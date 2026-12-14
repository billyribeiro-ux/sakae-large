"""Check an independently frozen paired study design, then summarize hash-bound grader receipts."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

from mine_divpo_pairs import semantic_turn
from run_benchmark import HEX, canonical, compare, corpus_check, file_hash, loads, prompt, require, rows, spec

# Two one-sided binomial limits with a simultaneous confidence level of at least 95%.
ALPHA = .025
TARGETS = {"audit": .02, "wire": .01}


def upper_limit(events, total):
    """Invert P_p(X <= events) = alpha. Log probabilities avoid tail underflow."""
    require(type(events) is int and type(total) is int and 0 <= events <= total and total > 0,
            "invalid study counts")
    if events == total:
        return 1.0
    if events == 0:
        return -math.expm1(math.log(ALPHA) / total)
    logs = [math.lgamma(total+1) - math.lgamma(i+1) - math.lgamma(total-i+1)
            for i in range(events+1)]
    low, high = events/total, 1.0
    for _ in range(52):
        p = (low + high) / 2
        if p == 1.0:
            break
        cdf = math.fsum(math.exp(term + i*math.log(p) + (total-i)*math.log1p(-p))
                        for i, term in enumerate(logs))
        if cdf > ALPHA:
            low = p
        else:
            high = p
    return high


def read_bound(path, expected):
    raw = path.read_bytes()
    require(HEX.fullmatch(expected) and hashlib.sha256(raw).hexdigest() == expected,
            f"SHA-256 mismatch for {path.name}")
    return loads(raw)


def design(suite):
    groups = {"audit":[], "wire":[]}
    ids, families, prompts = set(), set(), set()
    for task in suite["tasks"]:
        ident = task["id"]
        require(ident not in ids, "duplicate study task ID")
        ids.add(ident)
        if task["pillar"] == "audit":
            metric = "audit"
        elif task["pillar"] == "agent" and "tool" in task:
            metric = "wire"
        else:
            continue
        family = task.get("task_family_id")
        require(isinstance(family, str) and family.strip() == family and family, "missing study family ID")
        body = semantic_turn(prompt(task))
        require(family not in families and body not in prompts, "repeated study family or prompt")
        families.add(family)
        prompts.add(body)
        groups[metric].append(ident)
    for name, limit in TARGETS.items():
        minimum = math.ceil(math.log(ALPHA) / math.log1p(-limit))
        require(len(groups[name]) >= minimum, f"{name} needs at least {minimum} independent families")
    sampling = suite.get("holdout_study", {})
    for name in ("sampling_frame", "selection_method"):
        require(isinstance(sampling.get(name), str) and sampling[name].strip(), f"missing {name}")
    return groups


def review_training(suite, paths):
    declared = suite["holdout_study"]["training_corpora_sha256"]
    require(isinstance(declared, list) and declared and len(set(declared)) == len(declared),
            "invalid frozen training inventory")
    identities = [file_hash(path) for path in paths]
    require(sorted(identities) == sorted(declared), "training data differs from the frozen study inventory")
    reserved = {task["task_family_id"] for task in suite["tasks"] if task.get("task_family_id")}
    locked = [semantic_turn(task["prompt"]) for task in suite["tasks"]]
    inventory = corpus_check(paths, locked)
    for path, expected in zip(paths, identities, strict=True):
        for row in rows(path):
            require(row.get("task_family_id") not in reserved, "study family present in training data")
        require(file_hash(path) == expected, "training corpus changed during family review")
    return inventory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("design", "analyze"))
    cli.add_argument("--spec", type=Path, required=True)
    cli.add_argument("--spec-sha256", required=True)
    cli.add_argument("--training-data", type=Path, nargs="+", required=True)
    for name in ("baseline", "candidate"):
        cli.add_argument("--"+name, type=Path)
        cli.add_argument("--"+name+"-sha256")
    args = cli.parse_args()
    suite = read_bound(args.spec, args.spec_sha256)
    groups = design(suite)
    inventory = review_training(suite, args.training_data)
    summary = dict(scope="independent_family_study", spec_sha256=args.spec_sha256,
                   families={k:len(v) for k,v in groups.items()}, limits=TARGETS,
                   per_endpoint_alpha=ALPHA, sampling=suite["holdout_study"])
    if args.action == "design":
        print(canonical({**summary, "status":"DESIGN_CHECKED"}))
        return 0
    for name in ("baseline", "candidate"):
        require(getattr(args, name) and getattr(args, name+"_sha256"), f"need trusted {name} receipt and digest")
    base = read_bound(args.baseline, args.baseline_sha256)
    cand = read_bound(args.candidate, args.candidate_sha256)
    require(base["checkpoint"] != cand["checkpoint"], "need two distinct checkpoints")
    covered = {r["sha256"]:r["rows"] for r in inventory}
    seen = set()
    for receipt in (base, cand):
        require(receipt["training_inventory"], "missing receipt training inventory")
        for corpus in receipt["training_inventory"]:
            require(covered.get(corpus["sha256"]) == corpus["rows"], "unreviewed receipt training corpus")
            seen.add(corpus["sha256"])
    require(seen == covered.keys(), "frozen corpus inventory differs from the checkpoint receipts")
    require(base["contract"]["spec_sha256"] == args.spec_sha256, "baseline belongs to another inventory")
    contract = base["contract"]
    require(HEX.fullmatch(contract["grader_sha256"]) and contract["image"].startswith("sha256:")
            and HEX.fullmatch(contract["image"][7:]) and contract["host"], "incomplete grader identity")
    # The regular comparator checks both contracts, all hard stops, coverage and per-task metrics.
    policy = spec()["policy"]
    require(suite["policy"] == policy, "study policy differs from the release policy")
    decision = compare(cand, base, suite["tasks"], policy)["decision"]
    a, b = [{r["id"]:r for r in rec["results"]} for rec in (base, cand)]
    losses = sum(a[i]["passed"] and not b[i]["passed"] for i in groups["audit"])
    gains = sum(b[i]["passed"] and not a[i]["passed"] for i in groups["audit"])
    malformed = sum("malformed_tool_call" in b[i]["p0"] for i in groups["wire"])
    upper = {k:upper_limit(events,len(groups[k])) for k,events in (("audit",losses),("wire",malformed))}
    supported = decision == "PROMOTE" and all(upper[k] <= v for k,v in TARGETS.items())
    print(canonical({**summary, "status":"TARGETS_MET" if supported else "TARGETS_UNMET",
                     "release_decision":decision, "audit_losses":losses, "audit_gains":gains,
                     "audit_delta_pp":100*(gains-losses)/len(groups["audit"]), "malformed":malformed,
                     "upper_limits":upper, "baseline_sha256":args.baseline_sha256,
                     "candidate_sha256":args.candidate_sha256}))
    return 0 if supported else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(canonical({"status":"BLOCK", "error":str(exc)}), file=sys.stderr)
        sys.exit(2)
