"""Read-only integrity check for a mined generation or a pair of historical trainer files."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

from mine_divpo_pairs import IDENTITY_VERSION, MIN_VALID, family_identity, semantic_turn, verify_disjoint
from run_benchmark import canonical, digest, file_hash, loads, require, rows


def inspect(train, valid, manifest=None):
    paths = {"train": train, "valid": valid}
    hashes = {s: file_hash(p) for s, p in paths.items()}
    families, turns, pools = {}, {}, {}
    prompt_families = {}
    problems = set()
    for split, path in paths.items():
        families[split], turns[split] = set(), set()
        by_pool, counts = defaultdict(set), Counter()
        for pair in rows(path):
            tag = pair["source_pool"]
            require(isinstance(tag, str) and tag, "missing source pool")
            prompts = set()
            for side in ("chosen", "rejected"):
                chat = pair[side]
                require(isinstance(chat, list) and chat and chat[-1]["role"] == "assistant",
                        "expected a trainer conversation ending in an assistant turn")
                history = [digest(semantic_turn(m["content"])) for m in chat if m["role"] == "user"]
                require(history, "missing user instruction")
                turns[split].update(history)
                prompts.add(history[-1])
            require(len(prompts) == 1, "chosen and rejected final user instructions differ")
            prompt = prompts.pop()
            family = pair.get("task_family_id")
            require(family is None or isinstance(family, str) and family and family.strip() == family,
                    "invalid task_family_id")
            key = family_identity(prompt, family)
            if prompt_families.setdefault(prompt, key) != key:
                problems.add("conflicting task families for the same instruction")
            families[split].add(key)
            by_pool[tag].add(key)
            counts[tag] += 1
        pools[split] = {tag: {"rows": counts[tag], "distinct_families": len(keys)}
                        for tag, keys in sorted(by_pool.items())}
    shared = sorted(families["train"] & families["valid"])
    shared_turns = sorted(turns["train"] & turns["valid"])
    if shared or shared_turns:
        problems.add("train/validation overlap")
    if not pools["valid"] or pools["train"].keys() != pools["valid"].keys():
        problems.add("missing train or validation pools")
    weak = [tag for tag, n in pools["valid"].items() if n["distinct_families"] < MIN_VALID]
    if weak:
        problems.add("underpowered validation pools")
    if any(n["rows"] != n["distinct_families"] for split in pools.values() for n in split.values()):
        problems.add("duplicate family within a pool and split")
    if manifest is not None:
        recorded = loads(manifest.read_bytes())
        require(recorded["identity_version"] == IDENTITY_VERSION, "stale identity version")
        require(recorded["files"] == {p.name: hashes[s] for s, p in paths.items()},
                "generation file digests disagree with manifest")
        staged = verify_disjoint({s: rows(p) for s, p in paths.items()})
        require(staged == recorded["pool_counts"] == pools, "manifest pool counts disagree with files")
        physical = {s:{tag:n["rows"] for tag,n in ps.items()} for s,ps in pools.items()}
        require(recorded["published_by_pool"] == physical, "published counts disagree with files")
    require(all(file_hash(p) == hashes[s] for s, p in paths.items()), "input changed during inspection")
    return dict(decision="BLOCK" if problems else "PASS", scope="split_and_pool_integrity",
                manifest_checked=manifest is not None, identity_version=IDENTITY_VERSION,
                file_sha256=hashes, pools=pools, underpowered_pools=weak,
                shared_family_keys=shared, shared_user_turn_hashes=shared_turns, reasons=sorted(problems))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "valid", "manifest"):
        parser.add_argument("--" + name, type=Path, required=name != "manifest")
    args = parser.parse_args()
    try:
        report = inspect(args.train, args.valid, args.manifest)
        print(canonical(report))
        sys.exit(0 if report["decision"] == "PASS" else 1)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        sys.exit("BLOCK: " + str(exc))
