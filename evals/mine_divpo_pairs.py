"""Mine same-checkpoint preferences from captured completions and independent grader artifacts."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import os
import re
import sys
import tempfile
import unicodedata

from run_benchmark import (HEX, ROOT, canonical, check_holdout, digest, file_hash, loads,
                           normalize, owned, require, rows, spec)
from stack_policy import submitted_violations

TAXONOMY = frozenset(("svelte4_legacy","hallucinated_api","shallow_audit","layout_thrash",
                      "gpu_leak","malformed_tool_call","false_completion"))
MIN_VALID = 25
IDENTITY_VERSION = "sakae-prompt-family-v2"
ADMIN_HEADER = re.compile(r"(?:(?:record|case)\s+id(?:\s*:\s*|\s+)[\w.-]+|"
                          r"task\s*#\s*[\w.-]+)", re.I)


def semantic_turn(content):
    lines = unicodedata.normalize("NFKC", content).splitlines()
    for index, line in enumerate(lines):
        if line.strip() and not ADMIN_HEADER.fullmatch(line.strip()):
            return normalize("\n".join(lines[index:]))
    raise ValueError("user turn has no task content after administrative headers")


def family_identity(prompt_key, family):
    return prompt_key if family is None else digest(["task_family_id", family])


def assistant_body(message):
    """Serialize structured provider calls with the pinned Qwen trainer's whitespace."""
    calls = message.get("tool_calls")
    if not calls:
        return message["content"], True
    require(isinstance(calls,list), "invalid provider tool calls")
    content = (message.get("content") or "").strip()
    parts = []
    for call in calls:
        fn = call["function"]
        args = fn["arguments"]
        if isinstance(args,str):
            args = loads(args)
        require(isinstance(args,dict) and isinstance(fn["name"],str), "invalid structured tool call")
        body = [f"<tool_call>\n<function={fn['name']}>\n"]
        for key,value in args.items():
            value = value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
            body.append(f"<parameter={key}>\n{value}\n</parameter>\n")
        parts.append("".join(body)+"</function>\n</tool_call>")
    rendered = "\n".join(parts)
    if content:
        rendered = content + "\n\n" + rendered
    return rendered, False


def split_for(key):
    # Independent of checkpoint, grader, sampling order and the number of other prompts.
    return "valid" if int(digest(["sakar-split-v1",key])[:16],16) % 5 == 0 else "train"


def completions(records, locked, checkpoint):
    seen = {}
    prompt_families = {}
    for row in records:
        model = row.get("checkpoint",row.get("model"))
        require(model==checkpoint,"mixed or unexpected checkpoint")
        prefix = row.get("messages",row.get("prompt"))
        if isinstance(prefix,str):
            prefix = [{"role":"user","content":prefix}]
        require(isinstance(prefix,list) and prefix and prefix[-1]["role"] in ("user","tool"),
                "expected a prompt ending before the generated assistant turn")
        user_turns = []
        chat = []
        for msg in prefix:
            require(msg["role"] in ("system","user","assistant","tool"), "invalid chat role")
            content = assistant_body(msg)[0] if msg["role"]=="assistant" else msg["content"]
            require(isinstance(content,str) and content.strip(), "invalid text chat message")
            chat.append({"role":msg["role"],"content":content})
            if msg["role"]=="user":
                user_turns.append(content)
            check_holdout(content,locked)
        require(user_turns,"no user prompt")
        key = digest(semantic_turn(user_turns[-1]))
        family = row.get("task_family_id")
        if "task_family_id" in row:
            require(isinstance(family, str) and family.strip() and family == family.strip(),
                    "invalid task_family_id")
        family_key = family_identity(key, family)
        require(prompt_families.setdefault(key, family_key) == family_key,
                "conflicting task families for the same semantic prompt")
        if "split" in row:
            split = split_for(family_key)
            require(row["split"] in (split, "divpo_" + split), "task family crosses declared train/valid split")
        rid = row["id"]
        require(isinstance(rid,str) and rid.strip(),"invalid rollout ID")
        payload = row.get("response",row)
        if "choices" in payload:
            require(payload.get("model",model)==checkpoint,"response checkpoint mismatch")
            samples = [(c["index"],*assistant_body(c["message"])) if "message" in c
                       else (c["index"],c["text"],True) for c in payload["choices"]]
        elif "outputs" in payload:
            samples = [(c["index"],c["text"],True) for c in payload["outputs"]]
        else:
            samples = [(None,payload["text"],True)]
        require(samples,"empty inference response")
        for index,text,raw in samples:
            require(index is None or type(index) is int and index >= 0,"invalid sample index")
            ident = rid if index is None else f"{rid}#{index}"
            require(ident not in seen and isinstance(text,str),"invalid or duplicate completion ID")
            check_holdout(text,locked)
            seen[ident] = dict(id=ident,checkpoint=checkpoint,messages=chat,text=text,prompt_key=key,
                               family_key=family_key,task_family_id=family,raw=raw)
    require(seen,"empty rollout input")
    return seen


def binding(sample):
    fields = {k:sample[k] for k in ("id","checkpoint","messages","text")}
    if sample.get("task_family_id") is not None:
        fields["task_family_id"] = sample["task_family_id"]
    return digest(fields)


def join_verdicts(samples, verdicts, evidence_dir):
    seen = set()
    checked_logs = set()
    for v in verdicts:
        ident = v["id"]
        require(ident in samples and ident not in seen,"unmatched or duplicate grader verdict")
        seen.add(ident)
        sample = samples[ident]
        sha = v["evidence_sha256"]
        require(isinstance(sha,str) and HEX.fullmatch(sha),"invalid grader artifact digest")
        path = (evidence_dir / (sha+".json")).resolve()
        require(path.parent==evidence_dir.resolve(),"grader artifact outside evidence directory")
        raw=path.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==sha,"grader artifact digest mismatch")
        proof = loads(raw)
        require(proof["rollout_sha256"]==binding(sample),"grader artifact is for a different rollout")
        require(proof["status"]=="completed" and isinstance(proof["grader"],str) and proof["grader"].strip(),
                "grader did not complete")
        checks = proof["checks"]
        require(isinstance(checks,list) and checks,"missing checks")
        failed = set()
        for check in checks:
            rc = check["exit_code"]
            require(isinstance(check["name"],str) and check["name"].strip() and
                    type(rc) is int and 0 <= rc < 124 and HEX.fullmatch(check["output_sha256"]),
                    "invalid check or infrastructure failure")
            log_sha = check["output_sha256"]
            if log_sha not in checked_logs:
                log = (evidence_dir/(log_sha+".log")).resolve()
                require(log.parent==evidence_dir.resolve() and file_hash(log)==log_sha,
                        "grader output log digest mismatch")
                checked_logs.add(log_sha)
            tag = check["failure"]
            require(tag is None if rc==0 else tag in TAXONOMY,"invalid check failure taxonomy")
            if rc:
                failed.add(tag)
        tag = v["failure"]
        require(type(v["passed"]) is bool and v["passed"] == (not failed) and
                (tag in failed if failed else tag is None),"verdict contradicts independent checks")
        require(tag!="malformed_tool_call" or sample["raw"],"wire-format failure requires raw completion text")
        sample.update(passed=v["passed"],failure=tag,evidence=sha)
    require(seen==set(samples),"rollout missing ground-truth verdict")


def mine(samples):
    policy=spec()["policy"]
    buckets = defaultdict(list)
    for s in samples.values():
        if s["passed"]:
            for body in [s["text"],*(m["content"] for m in s["messages"] if m["role"]=="assistant")]:
                violations=submitted_violations(body,policy)
                require(not violations, f"positive rollout {s['id']} violates stack policy: {violations}")
        buckets[canonical(s["messages"])].append(s)
    pairs = defaultdict(dict)
    skipped = Counter()
    for group in buckets.values():
        outcomes = defaultdict(set)
        for s in group:
            outcomes[s["text"].strip()].add((s["passed"],s["failure"]))
        require(all(len(x)==1 for x in outcomes.values()),"inconsistent verdicts for identical output")
        passes = [s for s in group if s["passed"] and s["text"].strip()]
        failures = [s for s in group if not s["passed"]]
        if not passes or not failures:
            skipped["unpaired_prompt_contexts"] += 1
            continue
        chosen = min(passes,key=lambda s:(digest(s["text"]),s["id"]))
        for bad in failures:
            if not bad["text"].strip():
                skipped["empty_untrainable_rejections"]+=1
                continue
            tag,key = bad["failure"],bad["prompt_key"]
            family_key = bad["family_key"]
            split = split_for(family_key)
            pair = {"id":digest([binding(chosen),binding(bad)]),"axis":tag,"source_pool":tag,"split":split,
                    "checkpoint":bad["checkpoint"],"prompt_key":key,"family_key":family_key,
                    "task_family_id":bad["task_family_id"],
                    "chosen":chosen["messages"]+[{"role":"assistant","content":chosen["text"]}],
                    "rejected":bad["messages"]+[{"role":"assistant","content":bad["text"]}],
                    "provenance":{"chosen_id":chosen["id"],"chosen_evidence":chosen["evidence"],
                                  "rejected_id":bad["id"],"rejected_evidence":bad["evidence"]}}
            pool = pairs[split,tag]
            if family_key not in pool or pair["id"] < pool[family_key]["id"]:
                pool[family_key] = pair
    observed = sorted({s["failure"] for s in samples.values() if s["failure"] is not None})
    sizes = {t:{s:len(pairs[s,t]) for s in ("train","valid")} for t in observed}
    weak = {t:n for t,n in sizes.items() if n["valid"]<MIN_VALID or not n["train"]}
    require(observed,"no failing rollouts")
    require(not weak, "underpowered pools; no generation published: "+canonical(weak))
    out = {}
    for split in ("train","valid"):
        take = min(sizes[tag][split] for tag in observed)
        out[split] = sorted((pair for tag in observed for pair in
                            sorted(pairs[split,tag].values(),key=lambda p:p["id"])[:take]),key=lambda p:p["id"])
    staged = verify_disjoint(out)
    return out, {"eligible_by_pool":sizes, "missing_taxa":sorted(TAXONOMY-set(observed)),
                 "identity_version":IDENTITY_VERSION, "pool_counts":staged,
                 "published_by_pool":{s:{tag:n["rows"] for tag,n in pools.items()} for s,pools in staged.items()},
                 "skipped":dict(skipped)}


def verify_disjoint(out):
    families, turns = {}, {}
    prompt_families = {}
    counts = {}
    for split in ("train", "valid"):
        families[split], turns[split] = set(), set()
        by_pool = defaultdict(set)
        physical = Counter()
        for pair in out[split]:
            require(pair["split"] == split, "pair in wrong split")
            prefix = pair["chosen"][:-1]
            require(prefix == pair["rejected"][:-1], "chosen and rejected histories differ")
            history = [semantic_turn(m["content"]) for m in prefix if m["role"] == "user"]
            require(history and digest(history[-1]) == pair["prompt_key"], "invalid serialized prompt key")
            key = family_identity(pair["prompt_key"], pair["task_family_id"])
            require(key == pair["family_key"] and split_for(key) == split, "task family crosses train/valid split")
            require(prompt_families.setdefault(pair["prompt_key"], key) == key,
                    "conflicting task families for the same semantic prompt")
            tag = pair["source_pool"]
            require(tag == pair["axis"] and tag in TAXONOMY, "invalid serialized source pool")
            by_pool[tag].add(key)
            physical[tag] += 1
            families[split].add(key)
            turns[split].update(history)
        counts[split] = {tag:{"rows":physical[tag], "distinct_families":len(keys)}
                         for tag,keys in by_pool.items()}
    require(families["train"].isdisjoint(families["valid"]), "task family crosses train/valid split")
    require(turns["train"].isdisjoint(turns["valid"]), "shared user turn across train and validation histories")
    require(counts["train"] and counts["train"].keys() == counts["valid"].keys(),
            "missing serialized train or validation pool")
    for split, pools in counts.items():
        for tag, n in pools.items():
            require(n["distinct_families"] == n["rows"], f"duplicate serialized family in {split}/{tag}")
            require(split != "valid" or n["distinct_families"] >= MIN_VALID,
                    f"underpowered serialized pool {tag}: {n['distinct_families']} validation families")
    return counts


def publish(out, report, dest):
    dest=owned(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    require(not dest.exists(),"output generation already exists; choose a new directory")
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        directory=Path(stage)/"generation"
        directory.mkdir()
        for s,pairs in out.items():
            with (directory/f"divpo_{s}_sakar.jsonl").open("w",encoding="utf-8") as stream:
                for p in pairs:
                    stream.write(canonical(p)+"\n")
        actual = verify_disjoint({s: rows(directory/f"divpo_{s}_sakar.jsonl") for s in ("train", "valid")})
        require(actual == report["pool_counts"], "serialized pool counts differ from mining inventory")
        (directory/"manifest.json").write_text(canonical({**report,"files":{
            p.name:file_hash(p) for p in directory.glob("*.jsonl")}})+"\n")
        os.rename(directory,dest)  # one filesystem transition for both splits and the manifest


def historical_turns(row):
    if "messages" in row:
        branches = [row["messages"]]
    elif "prompt_messages" in row:
        branches = [row["prompt_messages"] + row[k] for k in ("chosen_messages","rejected_messages")]
    else:
        branches = [row[k] for k in ("chosen","rejected")]
    result = set()
    for branch in branches:
        require(isinstance(branch, list), "invalid historical chat branch")
        turns = tuple(semantic_turn(m["content"]) for m in branch if m["role"] == "user")
        require(turns, "historical branch missing user turns")
        result.add(turns)
    return tuple(sorted(result))


def verify_existing_splits(manifest):
    """Audit externally assigned partitions without reassigning, mining, or writing rows."""
    require(manifest["version"] == "sakae-existing-split-lineage-v1", "unsupported lineage manifest")
    parts = manifest["splits"]
    require(set(parts) == {"sft_train","divpo_train","divpo_valid"}, "expected both training stages and DivPO validation")
    inputs = {}
    def bound_file(entry):
        path = Path(entry["path"]).resolve(strict=True)
        checksum = entry["sha256"]
        require(HEX.fullmatch(checksum) and file_hash(path) == checksum, f"changed lineage input: {path}")
        inputs[path] = checksum
        return path

    # A source ID alone is insufficient: require the same normalized user history on both branches.
    by_record = defaultdict(set)
    witnesses = defaultdict(list)
    corpus_paths = {bound_file(entry) for entry in parts.values()}
    require(len(corpus_paths) == len(parts), "split files alias one another")
    for artifact in manifest.get("supporting_files",[]):
        bound_file(artifact)
    for entry in manifest["sources"]:
        path = bound_file(entry)
        require(path not in corpus_paths and inputs[path] not in {inputs[p] for p in corpus_paths},
                "a split or byte-identical copy cannot witness its own lineage")
        require(entry["family_field"] in {"family","task_family_id","prompt_family","archetype"}, "unrecognized family field")
        for index, row in enumerate(rows(path), 1):
            family = row.get(entry["family_field"])
            if family is None:
                continue
            require(isinstance(family,str) and family.strip() == family and family, "invalid source family")
            identity = (row["id"], historical_turns(row))
            by_record[identity].add(normalize(family))
            witnesses[identity].append((entry["sha256"],index))
    family_sets, turn_sets = defaultdict(set), defaultdict(set)
    valid_members = defaultdict(list)
    unknown, conflicts, coverage = {}, {}, {}
    for split, part in parts.items():
        path = bound_file(part)
        side = "valid" if split.endswith("valid") else "train"
        seen = set()
        unresolved, ambiguous, resolved = [], [], []
        for row in rows(path):
            ident = row["id"]
            require(isinstance(ident,str) and ident and ident not in seen, f"invalid or duplicate ID in {split}")
            seen.add(ident)
            turns = historical_turns(row)
            turn_sets[side].update(t for history in turns for t in history)
            identity = (ident, turns)
            families = by_record.get(identity, set())
            embedded = row.get("task_family_id",row.get("family"))
            if families and embedded is not None and normalize(embedded) not in families:
                ambiguous.append(ident)
                continue
            if len(families) != 1:
                (ambiguous if families else unresolved).append(ident)
                continue
            family, = families
            family_sets[side].add(family)
            if side == "valid":
                valid_members[family].append(ident)
            resolved.append([ident, family, sorted(witnesses[identity])])
        require(bool(seen), f"empty split: {split}")
        coverage[split] = {"rows":len(seen),"resolved":len(resolved),"witnesses_sha256":digest(resolved)}
        unknown[split], conflicts[split] = unresolved, ambiguous
    shared_turns = sorted(turn_sets["train"] & turn_sets["valid"])
    shared_families = sorted(family_sets["train"] & family_sets["valid"])
    repeated = {f:ids for f,ids in sorted(valid_members.items()) if len(ids)>1}
    require(all(file_hash(p) == sha for p,sha in inputs.items()), "lineage input changed during verification")
    passed = not (any(unknown.values()) or any(conflicts.values()) or shared_turns or shared_families or repeated)
    return {"status":"PASS" if passed else "BLOCKED","coverage":coverage,"unknown_ids":unknown,
            "conflicting_ids":conflicts,"shared_user_turn_sha256":[digest(t) for t in shared_turns],
            "shared_known_families":shared_families,
            "train_exposed_valid_ids":{f:valid_members[f] for f in shared_families},
            "repeated_valid_families":repeated,"manifest_sha256":digest(manifest)}


def main():
    if sys.argv[1:2] == ["--verify-existing-splits"]:
        check = argparse.ArgumentParser(description="Read-only prompt and family audit of fixed historical splits")
        check.add_argument("--verify-existing-splits", type=Path, required=True, metavar="LINEAGE_MANIFEST")
        report = verify_existing_splits(loads(check.parse_args().verify_existing_splits.read_bytes()))
        print(canonical(report))
        if report["status"] != "PASS":
            raise SystemExit(1)
        return
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rollouts","verdicts","evidence-dir","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--checkpoint",required=True)
    args=p.parse_args()
    locked = [normalize(t["prompt"]) for t in spec()["tasks"]]
    rollout_sha,verdict_sha=file_hash(args.rollouts),file_hash(args.verdicts)
    data=completions(rows(args.rollouts),locked,args.checkpoint)
    join_verdicts(data,rows(args.verdicts),args.evidence_dir)
    out,report=mine(data)
    require(rollout_sha==file_hash(args.rollouts) and verdict_sha==file_hash(args.verdicts),
            "mining inputs changed during processing")
    report.update(checkpoint=args.checkpoint,rollouts_sha256=rollout_sha,
                  verdicts_sha256=verdict_sha,completions=len(data))
    publish(out,report,args.out)
    print(canonical(report))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,TypeError,OSError) as exc:
        sys.exit("BLOCK: "+str(exc))
