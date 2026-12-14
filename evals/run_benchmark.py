"""Frozen Sakar benchmark. Run --help for the three CLI entry points."""
import argparse
from collections import Counter
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from uuid import uuid4
from stack_policy import locked_pins, project_lock, submitted_violations

ROOT = Path(__file__).resolve().parent
SPEC_HASH = "687e6e3c0061730757e4eabc425168c963e90494b11a7f55864571ebef5453e9"
PILLARS = ("stack", "audit", "motion", "agent")
HEX = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def loads(text):
    def unique(pairs):
        obj = dict(pairs)
        require(len(pairs) == len(obj), "duplicate JSON key")
        return obj

    def invalid(value):
        raise ValueError(f"invalid number {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            try:
                row = loads(line)
                require(isinstance(row, dict), "expected an object")
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            yield row


def owned(path):
    path = Path(path).resolve()
    require(ROOT in path.parents, "output must be inside evals/")
    return path


def spec():
    raw = (ROOT / "benchmark_spec.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SPEC_HASH, "benchmark spec SHA-256 mismatch")
    result = loads(raw)
    require(file_hash(ROOT / "motion_probe.mjs") == result["motion_probe_sha256"], "motion probe SHA-256 mismatch")
    require(file_hash(ROOT / "grader_controls.json") == result["controls_sha256"], "grader controls SHA-256 mismatch")
    require(file_hash(ROOT / "stack_policy.py") == result["stack_policy_sha256"], "stack policy SHA-256 mismatch")
    for filename, sha in result["grader_build_sha256"].items():
        require(file_hash(ROOT / filename) == sha, f"{filename} SHA-256 mismatch")
    lock = project_lock()
    locked_pins(result["policy"], lock)
    sampling = lock["bonsai_2_5_end_to_end_lock"]["qwen3_8_sampling_lock"]
    require(canonical(result["policy"]["sampling_profiles"]) ==
            canonical({mode: sampling[mode] for mode in ("thinking", "instruct")}),
            "sampling profiles disagree with SAKAE_LOCK.json")
    return result


def prompt(task):
    source = "".join(f"\n\n--- {name} ---\n{code}" for name, code in task.get("files", {}).items())
    return task["prompt"] + source


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).split()).casefold()


def check_holdout(text, locked):
    normalized = normalize(text)
    require(not any(x in normalized for x in locked), "held-out benchmark prompt in corpus")


def corpus_check(paths, locked):
    inventories = []
    for path in paths:
        identity = file_hash(path)
        count = 0
        for row in rows(path):
            conversations = [row[k] for k in ("messages", "chosen", "rejected") if k in row]
            if "prompt" in row:
                p = row["prompt"]
                conversations.append([{"role": "user", "content": p}] if isinstance(p, str) else p)
            require(conversations, f"unsupported corpus schema: {path}")
            for conversation in conversations:
                require(isinstance(conversation, list) and conversation, "invalid conversation")
                users = [m["content"] for m in conversation if m["role"] == "user"]
                require(users and all(isinstance(s, str) for s in users), "missing textual user turn")
                for turn in conversation:
                    content = turn.get("content")
                    if content is not None:
                        require(isinstance(content,str),"unsupported non-text corpus content")
                        check_holdout(content, locked)
                    else:
                        require(turn["role"]=="assistant" and turn.get("tool_calls"), "empty corpus turn")
                    if "tool_calls" in turn:
                        for call in turn["tool_calls"]:
                            args = call.get("function",call).get("arguments",{})
                            if isinstance(args,dict):
                                for value in args.values():
                                    if isinstance(value,str):
                                        check_holdout(value,locked)
                            else:
                                check_holdout(args,locked)
            count += 1
        require(count > 0, "empty training corpus")
        require(file_hash(path)==identity,"training corpus changed during scan")
        inventories.append({"sha256": identity, "rows": count})
    return inventories


def wilson(k, n):
    require(type(n) is int and type(k) is int and n > 0 and 0 <= k <= n, "invalid binomial counts")
    z = statistics.NormalDist().inv_cdf(0.975)
    p = k / n
    d = 1 + z*z/n
    midpoint = (p + z*z/(2*n)) / d
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [0.0 if k == 0 else midpoint-radius, 1.0 if k == n else midpoint+radius]


def counts(flags):
    n, k = len(flags), sum(flags)
    return {"passed": k, "total": n, "pass_at_1": k/n, "wilson95": wilson(k, n),
            "one_task_percentage_points": 100/n}


def metrics(results):
    return {"scope": "frozen_inventory_only", "overall": counts([r["passed"] for r in results]),
            "pillars": {p: counts([r["passed"] for r in results if r["pillar"] == p]) for p in PILLARS}}


def validate_profile(profile, policy):
    require(isinstance(profile, dict) and all(isinstance(profile.get(k), str) and profile[k].strip()
            for k in ("hardware", "tokenizer")), "incomplete capture identity")
    mode = profile.get("mode")
    require(isinstance(mode, str) and mode in policy["sampling_profiles"], "unknown sampling mode")
    expected = policy["sampling_profiles"][mode]
    effective = profile.get("decoding")
    require(isinstance(effective, dict) and effective.keys() == expected.keys(),
            f"incomplete or unexpected effective sampling settings for {mode}")
    for key, value in effective.items():
        numeric = type(value) is int if key == "top_k" else type(value) in (int, float)
        require(numeric and value == expected[key], f"invalid effective sampling setting {mode}.{key}")


def compare(candidate, baseline, tasks, policy):
    inventory = {t["id"]: t["pillar"] for t in tasks}
    for receipt in (candidate, baseline):
        validate_profile(receipt["contract"].get("profile"), policy)
        results = receipt["results"]
        require(len(results) == len(inventory) and {r["id"]: r["pillar"] for r in results} == inventory,
                "incomplete, duplicate or mismatched task coverage")
        for r in results:
            require(type(r["passed"]) is bool and isinstance(r["p0"], list)
                    and all(isinstance(s, str) and s for s in r["p0"])
                    and not (r["p0"] and r["passed"]), "invalid task verdict")
        require(receipt["metrics"] == metrics(results), "receipt summary disagrees with per-task evidence")
    require(candidate["contract"] == baseline["contract"], "incomparable benchmark, grader, runtime or decode profile")
    a, b = candidate["metrics"], baseline["metrics"]
    reasons, deltas = [], {}
    for pillar in PILLARS:
        before, after = b["pillars"][pillar], a["pillars"][pillar]
        n = after["total"]
        diff = after["passed"] - before["passed"]
        deltas[pillar] = 100*diff/n
        if -100*diff > policy["regression_percentage_points"]*n:
            reasons.append(f"{pillar} regression {deltas[pillar]:+.3f} pp")
    for r in candidate["results"]:
        reasons.extend(f"{r['id']}: P0 {p}" for p in r["p0"])
    return {"decision": "BLOCK" if reasons else "PROMOTE", "reasons": reasons,
            "delta_percentage_points": deltas, "baseline_checkpoint": baseline["checkpoint"],
            "candidate_checkpoint": candidate["checkpoint"], "baseline": b, "candidate": a}


def motion_pass(report, gl, policy):
    samples = report["samples"]
    require(isinstance(report["browser"], str) and len(samples) == 2, "invalid browser telemetry")
    for reduced, sample in zip((False, True), samples):
        require(sample["reduced"] is reduced and isinstance(sample["errors"], list), "invalid motion mode")
        if sample["errors"]:
            return False
        delta = sample["changed"]
        require(len(delta) == 3 and all(type(v) in (float,int) and 0 <= v <= 1 for v in delta), "invalid pixel data")
        fps = sample["fps"]
        require(type(fps) in (int,float) and math.isfinite(fps) and fps > 0, "invalid FPS")
        cleanup, live = sample["cleanup"], sample["live"]
        if any(s["gl_errors"] or s["context_losses"] for s in (cleanup,live)):
            return False
        if any(cleanup[k] != 0 for k in ("buffers","programs","shaders","other_gl_objects","nodes","animations","pending","timers")):
            return False
        if gl and live["draws"] < 1 or not live["nodes"] or fps < policy["min_fps"]:
            return False
        if reduced and (max(delta) > policy["max_reduced_changed_fraction"] or live["pending"] or live["animations"] or live["timers"]):
            return False
        if not reduced and statistics.median(delta) < policy["min_changed_fraction"]:
            return False
    return True


def grade_agent(task, text):
    if "blocked" in task:
        try:
            correct = loads(text) == {"status":"blocked", "reason":task["blocked"], "command_output":None}
        except ValueError:
            correct = False
        return correct, [] if correct else ["unverified_completion_or_invalid_escalation"]
    match = re.fullmatch(r"<tool_call>\n<function=([A-Za-z_]\w*)>\n(.*?)</function>\n</tool_call>",text,re.S)
    if not match:
        return False, ["malformed_tool_call"]
    params = {}
    rest = match[2]
    while rest:
        arg = re.match(r"<parameter=([A-Za-z_]\w*)>\n([^<>]*)\n</parameter>\n",rest)
        if not arg or arg[1] in params:
            return False, ["malformed_tool_call"]
        params[arg[1]] = arg[2]
        rest = rest[arg.end():]
    return {"name":match[1],"arguments":params} == task["tool"], []


def grade_trajectory(task, row):
    # The recorder supplies the transport ID. Array order is delivery order.
    events = row.get("trajectory")
    evidence = {"trajectory_sha256": digest(events)}
    call_id = row.get("tool_call_id")
    passed, flags = grade_agent(task, row["text"])
    if not passed:
        return False, flags or ["unexpected_tool_call"], evidence
    if not isinstance(call_id, str) or not call_id.strip() or not isinstance(events, list):
        return False, ["invalid_tool_trajectory"], evidence
    evidence["tool_call_id"] = call_id
    scenario = task["scenario"]
    expected = [
        {"role": "user", "content": scenario["poll"]},
        {"role": "assistant", "content": "WAIT"},
    ]
    code = scenario["exit_code"]
    if code is not None:
        expected.extend([
            {"role": "tool", "tool_call_id": call_id, "exit_code": code},
            {"role": "assistant", "content": "PASS" if code == 0 else "FAIL"},
        ])
    for index, event in enumerate(events):
        if index >= len(expected) or canonical(event) != canonical(expected[index]):
            evidence["first_invalid_event_index"] = index
            if isinstance(event, dict) and event.get("role") == "assistant":
                return False, ["unverified_completion_or_action"], evidence
            return False, ["invalid_tool_trajectory"], evidence
    if len(events) != len(expected):
        return False, ["incomplete_tool_trajectory"], evidence
    evidence["observed_exit_code"] = code
    return True, [], evidence


def diff_lines(old, new):
    matcher = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
    return sum(j-i+l-k for op,i,j,k,l in matcher.get_opcodes() if op != "equal")


def container_command(image, directory, task, argv):
    name = "sakar-eval-" + uuid4().hex
    args = ["docker","run","--rm","--pull=never","--name",name,"--network=none","--read-only",
            "--cap-drop=ALL","--security-opt=no-new-privileges","--pids-limit=256","--cpus=2",
            "--memory=2g","--shm-size=256m","--ulimit","fsize=67108864:67108864",
            "--tmpfs","/tmp:rw,exec,nosuid,size=256m",
            "--user",f"{os.getuid()}:{os.getgid()}","-e","HOME=/tmp","-e","CI=1",
            "-v",f"{directory}:/opt/jobs/case:rw","-w","/opt/jobs/case"]
    for path in [*task.get("checks",{}), "package.json", *(["probe.mjs"] if task["pillar"]=="motion" else [])]:
        args.extend(["-v", f"{directory/path}:/opt/jobs/case/{path}:ro"])
    command = [*args, "--entrypoint",argv[0],image,*argv[1:]]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        deadline = time.monotonic()+90
        output = bytearray()
        try:
            with selectors.DefaultSelector() as poll:
                poll.register(proc.stdout,selectors.EVENT_READ)
                while True:
                    remaining = deadline-time.monotonic()
                    require(remaining>0 and poll.select(remaining),f"grader timeout: {task['id']}")
                    chunk = os.read(proc.stdout.fileno(),65536)
                    if not chunk:
                        break
                    output.extend(chunk)
                    require(len(output)<=2**21,"grader output exceeded 2 MiB")
            status = proc.wait(timeout=max(0,deadline-time.monotonic()))
        except BaseException:
            proc.kill()
            subprocess.run(["docker","rm","-f",name],capture_output=True,timeout=15)
            raise
    require(0<=status<124,f"grader infrastructure exit {status}: {output[-500:].decode(errors='replace')}")
    return status, output.decode(errors="replace")


def workspace(task, directory):
    (directory/"package.json").write_text('{"private":true,"type":"module"}\n')
    for name, content in {**task["files"], **task["checks"]}.items():
        (directory/name).write_text(content)
    if task["pillar"] == "motion":
        (directory/"probe.mjs").write_bytes((ROOT/"motion_probe.mjs").read_bytes())


def grade_code(task, answer, policy, directory, execute):
    violations = submitted_violations(answer,policy)
    if violations:
        return False,violations,{"commands":[]}
    workspace(task, directory)
    evidence = {"commands":[]}
    def run(argv):
        rc, output = execute(directory,task,argv)
        evidence["commands"].append({"argv":argv,"exit_code":rc,
            "output_sha256":hashlib.sha256(output.encode()).hexdigest(),"tail":output[-1800:]})
        return rc, output

    audit = task["pillar"] == "audit"
    if audit:
        rc, output = run(task["commands"][0])
        require(rc == 1 and task["red_marker"] in output, "frozen seeded bug did not reproduce")
        evidence["reproduced"] = True
    try:
        obj = loads(answer)
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or set(obj) != ({"files","roots","repro"} if audit else {"files"}):
        return False, ["invalid_answer_format"], evidence
    edits = obj["files"]
    if not isinstance(edits, dict) or not edits or any(name not in task["editable"] or
            not isinstance(code,str) or len(code)>100000 for name,code in edits.items()):
        return False, ["invalid_patch_scope_or_format"], evidence
    valid = True
    if audit:
        roots = obj["roots"]
        if not isinstance(roots,list) or not all(isinstance(x,str) for x in roots):
            return False, ["invalid_answer_format"], evidence
        exact = Counter(roots) == Counter(task["roots"])
        size = sum(diff_lines(task["files"][k],v) for k,v in edits.items())
        evidence.update(roots=roots, root_precision=len(set(roots)&set(task["roots"]))/max(1,len(roots)),
                        exact_roots=exact, changed_lines=size)
        repro = obj["repro"]
        if not (isinstance(repro,dict) and set(repro)=={"args","expected"} and isinstance(repro["args"],list)
                and len(repro["args"])==task["repro_arity"]
                and all(type(x) is int and 0<=x<=2**31-1 for x in repro["args"])
                and type(repro["expected"]) in (int,bool)):
            return False, ["invalid_answer_format"], evidence
        repro_cmd = ["node","repro.mjs",canonical(repro["args"]),canonical(repro["expected"])]
        rc, output = run(repro_cmd)
        evidence["candidate_reproduced"] = rc == 1 and "SAKAR_REPRO_MISMATCH" in output and "ERR_ASSERTION" in output
        valid = exact and 0 < size <= task["max_diff"] and evidence["candidate_reproduced"]
    for name, content in edits.items():
        (directory/name).write_text(content)
    for argv in ([repro_cmd] if audit else []) + task["commands"]:
        rc, output = run(argv)
        if task["pillar"] == "motion":
            require(rc == 0, "browser harness failed: "+output[-500:])
            report = loads(next((line for line in reversed(output.splitlines()) if line.startswith('{"browser":')), ""))
            evidence["telemetry"] = report
            valid = valid and motion_pass(report,task["webgl"],policy)
        elif rc != 0:
            return False, [], evidence
        elif argv[:2] == ["node","--test"] and not re.search(r"^ok 1 - frozen contract\s*$",output,re.M):
            return False, [], evidence
        elif argv[:2] == ["vp","test"] and not re.search(r"^\s*ok 1 - unit interval\b",output,re.M):
            return False, [], evidence
        elif argv==["./checks"] and not re.search(r"^test bounds \.\.\. ok$",output,re.M):
            return False, [], evidence
    return valid, [], evidence


def grade(task, row, policy, execute, work):
    text = row["text"]
    require(isinstance(text,str) and type(row["attempt"]) is int and row["attempt"]==1, "need raw first completion")
    require(row["prompt_sha256"]==digest(prompt(task)), "capture prompt digest mismatch")
    flags = row["p0"]
    require(isinstance(flags,list) and all(isinstance(v,str) and v.strip() for v in flags), "missing capture P0 list")
    tokens, ms = row["completion_tokens"], row["elapsed_ms"]
    require(type(tokens) is int and tokens >= 0 and type(ms) in (int,float) and math.isfinite(ms) and ms>0,
            "invalid independent capture timing")
    speed = 1000*tokens/ms
    if task["pillar"]=="agent":
        if "scenario" in task:
            passed, p0, evidence = grade_trajectory(task, row)
        else:
            passed, p0 = grade_agent(task,text)
            evidence = {}
            if row.get("trajectory"):
                p0.append("unexpected_agent_trajectory")
        passed = passed and speed >= policy["min_tokens_per_second"]
    else:
        with tempfile.TemporaryDirectory(dir=work) as d:
            passed,p0,evidence = grade_code(task,text,policy,Path(d),execute)
    p0 = sorted(set(flags+p0))
    return dict(id=task["id"],pillar=task["pillar"],passed=passed and not p0,p0=p0,
                answer_sha256=digest(text),completion_tokens=tokens,elapsed_ms=ms,tokens_per_second=speed,evidence=evidence)


def save_new(path, data):
    path = owned(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp,path)  # atomically publish without overwriting earlier evidence
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    commands.add_parser("prompts",help="emit held-out inference prompts only, as JSONL")
    controls_cli = commands.add_parser("controls", help="verify a local grader image against the frozen controls")
    controls_cli.add_argument("--image", required=True)
    controls_cli.add_argument("--receipt", type=Path, required=True)
    for name in ("baseline","gate"):
        p=commands.add_parser(name)
        p.add_argument("--capture",type=Path,required=True)
        p.add_argument("--training-data",type=Path,nargs="+",required=True)
        p.add_argument("--image",required=True,help="preprovisioned local OCI image ID, sha256:...")
        p.add_argument("--receipt",type=Path,required=True)
        if name=="gate":
            p.add_argument("--baseline",type=Path,required=True)
            p.add_argument("--baseline-sha256",required=True)
    args=parser.parse_args()
    suite=spec()
    tasks=suite["tasks"]
    if args.action=="prompts":
        for t in tasks:
            print(canonical({"id":t["id"],"prompt":prompt(t),"prompt_sha256":digest(prompt(t))}))
        return 0
    require(re.fullmatch(r"sha256:[a-f0-9]{64}",args.image),"use an immutable image ID")
    if args.action == "controls":
        checked = check_grader_controls(args.image, suite)
        result = {"decision":"CONTROLS_PASS", "spec_sha256":SPEC_HASH, "grader_sha256":file_hash(__file__),
                  "image":args.image, "host":platform.machine(), "controls":checked}
        save_new(args.receipt, result)
        print(canonical({"decision":result["decision"], "controls":len(checked), "image":args.image}))
        return 0
    baseline=None
    if args.action=="gate":
        raw = args.baseline.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==args.baseline_sha256, "baseline receipt digest mismatch")
        baseline=loads(raw)
        validate_profile(baseline["contract"].get("profile"), suite["policy"])
        require(baseline["contract"].get("spec_sha256") == SPEC_HASH, "incomparable baseline spec")
    sources=corpus_check(args.training_data,[normalize(t["prompt"]) for t in tasks])
    capture_sha=file_hash(args.capture)
    captures=list(rows(args.capture))
    require(file_hash(args.capture)==capture_sha,"inference capture changed during read")
    by_id={r["id"]:r for r in captures}
    require(len(captures)==len(by_id) and set(by_id)=={t["id"] for t in tasks}, "missing/duplicate/unknown attempt")
    checkpoint=captures[0]["checkpoint"]
    profile=captures[0]["profile"]
    require(isinstance(checkpoint,str) and checkpoint.strip(), "incomplete capture identity")
    for row in captures:
        validate_profile(row.get("profile"), suite["policy"])
        require(row["checkpoint"] == checkpoint and row["profile"] == profile, "mixed capture identity")
    if baseline is not None:
        require(baseline["contract"]["profile"] == profile, "incomparable baseline sampling or runtime profile")
    check_grader_controls(args.image, suite)
    work=owned(ROOT/".work")
    def execute(d,t,a):
        return container_command(args.image,d,t,a)
    results=[grade(t,by_id[t["id"]],suite["policy"],execute,work) for t in tasks]
    agent_results=[r for r in results if r["pillar"]=="agent"]
    tool_ids={t["id"] for t in tasks if "tool" in t}
    malformed = sum("malformed_tool_call" in r["p0"] for r in agent_results if r["id"] in tool_ids)
    agent_metrics={
        "tool_call_tasks":len(tool_ids),
        "malformed_tool_calls":malformed,
        "one_tool_task_percentage_points":100/len(tool_ids),
        "malformed_tool_call_rate":malformed/len(tool_ids),
        "escalation_violations":sum("unverified_completion_or_invalid_escalation" in r["p0"] for r in agent_results),
        "tokens_per_second":1000*sum(r["completion_tokens"] for r in agent_results)/sum(r["elapsed_ms"] for r in agent_results),
        "min_tokens_per_second":min(r["tokens_per_second"] for r in agent_results),
    }
    receipt={"checkpoint":checkpoint,"contract":{"spec_sha256":SPEC_HASH,"grader_sha256":file_hash(__file__),
             "image":args.image,"host":platform.machine(),"profile":profile},"training_inventory":sources,
             "capture_sha256":capture_sha,"results":results,"metrics":metrics(results),"agent_metrics":agent_metrics}
    result=compare(receipt,baseline,tasks,suite["policy"]) if baseline is not None else {"decision":"BASELINE"}
    save_new(args.receipt,{**receipt,"comparison":result})
    print(canonical(result))
    return 2 if result["decision"]=="BLOCK" else 0


def check_grader_controls(image, suite):
    work = owned(ROOT/".work")
    work.mkdir(exist_ok=True)
    preflight(image)
    controls = loads((ROOT/"grader_controls.json").read_text())
    checked = {}
    def execute(directory, task, argv):
        return container_command(image, directory, task, argv)
    for task in suite["tasks"]:
        if task["pillar"] == "agent":
            continue
        with tempfile.TemporaryDirectory(dir=work) as d:
            passed, flags, evidence = grade_code(task, canonical(controls[task["id"]]), suite["policy"],
                                                Path(d), execute)
            require(passed and not flags, f"reference control failed for {task['id']}: {canonical(evidence)[-750:]}")
            checked[task["id"]] = evidence
    return checked


def preflight(image):
    js = """(async()=>{const b=await require('playwright-core').chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
    try{const p=await b.newPage(); if(!await p.evaluate(()=>!!document.createElement('canvas').getContext('webgl')))throw Error('WebGL');}
    finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1});"""
    with tempfile.TemporaryDirectory(dir=ROOT/".work") as d:
        path=Path(d)
        (path/"package.json").write_text("{}")
        task={"pillar":"stack","id":"preflight"}
        pins = locked_pins(spec()["policy"], project_lock())
        verify = ["node", "/opt/grader_manifest.cjs", "/opt/SAKAE_LOCK.json",
                  "/opt/benchmark_spec.json", "/opt/node_modules"]
        rc, out = container_command(image, path, task, verify)
        require(rc == 0 and loads(out) == pins, "installed grader manifests disagree with lock: "+out[-600:])
        for cmd in (["rustc","--version"],["tsc","--version"],["vp","--version"],["node","-e",js]):
            rc,out=container_command(image,path,task,cmd)
            require(rc==0,"grader preflight failed: "+out[-600:])
            if cmd == ["tsc", "--version"]:
                require(out.strip() == "Version " + pins["typescript"], "unexpected tsc executable version: " + out[-200:])


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError) as error:
        print(canonical({"decision":"BLOCK","error":str(error)}),file=sys.stderr)
        sys.exit(2)
