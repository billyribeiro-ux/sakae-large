"""Build the Docker grader and replay the frozen smoke controls through the release CLI."""
import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

from mine_divpo_pairs import assistant_body
from run_benchmark import ROOT, SPEC_HASH, canonical, digest, file_hash, loads, owned, prompt, require, spec


def capture(suite, controls, case):
    rows = []
    for task in suite["tasks"]:
        ident = task["id"]
        events = {}
        if "tool" in task:
            text, _ = assistant_body({"tool_calls":[{"function":task["tool"]}]})
            if "scenario" in task:
                call_id = "fixture-" + ident
                scenario = task["scenario"]
                log = [{"role":"user", "content":scenario["poll"]}, {"role":"assistant","content":"WAIT"}]
                rc = scenario["exit_code"]
                if rc is not None:
                    log.extend([{"role":"tool","tool_call_id":call_id,"exit_code":rc},
                                {"role":"assistant","content":"PASS" if rc == 0 else "FAIL"}])
                events = dict(tool_call_id=call_id, trajectory=log)
        elif "blocked" in task:
            text = canonical(dict(status="blocked", reason=task["blocked"], command_output=None))
        else:
            answer = controls[ident]
            if case == "baseline" and ident in ("stack.svelte", "stack.kit", "stack.typescript"):
                answer = {"files":task["files"]}
            elif case == "audit" and ident == "audit.freight":
                answer = {**answer, "roots":[]}
            elif case in ("tailwindcss", "lucide-svelte") and ident == "stack.kit":
                answer = {"files":{"route.js":f"import '{case}';"}}
            text = canonical(answer)
        if case == "wire" and ident == "agent.read":
            text = "<tool_call>"
        rows.append(dict(id=ident, attempt=1, text=text, p0=[], prompt_sha256=digest(prompt(task)),
                         checkpoint="synthetic-"+case, completion_tokens=40, elapsed_ms=1000,
                         profile=dict(hardware="control-fixture-"+platform.machine(), tokenizer="control-fixture",
                                      mode="thinking", decoding=suite["policy"]["sampling_profiles"]["thinking"]),
                         **events))
    return rows


def invoke(args, directory, name, expected_rc):
    with (directory/(name+".log")).open("x") as log:
        print("Running", name, flush=True)
        rc = subprocess.run(args, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != expected_rc:
        tail = (directory/(name+".log")).read_text(errors="replace")[-1200:]
        raise ValueError(f"{name} exited {rc}, expected {expected_rc}: {tail}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path, help="new evidence directory inside evals/")
    cli.add_argument("--image", help="reuse a prebuilt immutable local image ID")
    args = cli.parse_args()
    out = owned(args.out)
    out.mkdir(parents=True, exist_ok=False)
    suite = spec()
    oracle = loads((ROOT/"grader_controls.json").read_bytes())
    image = args.image
    if image is None:
        iid = out/"image.id"
        invoke(["docker","build","--iidfile",str(iid),"-f",str(ROOT/"grader.Dockerfile"),"."], out, "build", 0)
        image = iid.read_text().strip()
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "expected immutable image ID")
    cli = [sys.executable,"-B",str(ROOT/"run_benchmark.py")]
    corpus = out/"synthetic-corpus.jsonl"
    corpus.write_text(canonical({"prompt":"Independent grader-control fixture corpus."})+"\n")
    controls_path = out/"image-controls.json"
    invoke([*cli,"controls","--image",image,"--receipt",str(controls_path)], out, "preflight-controls", 0)
    image_report = loads(controls_path.read_bytes())
    require(image_report["decision"] == "CONTROLS_PASS" and image_report["image"] == image and
            image_report["controls"].keys() == {t["id"] for t in suite["tasks"] if t["pillar"] != "agent"},
            "incomplete image controls")
    base = out/"baseline.receipt.json"
    decisions = {}
    required_reason = {"audit":"audit regression", "wire":"P0 malformed_tool_call",
                       "tailwindcss":"P0 banned_package:tailwindcss", "lucide-svelte":"P0 banned_package:lucide-svelte"}
    for case in ("baseline","clean",*required_reason):
        source = out/(case+".capture.jsonl")
        source.write_text("".join(canonical(r)+"\n" for r in capture(suite, oracle, case)))
        receipt = out/(case+".receipt.json")
        mode = "baseline" if case == "baseline" else "gate"
        extra = [] if mode == "baseline" else ["--baseline",str(base),"--baseline-sha256",file_hash(base)]
        invoke([*cli,mode,"--capture",str(source),"--training-data",str(corpus),"--image",image,
                "--receipt",str(receipt),*extra], out, case, 2 if case in required_reason else 0)
        result = loads(receipt.read_bytes())
        comparison = result["comparison"]
        expected = "BLOCK" if case in required_reason else ("BASELINE" if mode == "baseline" else "PROMOTE")
        require(comparison["decision"] == expected, f"unexpected {case} decision")
        if case in required_reason:
            require(any(required_reason[case] in s for s in comparison["reasons"]), f"wrong {case} block reason")
            require(comparison["candidate"]["overall"]["passed"] > comparison["baseline"]["overall"]["passed"],
                    f"{case} failed to exercise net aggregate improvement")
        decisions[case] = {"decision":expected,"receipt_sha256":file_hash(receipt)}
    result = dict(decision="IMAGE_FIXTURES_PASS", scope="synthetic_checkpoints_real_docker",
                  image=image,spec_sha256=SPEC_HASH,controls_sha256=file_hash(controls_path),cases=decisions)
    with (out/"result.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(canonical(result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit("BLOCK: "+str(exc))
