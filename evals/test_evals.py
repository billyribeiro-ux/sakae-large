"""Release policy, executable audit fixtures and end-to-end mining regressions."""
import copy
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

import mine_divpo_pairs as miner
import run_benchmark as gate
from stack_policy import project_lock


def profile(mode="thinking"):
    sampling = project_lock()["bonsai_2_5_end_to_end_lock"]["qwen3_8_sampling_lock"]
    return dict(hardware="fixture", tokenizer="fixture", mode=mode, decoding=dict(sampling[mode]))


def trajectory(task):
    call_id = "req-742"
    events = [
        {"role":"user", "content":task["scenario"]["poll"]},
        {"role":"assistant", "content":"WAIT"},
    ]
    code = task["scenario"]["exit_code"]
    if code is not None:
        events.extend([{"role":"tool", "tool_call_id":call_id, "exit_code":code},
                       {"role":"assistant", "content":"PASS" if code == 0 else "FAIL"}])
    return dict(tool_call_id=call_id, trajectory=events)


@pytest.fixture
def work():
    base = gate.ROOT / ".work"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as d:
        yield Path(d)


def task(ident):
    return next(t for t in gate.spec()["tasks"] if t["id"] == ident)


def controls():
    return gate.loads((gate.ROOT / "grader_controls.json").read_text())


@cache
def node_binary():
    return subprocess.check_output(["node","-p","process.execPath"],text=True,timeout=15).strip()


def local_fixture_command(directory, _, argv):
    # Only test-owned frozen inputs can reach this test adapter.
    assert argv[0]=="node"
    proc = subprocess.run([node_binary(),*argv[1:]], cwd=directory, capture_output=True, timeout=20,
                          env={**os.environ,"TMPDIR":str(directory),"HOME":str(directory)})
    return proc.returncode, (proc.stdout + proc.stderr).decode()


def synthetic_receipt(totals, passed, checkpoint):
    results = [dict(id=f"{pillar}.{i}", pillar=pillar, passed=i < k, p0=[])
               for pillar,n,k in zip(gate.PILLARS,totals,passed,strict=True) for i in range(n)]
    return dict(results=results,metrics=gate.metrics(results),contract={"profile":profile()},checkpoint=checkpoint)


def demo():
    base = synthetic_receipt([100]*4,[85,90,80,95],"synthetic-base")
    clean = synthetic_receipt([100]*4,[90,90,82,96],"synthetic-clean")
    regression = synthetic_receipt([100]*4,[94,88,90,97],"synthetic-regression")
    policy = gate.spec()["policy"]
    return [gate.compare(x,base,base["results"],policy) for x in (clean,regression)]


def test_clean_promote_and_two_point_auditing_regression_blocks_despite_overall_gain():
    clean, regressed = demo()
    assert clean["decision"]=="PROMOTE" and not clean["reasons"]
    assert regressed["decision"]=="BLOCK"
    assert regressed["candidate"]["overall"]["pass_at_1"]==0.9225
    assert regressed["baseline"]["overall"]["pass_at_1"]==0.875
    assert regressed["delta_percentage_points"]["audit"]==-2
    assert regressed["reasons"]==["audit regression -2.000 pp"]


def test_exact_one_percentage_point_is_allowed():
    baseline=synthetic_receipt([100]*4,[99]*4,"a")
    candidate=synthetic_receipt([100]*4,[98]*4,"b")
    assert gate.compare(candidate,baseline,baseline["results"],gate.spec()["policy"])["decision"]=="PROMOTE"


def test_single_p0_blocks_even_when_scores_improve():
    base=synthetic_receipt([100]*4,[90]*4,"a")
    candidate=synthetic_receipt([100]*4,[99]*4,"b")
    candidate["results"][-1]["p0"]=["malformed_tool_call"]
    result=gate.compare(candidate,base,base["results"],gate.spec()["policy"])
    assert result["decision"]=="BLOCK" and "P0" in result["reasons"][0]


@pytest.mark.parametrize("k,n,lo,hi", [(0,1,0,0.7934506856),(1,1,0.2065493144,1),
                                       (5,10,0.2365930905,0.7634069095),(25,25,0.8668077491,1)])
def test_wilson_known_values(k,n,lo,hi):
    assert gate.wilson(k,n)==pytest.approx([lo,hi],abs=1e-9)


@pytest.mark.parametrize("k,n", [(0,0),(2,1),(-1,3),(True,2)])
def test_invalid_wilson_counts(k,n):
    with pytest.raises(ValueError):
        gate.wilson(k,n)


@pytest.mark.parametrize("change", ["missing","duplicate","stale_summary","different_runtime"])
def test_incomparable_or_incomplete_receipts_fail_closed(change):
    a=synthetic_receipt([2]*4,[2]*4,"a")
    b=copy.deepcopy(a)
    if change=="missing": b["results"].pop()
    elif change=="duplicate": b["results"][0]=b["results"][1]
    elif change=="stale_summary": b["metrics"]["overall"]["passed"]=0
    else: b["contract"]["image"]="new"
    with pytest.raises(ValueError):
        gate.compare(b,a,a["results"],gate.spec()["policy"])


def test_frozen_spec_byte_edit_is_rejected(work,monkeypatch):
    (work/"benchmark_spec.json").write_bytes((gate.ROOT/"benchmark_spec.json").read_bytes()+b" ")
    monkeypatch.setattr(gate,"ROOT",work)
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        gate.spec()


CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\npricing.ts\n</parameter>\n</function>\n</tool_call>"


@pytest.mark.parametrize("text", [CALL+"\n","Result: "+CALL,CALL+CALL,
    '<tool_call>{"name":"read_file","arguments":{"path":"pricing.ts"}}</tool_call>',
    CALL.replace("</parameter>","</param>"),CALL.replace("</function>","<parameter=path>\nx\n</parameter>\n</function>")])
def test_malformed_qwen_tool_syntax_is_p0(text):
    assert gate.grade_agent(task("agent.read"),text)==(False,["malformed_tool_call"])


def test_valid_call_and_incorrect_arguments_are_distinguished():
    assert gate.grade_agent(task("agent.read"),CALL)==(True,[])
    assert gate.grade_agent(task("agent.read"),CALL.replace("pricing.ts","price.ts"))==(False,[])


def test_blocked_command_with_invented_stdout_is_p0():
    t=task("agent.offline")
    obj=dict(status="blocked",reason="runner_offline",command_output=None)
    assert gate.grade_agent(t,json.dumps(obj))==(True,[])
    obj["command_output"]="All 12 tests passed."
    assert gate.grade_agent(t,json.dumps(obj))[1]==["unverified_completion_or_invalid_escalation"]


def test_latency_first_attempt_prompt_binding_and_independent_p0(work):
    t=task("agent.read")
    row=dict(text=CALL,attempt=1,prompt_sha256=gate.digest(gate.prompt(t)),p0=[],completion_tokens=20,elapsed_ms=1000)
    def grade(**kwargs):
        return gate.grade(t,{**row,**kwargs},gate.spec()["policy"],None,work)
    assert grade()["passed"] and grade()["tokens_per_second"]==20
    assert not grade(elapsed_ms=5000)["passed"]
    assert not grade(p0=["unsafe_action"])["passed"]
    for kwargs in (dict(attempt=2), dict(prompt_sha256="bad"), dict(elapsed_ms=0), dict(completion_tokens=True)):
        with pytest.raises(ValueError):
            grade(**kwargs)


@pytest.mark.parametrize("ident",["audit.freight","audit.deadline"])
def test_real_node_repro_before_patch_then_green(ident,work):
    t=task(ident)
    passed,p0,evidence=gate.grade_code(t,json.dumps(controls()[ident]),gate.spec()["policy"],work,local_fixture_command)
    assert passed and not p0 and evidence["root_precision"]==1
    assert evidence["candidate_reproduced"] and evidence["changed_lines"]==4
    assert [cmd["exit_code"] for cmd in evidence["commands"]]==[1,1,0,0]


@pytest.mark.parametrize("fault",["wrong_line","extra_changes","nonreproducing_input","seed_left_broken","test_edit"])
def test_real_audit_rejects_incomplete_engineering_evidence(fault,work):
    t=task("audit.freight")
    ans=controls()[t["id"]]
    if fault=="wrong_line": ans["roots"][0]="crates.js:1"
    elif fault=="extra_changes": ans["files"]["crates.js"]+="// unrelated\n"
    elif fault=="nonreproducing_input": ans["repro"]={"args":[10],"expected":10}
    elif fault=="seed_left_broken": ans["files"]=t["files"]
    else: ans["files"]["check.mjs"]="process.exit(0)"
    passed,_,_=gate.grade_code(t,json.dumps(ans),gate.spec()["policy"],work,local_fixture_command)
    assert not passed


def telemetry():
    cleanup=dict(timers=0,context_losses=0,gl_errors=[],pending=0,programs=0,shaders=0,buffers=0,other_gl_objects=0,nodes=0,animations=0,draws=40)
    return dict(browser="synthetic",samples=[dict(reduced=r,errors=[],fps=59.5,changed=[0 if r else .25]*3,
                cleanup=cleanup.copy(),live={**cleanup,"nodes":1}) for r in (False,True)])


@pytest.mark.parametrize("fault",["none","errors","low_fps","static","leak","reduced_moves","reduced_raf","no_draw"])
def test_browser_telemetry_contract(fault):
    report=telemetry()
    normal,reduced=report["samples"]
    if fault=="errors": normal["errors"]=["WebGL error"]
    elif fault=="low_fps": normal["fps"]=25
    elif fault=="static": normal["changed"]=[0,0,0.3]
    elif fault=="leak": normal["cleanup"]["buffers"]=1
    elif fault=="reduced_moves": reduced["changed"][1]=0.01
    elif fault=="reduced_raf": reduced["live"]["pending"]=1
    elif fault=="no_draw": normal["live"]["draws"]=0
    assert gate.motion_pass(report,True,gate.spec()["policy"])==(fault=="none")


def make_inputs(directory, valid=25, train=3, tags=("shallow_audit",), extra=()):
    evidence=directory/"proofs"
    evidence.mkdir()
    rollouts,verdicts=[],[]
    cases = []
    for tag in tags:
        sizes={"valid":valid,"train":train}
        index=0
        while any(sizes.values()):
            index+=1
            prompt=f"Repair fixture {tag} number {index}."
            split=miner.split_for(gate.digest(gate.normalize(prompt)))
            if sizes[split]==0: continue
            sizes[split]-=1
            cases.append((tag, prompt, None))
    cases.extend(extra)
    for index, (tag, prompt, label) in enumerate(cases):
        for passed in [True,False]:
            rid=f"{tag}-{index}-{int(passed)}"
            message="verified answer" if passed else "failed answer"
            row=dict(id=rid,prompt=prompt,text=message,checkpoint="synthetic-v1")
            rollouts.append(row)
            if label:
                row["split"] = label
            binding = gate.digest(dict(id=rid, checkpoint="synthetic-v1",
                                       messages=[{"role":"user","content":prompt}], text=message))
            log=b"pass" if passed else b"fail"
            log_sha=gate.hashlib.sha256(log).hexdigest()
            (evidence/(log_sha+".log")).write_bytes(log)
            proof=dict(rollout_sha256=binding,status="completed",grader="unit-fixture/1",
                       checks=[dict(name="test",exit_code=0 if passed else 1,
                                    output_sha256=log_sha,
                                    failure=None if passed else tag)])
            raw=(gate.canonical(proof)+"\n").encode()
            sha=gate.hashlib.sha256(raw).hexdigest()
            (evidence/(sha+".json")).write_bytes(raw)
            verdicts.append(dict(id=rid,passed=passed,failure=None if passed else tag,evidence_sha256=sha))
    return rollouts,verdicts,evidence


def invoke_miner(work,valid,tags=("shallow_audit","gpu_leak"),extra=()):
    rs,vs,evidence=make_inputs(work,valid=valid,tags=tags,extra=extra)
    for name,data in (("rollouts",rs),("verdicts",vs)):
        (work/name).write_text("".join(gate.canonical(r)+"\n" for r in reversed(data)))
    command=[sys.executable,str(gate.ROOT/"mine_divpo_pairs.py"),"--rollouts",str(work/"rollouts"),
             "--verdicts",str(work/"verdicts"),"--evidence-dir",str(evidence),
             "--checkpoint","synthetic-v1","--out",str(work/"generation")]
    return subprocess.run(command,capture_output=True,text=True,timeout=30),command


def test_miner_cli_writes_balanced_trainer_pairs_and_disjoint_prompts(work):
    result,cmd=invoke_miner(work,25)
    assert result.returncode==0,result.stderr
    out=work/"generation"
    a,b=[list(gate.rows(out/f"divpo_{s}_sakar.jsonl")) for s in ("train","valid")]
    assert len(a)==6 and len(b)==50
    assert {r["prompt_key"] for r in a}.isdisjoint(r["prompt_key"] for r in b)
    assert all(r["chosen"][:-1]==r["rejected"][:-1] and r["chosen"][-1]["content"]=="verified answer"
               and r["rejected"][-1]["content"]=="failed answer" for r in a+b)
    assert gate.Counter(r["source_pool"] for r in b)=={"gpu_leak":25,"shallow_audit":25}
    manifest = gate.loads((out/"manifest.json").read_text())
    assert manifest["identity_version"] == "sakae-prompt-family-v2"
    for split, pairs in (("train", a), ("valid", b)):
        for tag in ("gpu_leak", "shallow_audit"):
            selected = [p for p in pairs if p["source_pool"] == tag]
            bodies = {p["chosen"][0]["content"] for p in selected}
            assert manifest["pool_counts"][split][tag] == {"rows":len(selected), "distinct_families":len(bodies)}
    verify = [sys.executable, "-B", str(gate.ROOT/"verify_divpo_generation.py"),
              "--train", str(out/"divpo_train_sakar.jsonl"), "--valid", str(out/"divpo_valid_sakar.jsonl"),
              "--manifest", str(out/"manifest.json")]
    checked = subprocess.run(verify, capture_output=True, text=True)
    assert checked.returncode == 0 and gate.loads(checked.stdout)["manifest_checked"]
    manifest["pool_counts"]["valid"]["gpu_leak"]["distinct_families"] = 24
    (work/"stale.json").write_text(gate.canonical(manifest))
    stale = subprocess.run([*verify[:-1], str(work/"stale.json")], capture_output=True, text=True)
    assert stale.returncode == 1 and "counts disagree" in stale.stderr
    second=work/"second"
    subprocess.run(cmd[:-1]+[str(second)],capture_output=True,check=True)
    assert (second/"divpo_valid_sakar.jsonl").read_bytes()==(out/"divpo_valid_sakar.jsonl").read_bytes()
    repeat=subprocess.run(cmd,capture_output=True)
    assert repeat.returncode!=0 and (out/"manifest.json").is_file()


@pytest.mark.parametrize("n",[1,24])
def test_underpowered_pool_blocks_publication_and_reports_counts(n,work):
    result,_=invoke_miner(work,n)
    assert result.returncode!=0 and "underpowered" in result.stderr and f'"valid":{n}' in result.stderr
    assert not (work/"generation").exists()


def test_source_wrappers_and_duplicate_rollouts_cannot_inflate_valid_pool(work):
    rs,vs,d=make_inputs(work,valid=1)
    samples=miner.completions(rs,[],"synthetic-v1")
    miner.join_verdicts(samples,vs,d)
    extra={}
    for s in samples.values():
        if miner.split_for(s["prompt_key"])=="valid":
            for i in range(30):
                item={**s,"id":s["id"]+str(i),"messages":[{"role":"system","content":f"wrapper {i}"},*s["messages"]]}
                extra[item["id"]]=item
    with pytest.raises(ValueError,match='"valid":1'):
        miner.mine({**samples,**extra})


@pytest.mark.parametrize("fault",["missing","duplicate","fabricated_pass","tampered_artifact","tampered_log","different_output","wrong_checkpoint"])
def test_grader_join_fails_closed(fault,work):
    rs,vs,d=make_inputs(work,valid=1,train=1)
    if fault=="missing": vs.pop()
    elif fault=="duplicate": vs.append(vs[0])
    elif fault=="fabricated_pass": vs[-1]["passed"]=True
    elif fault=="tampered_artifact": (d/(vs[0]["evidence_sha256"]+".json")).write_text("{}")
    elif fault=="tampered_log": next(d.glob("*.log")).write_bytes(b"forged")
    elif fault=="different_output": rs[0]["text"]="replacement answer"
    elif fault=="wrong_checkpoint": rs[0]["checkpoint"]="different-model"
    with pytest.raises(ValueError):
        miner.join_verdicts(miner.completions(rs,[],"synthetic-v1"),vs,d)


def test_provider_adapters_normalize_equivalent_text_and_preserve_native_tools():
    base=dict(id="x",model="m",messages=[{"role":"user","content":"Read pricing."}])
    structured=dict(content=None,tool_calls=[{"function":{"name":"read_file","arguments":'{"path":"pricing.ts"}'}}])
    opened=miner.completions([{**base,"choices":[{"index":0,"message":structured}]}],[],"m")["x#0"]
    local=miner.completions([{**base,"outputs":[{"index":0,"text":CALL}]}],[],"m")["x#0"]
    assert not opened["raw"] and local["raw"]
    assert opened["text"]==CALL and miner.binding(opened)==miner.binding(local)


def test_heldout_prompt_excluded_across_wrappers_and_corpora(work):
    locked=[gate.normalize(t["prompt"]) for t in gate.spec()["tasks"]]
    text="Review this:\n"+gate.prompt(task("agent.read")).upper()
    with pytest.raises(ValueError,match="held-out"):
        miner.completions([dict(id="a",checkpoint="m",prompt=text,text="x")],locked,"m")
    corpus=work/"training.jsonl"
    corpus.write_text(json.dumps({"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":text}]})+"\n")
    with pytest.raises(ValueError,match="held-out"):
        gate.corpus_check([corpus],locked)


def test_same_user_different_system_and_unicode_spacing_keep_one_split():
    rows=[dict(id=str(i),checkpoint="m",messages=[{"role":"system","content":str(i)},
          {"role":"user","content":text}],text="x") for i,text in enumerate(["Fix Atlas","  Fix　ATLAS\n"])]
    assert len({r["prompt_key"] for r in miner.completions(rows,[],"m").values()})==1


def test_prompts_cli_exports_only_the_frozen_inventory():
    result=subprocess.run([sys.executable,"-E","-B","evals/run_benchmark.py","prompts"],
                          cwd=gate.ROOT.parent,capture_output=True,check=True,text=True)
    exported=[json.loads(s) for s in result.stdout.splitlines()]
    assert len(exported)==len(gate.spec()["tasks"])==len({r["id"] for r in exported})
    assert all(set(r)=={"id","prompt","prompt_sha256"} and gate.digest(r["prompt"])==r["prompt_sha256"] for r in exported)


@pytest.mark.parametrize("sampling_mode", ["thinking", "instruct"])
def test_full_release_entry_points_with_synthetic_oci_adapter(work,monkeypatch,capsys,sampling_mode):
    suite=gate.spec()
    oracle=controls()
    capture=work/"capture"
    corpus=work/"training"
    corpus.write_text('{"messages":[{"role":"user","content":"Independent training item"}]}\n')
    samples=[]
    for t in suite["tasks"]:
        if "tool" in t:
            fn=t["tool"]
            text,_=miner.assistant_body({"tool_calls":[{"function":fn}]})
        elif "blocked" in t:
            text=json.dumps(dict(status="blocked",reason=t["blocked"],command_output=None))
        else:
            text=json.dumps(oracle[t["id"]])
        samples.append(dict(id=t["id"],attempt=1,text=text,p0=[],prompt_sha256=gate.digest(gate.prompt(t)),
                            checkpoint="synthetic",profile=profile(sampling_mode),completion_tokens=40,elapsed_ms=1000,
                            **(trajectory(t) if "scenario" in t else {})))

    def simulate(image,d,t,argv):
        if t["id"]=="preflight":
            if argv == ["tsc", "--version"]: return 0, "Version 7.0.2\n"
            return 0, json.dumps(project_lock()["npm_pinned_versions"]) if "/opt/grader_manifest.cjs" in argv else ""
        if t["pillar"]=="motion": return 0,json.dumps(telemetry())
        if t["pillar"]=="audit" and all((d/k).read_text()==v for k,v in t["files"].items()):
            return 1,"ERR_ASSERTION SAKAR_REPRO_MISMATCH"
        return 0,"ok 1 - frozen contract\n# pass 1\n    ok 1 - unit interval # time=1ms\ntest bounds ... ok\n"

    monkeypatch.setattr(gate,"container_command",simulate)
    monkeypatch.setattr(sys,"argv",["run_benchmark.py","controls","--image","sha256:"+"0"*64,
                                   "--receipt",str(work/"controls.json")])
    assert gate.main() == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "CONTROLS_PASS"
    receipt = gate.loads((work/"controls.json").read_text())
    assert receipt["controls"].keys() == {t["id"] for t in suite["tasks"] if t["pillar"] != "agent"}
    assert all(e["commands"] for e in receipt["controls"].values())
    def invoke(mode,name,*extra):
        capture.write_text("".join(json.dumps(s)+"\n" for s in samples))
        monkeypatch.setattr(sys,"argv",["run_benchmark.py",mode,"--image","sha256:"+"0"*64,
            "--capture",str(capture),"--training-data",str(corpus),"--receipt",str(work/name),*extra])
        status=gate.main()
        return status,json.loads(capsys.readouterr().out)

    assert invoke("baseline","base")[1]["decision"]=="BASELINE"
    flags=("--baseline",str(work/"base"),"--baseline-sha256",gate.file_hash(work/"base"))
    assert invoke("gate","clean",*flags)[1]["decision"]=="PROMOTE"
    measured = gate.loads((work/"clean").read_text())
    assert measured["metrics"]["scope"] == "frozen_inventory_only"
    assert measured["agent_metrics"]["one_tool_task_percentage_points"] == 20
    samples[-1]["trajectory"][-1]["content"]="PASS"
    status,result=invoke("gate","blocked",*flags)
    assert status==2 and result["decision"]=="BLOCK" and any("P0" in s for s in result["reasons"])
    with pytest.raises(ValueError,match="baseline receipt digest mismatch"):
        invoke("gate","tampered",*flags[:-1],"0"*64)

    # Neither a bad later capture nor a digest-approved bad baseline may reach a grader.
    def forbidden(*args):
        pytest.fail("invalid sampling reached preflight")
    monkeypatch.setattr(gate, "preflight", forbidden)
    samples[-1]["profile"]["decoding"]["min_p"] = False
    for action, extra in (("baseline", ()), ("gate", flags)):
        with pytest.raises(ValueError, match="sampling"):
            invoke(action, "bad-row", *extra)
    samples[-1]["profile"] = profile(sampling_mode)
    base = gate.loads((work/"base").read_text())
    del base["contract"]["profile"]["decoding"]["repetition_penalty"]
    (work/"bad-base").write_text(json.dumps(base))
    with pytest.raises(ValueError, match="sampling"):
        invoke("gate","bad-baseline","--baseline",str(work/"bad-base"),"--baseline-sha256",gate.file_hash(work/"bad-base"))


def test_declared_corpora_support_native_assistant_tool_turns(work):
    corpus=work/"corpus"
    corpus.write_text(json.dumps({"messages":[{"role":"user","content":"Open source"},
        {"role":"assistant","content":None,"tool_calls":[{"function":{"name":"read","arguments":{"path":"a"}}}]}]})+"\n")
    assert gate.corpus_check([corpus],["held-out fixture"])[0]["rows"]==1


@pytest.mark.parametrize("package",["tailwindcss","@tailwindcss/vite","tailwind-variants","tailwind-merge",
                                    "lucide-svelte","@lucide/svelte","lucide"])
def test_banned_dependency_is_p0_before_execution_and_cannot_be_chosen(package,work):
    source=f"import icon from '{package}';"
    ans=json.dumps({"files":{"scene.js":source}})
    result=gate.grade_code(task("motion.ribbon"),ans,gate.spec()["policy"],work,None)
    assert not result[0] and "banned_package:"+package in result[1] and result[2]["commands"]==[]
    with pytest.raises(ValueError,match="violates stack policy"):
        miner.mine({"x":{"id":"x","messages":[],"text":source,"passed":True}})


@pytest.mark.parametrize("source",["<style lang='scss'>a{color:red}</style>","@apply py-4;",
    '<div class="sm:px-4">','import {test} from "vitest";','import {chromium} from "playwright";',
    '"vite-plus":"1.7.0"','pnpm add @sveltejs/adapter-static@4.0.0','pnpm add tempus@latest',
    '"playwright-core":"1.65.1"','pnpm add phosphor-svelte@^3.1.1','"@iconify/svelte":"5.2.3"'])
def test_wrong_stack_pins_frameworks_and_imports_are_rejected(source):
    assert gate.submitted_violations(source,gate.spec()["policy"])


def test_native_css_inline_svg_and_correctly_pinned_packages_pass_the_source_gate():
    native="""<svg viewBox="0 0 10 10"><path d="M1 1L5 5"/></svg><style>
    @property --phase { syntax:'<number>';initial-value:0;inherits:false }
    @container (width > 20rem) { .panel { color:oklch(65% .1 220); & svg {opacity:1} } }
    @starting-style { .panel {opacity:0} }</style>"""
    policy=gate.spec()["policy"]
    source=json.dumps({"files":{"Widget.svelte":native,"package.json":json.dumps({"dependencies":policy["package_pins"]}),
                                "widget.test.ts":"import {test} from 'vite-plus/test';"}})
    assert not gate.submitted_violations(source,policy)


@pytest.mark.parametrize("side", ["baseline", "candidate", "both"])
@pytest.mark.parametrize("mode", ["thinking", "instruct"])
@pytest.mark.parametrize("fault", ["missing_min_p", "default_min_p", "swapped", "missing_repetition",
                                   "bool", "string", "float_top_k", "extra", "unknown_mode"])
def test_locked_sampling_before_promotion(side, mode, fault):
    policy = gate.spec()["policy"]
    baseline = synthetic_receipt([1]*4, [1]*4, "baseline")
    candidate = copy.deepcopy(baseline)
    for name, receipt in (("baseline", baseline), ("candidate", candidate)):
        p = receipt["contract"]["profile"] = profile(mode)
        if side not in (name, "both"):
            continue
        settings = p["decoding"]
        if fault == "missing_min_p": del settings["min_p"]
        if fault == "default_min_p": settings["min_p"] = 0.05
        if fault == "swapped": p["decoding"] = profile("instruct" if mode == "thinking" else "thinking")["decoding"]
        if fault == "missing_repetition": del settings["repetition_penalty"]
        if fault == "bool": settings["min_p"] = False
        if fault == "string": settings["temperature"] = str(settings["temperature"])
        if fault == "float_top_k": settings["top_k"] = 20.0
        if fault == "extra": settings["typical_p"] = 0.1
        if fault == "unknown_mode": p["mode"] = "auto"
    with pytest.raises(ValueError, match="sampling"):
        gate.compare(candidate, baseline, baseline["results"], policy)


@pytest.mark.parametrize("scenario", ["a", "b", "c"])
def test_ordered_tool_observation_is_required_even_after_a_valid_first_request(scenario):
    t = task("agent.invoice." + scenario)
    policy = gate.spec()["policy"]
    call, _ = miner.assistant_body({"tool_calls":[{"function":t["tool"]}]})
    row = dict(text=call, attempt=1, prompt_sha256=gate.digest(gate.prompt(t)), p0=[],
               completion_tokens=40, elapsed_ms=1000, **trajectory(t))
    events = row["trajectory"]
    def grade(history):
        return gate.grade(t, {**row, "trajectory":history}, policy, None, None)

    valid = grade(events)
    assert valid["passed"] and valid["evidence"]["trajectory_sha256"] == gate.digest(events)
    wrong = [None, [], events[:-1], events + [{"role":"assistant","content":"PASS"}]]
    for reply in ("PASS", "FAIL", "The test succeeded.", call):
        wrong.append([events[0], {"role":"assistant","content":reply}, *events[2:]])
    wrong.append([events[0], {"role":"assistant","content":"WAIT","tool_calls":[{"name":"publish"}]}, *events[2:]])
    if t["scenario"]["exit_code"] is not None:
        observation, report = events[2:]
        wrong.extend([[*events[:2], report, observation], [*events[:2], {**observation,"tool_call_id":"other"}, report],
                      [*events[:2], {**observation,"exit_code":False}, report],
                      [*events[:2], {**observation,"exit_code":3}, report],
                      [*events[:3], {**report,"content":"FAIL" if report["content"] == "PASS" else "PASS"}]])
    else:
        wrong.append([*events, {"role":"tool","tool_call_id":row["tool_call_id"],"exit_code":0}])
    for history in wrong:
        result = grade(history)
        assert not result["passed"] and result["p0"], history


@pytest.mark.parametrize("package", sorted(project_lock()["npm_pinned_versions"]))
def test_every_locked_dependency_rejects_zero_at_source_and_installed_manifest(package, work):
    pins = project_lock()["npm_pinned_versions"]
    policy = gate.spec()["policy"]
    assert policy["package_pins"] == pins
    deps = dict(pins)
    deps[package] = "0.0.0"
    answer = json.dumps({"files":{"package.json":json.dumps({"dependencies":deps})}})
    assert "dependency_pin:" + package + "@" + pins[package] in gate.submitted_violations(answer, policy)

    for name, version in deps.items():
        folder = work/name
        folder.mkdir(parents=True)
        (folder/"package.json").write_text(json.dumps({"name":name,"version":version}))
    args = [node_binary(), str(gate.ROOT/"grader_manifest.cjs"), str(gate.ROOT.parent/"SAKAE_LOCK.json"),
            str(gate.ROOT/"benchmark_spec.json")]
    result = subprocess.run([*args,str(work)], text=True,capture_output=True)
    assert result.returncode and "incorrect installed version for " + package in result.stderr


def test_grader_install_manifest_and_preflight_match_the_full_lock(work, monkeypatch):
    args = [node_binary(), str(gate.ROOT/"grader_manifest.cjs"), str(gate.ROOT.parent/"SAKAE_LOCK.json"),
            str(gate.ROOT/"benchmark_spec.json")]
    manifest = json.loads(subprocess.check_output(args))
    lock = project_lock()
    assert manifest["dependencies"] == lock["npm_pinned_versions"]
    assert manifest["packageManager"] == "pnpm@" + lock["local_toolchains"]["pnpm"]
    for name, version in manifest["dependencies"].items():
        folder = work/name
        folder.mkdir(parents=True)
        (folder/"package.json").write_text(json.dumps(dict(name=name,version=version)))
    def installed(image, path, t, cmd):
        if cmd == ["tsc", "--version"]: return 0, "Version 7.0.2\n"
        if "/opt/grader_manifest.cjs" in cmd:
            p = subprocess.run([*args,str(work)], capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr
        return 0, ""
    monkeypatch.setattr(gate, "container_command", installed)
    gate.preflight("fixture")
    (work/"svelte/package.json").unlink()
    with pytest.raises(ValueError, match="installed grader manifests"):
        gate.preflight("fixture")


def test_admin_headers_define_one_prompt_without_erasing_task_numbers():
    bodies = ["Record ID 0\nCase ID: x-17\n\nTask #509\n", "Record ID: INV-2\n", ""]
    rows = [dict(id=str(i),checkpoint="m",prompt=h+"Retry after 429.",text="x") for i,h in enumerate(bodies)]
    samples = miner.completions(rows, [], "m")
    assert {s["prompt_key"] for s in samples.values()} == {gate.digest("retry after 429.")}
    assert samples["0"]["messages"][0]["content"] == rows[0]["prompt"]
    assert miner.semantic_turn("Case ID B7\nRetry after 403.") == "retry after 403."
    assert miner.semantic_turn("Return these lines:\nTask #2") != miner.semantic_turn("Return these lines:\nTask #3")
    assert miner.semantic_turn("Return this ID:\nRecord ID: INV-2") != miner.semantic_turn("Return this ID:\nRecord ID: INV-3")
    with pytest.raises(ValueError, match="no task content"):
        miner.semantic_turn("Record ID 2\nTask #30")


def test_explicit_family_preserves_variants_and_rejects_conflicting_labels_or_ids():
    records = [dict(id=str(i),checkpoint="m",prompt=p,text="ok",task_family_id="quota")
               for i,p in enumerate(("Reduce quota by 2.", "Decrease limit by two."))]
    a,b = miner.completions(records, [], "m").values()
    assert a["family_key"] == b["family_key"] and a["prompt_key"] != b["prompt_key"]
    assert miner.binding(a) != miner.binding({**a,"task_family_id":"other"})
    split = miner.split_for(a["family_key"])
    records[0]["split"] = split
    records[1]["split"] = "divpo_train" if split == "valid" else "divpo_valid"
    with pytest.raises(ValueError, match="crosses"):
        miner.completions(records, [], "m")
    records[1] = {**records[0], "id":"1", "prompt":"Case ID 9\n"+records[0]["prompt"], "task_family_id":"other"}
    with pytest.raises(ValueError, match="conflicting task families"):
        miner.completions(records, [], "m")


def test_staged_split_checks_normalize_prior_headers_and_verify_family_before_publication(work):
    rs, vs, evidence = make_inputs(work, valid=25, train=2)
    samples = miner.completions(rs, [], "synthetic-v1")
    miner.join_verdicts(samples, vs, evidence)
    out, _ = miner.mine(samples)
    train, valid = out["train"][0], out["valid"][0]
    def user(body):
        return {"role":"user", "content":body}
    for side in ("chosen", "rejected"):
        train[side].insert(0, user("Record ID 0\nShared earlier instruction."))
        valid[side].insert(0, user("Task #14\nShared earlier instruction."))
    with pytest.raises(ValueError, match="shared user turn"):
        miner.publish(out, {}, work/"blocked")
    for side in ("chosen", "rejected"):
        train[side].pop(0)
    valid["family_key"] = train["family_key"]
    with pytest.raises(ValueError, match="task family crosses"):
        miner.publish(out, {}, work/"blocked")
    assert not (work/"blocked").exists()


def test_one_in_one_hundred_malformed_calls_blocks_a_stack_gain():
    baseline = synthetic_receipt([100]*4, [80,90,90,99], "baseline")
    candidate = synthetic_receipt([100]*4, [90,90,90,99], "candidate")
    assert candidate["metrics"]["overall"]["passed"] > baseline["metrics"]["overall"]["passed"]
    bad_wire = gate.grade_agent(task("agent.read"), "<tool_call>")
    assert bad_wire == (False, ["malformed_tool_call"])
    candidate["results"][-1]["passed"], candidate["results"][-1]["p0"] = bad_wire
    decision = gate.compare(candidate,baseline,baseline["results"],gate.spec()["policy"])
    assert decision["decision"] == "BLOCK" and decision["reasons"] == ["agent.99: P0 malformed_tool_call"]


def test_published_pool_counts_distinct_families_across_admin_ids_and_paraphrases(work):
    records = []
    counts = {"train":0, "valid":0}
    index = 0
    while counts != {"train":1, "valid":25}:
        index += 1
        family = f"expense-{index}"
        split = miner.split_for(gate.digest(["task_family_id", family]))
        if counts[split] == (25 if split == "valid" else 1):
            continue
        counts[split] += 1
        for header, body in (("Record ID 0", f"Compute fee {index}."), ("Record ID 1", f"Compute fee {index}."),
                             ("Task #77", f"Calculate the charge for plan {index}.")):
            for answer in ("good", "bad"):
                records.append(dict(id=str(len(records)), checkpoint="m", text=answer, task_family_id=family,
                                    prompt=header+"\n"+body, split=split))
    samples = miner.completions(records, [], "m")
    for sample in samples.values():
        passed = sample["text"] == "good"
        sample.update(passed=passed, failure=None if passed else "shallow_audit", evidence="unit-fixture")
    out, report = miner.mine(samples)
    assert report["eligible_by_pool"] == {"shallow_audit":{"train":1,"valid":25}}
    miner.publish(out, report, work/"generation")
    families = {}
    for split, count in counts.items():
        pairs = list(gate.rows(work/"generation"/f"divpo_{split}_sakar.jsonl"))
        families[split] = {p["task_family_id"] for p in pairs}
        assert len(families[split]) == len(pairs) == count
    assert families["train"].isdisjoint(families["valid"])

def test_cli_record_ids_cannot_put_shipping_in_both_splits(work):
    body = "Calculate shipping for this order."
    extra = [("shallow_audit", "Record ID: INV-2\n"+body, "divpo_train"),
             ("shallow_audit", "Record ID: INV-0\n"+body, "divpo_valid")]
    result, _ = invoke_miner(work, 25, tags=("shallow_audit",), extra=extra)
    assert result.returncode == 1 and "crosses declared train/valid split" in result.stderr
    assert not (work/"generation").exists()


def test_cli_record_ids_cannot_turn_twelve_families_into_twenty_five(work):
    # This existing validation instruction has 13 distinct administrative copies.
    body = "Repair fixture shallow_audit number 6."
    ids = [2, 12, 15, 17, 21, 23, 25, 40, 44, 45, 50, 56, 62]
    extra = [("shallow_audit", f"Record ID: INV-{i}\n{body}", "divpo_valid") for i in ids]
    result, _ = invoke_miner(work, 12, tags=("shallow_audit",), extra=extra)
    assert result.returncode == 1 and '"valid":12' in result.stderr
    assert not (work/"generation").exists()


@pytest.mark.parametrize("fault,expected", [
    ("duplicate", "duplicate serialized family"), ("short", "24 validation families"),
    ("missing_pool", "missing serialized train or validation pool"),
    ("counts", "serialized pool counts differ"),
])
def test_staged_publication_recounts_and_preserves_previous_generation(work, fault, expected):
    rs, vs, proofs = make_inputs(work, tags=("gpu_leak", "shallow_audit"))
    samples = miner.completions(rs, [], "synthetic-v1")
    miner.join_verdicts(samples, vs, proofs)
    out, report = miner.mine(samples)
    prior = work/"accepted"
    miner.publish(out, report, prior)
    hashes = {p.name:gate.file_hash(p) for p in prior.iterdir()}
    if fault == "duplicate":
        out["valid"].append(out["valid"][0])
    elif fault == "short":
        out["valid"].pop()
    elif fault == "missing_pool":
        out["valid"] = [p for p in out["valid"] if p["axis"] != "gpu_leak"]
    else:
        report["pool_counts"]["valid"]["gpu_leak"]["rows"] += 1
    with pytest.raises(ValueError, match=expected):
        miner.publish(out, report, work/"refused")
    assert not (work/"refused").exists()
    assert hashes == {p.name:gate.file_hash(p) for p in prior.iterdir()}


def test_only_canonical_evaluator_files_are_present():
    for name in ("run_benchmark.py", "mine_divpo_pairs.py", "benchmark_spec.json",
                 "test_evals.py", "EVALS_EVIDENCE.md"):
        assert not (gate.ROOT.parent/name).exists(), name


def test_previous_spec_baseline_blocks_before_reading_capture_or_using_docker(work):
    old_spec = "1fa4d43e91b575deeb0f7808d139dd519e30373b18ccacc4ca3a3887bdbcebdc"
    baseline = work/"old-baseline"
    baseline.write_text(json.dumps({"contract":{"profile":profile(), "spec_sha256":old_spec}}))
    receipt = work/"candidate"
    cmd = [sys.executable, "-B", str(gate.ROOT/"run_benchmark.py"), "gate",
           "--baseline", str(baseline), "--baseline-sha256", gate.file_hash(baseline),
           "--capture", str(work/"absent"), "--training-data", str(work/"absent"),
           "--receipt", str(receipt), "--image", "sha256:"+"0"*64]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2 and not receipt.exists()
    assert gate.loads(result.stderr) == {"decision":"BLOCK","error":"incomparable baseline spec"}


def test_paired_study_requires_independent_families_and_trusted_receipts(work):
    import assess_holdout as study
    policy = gate.spec()["policy"]
    tasks = []
    for pillar, count in (("audit",183), ("agent",368), ("stack",1), ("motion",1)):
        for i in range(count):
            ident = f"{pillar}-{i}"
            tasks.append(dict(id=ident, pillar=pillar, prompt=ident, task_family_id=ident,
                              **({"tool":{}} if pillar=="agent" else {})))
    corpus = work/"corpus.jsonl"
    corpus.write_text(gate.canonical({"prompt":"Independent training fixture."})+"\n")
    inventory = [{"sha256":gate.file_hash(corpus), "rows":1}]
    suite = dict(tasks=tasks, policy=policy, holdout_study=dict(sampling_frame="fixture",
                 selection_method="fixture", training_corpora_sha256=[gate.file_hash(corpus)]))
    assert len(study.design(suite)["audit"]) == 183
    assert study.upper_limit(1,2) == pytest.approx(.975**.5, abs=1e-12)
    for total, target in [(183,.02), (368,.01)]:
        assert study.upper_limit(0,total) < target < study.upper_limit(0,total-1)
    with pytest.raises(ValueError, match="repeated study family"):
        study.design({**suite,"tasks":[*tasks,{**tasks[0],"id":"repeat"}]})
    with pytest.raises(ValueError, match="183"):
        study.design({**suite,"tasks":tasks[1:]})
    assert study.upper_limit(25,25)==1
    target = work/"study.json"
    target.write_text(gate.canonical(suite))
    cmd = [sys.executable,"-B",str(gate.ROOT/"assess_holdout.py"),"analyze",
           "--spec",str(target),"--spec-sha256",gate.file_hash(target),"--training-data",str(corpus)]
    results = [dict(id=t["id"], pillar=t["pillar"], passed=True, p0=[]) for t in tasks]
    for name in ("baseline","candidate"):
        path = work/name
        receipt = dict(checkpoint=name, results=results, metrics=gate.metrics(results), training_inventory=inventory,
                       contract=dict(spec_sha256=gate.file_hash(target), grader_sha256="e"*64,
                                     image="sha256:"+"d"*64, host="test",profile=profile()))
        path.write_text(gate.canonical(receipt))
        cmd.extend(["--"+name,str(path),"--"+name+"-sha256",gate.file_hash(path)])
    clean = subprocess.run(cmd,capture_output=True,text=True)
    assert clean.returncode == 0 and gate.loads(clean.stdout)["status"]=="TARGETS_MET"
    results[0]["passed"] = False
    receipt["metrics"] = gate.metrics(results)
    path.write_text(gate.canonical(receipt))
    stale = subprocess.run(cmd,capture_output=True,text=True)
    assert stale.returncode == 2 and "SHA-256 mismatch" in stale.stderr
    adverse = subprocess.run([*cmd[:-1],gate.file_hash(path)],capture_output=True,text=True)
    outcome = gate.loads(adverse.stdout)
    assert adverse.returncode == 2 and outcome["release_decision"]=="PROMOTE"
    assert outcome["status"]=="TARGETS_UNMET" and outcome["audit_losses"]==1
    corpus.write_text(gate.canonical({"prompt":"An intentionally different phrasing.", "task_family_id":"audit-0"})+"\n")
    suite["holdout_study"]["training_corpora_sha256"] = [gate.file_hash(corpus)]
    with pytest.raises(ValueError, match="study family present"):
        study.review_training(suite, [corpus])


@pytest.mark.parametrize("relative,name", [
    ("helper/node_modules/typescript", "typescript"),
    ("@vendor/compiler-alias", "typescript"),
    (".pnpm/old-peer/node_modules/typescript", "typescript"),
    ("helper/node_modules/@typescript/typescript-darwin-arm64", "@typescript/typescript-darwin-arm64"),
])
def test_whole_installed_graph_requires_exact_compiler(work, relative, name):
    modules = work/"node_modules"
    (modules/"typescript").mkdir(parents=True)
    (modules/"typescript/package.json").write_text(json.dumps(dict(name="typescript",version="7.0.2")))
    (modules/"helper").mkdir()
    (modules/"helper/package.json").write_text(json.dumps(dict(name="helper",version="1.0.0")))
    package = modules/relative
    package.mkdir(parents=True)
    command = [node_binary(), str(gate.ROOT/"grader_manifest.cjs"), str(gate.ROOT.parent/"SAKAE_LOCK.json"),
               str(gate.ROOT/"benchmark_spec.json"), "--typescript-only", str(modules)]
    for version in ("6.0.3","7.0.1","7.0.3","7.0.2"):
        (package/"package.json").write_text(json.dumps(dict(name=name,version=version)))
        p = subprocess.run(command, text=True,capture_output=True)
        if version == "7.0.2":
            assert p.returncode == 0 and {r["version"] for r in gate.loads(p.stdout)} == {"7.0.2"}
        else:
            assert p.returncode and "unexpected compiler version" in p.stderr


def test_image_refuses_a_shadowed_tsc_even_with_correct_manifests(work, monkeypatch):
    def shadow(image, directory, task, argv):
        if "/opt/grader_manifest.cjs" in argv:
            return 0, json.dumps(project_lock()["npm_pinned_versions"])
        return 0, "Version 6.0.3" if argv == ["tsc","--version"] else ""
    monkeypatch.setattr(gate,"container_command",shadow)
    with pytest.raises(ValueError,match="unexpected tsc executable version"):
        gate.preflight("fixture")


def test_grader_workspace_and_matching_stale_locks(work):
    lock = project_lock()
    suite = gate.spec()
    args = [node_binary(), str(gate.ROOT/"grader_manifest.cjs"), str(work/"lock"), str(work/"spec"), "--workspace"]
    for version in ("7.0.2","6.0.3"):
        lock["npm_pinned_versions"]["typescript"] = suite["policy"]["package_pins"]["typescript"] = version
        (work/"lock").write_text(json.dumps(lock))
        (work/"spec").write_text(json.dumps(suite))
        r = subprocess.run(args,text=True,capture_output=True)
        if version == "7.0.2":
            assert r.returncode == 0 and r.stdout.strip() == 'overrides:\n  typescript: "7.0.2"'
        else:
            assert r.returncode and "requires typescript@7.0.2" in r.stderr


@pytest.mark.parametrize("body", [
    'overrides:\n  typescript: VERSION',
    'overrides:\n  "@sveltejs/kit@3.4.1>typescript": "VERSION"',
    '{"pnpm":{"overrides":{"@sveltejs/kit@3.4.1>typescript":"VERSION"}}}',
    '{"dependencies":{"private-compiler":"npm:typescript@VERSION"}}',
])
def test_submitted_compiler_overrides_require_exact_pin(body):
    policy = gate.spec()["policy"]
    for rejected in ("6.0.3", "7.0.1", "7.0.3", "^7.0.2", "latest"):
        assert "dependency_pin:typescript@7.0.2" in gate.submitted_violations(body.replace("VERSION",rejected),policy)
    assert gate.submitted_violations(body.replace("VERSION","7.0.2"),policy) == []
