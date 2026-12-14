"""Local chaos tests. All subprocess Colab calls go through a generated fake executable."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

import pytest

import sakae_launch as launch
import sakae_monitor as monitor
import sakae_runbook as book
import sakae_sync as sync


FAKE = r'''
import hashlib, json, os, shutil, sys
from pathlib import Path
base = Path(os.environ["SAKAE_TEST"])
assert sys.argv.pop(3) == "--auth=adc"
config, op, name = Path(sys.argv[2]), sys.argv[3], sys.argv[5]
assert Path(os.path.expanduser("~/.config/colab-cli/history")) == config.parent / "cli/history"
assert sys.argv[1] == "--config" and sys.argv[4] == "-s"
assert config == base / "ops/.runs" / name / "colab-state.json"
assert name in {"sakae-chaos", "sakar-chaos"} and op in {"status","new","exec","upload","download","ls"}
with (base / "calls").open("a") as f:
    f.write(json.dumps([op, *sys.argv[6:]]) + "\n")
vm = base / "vm"
def vm_path(p):
    assert p.startswith("/content/") and ".." not in Path(p).parts
    return vm / p[len("/content/"):]
def missing(p):
    print("[colab] Download failed: File or directory not found:", p)
    sys.exit(1)
if op == "new":
    assert not vm.exists()
    vm.mkdir()
    epoch = base / "epoch"
    epoch.write_text(str(int(epoch.read_text())+1 if epoch.exists() else 1))
    config.write_text(json.dumps({name: {"name":name, "endpoint":"vm-"+epoch.read_text(),
                                         "url":"https://fixture.invalid", "token":"fixture"}}))
elif op == "status":
    if (base / "status-drop").exists(): sys.exit(1)
    state = json.loads(config.read_bytes()) if config.exists() else {}
    if vm.exists() and name in state and state[name]["endpoint"] == "vm-"+(base/"epoch").read_text():
        print(f"[{name}] vm-{(base/'epoch').read_text()} | Hardware: A100 | Status: IDLE")
    else:
        if state:
            config.write_text("{}")
            print("[colab] Pruned 1 stale local session(s).")
        print(f"[colab] Session '{name}' not found.")
elif op == "exec":
    code = sys.stdin.read().replace("/content/", str(vm)+"/").replace("'/content'", repr(str(vm)))
    if "sakae_file_matches" in code and (base / "quiet-cache").exists():
        import time
        idle = float(sys.argv[7]) if sys.argv[6:7] == ["--timeout"] else 30
        if idle <= 31:
            sys.exit(20)
        time.sleep(31)
    exec(code, {})
    if (base / "drop").exists() and "SAKAE_ACCEPTED" in code:
        (base / "drop").unlink()
        sys.exit(19)
elif op == "upload":
    shutil.copyfile(sys.argv[6], vm_path(sys.argv[7]))
elif op == "download":
    path = vm_path(sys.argv[6])
    if not path.exists(): missing(sys.argv[6])
    shutil.copyfile(path, sys.argv[7])
elif op == "ls":
    path = vm_path(sys.argv[6])
    if not path.exists(): missing(sys.argv[6])
    for p in sorted(path.iterdir()): print(p.name + ("/" if p.is_dir() else ""))
'''

TRAINER = r'''
import argparse, hashlib, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--preflight-only", action="store_true")
p.add_argument("--resume", type=Path)
p.add_argument("--out-dir", required=True, type=Path)
p.add_argument("--nf4-dir", required=True, type=Path)
p.add_argument("--ckpt-every", required=True, type=int)
a = p.parse_args()
base = Path(os.environ["SAKAE_TEST"])
def event(text):
    with (base/"events").open("a") as f: f.write(text+"\n")
assert a.ckpt_every == 50 and len(list(a.nf4_dir.iterdir())) == 49
out = a.out_dir
out.mkdir(exist_ok=True, parents=True)
if a.preflight_only:
    probe = {"length":4096, "gdn_layers":36, "budgeted_bytes": 72<<30, "grad_norm":1.2}
    receipts = {"sft":probe,"divpo":probe}
    if (base / "one-step").exists(): del receipts["divpo"]
    (out/"preflight.json").write_text(json.dumps(receipts))
    assert os.environ["SAKAE_PREFLIGHT_STEPS"] == "2"
    event("preflight:sft"); event("preflight:divpo")
    sys.exit(2 if (base/"bad-preflight").exists() else 0)
event("train:"+str(os.getpid()))
assert os.getsid(0) == os.getpgid(0) == os.getppid()
assert not sys.stdin.isatty()
def make_checkpoint(stage, n):
    tmp = out / ".pending"
    tmp.mkdir()
    (tmp/"anchor").mkdir()
    (tmp/"state.pt").write_bytes(b"optimizer-rng-50")
    for d in (tmp, tmp/"anchor"):
        (d/"adapter_model.safetensors").write_bytes(b"adapter")
        (d/"adapter_config.json").write_text(json.dumps({"weights_sha256":hashlib.sha256(b"adapter").hexdigest()}))
    (tmp/"commit.json").write_text(json.dumps({
        str(p.relative_to(tmp)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp.rglob("*") if p.is_file()}))
    dest = out/f"{stage}-{n:07d}-facefeed00"
    tmp.rename(dest)
    return dest
if a.resume:
    assert (a.resume/"state.pt").read_bytes() == b"optimizer-rng-50"
    event("resumed:50")
    active = a.resume
else:
    active = make_checkpoint("sft", 50)
print(json.dumps({"stage":"sft","step":50}), flush=True)
if (base/"oom-once").exists():
    (base/"oom-once").unlink()
    print("CUDA out of memory",flush=True)
    sys.exit(41)
while (base/"hold").exists(): time.sleep(.015)
print(json.dumps({"stage":"divpo","step":1}), flush=True)
(out/"selected.json").write_text(json.dumps({"adapter_directory": str(active/"anchor")}))
'''

# Disk geometry and the util-linux executable are emulated on macOS.
SITE = '''
import os, shutil
from pathlib import Path
_real_disk = shutil.disk_usage
def _disk(path):
    if Path(path).name == "vm":
        free = 149 if (Path(os.environ["SAKAE_TEST"])/"low").exists() else 500
        return shutil._ntuple_diskusage(600<<30, (600-free)<<30, free<<30)
    return _real_disk(path)
shutil.disk_usage = _disk
'''
FLOCK = '''
import fcntl, sys
assert sys.argv[1] == "-n"
try: fcntl.flock(int(sys.argv[2]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: sys.exit(1)
'''


def script(path, code):
    path.write_text("#!" + sys.executable + "\n" + code)
    path.chmod(0o755)


def wait_for(fn, deadline=30):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        result = fn()
        if result:
            return result
        time.sleep(.03)
    raise AssertionError("timed out waiting for " + repr(fn))


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path
    tools = root / "bin"
    tools.mkdir()
    # Borrow only the installed CLI interpreter, for its actual SessionState
    # model. Every command still executes the synthetic entry point below.
    entry = shutil.which("colab")
    header = Path(entry).read_bytes().splitlines()[0] if entry else ("#!" + sys.executable).encode()
    (tools / "colab").write_bytes(header + b"\n" + FAKE.encode())
    (tools / "colab").chmod(0o755)
    if sys.platform.startswith("linux"):
        native = shutil.which("flock")
        assert native, "Linux lock tests require util-linux flock"
        (tools / "flock").symlink_to(native)
    else:
        script(tools / "flock", FLOCK)
    script(tools / "nvidia-smi", 'print("NVIDIA A100-SXM4-80GB, 81920")')
    (tools / "sitecustomize.py").write_text(SITE)
    monkeypatch.setenv("SAKAE_TEST", str(root))
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("PYTHONPATH", str(tools))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("TMPDIR", str(root))
    assert Path(shutil.which("colab")).parent == tools
    ops = root / "ops"
    ops.mkdir()
    for name in ("sakae_launch.py", "sakae_sync.py", "sakae_runbook.py", "sakae_monitor.py"):
        shutil.copyfile(launch.OPS / name, ops / name)
    monkeypatch.setattr(launch, "OPS", ops)
    c = launch.Colab("chaos")
    store = sync.Files(root / "off-vm")
    nf4 = root / "seed"
    nf4.mkdir()
    for name in sync.NF4:
        (nf4 / name).write_text("test shard")
    pin = sync.cache(store, nf4)
    (root / "trainer.py").write_text(TRAINER)
    bundle = root / "bundle.tar"
    with tarfile.open(bundle, "w") as archive:
        archive.add(root / "trainer.py", "trainer.py")
    spec = dict(bundle_sha256=sync.sha(bundle), cache_pin=pin, gpu="A100",
                store=store.root.as_uri(), train=[sys.executable,"trainer.py"],
                out_dir="output", total_steps=51)
    yield argparse.Namespace(root=root, c=c, store=store, spec=spec, bundle=bundle)
    # Only the test VM's isolated Unix process group can be signalled.
    pid = root / "vm/.sakae_train.pid"
    if pid.exists():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(int(pid.read_text()), signal.SIGKILL)


def start(e, **opts):
    return book.drive(e.c, e.spec, e.bundle, interval=.04, **opts)


def record(e):
    return book.read_record(e.c.directory / "intent.json")


def events(e):
    path = e.root / "events"
    return path.read_text().splitlines() if path.exists() else []


def test_double_launch_and_websocket_drop_survival(env):
    e = env
    (e.root / "drop").touch()
    (e.root / "hold").touch()
    with pytest.raises(launch.Transport):
        start(e, launch_only=True)
    wait_for(lambda: any(s.startswith("train:") for s in events(e)))
    job = record(e)
    pid = int((e.root / "vm/.sakae_train.pid").read_text())
    assert os.getsid(pid) == pid
    before = time.monotonic()
    with pytest.raises(launch.Busy):
        start(e, launch_only=True)
    assert time.monotonic() - before < 1
    log = e.root / "vm" / launch.LOG
    log_prefix = log.read_bytes()
    competing = dict(job["payload"], attempt="b"*32)
    with pytest.raises(launch.Busy):
        launch.dispatch(e.c, job["app"], job["app_hash"], competing)
    launch.dispatch(e.c, job["app"], job["app_hash"], job["payload"])
    assert log.read_bytes().startswith(log_prefix)
    (e.root / "hold").unlink()
    assert start(e) == "finished"
    assert events(e)[:2] == ["preflight:sft", "preflight:divpo"]
    assert len(events(e)) == 3
    assert any(e.store.root.rglob("final/" + sync.SUMS))
    # Re-entry after completion does not resubmit.
    assert start(e) == "finished"


def test_local_pid_lock_is_immediate_and_crash_releases(env):
    path = env.c.directory
    with launch.pid_lock(path):
        t = time.monotonic()
        with pytest.raises(launch.Busy):
            with launch.pid_lock(path):
                pytest.fail("second owner")
        assert time.monotonic() - t < 1
    code = ("import fcntl,sys,time; lock=open(sys.argv[1],'a+'); "
            "fcntl.flock(lock,fcntl.LOCK_EX); print('locked',flush=True); time.sleep(30)")
    process = subprocess.Popen([sys.executable,"-c",code,str(path/"controller.pid")],
                               stdout=subprocess.PIPE)
    try:
        assert process.stdout.readline() == b"locked\n"
        with pytest.raises(launch.Busy):
            with launch.pid_lock(path):
                pytest.fail("live process lost lock")
    finally:
        process.kill()
        process.wait()
    with launch.pid_lock(path):
        assert int((path / "controller.pid").read_text()) == os.getpid()


def test_preemption_resumes_only_verified_off_vm_state(env):
    e = env
    (e.root / "hold").touch()
    result = []
    def controller():
        try:
            result.append(start(e))
        except Exception as exc:
            result.append(exc)
    thread = threading.Thread(target=controller, daemon=True)
    thread.start()
    wait_for(lambda: any(e.store.root.rglob("sft-000000000050/" + sync.SUMS)))
    vm = e.root / "vm"
    os.killpg(int((vm / ".sakae_train.pid").read_text()), signal.SIGKILL)
    # Completely remove the first SSD from the fake CLI's namespace.
    vm.rename(e.root / "evicted")
    (e.root / "hold").unlink()
    thread.join(40)
    assert result == ["finished"], result
    assert (e.root / "epoch").read_text() == "2"
    assert events(e).count("resumed:50") == 1
    assert len(list((vm / "reap440_nf4").iterdir())) == 49
    assert (e.root / "evicted/.sakae_train.pid").read_text() != (vm / ".sakae_train.pid").read_text()


def test_disk_low_abort_and_recovery(env):
    e = env
    (e.root / "low").touch()
    with pytest.raises(launch.ResourceGate, match="disk gate"):
        start(e, launch_only=True)
    assert not (e.root / "vm/.sakae_train.pid").exists()
    assert not any(json.loads(line)[0] == "upload" for line in (e.root/"calls").read_text().splitlines())
    assert events(e) == []
    (e.root / "low").unlink()
    assert start(e) == "finished"


def test_failed_two_step_preflight_never_trains(env):
    (env.root / "bad-preflight").touch()
    with pytest.raises(RuntimeError, match="exit 2"):
        start(env)
    assert events(env) == ["preflight:sft", "preflight:divpo"]
    assert not list(env.store.root.rglob("final/" + sync.SUMS))


def test_checksum_failure_preserves_destination_and_falls_back(tmp_path):
    store = sync.Files(tmp_path / "store")
    src = tmp_path / "state.pt"
    prefix = "runs/chaos/hash"
    for step in (50, 100):
        src.write_text(str(step))
        body = sync.snapshot(store, {"state.pt": src}, prefix, "checkpoint", step)
        body.update(stage="sft", cursors={"sft": step, "divpo": 0})
        sync.save_manifest(store, f"{prefix}/checkpoints/sft-{step:012}/{sync.SUMS}", body)
    h = sync.sha(src)
    (store.root / "objects" / h).write_text("broken")
    out = tmp_path / "known"
    out.write_text("previous")
    with pytest.raises(sync.IntegrityError):
        sync.checked_get(store, "objects/"+h, out, h)
    assert out.read_text() == "previous"
    step, path, _ = sync.latest(store, prefix, tmp_path / "restored")
    assert step == 50 and (path / "state.pt").read_text() == "50"
    assert not (tmp_path / "restored/sft-100").exists()
    for p in store.root.rglob(sync.SUMS):
        p.write_text("{}")
    with pytest.raises(sync.IntegrityError, match="all committed"):
        sync.latest(store, prefix, tmp_path / "blocked")


def test_damaged_upload_never_commits(tmp_path):
    class Damaged(sync.Files):
        def put(self, key, src):
            super().put(key, src)
            (self.root / key).write_bytes(b"lost bytes")
    store = Damaged(tmp_path / "store")
    path = tmp_path / "file"
    path.write_text("expected")
    with pytest.raises(sync.IntegrityError):
        sync.snapshot(store, {"state": path}, "run", "checkpoint", 50)
    assert not store.keys("runs")


def test_watchdog_read_only_and_verified_exit(env):
    e = env
    e.c.call("new", "--gpu", "A100")
    vm = e.root / "vm"
    (vm / launch.LOG).write_text("loss=nan\nCUDA out of memory\n")
    h = dict(run_id="chaos", attempt="test", phase="training", step=20, total_steps=100,
             timestamp=200, progress_at=199, vram_gib=61, exit_code=None)
    (vm / launch.HEART).write_text(json.dumps(h))
    earlier = dict(h, timestamp=190, step=15, vram_gib=60)
    sample = monitor.observe(e.c, "test", earlier, now=321)
    assert set(sample["alerts"]) == {"NaN", "OOM", "heartbeat stale", "step stalled"}
    assert (sample["steps_per_s"], sample["eta_s"], sample["vram_gib_per_min"]) == (.5,160,6)
    calls = [json.loads(s) for s in (e.root / "calls").read_text().splitlines()][1:]
    assert [s[0] for s in calls] == ["status","download","download"]
    assert [s[1] for s in calls[1:]] == ["/content/"+launch.HEART,"/content/"+launch.LOG]
    (vm / launch.HEART).write_text(json.dumps(dict(h, phase="finished")))
    with pytest.raises(ValueError, match="exit code"):
        monitor.observe(e.c, "test", now=321)


def test_unavailable_status_cannot_allocate(env):
    (env.root/"status-drop").touch()
    with pytest.raises(launch.Transport):
        start(env, launch_only=True)
    assert not (env.root/"epoch").exists()


def test_cache_and_bundle_corruption_block_training(env):
    e = env
    with (e.bundle).open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(sync.IntegrityError, match="bundle"):
        start(e)
    assert not (e.root / "calls").exists()
    cache_file = next(e.store.root.glob("nf4/*/" + sync.SUMS))
    cache_file.write_text("{}")
    with pytest.raises(sync.IntegrityError):
        sync.cache_manifest(e.store, e.spec["cache_pin"])


def test_cross_run_and_protected_names_rejected():
    for name in ("fa-a100_hm", "../fa-a100_hm", "/tmp/colab_hunt_A100_hm.json", "--config"):
        with pytest.raises(ValueError):
            launch.run_name(name)


def test_gpu_and_disk_boundary(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: argparse.Namespace(free=150<<30))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA A100, 76800\n")
    launch.hardware(tmp_path, "A100")
    with pytest.raises(ValueError, match="GPU gate"):
        launch.hardware(tmp_path, "H100")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA A100, 76799\n")
    with pytest.raises(ValueError, match="GPU gate"):
        launch.hardware(tmp_path, "A100")


def test_detached_cli_controller_handoff_and_fast_duplicate(env):
    e = env
    (e.root / "hold").touch()
    cfg = e.root / "spec.json"
    cfg.write_text(json.dumps(e.spec))
    cmd = [sys.executable, str(e.root/"ops/sakae_launch.py"), "--run-id", "chaos", "--spec", str(cfg),
           "--bundle", str(e.bundle), "--interval", ".05"]
    assert subprocess.run(cmd, capture_output=True, timeout=30, check=True).stdout.strip() == b"submitted"
    wait_for(lambda: any(e.store.root.rglob("sft-000000000050/" + sync.SUMS)))
    begin = time.monotonic()
    assert subprocess.run(cmd, capture_output=True, timeout=1).returncode == 75
    elapsed = time.monotonic() - begin
    assert elapsed < 1
    (e.root/"duplicate-latency").write_text(f"{elapsed:.4f}")
    (e.root/"hold").unlink()
    wait_for(lambda: record(e)["phase"] == "done")
    assert (e.c.directory/"controller.log").stat().st_size > 0


def test_stale_worker_recovery_preserves_vm_and_checkpoint(env):
    e = env
    (e.root/"hold").touch()
    assert start(e, launch_only=True) == "submitted"
    vm = e.root/"vm"
    wait_for(lambda: any(vm.rglob("sft-000000000050/" + sync.SUMS)))
    book.pull(e.c, e.store, record(e))
    h = vm/launch.HEART
    original = json.loads(h.read_bytes())
    original["timestamp"] -= 180
    sync.atomic(h, sync.canonical(original))
    assert not launch.unlocked_after_loss(e.c, record(e)["attempt"])
    os.killpg(int((vm/".sakae_train.pid").read_text()), signal.SIGKILL)
    wait_for(lambda: launch.unlocked_after_loss(e.c, record(e)["attempt"]))
    (e.root/"hold").unlink()
    assert start(e) == "finished"
    assert events(e).count("resumed:50") == 1
    assert (e.root/"epoch").read_text() == "1"


def test_two_probe_receipt_required(env):
    (env.root/"one-step").touch()
    with pytest.raises(RuntimeError):
        start(env)
    assert all(not item.startswith("train:") for item in events(env))


def test_cache_repair_without_rematerialization(env):
    env.c.call("new", "--gpu", "A100")
    cache = env.root/"vm/reap440_nf4"
    cache.mkdir()
    (cache/"layer_47.pt").write_text("partial")
    assert start(env) == "finished"
    assert set(p.name for p in cache.iterdir()) == sync.NF4
    assert sync.sha(cache/"layer_47.pt") == sync.sha(env.root/"seed/layer_47.pt")


def test_divpo_checkpoint_precedes_larger_sft_cursor(tmp_path):
    store = sync.Files(tmp_path/"remote")
    src = tmp_path/"optimizer"
    prefix = "runs/test/spec"
    for stage, n in [("sft",150),("divpo",50)]:
        src.write_text(stage)
        body = sync.snapshot(store, {"state.pt":src}, prefix, "checkpoint", n)
        body.update(stage=stage, cursors={"sft":150,"divpo": 50 if stage=="divpo" else 0})
        sync.save_manifest(store, f"{prefix}/checkpoints/{stage}-{n:012}/{sync.SUMS}",body)
    step, path, body = sync.latest(store, prefix, tmp_path/"restore")
    assert step == 50 and body["stage"] == "divpo" and (path/"state.pt").read_text() == "divpo"


def test_multipart_local_restore_and_transient_corruption(tmp_path, monkeypatch):
    class Flaky(sync.Files):
        damage_next = True
        def get(self, key, dest):
            super().get(key, dest)
            if self.damage_next:
                Path(dest).write_bytes(b"corrupt")
                self.damage_next = False
    monkeypatch.setattr(sync, "CHUNK", 4)
    store = Flaky(tmp_path/"source")
    path = tmp_path/"payload"
    path.write_bytes(b"abcdabcd123456")
    body = sync.snapshot(store, {"payload":path}, "x", "checkpoint", 50)
    assert len(body["files"]["payload"]["parts"]) == 4
    sync.restore(store, body, tmp_path/"restored")
    assert (tmp_path/"restored/payload").read_bytes() == path.read_bytes()


@pytest.mark.parametrize("provider", ["gcloud", "gsutil", "private-hf"])
@pytest.mark.parametrize("race", [False, True, "conflict"], ids=["new-object", "competing-writer", "manifest-conflict"])
def test_cloud_protocol_stages_reads_promotes_and_restores(tmp_path, monkeypatch, provider, race):
    from types import SimpleNamespace, ModuleType
    objects = {}
    committed = []
    competing = []

    def racing_bytes(key, staged):
        if race == "conflict" and key.endswith("/" + sync.SUMS):
            winner = dict(json.loads(staged)["snapshot"], writer="competing")
            return sync.canonical({"sha256": sync.digest(sync.canonical(winner)), "snapshot": winner})
        return staged

    if provider == "private-hf":
        class API:
            def repo_info(self, repo, repo_type):
                return SimpleNamespace(private=repo == "org/private", sha=str(len(committed)+len(competing)))
            def file_exists(self, repo, key, revision):
                assert revision == self.repo_info(repo, "model").sha
                return key in objects
            def upload_file(self, *, repo_id, path_or_fileobj, path_in_repo, commit_message):
                objects[path_in_repo] = Path(path_or_fileobj).read_bytes()
            def hf_hub_download(self, repo, key, local_dir, force_download):
                assert force_download
                p = local_dir/"payload"
                if key not in objects:
                    raise FileNotFoundError(key)
                p.write_bytes(objects[key])
                return str(p)
            def create_commit(self, *, repo_id, commit_message, operations, parent_commit=None):
                delete = operations[-1].path_in_repo
                assert delete.startswith("staging/")
                if len(operations) == 2:
                    add = operations[0]
                    key = add.path_in_repo
                    if key.startswith("objects/") or key.endswith("/" + sync.SUMS):
                        assert parent_commit == self.repo_info(repo_id, "model").sha
                        assert key not in objects
                        if race:
                            objects[key] = racing_bytes(key, objects[delete])
                            competing.append(key)
                            exc = RuntimeError("stale parent")
                            exc.response = SimpleNamespace(status_code=409)
                            raise exc
                    objects[key] = Path(add.path_or_fileobj).read_bytes()
                    assert objects[key] == objects[delete]
                    committed.append(key)
                else:
                    assert parent_commit == self.repo_info(repo_id, "model").sha
                del objects[delete]
            def list_repo_files(self, repo):
                return list(objects)
        hub = ModuleType("huggingface_hub")
        hub.HfApi = API
        hub.CommitOperationAdd = hub.CommitOperationDelete = SimpleNamespace
        errors = ModuleType("huggingface_hub.errors")
        errors.RemoteEntryNotFoundError = FileNotFoundError
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
        with pytest.raises(ValueError, match="private"):
            sync.backend("hf://org/public")
        store = sync.backend("hf://org/private")
    else:
        monkeypatch.setattr(shutil, "which", lambda x: x if provider == "gcloud" else None)
        def cli(argv, **kwargs):
            assert argv[0] == provider
            args = list(map(str, argv[2:] if provider == "gcloud" else argv[1:]))
            if args[0] == "ls":
                return SimpleNamespace(returncode=0, stdout="\n".join(k for k in objects if k.endswith(sync.SUMS)))
            if args[0] == "rm":
                del objects[args[1]]
                return SimpleNamespace(returncode=0)
            op, src, dest = args[-3:]
            if src.startswith("gs://") and dest.startswith("gs://") and ("/objects/" in dest or dest.endswith("/" + sync.SUMS)):
                expected = (["cp", "--if-generation-match=0"] if provider == "gcloud"
                            else ["-h", "x-goog-if-generation-match:0", "cp"])
                assert args[:-2] == expected and "/staging/" in src
                assert dest not in objects
                if race:
                    objects[dest] = racing_bytes(dest, objects[src])
                    competing.append(dest)
                    return SimpleNamespace(returncode=1, stderr="412 Precondition Failed")
                objects[dest] = objects[src]
                committed.append(dest)
            elif op == "mv":
                assert "/staging/" in src and "/objects/" not in dest
                objects[dest] = objects.pop(src)
                committed.append(dest)
            elif src.startswith("gs://"):
                if src not in objects:
                    return SimpleNamespace(returncode=1, stderr="no URLs matched")
                Path(dest).write_bytes(objects[src])
            else:
                assert "/objects/" not in dest
                objects[dest] = Path(src).read_bytes()
            return SimpleNamespace(returncode=0)
        monkeypatch.setattr(subprocess, "run", cli)
        store = sync.backend("gs://test/sakae")
    file = tmp_path/"payload"
    file.write_bytes(b"resumable-state")
    body = sync.snapshot(store, {"state.pt":file}, "runs/x/hash", "checkpoint", 50)
    key = "runs/x/hash/checkpoints/sft-000000000050/" + sync.SUMS
    if race == "conflict":
        with pytest.raises(sync.IntegrityError, match="SHA-256 mismatch"):
            sync.save_manifest(store, key, body)
        winner = sync.load_manifest(store, key)
        assert winner == dict(body, writer="competing")
        sync.restore(store, winner, tmp_path/"restored")
        assert (tmp_path/"restored/state.pt").read_bytes() == file.read_bytes()
        return
    sync.save_manifest(store, key, body)
    assert store.keys("runs/x/hash") == [key]
    sync.restore(store, sync.load_manifest(store, key), tmp_path/"restored")
    previous = dict(objects)
    sync.save_manifest(store, key, body)
    with pytest.raises(sync.IntegrityError, match="SHA-256 mismatch"):
        sync.save_manifest(store, key, dict(body, step=100))
    assert sync.load_manifest(store, key) == body
    store.put("objects/" + sync.sha(file), file)
    assert objects == previous
    assert len(committed) + len(competing) == 2
    assert bool(competing) == bool(race)
    assert (tmp_path/"restored/state.pt").read_bytes() == file.read_bytes()


def test_final_archive_restores_through_public_cli(env):
    e = env
    assert start(e) == "finished"
    dest = e.root / "export"
    subprocess.run([sys.executable, str(e.root/"ops/sakae_sync.py"), "restore-final",
                    "--run-id", "chaos", "--store", e.spec["store"], "--directory", str(dest)],
                   check=True)
    with tarfile.open(dest/"sakae-final.tar") as archive:
        assert archive.extractfile("adapter/adapter_model.safetensors").read() == b"adapter"
        selected = json.load(archive.extractfile("selected.json"))
        assert selected["adapter_directory"] == "adapter"


def test_cache_probe_and_corrupt_uploaded_bundle(env):
    e = env
    e.c.call("new", "--gpu", "A100")
    shutil.copytree(e.root/"seed", e.root/"vm/reap440_nf4")
    rec = book.new_attempt(e.c, "runs/chaos/hash", "vm-1")
    book.plan(e.c, e.store, e.spec, rec)
    book.prepare(e.c, e.store, e.spec, e.bundle, rec)
    assert not list((e.root/"vm").glob(".sakae-*-"+sync.digest(b"test shard")))
    bundle = e.root/"vm"/Path(rec["payload"]["bundle"]).name
    bundle.write_bytes(b"transit corruption")
    launch.dispatch(e.c, rec["app"], rec["app_hash"], rec["payload"])
    beat = e.root/"vm"/launch.HEART
    wait_for(lambda: beat.exists() and json.loads(beat.read_bytes())["phase"] == "failed")
    assert "bundle SHA-256" in json.loads(beat.read_bytes())["error"]
    assert events(e) == []


def test_missing_allocation_ack_reconciles_without_second_new(env, monkeypatch):
    e = env
    original = e.c.call
    once = True
    def lose_ack(op, *args, **kw):
        nonlocal once
        out = original(op, *args, **kw)
        if op == "new" and once:
            once = False
            raise launch.Transport("lost allocation acknowledgment")
        return out
    monkeypatch.setattr(e.c, "call", lose_ack)
    assert start(e) == "finished"
    assert (e.root/"epoch").read_text() == "1"


def test_provider_refusal_retries_same_run_without_duplicate_vm(env, monkeypatch):
    e = env
    original = e.c.call
    once = True
    def refuse_first(op, *args, **kw):
        nonlocal once
        if op == "new" and once:
            once = False
            raise launch.AllocationRefused("no capacity")
        return original(op, *args, **kw)
    monkeypatch.setattr(e.c, "call", refuse_first)
    assert start(e) == "finished"
    assert (e.root/"epoch").read_text() == "1"


def test_oom_exit_recovers_from_committed_checkpoint(env):
    (env.root/"oom-once").touch()
    assert start(env) == "finished"
    assert events(env).count("resumed:50") == 1
    assert record(env)["recovery_retries"] == 1


def test_dead_owner_corrupt_outbox_is_quarantined_and_resumes_50(env, monkeypatch):
    e = env
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    rec = record(e)
    vm = e.root / "vm"
    outbox = sync.Files(vm / ("sakae-outbox-" + rec["attempt"]))
    wait_for(lambda: sync.checkpoint_keys(outbox, rec["prefix"]))
    book.pull(e.c, e.store, rec)
    unique = e.root / "step-100-state"
    unique.write_bytes(b"unreadable optimizer at 100")
    candidate = sync.snapshot(outbox, {"state.pt": unique}, rec["prefix"], "checkpoint", 100)
    candidate.update(stage="sft", cursors={"sft": 100, "divpo": 0})
    key = rec["prefix"] + "/checkpoints/sft-000000000100/" + sync.SUMS
    sync.save_manifest(outbox, key, candidate)
    (outbox.root / "objects" / sync.sha(unique)).write_bytes(b"damage")
    receipt = e.c.directory / "quarantine" / (rec["attempt"] + ".json")
    with pytest.raises(launch.Transport, match="outbox candidate"):
        book.pull(e.c, e.store, rec)
    assert not receipt.exists()
    beat = vm / launch.HEART
    pid = int((vm / ".sakae_train.pid").read_text())
    assert os.getpgid(pid) == pid
    os.killpg(pid, signal.SIGKILL)
    old = json.loads(beat.read_bytes())
    sync.atomic(beat, sync.canonical(dict(old, timestamp=time.time()-180)))
    wait_for(lambda: launch.unlocked_after_loss(e.c, rec["attempt"]))
    (e.root / "hold").unlink()
    calls = []
    download = e.c.download

    def bounded_download(remote, dest):
        if remote.endswith(key):
            calls.append(remote)
            assert len(calls) <= 2, "retry loop exceeded candidate budget"
        download(remote, dest)

    monkeypatch.setattr(e.c, "download", bounded_download)
    assert start(e) == "finished"
    assert len(calls) == 1 and key in json.loads(receipt.read_bytes())["candidates"]
    assert events(e).count("resumed:50") == 1
    assert record(e)["attempt"] != rec["attempt"] and (e.root / "epoch").read_text() == "1"
    assert sync.latest(e.store, rec["prefix"], e.root / "fresh")[0] == 50


def test_one_bit_install_fault_preserves_shared_checkpoint(tmp_path, monkeypatch):
    store = sync.Files(tmp_path / "remote")
    prefix = "runs/chaos/hash"
    anchor, state = tmp_path / "anchor", tmp_path / "state"
    anchor.write_bytes(b"immutable anchor")

    def publish(step):
        state.write_text(str(step))
        body = sync.snapshot(store, {"anchor": anchor, "state.pt": state}, prefix, "checkpoint", step)
        body.update(stage="sft", cursors={"sft": step, "divpo": 0})
        sync.save_manifest(store, f"{prefix}/checkpoints/sft-{step:012}/{sync.SUMS}", body)

    publish(50)
    shared = store.root / "objects" / sync.sha(anchor)
    inode = shared.stat().st_ino
    install, replace = os.link, os.replace
    injected = []

    def fail_install(src, dest):
        assert Path(dest) != shared, "existing digest reached the install boundary"
        if Path(dest).parent == shared.parent:
            raw = Path(src).read_bytes()
            Path(src).write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            injected.append(dest)
        return install(src, dest)

    def guard_replace(src, dest):
        assert Path(dest).parent != shared.parent, "mutable digest replacement"
        return replace(src, dest)

    monkeypatch.setattr(os, "link", fail_install)
    monkeypatch.setattr(os, "replace", guard_replace)
    with pytest.raises(sync.IntegrityError):
        publish(100)
    assert len(injected) == 1 and len(sync.checkpoint_keys(store, prefix)) == 1
    assert shared.stat().st_ino == inode and shared.read_bytes() == anchor.read_bytes()
    step, path, _ = sync.latest(store, prefix, tmp_path / "fresh")
    assert step == 50 and (path / "state.pt").read_bytes() == b"50"
    monkeypatch.undo()
    publish(100)
    step, path, _ = sync.latest(store, prefix, tmp_path / "after-retry")
    assert step == 100 and (path / "state.pt").read_bytes() == b"100"
    assert shared.stat().st_ino == inode and shared.read_bytes() == anchor.read_bytes()



@pytest.mark.parametrize("valid_winner", [True, False])
def test_local_immutable_create_race(tmp_path, monkeypatch, valid_winner):
    store = sync.Files(tmp_path / "remote")
    src = tmp_path / "input"
    src.write_bytes(b"winner")
    key = "objects/" + sync.sha(src)
    link = os.link
    winner = src.read_bytes() if valid_winner else b"corrupt winner"

    def competing_install(staged, dest):
        Path(dest).write_bytes(winner)
        return link(staged, dest)

    monkeypatch.setattr(os, "link", competing_install)
    if valid_winner:
        store.put(key, src)
    else:
        with pytest.raises(sync.IntegrityError):
            store.put(key, src)
    assert (store.root / key).read_bytes() == winner


@pytest.mark.parametrize("invalid", [
    {"endpoint": "vm-1"}, {"name": "other"}, {"url": ""},
    {"token": 7}, {"variant": None}, {"accelerator": 3}, {"machine_shape": []},
    {"last_execution": ["file", None, 4]}, {"running": {}}, {"kernel_id": False},
    {"session_id": []}, {"token_expires_at": "nonsense"},
    {"token_expires_at": "2026-W01-1T00:00:00+00:00"},
])
def test_invalid_assignment_preserves_backup_and_blocks_allocation(env, invalid):
    c = env.c
    c.call("new", "--gpu", "A100")
    assert c.status() == "vm-1"
    backup = c.directory / "assignment.json"
    before = backup.read_bytes()
    rec = book.new_attempt(c, "runs/chaos/hash", "vm-1")
    valid = json.loads(before)[c.name]
    broken = invalid if set(invalid) == {"endpoint"} else dict(valid, **invalid)
    c.config.write_text(json.dumps({c.name: broken}))
    calls = (env.root / "calls").read_bytes()
    with pytest.raises(launch.Transport, match="invalid assignment"):
        book.allocate(c, rec, env.spec)
    assert backup.read_bytes() == before and (env.root / "calls").read_bytes() == calls
    assert record(env) == rec


@pytest.mark.parametrize("failure", ["false-absence", "swapped-endpoint", "both-records-lost"])
def test_recorded_endpoint_requires_positive_prune_before_new(env, monkeypatch, failure):
    c = env.c
    c.call("new", "--gpu", "A100")
    assert c.status() == "vm-1"
    backup = c.directory / "assignment.json"
    rec = book.new_attempt(c, "runs/chaos/hash", None, preempted_endpoint="vm-1")
    if failure == "swapped-endpoint":
        state = json.loads(c.config.read_bytes())
        state[c.name]["endpoint"] = "vm-other"
        c.config.write_text(json.dumps(state))
    else:
        c.config.unlink()
    if failure == "both-records-lost":
        backup.unlink()

    def false_absence(op, *args, **kwargs):
        assert op == "status", "second allocation attempted"
        c.config.write_text("{}")
        return f"[colab] Session '{c.name}' not found."

    monkeypatch.setattr(c, "call", false_absence)
    with pytest.raises(launch.Transport):
        book.allocate(c, rec, env.spec)
    assert record(env) == rec and (env.root / "epoch").read_text() == "1"


def test_dead_token_replay_cannot_acknowledge_replacement(env):
    e = env
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    rec = record(e)
    vm = e.root / "vm"
    wait_for(lambda: any(v.startswith("train:") for v in events(e)))
    pid = int((vm / ".sakae_train.pid").read_text())
    assert os.getpgid(pid) == pid
    os.killpg(pid, signal.SIGKILL)
    lock = vm / ".sakae_train.lock"

    def lock_free():
        with lock.open("r") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    wait_for(lock_free)
    next_rec = book.new_attempt(e.c, rec["prefix"], rec["endpoint"])
    book.plan(e.c, e.store, e.spec, next_rec)
    book.prepare(e.c, e.store, e.spec, e.bundle, next_rec)
    launch.dispatch(e.c, next_rec["app"], next_rec["app_hash"], next_rec["payload"])
    new_pid = (vm / ".sakae_train.pid").read_text()
    assert int(new_pid) != pid
    with pytest.raises(launch.Busy):
        launch.dispatch(e.c, rec["app"], rec["app_hash"], rec["payload"])
    launch.dispatch(e.c, next_rec["app"], next_rec["app_hash"], next_rec["payload"])
    assert (vm / ".sakae_train.pid").read_text() == new_pid


def test_cache_probe_survives_31_quiet_seconds_with_matching_deadlines(env, monkeypatch):
    c = env.c
    c.call("new", "--gpu", "A100")
    shutil.copytree(env.root / "seed", env.root / "vm/reap440_nf4")
    (env.root / "quiet-cache").touch()
    call = c.call

    def check_deadline(op, *args, **kwargs):
        assert op == "exec" and args == ("--timeout", "600") and kwargs["timeout"] == 600
        return call(op, *args, **kwargs)

    monkeypatch.setattr(c, "call", check_deadline)
    begin = time.monotonic()
    assert launch.vm_cache_ready(c, sync.cache_manifest(env.store, env.spec["cache_pin"]))
    assert time.monotonic() - begin >= 31


def test_final_requires_every_named_checkpoint_to_restore(tmp_path):
    store = sync.Files(tmp_path / "off-vm")
    source = tmp_path / "input"
    prefix = "runs/test/hash"
    keys = []
    for step in (50, 100):
        source.write_text(str(step))
        body = sync.snapshot(store, {"state.pt": source}, prefix, "checkpoint", step)
        body.update(stage="sft", cursors={"sft": step, "divpo": 0})
        key = f"{prefix}/checkpoints/sft-{step:012}/{sync.SUMS}"
        sync.save_manifest(store, key, body)
        keys.append(key)
    source.write_bytes(b"intact final")
    final = sync.snapshot(store, {"sakae-final.tar": source}, prefix, "final", 100)
    final["checkpoints"] = keys
    sync.save_manifest(store, f"{prefix}/final/{sync.SUMS}", final)
    assert book.final_valid(store, prefix, tmp_path)
    (store.root / "objects" / sync.digest(b"50")).write_bytes(b"damaged")
    assert sync.latest(store, prefix, tmp_path / "latest")[0] == 100
    with pytest.raises(sync.IntegrityError, match="SHA-256 mismatch"):
        book.final_valid(store, prefix, tmp_path)


def test_legacy_run_reuses_namespace_lock_telemetry_outbox_and_archive(env):
    e = env
    old = e.c.directory.with_name("sakar-chaos")
    e.c.directory.rename(old)
    c = launch.Colab("chaos")
    assert c.name == "sakar-chaos" and c.directory == old and c.run_id == "chaos"
    c.call("new", "--gpu", "A100")
    prefix = "runs/chaos/" + sync.digest(sync.canonical(e.spec))
    rec = book.new_attempt(c, prefix, c.status())
    rec.update(app="/content/.sakar-previous.pyz", phase="running")
    book.write(c, rec)
    vm = e.root / "vm"
    beat = dict(run_id="chaos", attempt=rec["attempt"], phase="finished", exit_code=0,
                step=1, total_steps=1, timestamp=time.time())
    (vm / "sakar_heartbeat.json").write_text(json.dumps(beat))
    (vm / "sakar_train.log").write_text("historical log")
    with (vm / ".sakar_train.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert not launch.unlocked_after_loss(c, rec["attempt"], legacy=True, terminal=True)
        with pytest.raises(launch.Busy):
            launch.dispatch(c, "new-synthetic.pyz", "0"*64, {"attempt": "replacement"})
    assert monitor.observe(c, rec["attempt"], legacy=True)["phase"] == "finished"
    store = sync.Files(vm / ("sakar-outbox-" + rec["attempt"]))
    file = e.root / "historical"
    file.write_bytes(b"historical archive bytes")
    final = sync.snapshot(store, {"sakar-final.tar": file}, prefix, "final", 1)
    final["checkpoints"] = []
    sync.save_manifest(store, prefix + "/final/" + sync.SUMS, final)
    assert book.drive(c, e.spec, e.bundle) == "finished"
    export = e.root / "legacy-export"
    subprocess.run([sys.executable, str(e.root/"ops/sakae_sync.py"), "restore-final",
                    "--run-id", "chaos", "--store", e.spec["store"], "--directory", str(export)],
                   check=True)
    assert (export / "sakar-final.tar").read_bytes() == file.read_bytes()
    assert not old.with_name("sakae-chaos").exists()


def test_malformed_replacement_after_confirmed_preemption_keeps_last_good_backup(env, monkeypatch):
    c = env.c
    c.call("new", "--gpu", "A100")
    assert c.status() == "vm-1"
    backup = c.directory / "assignment.json"
    previous = backup.read_bytes()
    rec = book.new_attempt(c, "runs/chaos/hash", None, preempted_endpoint="vm-1")
    (env.root / "vm").rename(env.root / "evicted")
    call = c.call

    def damaged_new(op, *args, **kwargs):
        result = call(op, *args, **kwargs)
        if op == "new":
            c.config.write_text(json.dumps({c.name: {"endpoint": "vm-2"}}))
        return result

    monkeypatch.setattr(c, "call", damaged_new)
    with pytest.raises(launch.Transport, match="invalid assignment"):
        book.allocate(c, rec, env.spec)
    assert backup.read_bytes() == previous
    assert record(env)["phase"] == "allocating" and record(env)["retired_endpoint"] == "vm-1"
    with pytest.raises(launch.Transport):
        launch.Colab("chaos").status()
    assert (env.root / "epoch").read_text() == "2"


def test_manifest_replay_preserves_last_restore_after_crash(tmp_path, monkeypatch):
    store = sync.Files(tmp_path / "store")
    prefix = "runs/replay/spec"
    key = f"{prefix}/checkpoints/sft-000000000050/{sync.SUMS}"
    state = tmp_path / "state"
    state.write_bytes(b"verified optimizer at fifty")
    body = sync.snapshot(store, {"state.pt": state}, prefix, "checkpoint", 50)
    body.update(stage="sft", cursors={"sft": 50, "divpo": 0})
    # Kill a separate writer at actual first publication, before acknowledgment.
    source = """
import json, os, signal, sys
from pathlib import Path
import sakae_sync as s
s.SCRATCH = Path(sys.argv[1])
store = s.Files(s.SCRATCH / "store")
key = sys.argv[2]
def crash_after_install(fn):
    def installed(src, dst):
        result = fn(src, dst)
        if Path(dst) == store.root / key:
            os.kill(os.getpid(), signal.SIGKILL)
        return result
    return installed
os.link = crash_after_install(os.link)
os.replace = crash_after_install(os.replace)
s.save_manifest(store, key, json.loads(sys.argv[3]))
"""
    proc = subprocess.run([sys.executable, "-B", "-c", source, str(tmp_path), key, json.dumps(body)],
                          cwd=Path(sync.__file__).parent, timeout=10)
    assert proc.returncode == -signal.SIGKILL
    manifest = store.root / key
    original = manifest.read_bytes(), manifest.stat().st_ino
    def guard_install(fn):
        def install(src, dst):
            if Path(dst) == manifest:
                pytest.fail(f"replay touched the publish boundary: {dst}")
            return fn(src, dst)
        return install
    with monkeypatch.context() as m:
        m.setattr(os, "replace", guard_install(os.replace))
        m.setattr(os, "link", guard_install(os.link))
        sync.save_manifest(store, key, body)
        with pytest.raises(sync.IntegrityError, match="conflict"):
            sync.save_manifest(store, key, dict(body, different_receipt=True))
    assert (manifest.read_bytes(), manifest.stat().st_ino) == original
    step, path, _ = sync.latest(sync.Files(store.root), prefix, tmp_path / "fresh")
    assert step == 50 and (path / "state.pt").read_bytes() == state.read_bytes()


def test_concurrent_checkpoint_manifests_preserve_one_complete_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    store = sync.Files(tmp_path / "store")
    prefix = "runs/race/spec"
    key = f"{prefix}/checkpoints/sft-000000000050/{sync.SUMS}"
    barrier = threading.Barrier(2)
    def writer(value):
        path = tmp_path / value
        path.write_text(value)
        body = sync.snapshot(store, {"state.pt": path}, prefix, "checkpoint", 50)
        body.update(stage="sft", cursors={"sft": 50, "divpo": 0})
        barrier.wait(timeout=5)
        try:
            sync.save_manifest(store, key, body)
        except sync.IntegrityError:
            return None
        return value
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(writer, ["left", "right"]))
    winner, = [result for result in results if result]
    step, path, _ = sync.latest(store, prefix, tmp_path / "fresh")
    assert step == 50 and (path / "state.pt").read_text() == winner


def test_clean_retry_repairs_corrupt_digest_after_interruption(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    store = sync.Files(tmp_path / "store")
    path = tmp_path / "state"
    path.write_bytes(b"good")
    key = "objects/" + sync.sha(path)
    store.put(key, path)
    dest = store.root / key
    dest.write_bytes(b"bad")
    source = """
import os, sys
from pathlib import Path
import sakae_sync as s
def interrupted(src, dst):
    os._exit(73)
os.replace = interrupted
s.Files(Path(sys.argv[1])).put(sys.argv[2], Path(sys.argv[3]))
"""
    proc = subprocess.run([sys.executable, "-B", "-c", source, str(store.root), key, str(path)],
                          cwd=Path(sync.__file__).parent, timeout=5)
    assert proc.returncode == 73
    gate = threading.Barrier(2)
    def repair(_):
        gate.wait(timeout=5)
        store.put(key, path)
        return dest.stat().st_ino
    with ThreadPoolExecutor(2) as pool:
        inodes = list(pool.map(repair, range(2)))
    assert inodes[0] == inodes[1] and dest.read_bytes() == b"good"


def test_missing_log_keeps_live_owner_and_resumes_after_sigkill(env, monkeypatch):
    e = env
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    vm = e.root / "vm"
    wait_for(lambda: any(vm.rglob("sft-000000000050/" + sync.SUMS)))
    r = record(e)
    book.pull(e.c, e.store, r)
    (vm / launch.LOG).unlink()
    download = e.c.download
    def unavailable(remote, path):
        if remote.endswith("/" + launch.LOG):
            raise FileNotFoundError(remote)
        download(remote, path)
    monkeypatch.setattr(e.c, "download", unavailable)
    beat = vm / launch.HEART
    sync.atomic(beat, sync.canonical(dict(json.loads(beat.read_bytes()), timestamp=time.time()-181)))
    sample = monitor.observe(e.c, r["attempt"])
    assert {"training log unavailable", "heartbeat stale"}.issubset(sample["alerts"])
    assert sample["phase"] == "training"
    assert not launch.unlocked_after_loss(e.c, r["attempt"])
    class PollComplete(Exception): pass
    def stop_poll(_): raise PollComplete
    with monkeypatch.context() as m:
        m.setattr(book.time, "sleep", stop_poll)
        with pytest.raises(PollComplete):
            start(e)
        assert record(e)["attempt"] == r["attempt"]
        def disconnected(*args, **kwargs): raise launch.Transport("probe unavailable")
        m.setattr(book, "unlocked_after_loss", disconnected)
        with pytest.raises(PollComplete):
            start(e)
        assert record(e)["attempt"] == r["attempt"]
    os.killpg(int((vm / ".sakae_train.pid").read_text()), signal.SIGKILL)
    wait_for(lambda: launch.unlocked_after_loss(e.c, r["attempt"]))
    (e.root / "hold").unlink()
    assert start(e) == "finished"
    assert events(e).count("resumed:50") == 1 and (e.root / "epoch").read_text() == "1"


@pytest.mark.parametrize("present", [(), ("sakar",), ("sakae",), ("sakar","sakae")])
def test_vm_lock_names_agree_for_launch_and_probe(env, present):
    e = env
    e.c.call("new", "--gpu", "A100")
    vm = e.root / "vm"
    for name in present:
        (vm / f".{name}_train.lock").touch()
    # Exercise dispatch before the reconciliation probe creates any lock files.
    app = vm / "idle.py"
    app.write_text("import time\ntime.sleep(60)\n")
    launch.dispatch(e.c, "/content/idle.py", sync.sha(app), {"attempt":"one"})
    assert not launch.unlocked_after_loss(e.c, "two")
    with pytest.raises(launch.Busy):
        launch.dispatch(e.c, "/content/idle.py", sync.sha(app), {"attempt":"two"})
    for name in ("sakar","sakae"):
        with (vm / f".{name}_train.lock").open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("held", ["sakar", "sakae"])
def test_one_legacy_or_current_owner_blocks_both_paths(env, held):
    e = env
    e.c.call("new", "--gpu", "A100")
    vm = e.root / "vm"
    with (vm / f".{held}_train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not launch.unlocked_after_loss(e.c, "new")
        with pytest.raises(launch.Busy):
            launch.dispatch(e.c, "unused", "f"*64, {"attempt":"new"})
    assert launch.unlocked_after_loss(e.c, "new")


def test_trainer_inherits_both_locks_after_supervisor_death(env):
    e = env
    vm = e.root / "vm"
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    wait_for(lambda: any(event.startswith("train:") for event in events(e)))
    pid = int((vm / ".sakae_train.pid").read_text())
    assert os.getpgid(pid) == pid
    os.kill(pid, signal.SIGKILL)
    def supervisor_exited():
        with (vm / (".sakae-owner-" + record(e)["attempt"])).open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True
    wait_for(supervisor_exited)
    for name in ("sakae", "sakar"):
        with (vm / f".{name}_train.lock").open("r") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (e.root / "hold").unlink()
    def released():
        with launch.vm_locks(vm) as locks:
            return bool(locks)
    wait_for(released)


def test_persistent_digest_fault_stops_worker_and_reaches_controller(env):
    e = env
    (e.root / "hold").touch()
    damaged = sync.digest(b"optimizer-rng-50")
    # Only the fixture worker imports this sitecustomize in its disposable VM.
    with (e.root / "bin/sitecustomize.py").open("a") as site:
        site.write(f"""
_real_link, _real_replace = os.link, os.replace
def fault(fn):
    def install(src, dst, *args, **kw):
        if Path(dst).name == {damaged!r} and 'vm' in Path(dst).parts:
            Path(src).write_bytes(b'persistent storage failure')
        return fn(src, dst, *args, **kw)
    return install
os.link, os.replace = fault(_real_link), fault(_real_replace)
""")
    assert start(e, launch_only=True) == "submitted"
    h = e.root/"vm"/launch.HEART
    wait_for(lambda: h.exists() and json.loads(h.read_bytes())["phase"] == "failed")
    sample = json.loads(h.read_bytes())
    assert sample["failed_phase"] == "artifact_integrity" and sample["exit_code"] != 0
    assert damaged in sample["error"] and "sft step 50" in sample["error"]
    assert "after 3 attempts" in sample["error"]
    alerts = monitor.observe(e.c, record(e)["attempt"])["alerts"]
    assert "artifact integrity failure" in alerts and "artifact transfer requires retry" not in alerts
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        start(e)
    assert len([line for line in events(e) if line.startswith("train:")]) == 1
    assert not sync.checkpoint_keys(e.store, record(e)["prefix"])


def test_two_bootstrap_processes_race_in_mixed_namespace(env):
    from concurrent.futures import ThreadPoolExecutor
    e = env
    e.c.call("new", "--gpu", "A100")
    vm = e.root / "vm"
    for name in ("sakar", "sakae"):
        (vm / f".{name}_train.lock").touch()
    app = vm / "idle.py"
    app.write_text("import time\ntime.sleep(60)\n")
    barrier = threading.Barrier(2)
    def launch_once(token):
        barrier.wait(timeout=5)
        try:
            launch.dispatch(e.c, "/content/idle.py", sync.sha(app), {"attempt":token})
        except launch.Busy:
            return "busy"
        return "accepted"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(launch_once, ("one", "two"))) == ["accepted", "busy"]
    pid = int((vm / ".sakae_train.pid").read_text())
    assert os.getsid(pid) == pid
    with pytest.raises(launch.Busy):
        launch.dispatch(e.c, "/content/idle.py", sync.sha(app), {"attempt":"three"})
    assert int((vm / ".sakae_train.pid").read_text()) == pid


def test_trainer_finishes_with_unlinked_log(env):
    e = env
    vm = e.root / "vm"
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    wait_for(lambda: any(vm.rglob("sft-000000000050/" + sync.SUMS)))
    (vm / launch.LOG).unlink()
    (e.root / "hold").unlink()
    beat = vm / launch.HEART
    wait_for(lambda: json.loads(beat.read_bytes())["phase"] in {"failed", "finished"})
    assert json.loads(beat.read_bytes())["phase"] == "finished"
    assert start(e) == "finished"
    assert not (vm / launch.LOG).exists()
    assert len([line for line in events(e) if line.startswith("train:")]) == 1
    assert record(e)["phase"] == "done"


@pytest.mark.parametrize("persistent", [False, True], ids=["repair", "terminal"])
def test_mirror_recovers_or_reports_local_digest_fault(env, monkeypatch, persistent):
    e = env
    (e.root / "hold").touch()
    assert start(e, launch_only=True) == "submitted"
    rec = record(e)
    wait_for(lambda: any((e.root / "vm").rglob("sft-000000000050/" + sync.SUMS)))
    digest = sync.digest(b"optimizer-rng-50")
    dest = e.store.root / "objects" / digest
    faults = []
    def with_fault(fn):
        def install(src, dst):
            if Path(dst) == dest and (persistent or not faults):
                faults.append(1)
                Path(src).write_bytes(b"mirror fault")
            return fn(src, dst)
        return install
    monkeypatch.setattr(os, "link", with_fault(os.link))
    monkeypatch.setattr(os, "replace", with_fault(os.replace))
    if persistent:
        with pytest.raises(sync.IntegrityError, match=f"sft-000000000050.*3 attempts.*{digest}"):
            book.pull(e.c, e.store, rec)
        assert len(faults) == 3 and not rec["mirrored"]
        assert not sync.checkpoint_keys(e.store, rec["prefix"])
    else:
        book.pull(e.c, e.store, rec)
        step, path, _ = sync.latest(e.store, rec["prefix"], e.root / "fresh")
        assert len(faults) == 1 and step == 50
        assert (path / "state.pt").read_bytes() == b"optimizer-rng-50"


def test_preflight_receipt_h200_vram_budget_scaling(tmp_path):
    gib = 2 ** 30
    def write_receipt(total_gib, used_gib):
        payload = {
            "hardware": {"total_memory_bytes": int(total_gib * gib)},
            "sft": {"length": 4096, "gdn_layers": 36, "budgeted_bytes": int(used_gib * gib), "grad_norm": 1.25},
            "divpo": {"length": 4096, "gdn_layers": 36, "budgeted_bytes": int(used_gib * gib), "grad_norm": 0.61},
        }
        (tmp_path / "preflight.json").write_text(json.dumps(payload))

    # A100 80 GiB stays capped at 76 GiB
    write_receipt(80, 75)
    launch.preflight_receipt(tmp_path)
    write_receipt(80, 77)
    with pytest.raises(ValueError, match="invalid sft optimizer probe"):
        launch.preflight_receipt(tmp_path)

    # H200 141 GiB scales cleanly to 135 GiB and rejects > 135 GiB
    write_receipt(141, 118)
    launch.preflight_receipt(tmp_path)
    write_receipt(141, 136)
    with pytest.raises(ValueError, match="invalid sft optimizer probe"):
        launch.preflight_receipt(tmp_path)


def test_preflight_receipt_vlm_multimodal_and_package_final_gamma_sweep(tmp_path):
    gib = 2 ** 30
    base = {
        "hardware": {"total_memory_bytes": int(80 * gib)},
        "sft": {"length": 4096, "gdn_layers": 36, "budgeted_bytes": int(60 * gib), "grad_norm": 1.1},
        "divpo": {"length": 4096, "gdn_layers": 36, "budgeted_bytes": int(60 * gib), "grad_norm": 0.7},
        "vlm_multimodal": {
            "vision_tower_executed": True,
            "visual_frozen": True,
            "visual_frozen_tensors": 333,
            "visual_lora_tensors": 0,
            "budgeted_bytes": int(62 * gib),
            "grad_norm": 0.9,
        },
    }
    (tmp_path / "preflight.json").write_text(json.dumps(base))
    launch.preflight_receipt(tmp_path)

    # Missing visual_lora_tensors, zero visual_frozen_tensors, or non-zero visual_lora_tensors must fail
    for mutate in (
        lambda v: v.pop("visual_lora_tensors"),
        lambda v: v.__setitem__("visual_frozen_tensors", 0),
        lambda v: v.__setitem__("visual_lora_tensors", 1),
    ):
        bad = json.loads(json.dumps(base))
        mutate(bad["vlm_multimodal"])
        (tmp_path / "preflight.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="invalid vlm_multimodal preflight probe"):
            launch.preflight_receipt(tmp_path)

    # package_final archives portable gamma_sweep_manifest.json and validates slot digests
    work = tmp_path / "work"
    out = work / "out"
    out.mkdir(parents=True)
    (out / "preflight.json").write_text(json.dumps(base))

    def make_slot(name, payload: bytes):
        d = out / name
        d.mkdir()
        wts = d / "adapter_model.safetensors"
        wts.write_bytes(payload)
        (d / "adapter_config.json").write_text(json.dumps({"weights_sha256": sync.sha(wts)}))
        return d

    winner = make_slot("winner", b"winner-bytes")
    anchor = make_slot("sft_anchor", b"anchor-bytes")
    ep50 = make_slot("ep0_50", b"ep50-bytes")
    (out / "selected.json").write_text(json.dumps({"adapter_directory": str(winner)}))
    (out / "gamma_sweep_manifest.json").write_text(
        json.dumps({
            "checkpoints": {
                "sft_anchor": {"directory": str(anchor)},
                "ep0_50": {"directory": str(ep50)},
            }
        })
    )
    tar_path = launch.package_final(work, out)
    with tarfile.open(tar_path) as tf:
        names = set(tf.getnames())
        assert "gamma_sweep_manifest.json" in names
        assert "gamma_sweep/sft_anchor/adapter_model.safetensors" in names
        assert "gamma_sweep/ep0_50/adapter_config.json" in names
        archived_gm = json.loads(tf.extractfile("gamma_sweep_manifest.json").read())
        assert archived_gm["checkpoints"]["sft_anchor"]["directory"] == "gamma_sweep/sft_anchor"
        assert archived_gm["checkpoints"]["ep0_50"]["directory"] == "gamma_sweep/ep0_50"

    # Tampered gamma slot digest must fail closed
    tar_path.unlink()
    (ep50 / "adapter_model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="gamma_sweep slot ep0_50 digest mismatch"):
        launch.package_final(work, out)
