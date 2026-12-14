#!/usr/bin/env python3
"""Single-flight Sakae controller and detached VM supervisor (Python 3.11+)."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import zipfile
from urllib.parse import urlsplit

import sakae_sync as sync

OPS = Path(__file__).resolve().parent
CONTENT = Path("/content")
LOG = "sakae_train.log"
HEART = "sakae_heartbeat.json"


class Busy(RuntimeError):
    pass


class Transport(RuntimeError):
    pass


class AllocationRefused(RuntimeError):
    pass


def run_name(run_id):
    if not re.fullmatch("[a-z0-9][a-z0-9-]{0,48}", run_id):
        raise ValueError("run ID must contain lowercase letters, digits or hyphens")
    return "sakae-" + run_id


@contextmanager
def pid_lock(directory, name="controller.pid"):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / name).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise Busy("run already has a controller") from e
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + "\n")
        lock.flush()
        yield lock


# The 0.8.0 CLI hardcodes its log/history/settings paths independently of --config.
# Redirect only that namespace in the CLI process, preserving credential discovery.
_CLI_ENTRY = """
import os, runpy, sys
directory, entry = sys.argv[1:3]
expand = os.path.expanduser
def isolated(path):
    base = '~/.config/colab-cli'
    if isinstance(path, str) and (path == base or path.startswith(base + '/')):
        return os.path.join(directory, 'cli', path[len(base):].lstrip('/'))
    return expand(path)
os.path.expanduser = isolated
sys.argv = [entry, *sys.argv[3:]]
runpy.run_path(entry, run_name='__main__')
"""


def cli_entry():
    entry = shutil.which("colab")
    if not entry:
        raise ValueError("install the google-colab-cli Python entry point")
    with open(entry, "rb") as script:
        header = script.readline(1024)
    if not header.startswith(b"#!") or b"python" not in header.lower():
        raise ValueError("expected a Python google-colab-cli entry point")
    return shlex.split(header[2:].decode().strip()), entry


# Import only the CLI's Pydantic model, in the interpreter that will consume
# this state. StateStore.get() swallows model errors and reports absence.
_VALIDATE_ASSIGNMENT = """
import sys
from colab_cli.state import SessionState
try:
    SessionState.model_validate_json(sys.stdin.buffer.read())
except ValueError:
    sys.exit(2)
"""


def legacy_worker(record):
    return Path(record.get("app", "")).name.startswith(".sakar-")


class Colab:
    def __init__(self, run_id):
        self.name = run_name(run_id)
        self.run_id = run_id
        self._validated_assignment = None
        self.directory = OPS / ".runs" / self.name
        legacy = self.directory.with_name("sakar-" + run_id)
        if legacy.exists():
            if self.directory.exists():
                raise ValueError("ambiguous run directories")
            self.directory, self.name = legacy, legacy.name
        self.config = self.directory / "colab-state.json"
        if self.directory.resolve() != self.directory or self.config.is_symlink():
            raise ValueError("isolated state must not be redirected")
        if self.config.exists() and self.config.stat().st_nlink != 1:
            raise ValueError("shared config inode")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def call(self, op, *args, code=None, timeout=120):
        if op not in {"new", "status", "exec", "download", "upload", "ls"}:
            raise ValueError(op)
        interpreter, entry = cli_entry()
        auth = os.environ.get("SAKAE_COLAB_AUTH", os.environ.get("SAKAR_COLAB_AUTH", "adc"))
        if auth not in {"adc", "oauth2"}:
            raise ValueError("invalid SAKAE_COLAB_AUTH")
        argv = [*interpreter, "-B", "-c", _CLI_ENTRY, str(self.directory), entry, "--config",
                str(self.config), "--auth=" + auth, op, "-s", self.name, *map(str, args)]
        try:
            r = subprocess.run(argv, input=code or "", capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as e:
            raise Transport(f"{op} transport unavailable") from e
        if r.returncode:
            # The CLI may include credential-bearing URLs in exceptions.
            if op == "new" and "[colab] Allocation refused (precondition failed)." in r.stderr:
                raise AllocationRefused("Colab refused allocation")
            if op in {"ls", "download"} and "File or directory not found:" in r.stdout:
                raise FileNotFoundError(args[0])
            raise Transport(f"{op} failed ({r.returncode})")
        return r.stdout

    def read_assignment(self, path):
        if not path.exists():
            return {}
        try:
            state = json.loads(path.read_bytes() or b"{}")
            if state == {}:
                return {}
            if not isinstance(state, dict) or set(state) != {self.name}:
                raise ValueError("unexpected session")
            item = state[self.name]
            if not isinstance(item, dict) or item.get("name") != self.name:
                raise ValueError("session name mismatch")
            for field in ("endpoint", "token", "url"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(field)
            url = urlsplit(item["url"])
            if url.scheme not in {"http", "https"} or not url.hostname:
                raise ValueError("url")
            raw = sync.canonical(item)
            pin = sync.digest(raw)
            if pin != self._validated_assignment:
                interpreter, _ = cli_entry()
                result = subprocess.run([*interpreter, "-B", "-c", _VALIDATE_ASSIGNMENT],
                                        input=raw, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        timeout=30)
                if result.returncode:
                    raise ValueError("CLI assignment model rejected state or could not load")
                self._validated_assignment = pin
            return state
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            raise Transport("invalid assignment in isolated CLI state") from exc

    @contextmanager
    def status_lock(self):
        # status prunes the CLI state. Serialize observers and keep a private seed
        # so local state loss can never masquerade as server-confirmed preemption.
        with (self.directory / "status.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def status(self):
        with self.status_lock():
            return self._status()

    def _status(self):
        backup = self.directory / "assignment.json"
        state = self.read_assignment(self.config)
        saved = self.read_assignment(backup)
        intent = self.directory / "intent.json"
        record = json.loads(intent.read_bytes()) if intent.exists() else {}
        if (record.get("phase") == "allocating" and saved
                and saved[self.name]["endpoint"] == record.get("retired_endpoint")):
            # Its provider prune was confirmed at the allocation boundary. Keep
            # the backup on disk until the CLI supplies a valid successor.
            saved = {}
        expected = record.get("endpoint") or record.get("preempted_endpoint")
        endpoints = {entry[self.name]["endpoint"] for entry in (state, saved) if entry}
        if (expected and endpoints != {expected}) or len(endpoints) > 1:
            raise Transport("recorded endpoint cannot be reconciled with isolated assignment")
        if state and state != saved:
            sync.atomic(backup, sync.canonical(state))
        elif not state and saved:
            sync.atomic(self.config, sync.canonical(saved))

        lines = self.call("status").splitlines()
        if f"[colab] Session '{self.name}' not found." in lines:
            # With one validated seed the 0.8.0 CLI prints this only after
            # listing provider assignments and pruning the missing endpoint.
            if endpoints and ("[colab] Pruned 1 stale local session(s)." not in lines
                              or self.read_assignment(self.config)):
                raise Transport("named absence without confirmed endpoint pruning")
            return None
        for line in lines:
            m = re.fullmatch(r"\[" + re.escape(self.name) + r"\] (\S+) \| Hardware: .+ \| Status: .+", line)
            if m and endpoints == {m[1]}:
                return m[1]
        raise Transport("unrecognized status response")

    def download(self, remote, path):
        self.call("download", remote, path, timeout=600)


def validate_spec(s):
    for name in ("bundle_sha256", "cache_pin"):
        if not re.fullmatch("[0-9a-f]{64}", s[name]):
            raise ValueError(name)
    if s["gpu"] not in {"A100", "H100", "G4"}:
        raise ValueError("supported GPU selectors: A100, H100, G4")
    argv = s["train"]
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("train must be an argument vector")
    owned = {"--preflight-only", "--dry-run", "--resume", "--out-dir", "--nf4-dir", "--ckpt-every"}
    if any(arg.split("=")[0] in owned for arg in argv):
        raise ValueError("the supervisor supplies output, NF4, checkpoint, resume and preflight flags")
    setup = s.get("setup", [])
    if not isinstance(setup, list) or not all(isinstance(x, str) for x in setup):
        raise ValueError("setup must be an argument vector")
    sync.safe_key(s["out_dir"])
    if "store" in s and (not isinstance(s["store"], str) or not s["store"].strip()):
        raise ValueError("invalid store")
    if "preflight_only" in s and type(s["preflight_only"]) is not bool:
        raise ValueError("invalid preflight_only")
    if type(s.get("total_steps", 0)) is not int or s.get("total_steps", 0) < 0:
        raise ValueError("invalid total_steps")
    return s


def hardware(root, gpu):
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                     "--format=csv,noheader,nounits"], text=True).splitlines()
    name, mem = query[0].rsplit(",", 1)
    model = {"A100": r"\bA100\b", "H100": r"\bH100\b", "G4": r"\bRTX PRO 6000\b"}[gpu]
    if not re.search(model, name, re.I) or float(mem) < 75 * 1024 or not math.isfinite(float(mem)):
        raise ValueError(f"GPU gate: {name}, {mem} MiB")
    if shutil.disk_usage(root).free < 150 * 2**30:
        raise ValueError("disk gate: less than 150 GiB free")


def unpack(bundle, expected, dest):
    if sync.sha(bundle) != expected:
        raise sync.IntegrityError("bundle SHA-256 mismatch")
    dest.mkdir()
    with tarfile.open(bundle) as archive:
        seen = set()
        for member in archive:
            name = member.name.removeprefix("./").rstrip("/")
            if name in {"", "."} and member.isdir():
                continue
            sync.safe_key(name)
            if name in seen or not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported bundle member: {member.name}")
            seen.add(name)
            target = dest / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
                target.chmod(member.mode & 0o755)


@contextmanager
def vm_locks(root):
    """Hold both generations of the VM lock, always in the same order."""
    from contextlib import ExitStack
    import subprocess

    with ExitStack() as stack:
        descriptors = []
        for name in (".sakae_train.lock", ".sakar_train.lock"):
            fd = stack.enter_context((root / name).open("a+")).fileno()
            rc = subprocess.run(["flock", "-n", str(fd)], pass_fds=(fd,)).returncode
            if rc == 1:
                stack.close()
                yield ()
                return
            if rc:
                raise RuntimeError(f"VM lock probe failed for {name} (exit {rc})")
            descriptors.append(fd)
        yield tuple(descriptors)


def vm_lock_source():
    import inspect
    return "from contextlib import contextmanager\n" + inspect.getsource(vm_locks) + "\n"


def bootstrap(app, app_hash, payload, root=CONTENT):
    """This small function is sent to Jupyter as source. All external inputs are literals."""
    import fcntl
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(root)
    # An existing VM keeps its historical lock inode, including a surviving trainer.
    legacy = Path(app).name.startswith(".sakar-")
    prefix = "sakar" if legacy else "sakae"
    receipt = root / ("." + prefix + "-issued-" + payload["attempt"])
    owner_path = root / (".sakae-owner-" + payload["attempt"])
    with vm_locks(root) as fds, owner_path.open("a+") as owner:
        if not fds:
            if receipt.exists():
                try:
                    fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("SAKAE_OWNED")
                    return
            print("SAKAE_BUSY")
            return
        if receipt.exists():
            print("SAKAE_ALREADY_ISSUED")
            return
        with open(app, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != app_hash:
                raise ValueError("supervisor SHA-256 mismatch")
        job = root / (".sakae-job-" + payload["attempt"] + ".json")
        job.write_text(json.dumps(payload))
        fcntl.flock(owner, fcntl.LOCK_EX)
        with (root / (prefix + "_train.log")).open("wb") as log:
            # Historical worker archives consume only the first descriptor argument.
            worker_fds = tuple(reversed(fds)) if legacy or payload.get("legacy_lock") else fds
            process = subprocess.Popen([sys.executable, "-u", app, "worker", str(job), *map(str, worker_fds)],
                                       pass_fds=(*fds, owner.fileno()), cwd=root, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # The worker also writes the receipt before starting training.
        receipt.touch()
        tmp = root / (".sakae-pid-" + payload["attempt"])
        tmp.write_text(str(process.pid) + "\n")
        tmp.replace(root / ("." + prefix + "_train.pid"))
        print("SAKAE_ACCEPTED", flush=True)


def vm_gate(c, gpu):
    import inspect
    code = ("import math,re,shutil,subprocess\nfrom pathlib import Path\n" + inspect.getsource(hardware)
            + f"\ntry:\n    hardware(Path('/content'), {gpu!r})\n"
            + "except ValueError as exc:\n    print('SAKAE_GATE_REJECTED', str(exc))\n"
            + "else:\n    print('SAKAE_GATE_PASSED')\n")
    lines = c.call("exec", code=code).splitlines()
    if "SAKAE_GATE_PASSED" in lines:
        return
    for line in lines:
        if line.startswith("SAKAE_GATE_REJECTED "):
            raise ResourceGate(line)
    raise Transport("hardware probe did not return a verdict")


class ResourceGate(RuntimeError):
    pass


def unlocked_after_loss(c, attempt, *, legacy=False, terminal=False):
    # Only the reconciler uses this after stale or missing telemetry. Never signal the kernel.
    code = vm_lock_source() + """import json,time
from pathlib import Path
with vm_locks(Path('/content')) as fds:
    if not fds:
        print('SAKAE_OWNER_ALIVE')
    else:
        try:
            beat=json.loads(Path(HEART_PATH).read_bytes())
        except (FileNotFoundError, ValueError):
            beat={}
        same = beat.get('attempt') == ATTEMPT
        recent = time.time() - beat.get('timestamp', 0) <= 120
        terminal = beat.get('phase') in {'finished','failed'}
        print('SAKAE_OBSERVE' if same and (recent or terminal) and not (TERMINAL_OK and terminal) else 'SAKAE_OWNER_GONE')
"""
    code = (code.replace("ATTEMPT", repr(attempt))
            .replace("TERMINAL_OK", repr(terminal))
            .replace("HEART_PATH", repr("/content/sakar_heartbeat.json" if legacy else "/content/" + HEART)))
    return "SAKAE_OWNER_GONE" in c.call("exec", code=code).splitlines()


def vm_cache_ready(c, nf4):
    expected = {name: item["sha256"] for name, item in nf4["files"].items()}
    code = """import hashlib
from pathlib import Path
def sakae_file_matches(path, expected):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected
ready = all(sakae_file_matches(Path('/content/reap440_nf4') / n, h) for n,h in EXPECTED.items())
print('SAKAE_CACHE_READY' if ready else 'SAKAE_CACHE_MISSING')
"""
    deadline = 600
    lines = c.call("exec", "--timeout", str(deadline), code=code.replace("EXPECTED", repr(expected)),
                   timeout=deadline).splitlines()
    if "SAKAE_CACHE_READY" in lines:
        return True
    if "SAKAE_CACHE_MISSING" in lines:
        return False
    raise Transport("unrecognized cache probe")


def stage_app(c, attempt):
    with sync.temporary(c.directory) as tmp:
        app = tmp / "worker.pyz"
        with zipfile.ZipFile(app, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("sakae_launch", "sakae_sync"):
                z.write(OPS / (name + ".py"), name + ".py")
            z.writestr("__main__.py", "from sakae_launch import main\nmain()\n")
        remote = f"/content/.sakae-{attempt}.pyz"
        c.call("upload", app, remote)
        return remote, sync.sha(app)


def dispatch(c, app, app_hash, payload):
    import inspect
    code = vm_lock_source() + inspect.getsource(bootstrap).replace("root=CONTENT", "root='/content'")
    code += f"\nbootstrap({app!r}, {app_hash!r}, {payload!r})\n"
    out = c.call("exec", code=code)
    markers = [s.strip() for s in out.splitlines()]
    if "SAKAE_BUSY" in markers:
        raise Busy("VM lock held")
    if not ({"SAKAE_ACCEPTED", "SAKAE_ALREADY_ISSUED", "SAKAE_OWNED"} & set(markers)):
        raise Transport("missing VM launch acknowledgment")


class FlatInbox:
    """Controller uploaded a verified restore plan as flat, attempt-scoped chunks."""
    def __init__(self, root, attempt):
        self.root, self.attempt = root, attempt

    def get(self, key, dest):
        h = sync.safe_key(key).split("/")[-1]
        shutil.copyfile(self.root / f".sakae-{self.attempt}-{h}", dest)


def arguments(argv, substitutions):
    for name, value in substitutions.items():
        argv = [s.replace("{" + name + "}", str(value)) for s in argv]
    return argv


def collect(store, prefix, output, committed, cursors):
    for path in sorted(output.iterdir()):
        match = re.fullmatch(r"(sft|divpo)-(\d{7,})-([a-f0-9]{10})", path.name)
        if not match:
            continue
        stage, step = match[1], int(match[2])
        if step == 0 or step % 50 or (stage, step) in committed:
            continue
        receipt = json.loads((path / "commit.json").read_bytes())
        required = {"state.pt", "adapter_model.safetensors", "adapter_config.json",
                    "anchor/adapter_model.safetensors", "anchor/adapter_config.json"}
        if not required.issubset(receipt):
            raise ValueError("incomplete optimizer/adapter/anchor checkpoint")
        files = {name: path / sync.safe_key(name) for name in receipt}
        files["commit.json"] = path / "commit.json"
        try:
            body = sync.snapshot(store, files, prefix, "checkpoint", step)
        except sync.IntegrityError as exc:
            raise sync.IntegrityError(f"{stage} step {step}: {exc}") from exc
        if any(body["files"][name]["sha256"] != h for name, h in receipt.items()):
            raise ValueError("trainer commit digest mismatch")
        body["stage"] = stage
        body["cursors"] = {"sft": step, "divpo": 0} if stage == "sft" else {
            "sft": cursors["sft"], "divpo": step}
        sync.save_manifest(store, f"{prefix}/checkpoints/{stage}-{step:012}/{sync.SUMS}", body)
        committed.add((stage, step))


def preflight_receipt(output):
    receipt = json.loads((output / "preflight.json").read_bytes())
    total_vram = (receipt.get("hardware") or {}).get("total_memory_bytes") or 0
    vram_limit = 135 * 2**30 if total_vram >= 135 * 2**30 else 76 * 2**30
    for stage in ("sft", "divpo"):
        probe = receipt[stage]
        if not (probe["length"] in (4096, 8192, 12288) and probe["gdn_layers"] == 36
                and 0 < probe["budgeted_bytes"] <= vram_limit
                and math.isfinite(probe["grad_norm"]) and probe["grad_norm"] > 0):
            raise ValueError(f"invalid {stage} optimizer probe")
    if "vlm_multimodal" in receipt:
        vlm = receipt["vlm_multimodal"]
        if not (isinstance(vlm, dict)
                and vlm.get("vision_tower_executed") is True
                and vlm.get("visual_frozen") is True
                and type(vlm.get("visual_frozen_tensors")) is int and vlm["visual_frozen_tensors"] > 0
                and type(vlm.get("visual_lora_tensors")) is int and vlm["visual_lora_tensors"] == 0
                and type(vlm.get("budgeted_bytes")) is int and 0 < vlm["budgeted_bytes"] <= vram_limit
                and type(vlm.get("grad_norm")) in (int, float)
                and math.isfinite(vlm["grad_norm"]) and vlm["grad_norm"] > 0):
            raise ValueError("invalid vlm_multimodal preflight probe")


def package_final(work, output):
    selected = json.loads((output / "selected.json").read_bytes())
    adapter = Path(selected["adapter_directory"]).resolve(strict=True)
    if not adapter.is_relative_to(work.resolve()):
        raise ValueError("selected adapter outside attempt")
    config = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    if json.loads(config.read_bytes())["weights_sha256"] != sync.sha(weights):
        raise ValueError("selected adapter digest mismatch")
    final = work / "sakae-final.tar"
    with tarfile.open(final, "x") as tar:
        tar.add(config, "adapter/adapter_config.json")
        tar.add(weights, "adapter/adapter_model.safetensors")
        tar.add(output / "preflight.json", "preflight.json")
        # The exported selection must open on a different machine.
        selection = work / "selection.json"
        sync.atomic(selection, sync.canonical(dict(selected, adapter_directory="adapter")))
        tar.add(selection, "selected.json")
        gamma_manifest_path = output / "gamma_sweep_manifest.json"
        if gamma_manifest_path.is_file():
            gm = json.loads(gamma_manifest_path.read_bytes())
            portable_ckpts = {}
            for slot, info in sorted((gm.get("checkpoints") or {}).items()):
                sdir = Path(info["directory"]).resolve(strict=True)
                if not sdir.is_relative_to(work.resolve()):
                    raise ValueError(f"gamma_sweep slot {slot} outside attempt")
                s_cfg = sdir / "adapter_config.json"
                s_wts = sdir / "adapter_model.safetensors"
                if json.loads(s_cfg.read_bytes())["weights_sha256"] != sync.sha(s_wts):
                    raise ValueError(f"gamma_sweep slot {slot} digest mismatch")
                tar.add(s_cfg, f"gamma_sweep/{slot}/adapter_config.json")
                tar.add(s_wts, f"gamma_sweep/{slot}/adapter_model.safetensors")
                portable_ckpts[slot] = {**info, "directory": f"gamma_sweep/{slot}"}
            portable_gm = work / "gamma_sweep_manifest.portable.json"
            sync.atomic(portable_gm, sync.canonical({**gm, "checkpoints": portable_ckpts}))
            tar.add(portable_gm, "gamma_sweep_manifest.json")
    return final


def read_progress(stream, offset, cursors):
    stream.seek(offset)
    for raw in stream:
        if not raw.endswith(b"\n"):
            break
        offset += len(raw)
        if not raw.startswith(b"{"):
            continue
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("stage") in cursors and type(event.get("step")) is int:
            cursors[event["stage"]] = max(cursors[event["stage"]], event["step"])
    return offset


def train_worker(payload, fd, root=CONTENT, *, additional_fds=()):
    """The supervisor and its child both retain the VM lock across controller loss."""
    root = Path(root)
    worker_fds = (fd, *additional_fds)
    sync.SCRATCH = root
    attempt = payload["attempt"]
    (root / (".sakae-issued-" + attempt)).touch()
    spec = payload["spec"]
    prefix = payload["prefix"]
    work = root / (".sakae-work-" + attempt)
    resume = payload.get("resume")
    cursors = dict(resume["cursors"]) if resume else {"sft": 0, "divpo": 0}
    starting = dict(cursors)
    state = dict(run_id=payload["run_id"], attempt=attempt, phase="preparing", exit_code=None,
                 step=sum(cursors.values()), total_steps=spec.get("total_steps", 0),
                 progress_at=time.time(), vram_gib=None)
    stop = threading.Event()
    mutex = threading.Lock()

    def beat(**updates):
        with mutex:
            state.update(updates, timestamp=time.time())
            sync.atomic(root / HEART, sync.canonical(state))

    def publish_with_retry(action, label):
        failures = 0
        while True:
            try:
                action()
                if state.get("sync_error"):
                    beat(sync_error=None)
                return
            except sync.IntegrityError as exc:
                failures += 1
                detail = f"{label}: {exc}"
                beat(sync_error=detail)
                if failures >= 3:
                    beat(phase="artifact_integrity")
                    raise sync.IntegrityError(f"{detail} after {failures} attempts") from exc
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                beat(sync_error=type(exc).__name__)
            time.sleep(5)

    # Keep reading the same inode as the trainer if telemetry is unlinked or rotated.
    progress_stream = (root / LOG).open("rb")
    offset = 0
    progress_lock = threading.Lock()
    def telemetry():
        nonlocal offset
        with progress_lock:
            offset = read_progress(progress_stream, offset, cursors)
            if sum(cursors.values()) > state["step"]:
                beat(step=sum(cursors.values()), progress_at=time.time(), cursors=dict(cursors))
            return dict(cursors)

    def ticker():
        while not stop.wait(10):
            telemetry()
            updates = {}
            try:
                usage = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                             "--format=csv,noheader,nounits"], text=True, timeout=4)
                updates["vram_gib"] = int(usage.splitlines()[0]) / 1024
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            beat(**updates)

    beat()
    thread = threading.Thread(target=ticker, daemon=True)
    thread.start()
    rc = 1
    child = None
    try:
        validate_spec(spec)
        hardware(root, spec["gpu"])
        bundle = Path(payload["bundle"])
        if payload.get("bundle_parts"):
            staged = bundle.with_suffix(".part")
            with staged.open("wb") as out:
                for name, h in payload["bundle_parts"]:
                    part = Path(name)
                    if sync.sha(part) != h:
                        raise sync.IntegrityError("uploaded bundle part SHA-256 mismatch")
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, out)
            if sync.sha(staged) != spec["bundle_sha256"]:
                raise sync.IntegrityError("assembled bundle SHA-256 mismatch")
            staged.replace(bundle)
            for name, _ in payload["bundle_parts"]:
                Path(name).unlink()
        unpack(bundle, spec["bundle_sha256"], work)
        tokens = dict(work=work, nf4=root / "reap440_nf4", content=root)
        if spec.get("setup"):
            beat(phase="setup")
            subprocess.run(arguments(spec["setup"], tokens), cwd=work, check=True, pass_fds=worker_fds)
        local = spec["store"].startswith("file://")
        store = sync.Files(root / ("sakae-outbox-" + attempt)) if local else sync.backend(spec["store"])
        incoming = FlatInbox(root, attempt) if local else store
        nf4 = payload["nf4"]
        if (sync.digest(sync.canonical(nf4)) != spec["cache_pin"] or set(nf4["files"]) != sync.NF4
                or nf4["identity"] != sync.REVISION + "/" + sync.REAP):
            raise sync.IntegrityError("untrusted cache restore plan")
        beat(phase="restoring")
        restore_started = time.monotonic()
        cache_dir = root / "reap440_nf4"
        try:
            sync.restore(incoming, nf4, cache_dir)
        except sync.IntegrityError:
            if not cache_dir.is_dir():
                raise
            # Retain the rejected copy until all replacement bytes verify.
            quarantine = work / ".rejected-nf4"
            cache_dir.rename(quarantine)
            sync.restore(incoming, nf4, cache_dir)
            shutil.rmtree(quarantine)
        beat(nf4_restore_s=round(time.monotonic() - restore_started, 3), nf4_files=len(sync.NF4))
        output = work / spec["out_dir"]
        base_cmd = arguments(spec["train"], tokens) + ["--nf4-dir", str(root / "reap440_nf4"),
                                                       "--out-dir", str(output), "--ckpt-every", "50"]
        cmd = list(base_cmd)
        if resume:
            if resume["identity"] != prefix or resume["step"] != payload["step"]:
                raise sync.IntegrityError("resume identity mismatch")
            dest = work / ".restore"
            sync.restore(incoming, resume, dest)
            cmd += ["--resume", str(dest)]
        if local:
            for part in root.glob(f".sakae-{attempt}-*"):
                if re.fullmatch(r"[0-9a-f]{64}", part.name.rsplit("-", 1)[-1]):
                    part.unlink()
        beat(phase="preflight")
        env = dict(os.environ, PYTHONUNBUFFERED="1", SAKAE_PREFLIGHT_STEPS="2")
        if (output / "preflight.json").exists():
            raise ValueError("bundle contains stale preflight receipt")
        subprocess.run([*base_cmd, "--preflight-only"], cwd=work, env=env, check=True, pass_fds=worker_fds)
        preflight_receipt(output)
        if spec.get("preflight_only"):
            beat(phase="preflight_passed")
            rc = 0
            return rc
        beat(phase="training", progress_at=time.time())
        child = subprocess.Popen(cmd, cwd=work, env=env, pass_fds=worker_fds)
        committed = set()
        while True:
            status = child.poll()
            # Completed checkpoint names are an atomic trainer interface.
            publish_with_retry(lambda: collect(store, prefix, output, committed, telemetry()), "checkpoint")
            if status is not None:
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
                break
            time.sleep(1)
        missing = {(stage, step) for stage, end in cursors.items()
                   for step in range((starting[stage] // 50 + 1) * 50, end + 1, 50)} - committed
        if missing:
            raise ValueError(f"missing resumable checkpoints: {sorted(missing)}")
        if spec.get("total_steps") and state["step"] != spec["total_steps"]:
            raise ValueError("observed optimizer steps differ from the specified total")
        final = package_final(work, output)
        beat(phase="publishing")
        def publish_final():
            body = sync.snapshot(store, {final.name: final}, prefix, "final", state["step"])
            body["checkpoints"] = [
                f"{prefix}/checkpoints/{stage}-{step:012}/{sync.SUMS}"
                for stage, end in cursors.items() for step in range(50, end + 1, 50)]
            sync.save_manifest(store, f"{prefix}/final/{sync.SUMS}", body)
        publish_with_retry(publish_final, "final")
        rc = 0
    except Exception as e:
        traceback.print_exc()
        if isinstance(e, subprocess.CalledProcessError):
            rc = e.returncode or 1
        beat(error=str(e), failed_phase=state["phase"])
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        stop.set()
        thread.join()
        progress_stream.close()
        beat(phase="finished" if rc == 0 else "failed", exit_code=rc)
    return rc


def main():
    if sys.argv[1:2] == ["worker"]:
        job = Path(sys.argv[2])
        raise SystemExit(train_worker(json.loads(job.read_text()), int(sys.argv[3]), job.parent,
                                      additional_fds=tuple(map(int, sys.argv[4:]))))
    from sakae_runbook import controller_cli
    controller_cli(launch_only=True)


if __name__ == "__main__":
    main()
