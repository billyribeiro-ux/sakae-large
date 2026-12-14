import os
from contextlib import redirect_stdout
from io import StringIO
import json, os, signal, tempfile
from pathlib import Path
from unittest.mock import patch
import pytest
import test_sakar_ops as t
import sakar_launch as l, sakar_runbook as b, sakar_sync as s

with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d, pytest.MonkeyPatch.context() as m:
    root = Path(d).resolve()
    m.setattr(s, "SCRATCH", root)
    fixture = t.env.__wrapped__(root, m)
    e = next(fixture)
    try:
        vm = root / "vm"
        (root / "hold").touch()
        assert t.start(e, launch_only=True) == "submitted"
        t.wait_for(lambda: any(vm.rglob("sft-000000000050/" + s.SUMS)))
        job = t.record(e)
        b.pull(e.c, e.store, job)
        pid = int((vm / ".sakar_train.pid").read_text())
        trainer = int(next(v for v in t.events(e) if v.startswith("train:")).split(":")[1])
        assert os.getpgid(trainer) == os.getsid(pid) == pid
        os.kill(pid, signal.SIGKILL)
        h = vm / l.HEART
        beat = json.loads(h.read_bytes())
        beat["timestamp"] -= 180
        s.atomic(h, s.canonical(beat))
        print("only supervisor killed; trainer holds lock:", not l.unlocked_after_loss(e.c, job["attempt"]))
        (root / "hold").unlink()
        t.wait_for(lambda: l.unlocked_after_loss(e.c, job["attempt"]))
        print("trainer exited; same stale PID still recorded:", int((vm / ".sakar_train.pid").read_text()) == pid)
        with redirect_stdout(StringIO()):
            result = t.start(e)
        print("reconcile:", result, "resume events:", t.events(e).count("resumed:50"),
              "VM allocations:", (root / "epoch").read_text())
    finally:
        list(fixture)