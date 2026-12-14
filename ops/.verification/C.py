import os
import contextlib, io, json, os, shutil, signal, tempfile
from pathlib import Path
from unittest.mock import patch
import pytest, test_sakar_ops as t
import sakar_launch as l, sakar_runbook as b, sakar_sync as s

class EndObservation(Exception):
    pass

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
        rec = t.record(e)
        b.pull(e.c, e.store, rec)
        pgid = int((vm / ".sakar_train.pid").read_text())
        assert os.getpgid(pgid) == pgid
        os.killpg(pgid, signal.SIGKILL)
        hp = vm / l.HEART
        beat = json.loads(hp.read_bytes())
        beat["timestamp"] -= 180
        s.atomic(hp, s.canonical(beat))
        t.wait_for(lambda: l.unlocked_after_loss(e.c, rec["attempt"]))
        out = next(vm.glob(".sakar-work-*/output"))
        cp = out / "sft-0000100-0123456789"
        shutil.copytree(next(out.glob("sft-0000050-*")), cp)
        state = cp / "state.pt"
        state.write_bytes(b"optimizer-rng-100")
        commit = json.loads((cp / "commit.json").read_bytes())
        commit["state.pt"] = s.sha(state)
        (cp / "commit.json").write_text(json.dumps(commit))
        spool = s.Files(vm / ("sakar-outbox-" + rec["attempt"]))
        l.collect(spool, rec["prefix"], out, {("sft", 50)}, {"sft":100, "divpo":0})
        obj = spool.root / "objects" / s.sha(state)
        raw = obj.read_bytes()
        obj.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        n = []
        def bound(_):
            n.append(1)
            if len(n) == 3:
                raise EndObservation
        capture = io.StringIO()
        with patch.object(b.time, "sleep", bound), contextlib.redirect_stdout(capture):
            try:
                t.start(e)
            except EndObservation:
                pass
        alerts = [json.loads(row)["detail"] for row in capture.getvalue().splitlines()
                  if json.loads(row).get("phase") == "reconciling"]
        print("first controller retry:", alerts[0])
        print("identical retries:", len(alerts), "attempt unchanged:", rec["attempt"] == t.record(e)["attempt"])
        print("lock free:", l.unlocked_after_loss(e.c, rec["attempt"]),
              "durable latest:", s.latest(e.store, rec["prefix"], root / "verify")[0])
    finally:
        list(fixture)