import os
import os, signal, subprocess, sys, tempfile, time
from pathlib import Path
import test_sakar_ops as t
import sakar_sync as sync

with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d:
    root = Path(d)
    native = __import__("shutil").which("flock")
    if native is None:
        t.script(root / "flock", t.FLOCK)
    env = dict(os.environ, PATH=str(root) if native is None else os.environ["PATH"])
    print("flock implementation:", native or "fixture CLI -> kernel fcntl.flock")
    app = root / "idle worker.py"
    app.write_text("import os,time\nprint('worker', os.getpid(), flush=True)\ntime.sleep(20)\n")
    code = """import sys
from pathlib import Path
from sakar_launch import bootstrap
root, app, digest, attempt = sys.argv[1:]
sys.stdin.buffer.read(1)
bootstrap(app, digest, {'attempt':attempt}, Path(root))
"""
    def spawn(token):
        return subprocess.Popen([sys.executable, "-B", "-c", code, d, str(app),
                                 sync.sha(app), token], env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=False)
    def verdict(p):
        line = p.stdout.read().decode().strip()
        assert p.wait(timeout=5) == 0
        return line
    peers = [spawn("a"), spawn("b")]
    pids = []
    try:
        for p in peers:
            p.stdin.write(b"x")
            p.stdin.close()
        outcomes = [verdict(p) for p in peers]
        winner = ("a", "b")[outcomes.index("SAKAR_ACCEPTED")]
        values = sorted(outcomes)
        assert values == ["SAKAR_ACCEPTED", "SAKAR_BUSY"]
        pidfile = root / ".sakar_train.pid"
        pid = int(pidfile.read_text())
        pids.append(pid)
        print("concurrent:", *values, "parents exited:", all(p.returncode == 0 for p in peers))
        print("session leader:", os.getsid(pid) == pid)
        later = spawn("c")
        later.stdin.close()
        print("fresh contender after both parents exited:", verdict(later))
        assert os.getpgid(pid) == pid
        os.kill(pid, signal.SIGKILL)
        import fcntl
        with (root / ".sakar_train.lock").open("r") as lock:
            for _ in range(200):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(.01)
            else:
                raise AssertionError("lock stayed held")
        print("stale pidfile still records first PID:", int(pidfile.read_text()) == pid)
        retry = spawn("d")
        retry.stdin.close()
        print("fresh token after SIGKILL:", verdict(retry))
        pids.append(int(pidfile.read_text()))
        print("PID replaced:", pids[-1] != pid)
        replay = spawn(winner)
        replay.stdin.close()
        print("replay of dead first owner while replacement holds lock:", verdict(replay))
    finally:
        for pid in set(pids):
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass