import os
import io, os, shutil, tarfile, tempfile
from pathlib import Path
from unittest.mock import patch
import sakar_launch as l, sakar_sync as s

prefix = "runs/chaos/hash"
def flip(p):
    with Path(p).open("r+b") as f:
        byte = f.read(1)
        f.seek(0)
        f.write(bytes([byte[0] ^ 1]))
with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d:
    root = Path(d)
    s.SCRATCH = root
    store = s.Files(root / "mirror")
    state, shared = root / "state.pt", root / "anchor"
    shared.write_bytes(b"stable shared anchor")
    def publish(n):
        state.write_text(str(n))
        body = s.snapshot(store, {"anchor":shared,"state.pt":state}, prefix, "checkpoint", n)
        body.update(stage="sft", cursors={"sft":n,"divpo":0})
        s.save_manifest(store, f"{prefix}/checkpoints/sft-{n:012}/{s.SUMS}", body)
    publish(50)
    assert s.latest(store, prefix, root / "known")[0] == 50
    shared_key = store.root / "objects" / s.sha(shared)
    original_copy, original_replace = shutil.copyfile, os.replace
    for mode in ("cut", "bitflip"):
        def bad_copy(src, dst):
            if Path(dst).name == "data":
                if mode == "cut":
                    Path(dst).write_bytes(Path(src).read_bytes()[:1])
                    raise OSError("injected transfer cut")
                original_copy(src, dst)
                flip(dst)
                return
            return original_copy(src, dst)
        with patch.object(shutil, "copyfile", bad_copy):
            try:
                publish(100)
            except (OSError, s.IntegrityError) as exc:
                print(mode, "=>", type(exc).__name__)
        print("manifest count:", len(store.keys(prefix)),
              "restored:", s.latest(store, prefix, root / mode)[0],
              "original object OK:", s.sha(shared_key) == s.sha(shared))
    def flip_at_replace(src, dst):
        if Path(dst) == shared_key:
            flip(src)
        return original_replace(src, dst)
    with patch.object(os, "replace", flip_at_replace):
        try:
            publish(100)
        except s.IntegrityError as exc:
            print("promotion-boundary fault =>", str(exc))
    print("manifest count:", len(store.keys(prefix)),
          "original object OK:", s.sha(shared_key) == s.sha(shared))
    try:
        s.latest(store, prefix, root / "fresh")
    except s.IntegrityError as exc:
        print("fresh restore:", str(exc))
    print("previously restored local copy OK:", s.sha(root / "known/sft-50/anchor") == s.sha(shared))
    tar = root / "bundle.tar"
    with tarfile.open(tar, "w") as f:
        info = tarfile.TarInfo("payload")
        info.size = 1
        f.addfile(info, io.BytesIO(b"A"))
    pin = s.sha(tar)
    import sakar_runbook as b
    final = s.snapshot(store, {"sakar-final.tar":tar}, prefix, "final", 50)
    final["checkpoints"] = store.keys(prefix + "/checkpoints")
    s.save_manifest(store, prefix + "/final/" + s.SUMS, final)
    print("final_valid with unreadable checkpoint:", b.final_valid(store, prefix, root))
    flip(tar)
    try:
        l.unpack(tar, pin, root / "work")
    except s.IntegrityError as exc:
        print("tarball:", str(exc), "| extraction directory exists:", (root / "work").exists())