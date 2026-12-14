#!/usr/bin/env python3
"""Pack a minimal, dereferenced, SHA-256-verified Colab upload bundle for sakae_v3_clean
and verify it in a clean-room temp directory using sakae_trainer.py --check-data --sft-only.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path("/Users/billyribeiro/sakae")
REL_DIR = ROOT / "trainer" / "releases" / "sakae_v3_clean"
BUNDLE_PATH = REL_DIR / "sakae_v3_clean_bundle.tar.gz"
OMLX_PY = "/Users/billyribeiro/.omlx/bin/omlx-cluster-python"
TOKENIZER_PATH = "/Users/billyribeiro/forge-flash-next-reap/data/tokenizer/tokenizer.json"

CORE_FILES = [
    "sft_train.jsonl",
    "sft_valid.jsonl",
    "RELEASE_MANIFEST.json",
    "svelte_autofixer_attestation.json",
    "PRE_GPU_GATE_V3_CLEAN.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_referenced_images() -> list[str]:
    imgs: set[str] = set()
    for split in ("sft_train.jsonl", "sft_valid.jsonl"):
        for line in (REL_DIR / split).read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for m in r.get("messages") or []:
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and isinstance(part.get("image"), str):
                            imgs.add(part["image"])
    return sorted(imgs)


def main() -> None:
    imgs = collect_referenced_images()
    print(f"Packing {len(CORE_FILES)} core files + {len(imgs)} dereferenced VLM PNGs into {BUNDLE_PATH}...")
    with tarfile.open(BUNDLE_PATH, "w:gz", dereference=True) as tf:
        for fname in CORE_FILES:
            src = REL_DIR / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing core file: {src}")
            tf.add(src, arcname=fname)
        for rel_img in imgs:
            src = (REL_DIR / rel_img).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Missing referenced VLM image: {rel_img} -> {src}")
            tf.add(src, arcname=rel_img)

    bundle_sha = sha256_file(BUNDLE_PATH)
    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    (REL_DIR / "sakae_v3_clean_bundle.tar.gz.sha256").write_text(
        f"{bundle_sha}  {BUNDLE_PATH.name}\n", encoding="utf-8"
    )
    print(f"Bundle written: {BUNDLE_PATH.name} ({size_mb:.2f} MiB, sha256={bundle_sha})")

    # Clean-room extraction & trainer verification
    with tempfile.TemporaryDirectory(prefix="sakae_v3_cleanroom_") as td:
        tdir = Path(td)
        with tarfile.open(BUNDLE_PATH, "r:gz") as tf:
            tf.extractall(tdir)
        cmd = [
            OMLX_PY,
            str(ROOT / "trainer" / "sakae_trainer.py"),
            "--check-data",
            "--sft-only",
            "--image-root",
            str(tdir),
            "--sft-train",
            str(tdir / "sft_train.jsonl"),
            "--sft-valid",
            str(tdir / "sft_valid.jsonl"),
            "--tokenizer-json",
            TOKENIZER_PATH,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Clean-room verification FAILED:\n{proc.stdout}\n{proc.stderr}")
        out_json = json.loads(proc.stdout[proc.stdout.index("\n{") + 1 :])
        assert out_json["status"] == "PASS"
        assert out_json["verified_vlm_images"] == len(imgs)
        assert out_json["files_sha256"]["sft_train"] == sha256_file(REL_DIR / "sft_train.jsonl")
        assert out_json["files_sha256"]["sft_valid"] == sha256_file(REL_DIR / "sft_valid.jsonl")
        print(
            f"CLEAN-ROOM VERIFICATION PASS: status={out_json['status']}, "
            f"sft_packs={out_json['sft_packs']}, vlm_train={out_json['sft_unpacked_vlm_rows']}, "
            f"vlm_valid={out_json['sft_valid_vlm_rows']}, verified_vlm_images={out_json['verified_vlm_images']}"
        )


if __name__ == "__main__":
    main()
