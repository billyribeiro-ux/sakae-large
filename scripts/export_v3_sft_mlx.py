#!/usr/bin/env python3
"""Sakae v3 Stage A SFT Local MLX Exporter ($0.00 Cloud GPU).

1. Runs exact thin-QR rank-1 SVD drift audit + damping (clamping ONLY modules with
   r1 = s1^2/frob^2 > 0.95 down to <= 0.90) on the trained Stage A SFT anchor.
2. Streams the 372 pristine BF16 base tensors from Qwen/Qwen3.8-Flash-Next@812d96e1
   (evicting each HF shard immediately after extraction) into a local cache.
3. Fuses FP32 LoRA deltas directly onto pristine BF16 base weights (zero double-quantization),
   quantizes once with forgev1's exact per-layer MLX config into `z_sakae_fused_lora.safetensors`,
   and symlinks all untouched REAP-440 / PLE / MTP / Vision shards from forgev1.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx  # type: ignore[import-not-found]
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
from huggingface_hub import hf_hub_download

SAKAE_ROOT = Path("/Users/billyribeiro/sakae")
sys.path.insert(0, str(SAKAE_ROOT / "trainer"))
import sakae_trainer as st  # noqa: E402

SFT_ROOT = SAKAE_ROOT / "exports" / "sakae_v3_sft"
SRC_ANCHOR = SFT_ROOT / "sft-0000091-47199e035e" / "anchor"
DAMPED_ANCHOR = SFT_ROOT / "damped_anchor"
PRISTINE_CACHE = SFT_ROOT / "pristine_372.safetensors"
OUT_DIR = SFT_ROOT / "mlx_post_sft"
STREAM_CACHE = SFT_ROOT / "_hf_stream_tmp"

FORGEV1_DIR = Path(
    "/Users/billyribeiro/Library/CloudStorage/GoogleDrive-willribeirodrums@gmail.com/"
    "My Drive/Forge-Models-Archive/forgev1"
)

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
FUSED_SHARD_NAME = "z_sakae_fused_lora.safetensors"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

R1_THRESHOLD = 0.95
R1_TARGET = 0.895
R1_MAX_AFTER = 0.90


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def damp_anchor() -> dict[str, Any]:
    t0 = time.time()
    DAMPED_ANCHOR.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((SRC_ANCHOR / "adapter_config.json").read_text(encoding="utf-8"))
    src_w = load_file(str(SRC_ANCHOR / "adapter_model.safetensors"))

    lora_alpha = float(src_cfg["lora_alpha"])
    lora_r = float(src_cfg["r"])
    use_rslora = bool(src_cfg.get("use_rslora", False))
    scaling = lora_alpha / (lora_r ** 0.5) if use_rslora else lora_alpha / lora_r

    pairs: dict[str, tuple[str, str]] = {}
    for k in src_w:
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (k, f"{stem}.lora_B")
    assert len(pairs) == 372, f"Expected 372 LoRA pairs, got {len(pairs)}"

    out: dict[str, np.ndarray] = {}
    damped_records: list[dict[str, Any]] = []
    max_r1_before = 0.0
    max_r1_after = 0.0
    max_frob_after = 0.0
    max_spec_after = 0.0

    for stem in sorted(pairs):
        ka, kb = pairs[stem]
        A_raw, B_raw = src_w[ka], src_w[kb]
        A = A_raw.astype(np.float64)
        B = B_raw.astype(np.float64)
        Q_B, R_B = np.linalg.qr(B, mode="reduced")
        Q_A, R_A = np.linalg.qr(A.T, mode="reduced")
        core = scaling * (R_B @ R_A.T)
        U, s, Vt = np.linalg.svd(core, full_matrices=False)
        frob_sq = float(np.sum(s * s))
        frob = float(np.sqrt(frob_sq))
        spec = float(s[0]) if len(s) else 0.0
        r1 = float((s[0] * s[0]) / max(frob_sq, 1e-30)) if frob > 0 else 0.0
        max_r1_before = max(max_r1_before, r1)

        if frob > 1e-6 and r1 > R1_THRESHOLD:
            tail_energy = float(np.sum(s[1:] * s[1:]))
            assert tail_energy > 0.0, f"degenerate pure rank-1 on {stem}"
            s0_new = float(np.sqrt((R1_TARGET / (1.0 - R1_TARGET)) * tail_energy))
            s_new = s.copy()
            s_new[0] = s0_new
            sqrt_s = np.sqrt(np.maximum(s_new / scaling, 0.0))
            B_new = ((Q_B @ U) * sqrt_s[None, :]).astype(B_raw.dtype)
            A_new = ((sqrt_s[:, None] * Vt) @ Q_A.T).astype(A_raw.dtype)

            _, R_B2 = np.linalg.qr(B_new.astype(np.float64), mode="reduced")
            _, R_A2 = np.linalg.qr(A_new.astype(np.float64).T, mode="reduced")
            s2 = np.linalg.svd(scaling * (R_B2 @ R_A2.T), compute_uv=False)
            frob2 = float(np.sqrt(np.sum(s2 * s2)))
            spec2 = float(s2[0]) if len(s2) else 0.0
            r1_2 = float((s2[0] * s2[0]) / max(frob2 * frob2, 1e-30))
            assert r1_2 <= R1_MAX_AFTER, f"post-cast r1={r1_2:.4f} on {stem}"
            out[ka] = A_new
            out[kb] = B_new
            max_r1_after = max(max_r1_after, r1_2)
            max_frob_after = max(max_frob_after, frob2)
            max_spec_after = max(max_spec_after, spec2)
            damped_records.append(
                {
                    "module": stem,
                    "before_r1": round(r1, 5),
                    "after_r1": round(r1_2, 5),
                    "before_frob": round(frob, 5),
                    "after_frob": round(frob2, 5),
                }
            )
        else:
            out[ka] = A_raw
            out[kb] = B_raw
            max_r1_after = max(max_r1_after, r1)
            max_frob_after = max(max_frob_after, frob)
            max_spec_after = max(max_spec_after, spec)

    dst_w = DAMPED_ANCHOR / "adapter_model.safetensors"
    save_file(out, str(dst_w))
    dst_sha = sha256_file(dst_w)
    dst_cfg = dict(src_cfg)
    dst_cfg["weights_sha256"] = dst_sha
    (DAMPED_ANCHOR / "adapter_config.json").write_text(
        json.dumps(dst_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    st.check_lora_delta_drift(
        load_file(str(dst_w)),
        lora_alpha=lora_alpha,
        lora_r=lora_r,
        max_frobenius=50.0,
        max_spectral=15.0,
        max_rank1_ratio=0.95,
    )

    rec = {
        "damped_modules": len(damped_records),
        "max_r1_before": round(max_r1_before, 5),
        "max_r1_after": round(max_r1_after, 5),
        "max_frob_after": round(max_frob_after, 5),
        "max_spec_after": round(max_spec_after, 5),
        "weights_sha256": dst_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "damped_details": damped_records,
    }
    (SFT_ROOT / "SVD_DRIFT_RECEIPT.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[svd_audit] damped={len(damped_records)}/372 | max_r1: {max_r1_before:.4f} -> {max_r1_after:.4f} | "
        f"max_frob={max_frob_after:.4f} | max_spec={max_spec_after:.4f} | {rec['elapsed_sec']:.1f}s",
        flush=True,
    )
    return rec


def ensure_pristine_372(stems: list[str]) -> None:
    if PRISTINE_CACHE.is_file():
        print(f"[pristine] Using cached {PRISTINE_CACHE}", flush=True)
        return
    t0 = time.time()
    STREAM_CACHE.mkdir(parents=True, exist_ok=True)
    idx_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            revision=REVISION,
            filename="model.safetensors.index.json",
            local_dir=str(STREAM_CACHE),
        )
    )
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for stem in stems:
        hf_key = f"model.language_model.{stem}.weight"
        assert hf_key in wmap, f"Missing HF key in weight_map: {hf_key}"
        by_shard.setdefault(wmap[hf_key], []).append((stem, hf_key))

    print(f"[pristine] Streaming 372 BF16 base tensors across {len(by_shard)} HF shards...", flush=True)
    pristine: dict[str, mx.array] = {}
    for i, shard_fn in enumerate(sorted(by_shard.keys()), 1):
        sh_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                revision=REVISION,
                filename=shard_fn,
                local_dir=str(STREAM_CACHE),
            )
        )
        # Load via mlx directly (handles bfloat16 natively without numpy bf16 issues)
        sh_dict = mx.load(str(sh_path))
        for stem, hf_key in by_shard[shard_fn]:
            pristine[stem] = sh_dict[hf_key].astype(mx.bfloat16)
        del sh_dict
        mx.eval(*[pristine[stem] for stem, _ in by_shard[shard_fn]])
        # Evict shard immediately to keep disk clean
        if sh_path.exists():
            sh_path.unlink()
        for cdir in (STREAM_CACHE / ".cache", Path.home() / ".cache/huggingface/xet"):
            if cdir.exists():
                shutil.rmtree(cdir, ignore_errors=True)
        if i % 8 == 0 or i == len(by_shard):
            free_gib = shutil.disk_usage("/").free / (1024**3)
            print(
                f"[pristine] Shard {i:2d}/{len(by_shard)} | tensors={len(pristine)}/372 | "
                f"elapsed={time.time()-t0:.0f}s | disk_free={free_gib:.1f} GiB",
                flush=True,
            )

    assert len(pristine) == 372, f"Expected 372 pristine tensors, got {len(pristine)}"
    tmp = PRISTINE_CACHE.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp), pristine)
    os.replace(tmp, PRISTINE_CACHE)
    shutil.rmtree(STREAM_CACHE, ignore_errors=True)
    print(
        f"[pristine] Saved {PRISTINE_CACHE} ({PRISTINE_CACHE.stat().st_size / (1024**3):.2f} GiB) in {time.time()-t0:.1f}s",
        flush=True,
    )


def export_mlx() -> dict[str, Any]:
    t0 = time.time()
    tpl_sha = sha256_file(FORGEV1_DIR / "chat_template.jinja")
    assert tpl_sha == EXPECTED_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {tpl_sha}"

    src_cfg = json.loads((FORGEV1_DIR / "config.json").read_text(encoding="utf-8"))
    src_index = json.loads((FORGEV1_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))

    adp_cfg = json.loads((DAMPED_ANCHOR / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(adp_cfg["r"])
    alpha = float(adp_cfg["lora_alpha"])
    scale = alpha / (r ** 0.5) if bool(adp_cfg.get("use_rslora", False)) else alpha / r

    raw_adp = mx.load(str(DAMPED_ANCHOR / "adapter_model.safetensors"))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw_adp.items():
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (v, raw_adp[f"{stem}.lora_B"])
    assert len(pairs) == 372

    ensure_pristine_372(sorted(pairs.keys()))
    pristine = mx.load(str(PRISTINE_CACHE))
    assert len(pristine) == 372

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    quant_cfg = src_cfg.get("quantization", {})
    default_q = {
        "bits": int(quant_cfg.get("bits", 4)),
        "group_size": int(quant_cfg.get("group_size", 64)),
        "mode": str(quant_cfg.get("mode", "affine")),
    }
    new_wmap: dict[str, str] = dict(src_index["weight_map"])

    fused_tensors: dict[str, mx.array] = {}
    max_delta_abs = 0.0
    remapped_keys = 0

    for stem in sorted(pairs):
        mod = f"language_model.model.{stem}"
        w_base_f32 = pristine[stem].astype(mx.float32)
        a0, b0 = pairs[stem]
        delta_f32 = (b0.astype(mx.float32) @ a0.astype(mx.float32)) * scale
        w_new_f32 = w_base_f32 + delta_f32
        if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
            raise RuntimeError(f"FAIL_CLOSED: non-finite fused weight {stem}")
        d_max = float(mx.max(mx.abs(delta_f32)).item())
        if d_max > max_delta_abs:
            max_delta_abs = d_max

        q_info = quant_cfg.get(mod)
        if not isinstance(q_info, dict):
            q_info = default_q
        wq, sc, bi = mx.quantize(
            w_new_f32.astype(mx.bfloat16),
            group_size=int(q_info.get("group_size", default_q["group_size"])),
            bits=int(q_info.get("bits", default_q["bits"])),
            mode=str(q_info.get("mode", default_q["mode"])),
        )
        mx.eval(wq, sc, bi)
        for suffix, tensor in (("weight", wq), ("scales", sc), ("biases", bi)):
            full_key = f"{mod}.{suffix}"
            fused_tensors[full_key] = tensor
            new_wmap[full_key] = FUSED_SHARD_NAME
            remapped_keys += 1

    fused_path = OUT_DIR / FUSED_SHARD_NAME
    tmp_path = OUT_DIR / f"{FUSED_SHARD_NAME}.tmp.safetensors"
    mx.save_safetensors(str(tmp_path), fused_tensors)
    os.replace(tmp_path, fused_path)

    for p in sorted(FORGEV1_DIR.iterdir()):
        if p.name in ("model.safetensors.index.json", FUSED_SHARD_NAME) or p.name.endswith(".tmp.safetensors"):
            continue
        dst = OUT_DIR / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(p, dst)

    new_index = dict(src_index)
    new_index["weight_map"] = new_wmap
    idx_path = OUT_DIR / "model.safetensors.index.json"
    idx_path.write_text(json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    vis_keys = [k for k in new_wmap if "vision" in k or "visual" in k]
    mtp_keys = [k for k in new_wmap if "mtp" in k.split(".")]
    assert len(vis_keys) == 333, f"Expected 333 vision keys, got {len(vis_keys)}"
    assert len(mtp_keys) == 76, f"Expected 76 MTP keys, got {len(mtp_keys)}"
    assert (OUT_DIR / "preprocessor_config.json").exists()

    receipt = {
        "candidate": "sakae_v3_post_sft",
        "out_dir": str(OUT_DIR),
        "base_revision": REVISION,
        "remapped_keys": remapped_keys,
        "vision_keys": len(vis_keys),
        "mtp_keys": len(mtp_keys),
        "fused_shard_gib": round(fused_path.stat().st_size / (1024**3), 3),
        "fused_shard_sha256": sha256_file(fused_path),
        "index_sha256": sha256_file(idx_path),
        "chat_template_sha256": tpl_sha,
        "max_delta_abs": round(max_delta_abs, 6),
        "elapsed_sec": round(time.time() - t0, 2),
        "disk_free_gib": round(shutil.disk_usage("/").free / (1024**3), 2),
    }
    (OUT_DIR / "sakae_export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("EXPORT_V3_POST_SFT_OK:", json.dumps(receipt, indent=2), flush=True)
    return receipt


def main() -> None:
    damp_anchor()
    export_mlx()


if __name__ == "__main__":
    main()
