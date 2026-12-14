#!/usr/bin/env python3
"""Sakae v2 Unified Stage A + Stage B Local MLX Gamma-Sweep Exporter ($0.00 Cloud GPU).

1. Runs exact thin-QR rank-1 SVD drift audit + damping (clamping ONLY modules with
   r1 = s1^2/frob^2 > 0.95 down to <= 0.90) on all 5 downloaded unified checkpoints
   (sft_anchor, ep0_25, ep0_50, ep0_75, ep1_00).
2. Computes exact linear delta interpolation:
      delta_W(gamma) = (1 - gamma) * delta_W_anchor + gamma * delta_W_ckpt
   directly in float32 onto cached pristine BF16 base tensors (zero double-fusion!),
   then quantizes once using forgev1's exact per-layer quantization config into a
   single ~2.9 GiB shard `z_sakae_fused_lora.safetensors` with symlinks to untouched
   REAP-440 / PLE / MTP / Vision shards.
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

import mlx.core as mx  # type: ignore[import-not-found]
import numpy as np
from safetensors.numpy import load_file, save_file

SAKAE_ROOT = Path("/Users/billyribeiro/sakae")
sys.path.insert(0, str(SAKAE_ROOT / "trainer"))
import sakae_trainer as st  # noqa: E402

UNIFIED_RUN = SAKAE_ROOT / "exports" / "sakae_v2_unified_run"
DAMPED_ROOT = UNIFIED_RUN / "damped_adapters"
OUT_ROOT = UNIFIED_RUN / "mlx_candidates"
PRISTINE_CACHE = SAKAE_ROOT / "exports" / "sakae_v2_run" / "pristine_bf16_372" / "pristine_372.safetensors"

FORGEV1_DIR = Path(
    "/Users/billyribeiro/Library/CloudStorage/GoogleDrive-willribeirodrums@gmail.com/"
    "My Drive/Forge-Models-Archive/forgev1"
)
RUN1_CHAMPION_MLX = SAKAE_ROOT / "exports" / "sakae_master_run" / "mlx_candidates" / "ep0_75_g055"

REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
FUSED_SHARD_NAME = "z_sakae_fused_lora.safetensors"
EXPECTED_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"

R1_THRESHOLD = 0.95
R1_TARGET = 0.895
R1_MAX_AFTER = 0.90

CANDIDATES: list[tuple[str, str, float]] = [
    ("u2_anchor", "sft_anchor", 0.00),
    ("u2_ep0_50_g070", "ep0_50", 0.70),
    ("u2_ep0_75_g055", "ep0_75", 0.55),
    ("u2_ep0_75_g070", "ep0_75", 0.70),
    ("u2_ep1_00_g055", "ep1_00", 0.55),
    ("u2_ep1_00_g070", "ep1_00", 0.70),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def damp_adapter(slot: str) -> dict[str, Any]:
    t0 = time.time()
    src_dir = UNIFIED_RUN / slot
    dst_dir = DAMPED_ROOT / slot
    dst_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((src_dir / "adapter_config.json").read_text(encoding="utf-8"))
    src_w = load_file(str(src_dir / "adapter_model.safetensors"))

    lora_alpha = float(src_cfg["lora_alpha"])
    lora_r = float(src_cfg["r"])
    use_rslora = bool(src_cfg.get("use_rslora", False))
    scaling = lora_alpha / (lora_r ** 0.5) if use_rslora else lora_alpha / lora_r

    pairs: dict[str, tuple[str, str]] = {}
    for k in src_w:
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (k, f"{stem}.lora_B")
    assert len(pairs) == 372, f"{slot}: expected 372 pairs, got {len(pairs)}"

    out: dict[str, np.ndarray] = {}
    damped_records: list[dict[str, Any]] = []
    max_r1_before = 0.0
    max_r1_after = 0.0
    max_frob_after = 0.0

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
        r1 = float((s[0] * s[0]) / max(frob_sq, 1e-30)) if frob > 0 else 0.0
        max_r1_before = max(max_r1_before, r1)

        if frob > 1e-6 and r1 > R1_THRESHOLD:
            tail_energy = float(np.sum(s[1:] * s[1:]))
            assert tail_energy > 0.0, f"degenerate pure rank-1 on {slot}/{stem}"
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
            r1_2 = float((s2[0] * s2[0]) / max(frob2 * frob2, 1e-30))
            assert r1_2 <= R1_MAX_AFTER, f"post-cast r1={r1_2:.4f} on {slot}/{stem}"
            out[ka] = A_new
            out[kb] = B_new
            max_r1_after = max(max_r1_after, r1_2)
            max_frob_after = max(max_frob_after, frob2)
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

    dst_w = dst_dir / "adapter_model.safetensors"
    save_file(out, str(dst_w))
    dst_sha = sha256_file(dst_w)
    dst_cfg = dict(src_cfg)
    dst_cfg["weights_sha256"] = dst_sha
    (dst_dir / "adapter_config.json").write_text(json.dumps(dst_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify with sakae_trainer's exact drift guard
    st.check_lora_delta_drift(
        load_file(str(dst_w)),
        lora_alpha=lora_alpha,
        lora_r=lora_r,
        max_frobenius=50.0,
        max_spectral=15.0,
        max_rank1_ratio=0.95,
    )

    rec = {
        "slot": slot,
        "damped_modules": len(damped_records),
        "max_r1_before": round(max_r1_before, 5),
        "max_r1_after": round(max_r1_after, 5),
        "max_frob_after": round(max_frob_after, 5),
        "weights_sha256": dst_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "damped_details": damped_records,
    }
    print(
        f"[damp] {slot:12s} | damped={len(damped_records):2d}/372 | "
        f"max_r1: {max_r1_before:.4f} -> {max_r1_after:.4f} | "
        f"max_frob={max_frob_after:.4f} | {rec['elapsed_sec']:.1f}s",
        flush=True,
    )
    return rec


def load_lora_pairs(adp_dir: Path) -> tuple[dict[str, tuple[mx.array, mx.array]], float]:
    cfg = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / (r ** 0.5) if bool(cfg.get("use_rslora", False)) else alpha / r
    raw = mx.load(str(adp_dir / "adapter_model.safetensors"))
    pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k, v in raw.items():
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            pairs[stem] = (v, raw[f"{stem}.lora_B"])
    assert len(pairs) == 372
    return pairs, scale


def export_blended(
    cand_name: str,
    slot: str,
    gamma: float,
    anchor_pairs: dict[str, tuple[mx.array, mx.array]],
    anchor_scale: float,
    pristine: dict[str, mx.array],
    src_cfg: dict[str, Any],
    src_index: dict[str, Any],
    tpl_sha: str,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = OUT_ROOT / cand_name
    out_dir.mkdir(parents=True, exist_ok=True)

    quant_cfg = src_cfg.get("quantization", {})
    default_q = {
        "bits": int(quant_cfg.get("bits", 4)),
        "group_size": int(quant_cfg.get("group_size", 64)),
        "mode": str(quant_cfg.get("mode", "affine")),
    }
    new_wmap: dict[str, str] = dict(src_index["weight_map"])

    if gamma > 0.0 and slot != "sft_anchor":
        ckpt_pairs, ckpt_scale = load_lora_pairs(DAMPED_ROOT / slot)
    else:
        ckpt_pairs, ckpt_scale = anchor_pairs, anchor_scale

    fused_tensors: dict[str, mx.array] = {}
    max_delta_abs = 0.0
    remapped_keys = 0

    for stem in sorted(anchor_pairs):
        mod = f"language_model.model.{stem}"
        w_base_f32 = pristine[stem].astype(mx.float32)

        a0, b0 = anchor_pairs[stem]
        d0 = (b0.astype(mx.float32) @ a0.astype(mx.float32)) * anchor_scale

        if gamma == 0.0 or slot == "sft_anchor":
            delta_f32 = d0
        elif gamma == 1.0:
            a1, b1 = ckpt_pairs[stem]
            delta_f32 = (b1.astype(mx.float32) @ a1.astype(mx.float32)) * ckpt_scale
        else:
            a1, b1 = ckpt_pairs[stem]
            d1 = (b1.astype(mx.float32) @ a1.astype(mx.float32)) * ckpt_scale
            delta_f32 = (1.0 - gamma) * d0 + gamma * d1

        w_new_f32 = w_base_f32 + delta_f32
        if not bool(mx.all(mx.isfinite(w_new_f32)).item()):
            raise RuntimeError(f"FAIL_CLOSED: non-finite fused weight {cand_name}/{stem}")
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

    fused_path = out_dir / FUSED_SHARD_NAME
    tmp_path = out_dir / f"{FUSED_SHARD_NAME}.tmp.safetensors"
    mx.save_safetensors(str(tmp_path), fused_tensors)
    os.replace(tmp_path, fused_path)

    for p in sorted(FORGEV1_DIR.iterdir()):
        if p.name in ("model.safetensors.index.json", FUSED_SHARD_NAME) or p.name.endswith(".tmp.safetensors"):
            continue
        dst = out_dir / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(p, dst)

    new_index = dict(src_index)
    new_index["weight_map"] = new_wmap
    idx_path = out_dir / "model.safetensors.index.json"
    idx_path.write_text(json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    vis_keys = [k for k in new_wmap if "vision" in k or "visual" in k]
    mtp_keys = [k for k in new_wmap if "mtp" in k.split(".")]
    assert len(vis_keys) == 333
    assert len(mtp_keys) == 76
    assert (out_dir / "preprocessor_config.json").exists()

    receipt = {
        "candidate": cand_name,
        "slot": slot,
        "gamma": gamma,
        "out_dir": str(out_dir),
        "base_revision": REVISION,
        "remapped_keys": remapped_keys,
        "fused_shard_gib": round(fused_path.stat().st_size / (1024**3), 3),
        "fused_shard_sha256": sha256_file(fused_path),
        "index_sha256": sha256_file(idx_path),
        "chat_template_sha256": tpl_sha,
        "max_delta_abs": round(max_delta_abs, 6),
        "elapsed_sec": round(time.time() - t0, 2),
        "disk_free_gib": round(shutil.disk_usage("/").free / (1024**3), 2),
    }
    (out_dir / "sakae_export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    del fused_tensors
    if ckpt_pairs is not anchor_pairs:
        del ckpt_pairs
    mx.clear_cache()
    gc.collect()
    print(
        f"[export] {cand_name:18s} (slot={slot:10s}, g={gamma:.2f}) DONE in {receipt['elapsed_sec']:5.1f}s | "
        f"shard={receipt['fused_shard_gib']:.2f} GiB | max_|delta|={max_delta_abs:.5f} | "
        f"disk_free={receipt['disk_free_gib']:.1f} GiB",
        flush=True,
    )
    return receipt


def main() -> None:
    assert PRISTINE_CACHE.is_file(), f"Missing pristine cache: {PRISTINE_CACHE}"
    tpl_sha = sha256_file(FORGEV1_DIR / "chat_template.jinja")
    assert tpl_sha == EXPECTED_TEMPLATE_SHA256, f"chat_template.jinja SHA mismatch: {tpl_sha}"

    damping_receipts: dict[str, Any] = {}
    for slot in ("sft_anchor", "ep0_25", "ep0_50", "ep0_75", "ep1_00"):
        damping_receipts[slot] = damp_adapter(slot)
    (UNIFIED_RUN / "SVD_DRIFT_AND_DAMPING_RECEIPT.json").write_text(
        json.dumps(damping_receipts, indent=2) + "\n", encoding="utf-8"
    )

    src_cfg = json.loads((FORGEV1_DIR / "config.json").read_text(encoding="utf-8"))
    src_index = json.loads((FORGEV1_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    pristine = mx.load(str(PRISTINE_CACHE))
    assert len(pristine) == 372

    anchor_pairs, anchor_scale = load_lora_pairs(DAMPED_ROOT / "sft_anchor")
    export_receipts: list[dict[str, Any]] = []
    for cand_name, slot, gamma in CANDIDATES:
        export_receipts.append(
            export_blended(cand_name, slot, gamma, anchor_pairs, anchor_scale, pristine, src_cfg, src_index, tpl_sha)
        )

    # Symlink Run 1 champion for head-to-head screening on isolated oMLX :8123
    champ_link = OUT_ROOT / "run1_ep0_75_g055"
    if champ_link.is_symlink() or champ_link.exists():
        champ_link.unlink()
    os.symlink(RUN1_CHAMPION_MLX, champ_link)

    (OUT_ROOT / "export_receipts.json").write_text(json.dumps(export_receipts, indent=2) + "\n", encoding="utf-8")
    print("ALL_6_UNIFIED_MLX_CANDIDATES_EXPORTED_OK", flush=True)


if __name__ == "__main__":
    main()
