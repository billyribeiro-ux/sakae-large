#!/usr/bin/env python3
"""Fail-fast Colab setup & Qwen3.8-Flash-Next preflight helper for future runs.

Prevents the three one-time setup traps hit on the first Flash-Next Colab run:
  1. Installs `fla-core` explicitly alongside `flash-linear-attention` and immediately
     runs the real runtime kernel import smoke check before touching disk.
  2. Verifies (or streaming-rebuilds at low RAM) the 97 GiB PLE `layer_01.pt` so
     128 separate `ngram_embedding` shards are concatenated into the single
     `ple.ple_embedding.ngram_embedding.weight` tensor expected by `sakae_trainer.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


REQUIRED_PACKAGES = (
    "flash-linear-attention",
    "fla-core",
    "causal-conv1d",
    "bitsandbytes",
    "safetensors",
)

PLE_CANONICAL_KEY = "ple.ple_embedding.ngram_embedding.weight"
PLE_SHARD_RE = re.compile(r"^ple\.ple_embedding\.ngram_embedding\.(?:shard_|weight_)?(\d+)(?:\.weight)?$")


def install_deps(pip_cmd: list[str] | None = None) -> None:
    cmd = list(pip_cmd) if pip_cmd else [sys.executable, "-m", "pip", "install", "-U"]
    cmd.extend(REQUIRED_PACKAGES)
    subprocess.run(cmd, check=True)
    smoke_check_kernels()


def smoke_check_kernels() -> dict[str, str]:
    """Fail immediately if FLA (`fla-core`) or `causal-conv1d` cannot be imported at runtime."""
    from importlib.metadata import version

    from causal_conv1d import causal_conv1d_fn  # noqa: F401
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

    if not chunk_gated_delta_rule.__module__.startswith("fla.ops.gated_delta_rule"):
        raise RuntimeError(f"Unexpected FLA module: {chunk_gated_delta_rule.__module__}")
    return {pkg: version(pkg) for pkg in REQUIRED_PACKAGES}


def verify_ple_layer(layer_path: Path) -> dict[str, Any]:
    """Verify `layer_01.pt` via mmap without copying the 97 GiB table into RAM."""
    import torch

    payload = torch.load(layer_path, weights_only=True, map_location="cpu", mmap=True)
    dense = payload.get("dense_state_dict") or {}
    shard_keys = sorted(k for k in dense if PLE_SHARD_RE.match(k))
    has_canonical = PLE_CANONICAL_KEY in dense
    shape = tuple(dense[PLE_CANONICAL_KEY].shape) if has_canonical else None
    dtype = str(dense[PLE_CANONICAL_KEY].dtype) if has_canonical else None
    ok = has_canonical and not shard_keys
    return {
        "layer_path": str(layer_path),
        "status": "PASS" if ok else "MISMATCH",
        "has_canonical_ple_weight": has_canonical,
        "canonical_shape": shape,
        "canonical_dtype": dtype,
        "sharded_ple_keys_found": len(shard_keys),
    }


def rebuild_ple_layer_streaming(
    layer_path: Path,
    source_dir: Path,
    *,
    layer_idx: int = 1,
    output_path: Path | None = None,
) -> Path:
    """Streaming-rebuild `layer_01.pt` by concatenating sharded PLE weights directly from NVMe safetensors."""
    import torch
    from safetensors import safe_open

    index_path = source_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {index_path}")
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    prefix = f"model.language_model.layers.{layer_idx}."
    ple_shard_pattern = re.compile(
        rf"^{re.escape(prefix)}ple\.ple_embedding\.ngram_embedding\.(?:shard_|weight_)?(\d+)(?:\.weight)?$"
    )
    shards: list[tuple[int, str, str]] = []
    for k, fname in weight_map.items():
        m = ple_shard_pattern.match(k)
        if m:
            shards.append((int(m.group(1)), k, fname))
    if not shards:
        raise RuntimeError(f"No sharded PLE ngram_embedding keys found for layer {layer_idx} in {index_path}")
    shards.sort(key=lambda item: item[0])

    # Pre-scan shapes & dtypes via header-only slices so we allocate exactly ONE output buffer
    rows_total = 0
    cols = None
    dtype = None
    shard_meta: list[tuple[int, str, str, int]] = []
    for idx, key, fname in shards:
        with safe_open(str(source_dir / fname), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            r, c = sl.get_shape()
            if cols is None:
                cols = c
            elif c != cols:
                raise RuntimeError(f"Inconsistent PLE shard width at {key}: {c} != {cols}")
            if dtype is None:
                dtype = f.get_tensor(key).dtype
            shard_meta.append((idx, key, fname, r))
            rows_total += r

    assert cols is not None and dtype is not None
    combined = torch.empty((rows_total, cols), dtype=dtype, device="cpu")
    offset = 0
    by_file: dict[str, list[tuple[int, str, int]]] = {}
    for _, key, fname, r in shard_meta:
        by_file.setdefault(fname, []).append((offset, key, r))
        offset += r

    for fname, entries in by_file.items():
        with safe_open(str(source_dir / fname), framework="pt", device="cpu") as f:
            for off, key, r in entries:
                combined[off : off + r].copy_(f.get_tensor(key))
        gc.collect()

    payload = torch.load(layer_path, weights_only=True, map_location="cpu", mmap=True)
    new_dense = {k: v for k, v in payload["dense_state_dict"].items() if not PLE_SHARD_RE.match(k)}
    new_dense[PLE_CANONICAL_KEY] = combined
    new_payload = {**payload, "dense_state_dict": new_dense}

    dest = output_path or layer_path
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(new_payload, tmp_dest)
    tmp_dest.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--install-deps", action="store_true", help="Install fla-core + FLA + causal-conv1d + bnb and smoke-test imports")
    ap.add_argument("--smoke-check", action="store_true", help="Verify runtime kernel imports (fla-core, causal-conv1d) without installing")
    ap.add_argument("--verify-ple-layer", type=Path, help="Verify mmap layout of layer_01.pt")
    ap.add_argument("--rebuild-ple-layer", type=Path, help="Streaming-rebuild sharded PLE layer_01.pt in place")
    ap.add_argument("--source-dir", type=Path, help="HF safetensors directory (required with --rebuild-ple-layer)")
    ap.add_argument("--layer-idx", type=int, default=1, help="PLE layer index (default: 1)")
    args = ap.parse_args(argv)

    if args.install_deps:
        install_deps()
        print(json.dumps({"status": "PASS", "step": "install_deps"}, indent=2))
    if args.smoke_check:
        versions = smoke_check_kernels()
        print(json.dumps({"status": "PASS", "step": "smoke_check", "versions": versions}, indent=2))
    if args.rebuild_ple_layer:
        if not args.source_dir:
            ap.error("--source-dir is required with --rebuild-ple-layer")
        out = rebuild_ple_layer_streaming(args.rebuild_ple_layer, args.source_dir, layer_idx=args.layer_idx)
        print(json.dumps({"status": "PASS", "step": "rebuild_ple_layer", "output": str(out)}, indent=2))
    if args.verify_ple_layer:
        res = verify_ple_layer(args.verify_ple_layer)
        print(json.dumps(res, indent=2))
        if res["status"] != "PASS":
            return 1
    if not any((args.install_deps, args.smoke_check, args.verify_ple_layer, args.rebuild_ple_layer)):
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
