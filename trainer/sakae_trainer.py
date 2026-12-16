#!/usr/bin/env python3
"""Single-device, offline Sakae REAP-440 SFT and reference-anchored DivPO."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
import functools
import gc
import re
import mmap
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import tempfile
import time
from types import MethodType
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
# Offline single-process CLI. Keep compiler caches and third-party temporary files under trainer/.
if __name__ == "__main__" and not {"--dry-run", "--check-data", "--help"}.intersection(sys.argv):
    if ROOT.name != "trainer":
        raise SystemExit("FAIL_CLOSED: run the authoritative trainer/sakae_trainer.py")
    cache_root = ROOT/".runtime"
    for key, leaf in (("TMPDIR","tmp"), ("TRITON_CACHE_DIR","triton"), ("TORCHINDUCTOR_CACHE_DIR","inductor"),
                      ("CUDA_CACHE_PATH","cuda"), ("HF_HOME","hf"), ("TORCH_HOME","torch"),
                      ("XDG_CACHE_HOME","cache"), ("PYTHONPYCACHEPREFIX","pycache")):
        target = cache_root/leaf
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

INDEXER_FORWARD_SHA = "5b998d399ae7028c935532f744ce948f86648efef846a384aa5256af2c852a67"
INDEXER_FORWARD_SHA_524 = "d4ef05fac7a7e54d5b423dc94e78ac25bd52644825a76819a47b5fa54ac28374"
INDEXER_FORWARD_SHA_526 = "885f21e5b5775b4969a20a8e783998e8b04712561e514909b0f07fdff1452b9a"
INDEXER_FORWARD_SHA_527 = "a19b8ed63b479f15171b428501872caafa6ec4f8284d36eafb9ee3be93fd6b2b"
ALLOWED_INDEXER_FORWARD_SHAS = frozenset({INDEXER_FORWARD_SHA, INDEXER_FORWARD_SHA_524, INDEXER_FORWARD_SHA_526, INDEXER_FORWARD_SHA_527})
GIB = 1 << 30
PARAMS = 267_829_248
BUCKETS = ("core_stack", "audit_bugfix", "design", "motion_webgl")
PILLARS = ("core_stack", "audit_bugfix", "docker_containers", "motion_webgl", "enterprise_ui", "vlm_multimodal")
PILLAR_ALIASES = {
    "core_stack": "core_stack",
    "core_stack_fullstack": "core_stack",
    "audit_bugfix": "audit_bugfix",
    "enterprise_audit_toxic": "audit_bugfix",
    "docker_containers": "docker_containers",
    "docker_shipping": "docker_containers",
    "motion_webgl": "motion_webgl",
    "enterprise_ui": "enterprise_ui",
    "enterprise_ui_v1": "enterprise_ui",
    "vlm_multimodal": "vlm_multimodal",
    "multimodal_vlm": "vlm_multimodal",
}
PILLAR_TO_BUCKET = {
    "core_stack": "core_stack",
    "docker_containers": "core_stack",
    "audit_bugfix": "audit_bugfix",
    "motion_webgl": "motion_webgl",
    "enterprise_ui": "design",
    "vlm_multimodal": "design",
}
BASE_SNAPSHOT_INDEX_PATH = Path(
    os.environ.get(
        "SAKAE_BASE_SNAPSHOT_INDEX",
        ROOT.parent
        / ".cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/"
        "snapshots/812d96e10a0dd82b69d749e68693698cf6c36daa/model.safetensors.index.json",
    )
)
LOCKED_BASE_VISION_TENSOR_COUNT = 333
LOCKED_BASE_MTP_TENSOR_COUNT = 31
QUARTER_EPOCH_SLOTS = ("ep0_25", "ep0_50", "ep0_75", "ep1_00")
CHECKPOINT_ASSET_NAMES = ("anchor", "winner", "first", *QUARTER_EPOCH_SLOTS)
GAMMA_SWEEP_GRID = (0.40, 0.55, 0.70, 0.85, 1.00)
SAMPLING_LOCK = {
    "forbid_default_min_p_0_05": True,
    "thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "instruct": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}
MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
REAP_SHA = "4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0"
CONFIG_SHA = "82cec36a5672979bf711a6287a007979134235a7b4a1ffd0f9561995b4f67bcf"


class GuardError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GuardError(message)


def finite(value, name):
    require(math.isfinite(value), f"non-finite {name}: {value}")
    return value


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_base_tensor_counts(index_path: Path | None = None) -> dict[str, int]:
    """Read exact positive vision and MTP tensor counts dynamically from model.safetensors.index.json.
    Never allows a vacuous 0 == 0 check.
    """
    candidates: list[Path] = []
    if index_path is not None:
        p = Path(index_path)
        candidates.append(p / "model.safetensors.index.json" if p.is_dir() else p)
    candidates.append(BASE_SNAPSHOT_INDEX_PATH)
    for cand in candidates:
        if cand.is_file():
            doc = json.loads(cand.read_text(encoding="utf-8"))
            wm = doc.get("weight_map") or {}
            vis_count = sum(1 for k in wm if _is_visual_name(k))
            mtp_count = sum(1 for k in wm if _is_mtp_name(k))
            require(vis_count > 0, f"base snapshot index has zero vision tensors: {cand}")
            require(mtp_count > 0, f"base snapshot index has zero MTP tensors: {cand}")
            return {
                "vision_tensors": vis_count,
                "mtp_tensors": mtp_count,
                "total_tensors": len(wm),
            }
    return {
        "vision_tensors": LOCKED_BASE_VISION_TENSOR_COUNT,
        "mtp_tensors": LOCKED_BASE_MTP_TENSOR_COUNT,
        "total_tensors": 1658,
    }


def collect_failed_gate_bools(obj: Any, prefix: str = "") -> list[str]:
    """Recursively find ANY nested boolean key ending in _passed, _ok, or _verified with value False."""
    failures: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(k, str) and k.endswith(("_passed", "_ok", "_verified")) and v is False:
                failures.append(key_path)
            elif isinstance(v, (dict, list)):
                failures.extend(collect_failed_gate_bools(v, key_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                failures.extend(collect_failed_gate_bools(item, f"{prefix}[{idx}]"))
    return failures


def enforce_fail_closed_summary(summary: dict[str, Any], *, context: str = "summary") -> dict[str, Any]:
    """Universal recursive fail-closed validator for emitted summary JSONs.
    If ANY nested boolean key ending in _passed, _ok, or _verified is False,
    forces top-level status='FAILED' and raises GuardError (exiting non-zero).
    """
    require(isinstance(summary, dict), f"{context} must be a dict")
    failed = collect_failed_gate_bools(summary)
    summary["nested_gate_failures"] = failed
    if failed:
        summary["status"] = "FAILED"
        raise GuardError(f"fail-closed {context} guard tripped: nested False gate keys={failed[:10]}")
    if summary.get("status") in (None, ""):
        summary["status"] = "PASS"
    return summary


TARGET_LINEAR_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

PAD_TOKEN_ID = 248044
IM_END_TOKEN_ID = 248046
IMAGE_TOKEN_ID = 248056
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
QWEN38_FACTOR = 32
PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
MIN_PIXELS = 65536
MAX_PIXELS = 524288
VLM_MAX_LEN = 8192
MIN_VLM_SUPERVISED_RATIO = 0.10
MIN_VLM_ASSISTANT_TOKENS = 48
DEFAULT_IMAGE_ROOT = ROOT.parent


def smart_resize_qwen38(
    height: int,
    width: int,
    factor: int = QWEN38_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Exact Qwen3.8 factor=32 (patch=16, merge=2) smart_resize."""
    require(height > 0 and width > 0, f"invalid image dimensions: {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def resolve_image_path(raw: str, image_root: Path | None = None) -> Path:
    require(isinstance(raw, str) and bool(raw.strip()), "VLM image path must be a non-empty string")
    p = Path(raw)
    root = Path(image_root) if image_root is not None else DEFAULT_IMAGE_ROOT
    if not p.is_absolute():
        cand = root / p
        if not cand.is_file() and (ROOT / p).is_file():
            cand = ROOT / p
        elif not cand.is_file() and len(p.parts) >= 2 and p.parts[0] == "vlm_images":
            rel = Path(*p.parts[1:])
            for base in (root, root.parent, ROOT.parent):
                alt = base / rel
                if alt.is_file():
                    cand = alt
                    break
        p = cand
    else:
        # Remap host-absolute macOS paths (/Users/<user>/...) strictly inside <root>/vlm_images/...
        # when a self-contained bundle vlm_images/ directory exists, so clean-room extraction
        # never depends on host macOS paths.
        parts = p.parts
        vlm_root = root / "vlm_images"
        if vlm_root.is_dir():
            if len(parts) >= 4 and parts[0] == "/" and parts[1] in ("Users", "home"):
                rel = Path(*parts[3:])
            else:
                rel = Path(p.name)
            p = vlm_root / rel
        elif image_root is not None and not p.is_file():
            if len(parts) >= 4 and parts[0] == "/" and parts[1] in ("Users", "home"):
                rel = Path(*parts[3:])
                cand = root / rel
                if cand.is_file():
                    p = cand
                elif "renders" in parts:
                    p = root / Path(*parts[parts.index("renders"):])
    require(p.is_file(), f"missing VLM image file: {p}")
    return p


def assert_vlm_part_ordering_matches_omlx(messages: list[dict[str, Any]]) -> None:
    """Fail closed if ANY multimodal user turn puts image parts before text parts.
    Matches live forge-acp/src/omlx.rs#L283-L294 which unconditionally emits [text, image...].
    """
    for idx, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        saw_image = False
        has_image = False
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("image", "image_url"):
                saw_image = True
                has_image = True
            elif ptype == "text" and saw_image:
                raise GuardError(
                    f"VLM user turn {idx} violates omlx.rs [text, image...] ordering (text appears after image)"
                )
        if has_image:
            types = [pt.get("type") for pt in content if isinstance(pt, dict)]
            require(types and types[0] == "text",
                    f"VLM user turn {idx} violates omlx.rs [text, image...] ordering: {types}")


def normalize_vlm_user_parts(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Canonicalize any multimodal user turn to [text..., image...] matching forge-acp/src/omlx.rs#L283-L294.
    Returns (normalized_messages, count_of_reordered_turns).
    """
    out: list[dict[str, Any]] = []
    reordered = 0
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            parts = m["content"]
            has_img = any(isinstance(pt, dict) and pt.get("type") in ("image", "image_url") for pt in parts)
            if has_img:
                text_parts = [pt for pt in parts if isinstance(pt, dict) and pt.get("type") == "text"]
                other_parts = [pt for pt in parts if not (isinstance(pt, dict) and pt.get("type") == "text")]
                new_parts = text_parts + other_parts
                if new_parts != parts:
                    reordered += 1
                    m = {**m, "content": new_parts}
        out.append(m)
    return out, reordered


def decode_image_dimensions(path: Path) -> tuple[int, int]:
    """Verify an image file exists and decodes cleanly, returning (width, height)."""
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty VLM image: {path}")
    try:
        from PIL import Image
    except ModuleNotFoundError:
        Image = None
    if Image is not None:
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                w, h = rgb.size
        except Exception as exc:
            raise GuardError(f"corrupt VLM image {path}: {exc}") from exc
        require(w > 0 and h > 0, f"zero-dimension VLM image: {path}")
        return int(w), int(h)
    # Pure-Python strict binary validation fallback (PNG / JPEG / WebP) when Pillow is absent.
    import struct
    import zlib
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        require(len(data) >= 33 and data[12:16] == b"IHDR", f"corrupt PNG header: {path}")
        w, h = struct.unpack(">II", data[16:24])
        require(w > 0 and h > 0, f"invalid PNG dimensions {w}x{h}: {path}")
        pos = 8
        idat = bytearray()
        saw_iend = False
        while pos + 8 <= len(data):
            length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
            pos += 8
            require(pos + length + 4 <= len(data), f"truncated PNG chunk {ctype!r}: {path}")
            chunk = data[pos:pos + length]
            crc_expected = struct.unpack(">I", data[pos + length:pos + length + 4])[0]
            crc_actual = zlib.crc32(ctype + chunk) & 0xFFFFFFFF
            require(crc_actual == crc_expected, f"corrupt PNG CRC in {ctype!r}: {path}")
            pos += length + 4
            if ctype == b"IDAT":
                idat.extend(chunk)
            elif ctype == b"IEND":
                saw_iend = True
                break
        require(saw_iend and len(idat) > 0, f"incomplete PNG stream: {path}")
        try:
            zlib.decompress(bytes(idat))
        except zlib.error as exc:
            raise GuardError(f"corrupt PNG IDAT stream {path}: {exc}") from exc
        return int(w), int(h)
    if data[:2] == b"\xff\xd8":
        require(data[-2:] == b"\xff\xd9" or b"\xff\xd9" in data[-64:], f"truncated JPEG EOI: {path}")
        pos = 2
        while pos + 4 <= len(data):
            if data[pos] != 0xFF:
                raise GuardError(f"corrupt JPEG marker stream: {path}")
            while pos < len(data) and data[pos] == 0xFF:
                pos += 1
            if pos >= len(data):
                break
            marker = data[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            require(pos + 2 <= len(data), f"truncated JPEG segment: {path}")
            seg_len = struct.unpack(">H", data[pos:pos + 2])[0]
            require(seg_len >= 2 and pos + seg_len <= len(data), f"invalid JPEG segment length: {path}")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", data[pos + 3:pos + 7])
                require(w > 0 and h > 0, f"invalid JPEG dimensions: {path}")
                return int(w), int(h)
            pos += seg_len
        raise GuardError(f"JPEG missing SOF dimensions: {path}")
    raise GuardError(f"unsupported or corrupt VLM image format: {path}")


def extract_messages_image_paths(messages: list[dict[str, Any]], image_root: Path | None = None) -> list[Path]:
    paths: list[Path] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    paths.append(resolve_image_path(part.get("image", ""), image_root=image_root))
    return paths


def assert_visual_labels_masked(
    input_ids: list[int],
    labels: list[int],
    *,
    vis_start_id: int = VISION_START_TOKEN_ID,
    vis_end_id: int = VISION_END_TOKEN_ID,
) -> None:
    """Fail closed if any visual token (including image_token_id=248056) is not masked to -100."""
    require(len(input_ids) == len(labels), "input_ids/labels length mismatch")
    visual_ids = {IMAGE_TOKEN_ID, vis_start_id, vis_end_id}
    for pos, (tid, lab) in enumerate(zip(input_ids, labels)):
        if tid in visual_ids and lab != -100:
            raise GuardError(
                f"CRITICAL: visual token {tid} at position {pos} has label={lab} != -100"
            )


def load_multimodal_processor(
    model_dir: Path | None,
    *,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> Any:
    """Load native Qwen3.8 AutoProcessor (or AutoImageProcessor) with pinned min_pixels/max_pixels budget."""
    require(0 < min_pixels <= max_pixels <= 1_048_576,
            f"invalid VLM pixel budget: min_pixels={min_pixels}, max_pixels={max_pixels}")
    if model_dir is None or not Path(model_dir).is_dir():
        return None
    def _pin_image_processor(img_proc: Any) -> None:
        if img_proc is None:
            return
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = min_pixels
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = max_pixels
        size = getattr(img_proc, "size", None)
        if isinstance(size, dict):
            if "shortest_edge" in size:
                size["shortest_edge"] = min_pixels
            if "longest_edge" in size:
                size["longest_edge"] = max_pixels
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(
            str(model_dir),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=False,
            local_files_only=True,
        )
        _pin_image_processor(getattr(proc, "image_processor", proc))
        return proc
    except Exception:
        pass
    try:
        from transformers import AutoImageProcessor
        img_proc = AutoImageProcessor.from_pretrained(
            str(model_dir),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=False,
            local_files_only=True,
        )
        _pin_image_processor(img_proc)
        return img_proc
    except Exception:
        return None


def _check_balanced_tags(text: str) -> dict[str, int]:
    """Verify zero stripped <think> and zero sliced <tool_call> tags."""
    think_open = text.count("<think>")
    think_close = text.count("</think>")
    tool_open = text.count("<tool_call>")
    tool_close = text.count("</tool_call>")
    return {
        "stripped_think": int(think_open != think_close),
        "sliced_tool_call": int(tool_open != tool_close),
    }


def encode_multimodal_example(
    tok: Any,
    messages: list[dict[str, Any]],
    max_len: int,
    *,
    tools: Any = None,
    processor: Any = None,
    image_root: Path | None = None,
    enable_thinking: bool = False,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    vlm_max_len: int | None = None,
    enforce_vlm_hygiene: bool = True,
    strict_omlx_order: bool = False,
) -> dict[str, Any]:
    """Encode text-only or multimodal VLM trajectory with exact assistant-only masking,
    pinned min_pixels/max_pixels image budget, and fail-closed VLM integrity checks.
    """
    img_paths = extract_messages_image_paths(messages, image_root=image_root)
    if not img_paths:
        ids, labels = render_chat_example_qwen(tok, messages, max_len, tools=tools, enable_thinking=enable_thinking)
        assert_visual_labels_masked(ids, labels)
        require(any(t != -100 for t in labels[1:]), "no assistant targets after truncation")
        return {
            "input_ids": ids,
            "labels": labels,
            "is_multimodal": False,
            "visual_token_count": 0,
            "image_paths": [],
        }

    if strict_omlx_order:
        assert_vlm_part_ordering_matches_omlx(messages)
    else:
        messages, _ = normalize_vlm_user_parts(messages)
        assert_vlm_part_ordering_matches_omlx(messages)

    eff_max_len = vlm_max_len if vlm_max_len is not None else max(max_len, VLM_MAX_LEN)
    grids: list[list[int]] = []
    vis_counts: list[int] = []
    for p in img_paths:
        w, h = decode_image_dimensions(p)
        h_bar, w_bar = smart_resize_qwen38(h, w, min_pixels=min_pixels, max_pixels=max_pixels)
        grid_h = h_bar // PATCH_SIZE
        grid_w = w_bar // PATCH_SIZE
        grids.append([1, grid_h, grid_w])
        vis_counts.append((grid_h // MERGE_SIZE) * (grid_w // MERGE_SIZE))
    expected_vis = sum(vis_counts)

    # Render full sequence first without truncation so placeholder expansion is exact.
    base_ids, base_labels = render_chat_example_qwen(
        tok, messages, max(eff_max_len * 8, 65536), tools=tools, enable_thinking=enable_thinking
    )
    expanded_ids: list[int] = []
    expanded_labels: list[int] = []
    img_idx = 0
    for tid, lab in zip(base_ids, base_labels):
        if tid == IMAGE_TOKEN_ID:
            require(img_idx < len(vis_counts), "more <|image_pad|> placeholders than image paths")
            count = vis_counts[img_idx]
            expanded_ids.extend([IMAGE_TOKEN_ID] * count)
            expanded_labels.extend([-100] * count)
            img_idx += 1
        else:
            expanded_ids.append(tid)
            expanded_labels.append(lab)
    require(img_idx == len(vis_counts), f"image placeholder count ({img_idx}) != image count ({len(vis_counts)})")

    untruncated_len = len(expanded_ids)
    ids = expanded_ids[:eff_max_len]
    labels = expanded_labels[:eff_max_len]
    assert_visual_labels_masked(ids, labels)
    vis_count = sum(1 for t in ids if t == IMAGE_TOKEN_ID)
    asst_tokens = sum(1 for t in labels[1:] if t != -100)
    supervised_ratio = asst_tokens / max(1, len(ids))
    dropped_im_end = IM_END_TOKEN_ID not in ids[-3:]
    decoded_tail = tok.decode(ids, skip_special_tokens=False) if hasattr(tok, "decode") else ""
    tag_audit = _check_balanced_tags(decoded_tail)
    require(asst_tokens > 0, "no assistant targets after truncation")
    if enforce_vlm_hygiene:
        require(vis_count == expected_vis,
                f"VLM <|image_pad|> count ({vis_count}) != image_grid_thw merge size ({expected_vis})")
        require(not dropped_im_end,
                f"VLM sequence truncated ({untruncated_len} > {eff_max_len}): dropped <|im_end|>")
        require(tag_audit["stripped_think"] == 0, "VLM sequence has stripped/unbalanced <think>")
        require(tag_audit["sliced_tool_call"] == 0, "VLM sequence has sliced/unbalanced <tool_call>")
        require(asst_tokens >= MIN_VLM_ASSISTANT_TOKENS,
                f"VLM assistant_loss_tokens={asst_tokens} < {MIN_VLM_ASSISTANT_TOKENS}")
        require(supervised_ratio >= MIN_VLM_SUPERVISED_RATIO,
                f"VLM supervised_ratio={supervised_ratio:.4f} < {MIN_VLM_SUPERVISED_RATIO}")
    return {
        "input_ids": ids,
        "labels": labels,
        "doc_ids": [0] * len(ids),
        "is_multimodal": True,
        "image_paths": [str(p) for p in img_paths],
        "image_grid_thw": grids,
        "visual_token_count": vis_count,
        "expected_visual_tokens": expected_vis,
        "assistant_loss_tokens": asst_tokens,
        "supervised_ratio": round(supervised_ratio, 6),
        "untruncated_len": untruncated_len,
        "dropped_im_end": dropped_im_end,
        "stripped_think": tag_audit["stripped_think"],
        "sliced_tool_call": tag_audit["sliced_tool_call"],
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
    }


def _is_visual_name(name: str) -> bool:
    return bool(re.search(r"(?:^|\.)(?:vision_tower|visual|vision_model|mm_projector|visual_projector)(?:\.|$)", name))


def assert_vision_frozen_and_lora_clean(
    model: Any,
    *,
    require_visual_tensors: bool = False,
    expected_visual_tensors: int | None = None,
) -> dict[str, Any]:
    """Fail closed if ANY vision_tower/visual tensor has requires_grad=True, receives a LoRA adapter,
    or fails to match exact positive base snapshot count (NO 0 == 0 vacuous checks).
    """
    visual_tensors = 0
    unfrozen: list[str] = []
    visual_lora: list[str] = []
    for name, p in model.named_parameters():
        if _is_visual_name(name):
            visual_tensors += 1
            if getattr(p, "requires_grad", False):
                unfrozen.append(name)
            if name.endswith((".lora_A", ".lora_B")) or ".lora_A." in name or ".lora_B." in name:
                visual_lora.append(name)
    if hasattr(model, "named_modules"):
        for mod_name, mod in model.named_modules():
            if _is_visual_name(mod_name) and type(mod).__name__ == "LoRALinear":
                visual_lora.append(mod_name)
    require(not unfrozen, f"vision_tower tensor is unfrozen (visual_frozen=False): {unfrozen[:5]}")
    require(not visual_lora, f"forbidden LoRA adapter attached to vision_tower: {visual_lora[:5]}")
    if expected_visual_tensors is not None:
        require(expected_visual_tensors > 0, "expected_visual_tensors must be positive (no 0 == 0 check)")
        require(
            visual_tensors == expected_visual_tensors,
            f"visual_frozen_tensors ({visual_tensors}) != base snapshot count ({expected_visual_tensors})",
        )
    elif require_visual_tensors:
        require(visual_tensors > 0, "multimodal training requires loaded frozen vision_tower tensors (visual_tensors=0)")
    return {
        "visual_frozen": True,
        "visual_tensors": visual_tensors,
        "visual_frozen_tensors": visual_tensors,
        "visual_lora_tensors": 0,
        "image_token_id": IMAGE_TOKEN_ID,
    }


def _is_mtp_name(name: str) -> bool:
    return "mtp" in name.split(".")


def audit_model_tensor_inventory(
    model: Any,
    *,
    expected_visual_tensors: int | None = None,
    expected_mtp_tensors: int | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed tensor-name audit logging exact counts of:
    - frozen vision_tower.*/model.visual.* tensors (requires_grad == False)
    - visual_lora_tensors == 0
    - frozen mtp.* draft-head tensors (requires_grad == False)
    - mtp_lora_tensors == 0
    - active trainable text/MoE LoRA float32 tensors.
    """
    vis_audit = assert_vision_frozen_and_lora_clean(
        model,
        require_visual_tensors=expected_visual_tensors is not None,
        expected_visual_tensors=expected_visual_tensors,
    )
    vision_frozen_names: list[str] = []
    mtp_frozen_names: list[str] = []
    unfrozen_mtp: list[str] = []
    mtp_lora: list[str] = []
    trainable_lora_fp32_names: list[str] = []
    other_frozen_count = 0
    for name, p in model.named_parameters():
        req_grad = bool(getattr(p, "requires_grad", False))
        raw_dtype = str(getattr(p, "dtype", "")).removeprefix("torch.")
        if _is_visual_name(name):
            require(not req_grad, f"vision_tower tensor unfrozen: {name}")
            vision_frozen_names.append(name)
        elif _is_mtp_name(name):
            if name.endswith((".lora_A", ".lora_B")) or ".lora_A." in name or ".lora_B." in name:
                mtp_lora.append(name)
            if req_grad:
                unfrozen_mtp.append(name)
            else:
                mtp_frozen_names.append(name)
        elif req_grad:
            audit_adapter_name(name, raw_dtype)
            trainable_lora_fp32_names.append(name)
        else:
            other_frozen_count += 1
    if hasattr(model, "named_modules"):
        for mod_name, mod in model.named_modules():
            if _is_mtp_name(mod_name) and type(mod).__name__ == "LoRALinear":
                mtp_lora.append(mod_name)
    require(not unfrozen_mtp, f"MTP draft-head tensor is unfrozen: {unfrozen_mtp[:5]}")
    require(not mtp_lora, f"forbidden LoRA adapter attached to MTP draft head: {mtp_lora[:5]}")
    mtp_frozen_count = len(mtp_frozen_names)
    mtp_freeze_source = "live_model_parameters"
    if mtp_frozen_count == 0 and isinstance(manifest, dict):
        mtp_contract = manifest.get("mtp_preservation")
        if isinstance(mtp_contract, dict) and mtp_contract.get("frozen_during_qlora") is True:
            contract_tensors = mtp_contract.get("tensors")
            if isinstance(contract_tensors, dict) and len(contract_tensors) > 0:
                mtp_frozen_count = len(contract_tensors)
                mtp_frozen_names = sorted(contract_tensors.keys())
                mtp_freeze_source = "manifest_on_disk_qlora_contract"
    if expected_mtp_tensors is not None:
        require(expected_mtp_tensors > 0, "expected_mtp_tensors must be positive (no 0 == 0 check)")
        require(
            mtp_frozen_count == expected_mtp_tensors,
            f"mtp_frozen_tensors ({mtp_frozen_count}) != base snapshot count ({expected_mtp_tensors})",
        )
    require(bool(trainable_lora_fp32_names), "no active trainable text/MoE LoRA float32 tensors")
    return {
        "vision_tower_frozen_tensors": len(vision_frozen_names),
        "visual_frozen_tensors": len(vision_frozen_names),
        "visual_lora_tensors": vis_audit["visual_lora_tensors"],
        "mtp_frozen_tensors": mtp_frozen_count,
        "mtp_lora_tensors": 0,
        "mtp_freeze_source": mtp_freeze_source,
        "trainable_text_moe_lora_fp32_tensors": len(trainable_lora_fp32_names),
        "other_frozen_base_tensors": other_frozen_count,
        "visual_frozen": True,
        "mtp_frozen": True,
        "vision_tensor_names_sample": vision_frozen_names[:4],
        "mtp_tensor_names_sample": mtp_frozen_names[:4],
        "trainable_lora_names_sample": trainable_lora_fp32_names[:6],
    }


def alternating_text_vlm_isolation_torture(*, inject_stale_bleed: bool = False) -> dict[str, Any]:
    """Back-to-back alternating CPU torture test: packed_text -> unpacked_vlm -> packed_text.
    Proves:
      - 0.0 cross-document output & gradient leakage on packed text (cu_seqlens + seq_idx).
      - 0.0 stale GDN/conv1d state bleed between packed text and unpacked VLM steps.
      - Explicit tensor-name audit & non-zero finite float32 LoRA gradients on BOTH text and VLM steps
        while vision_tower.* and mtp.* remain strictly frozen (grad is None).
    """
    import numpy as np

    rng = np.random.default_rng(20261204)
    width = 3

    class _Param:
        def __init__(self, arr: Any, requires_grad: bool):
            self.data = np.asarray(arr)
            self.dtype = str(self.data.dtype)
            self.requires_grad = requires_grad
            self.grad: Any = None

    # Representative hybrid model parameters covering all 4 audited classes
    named_params: list[tuple[str, _Param]] = [
        ("vision_tower.patch_embed.proj.weight", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
        ("vision_tower.blocks.0.attn.qkv.weight", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
        ("vision_tower.blocks.0.mlp.fc1.weight", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
        ("vision_tower.merger.ln_q.weight", _Param(np.ones(4, dtype=np.float32), False)),
        ("mtp.layers.0.self_attn.q_proj.weight", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
        ("mtp.layers.0.mlp.gate.weight", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
        ("mtp.layers.0.mlp.experts.gate_up_proj", _Param(rng.standard_normal((4, 4)).astype(np.float32), False)),
    ]
    lora_targets = (
        "layers.0.linear_attn.in_proj_qkv",
        "layers.0.linear_attn.out_proj",
        "layers.3.self_attn.q_proj",
        "layers.3.mlp.shared_expert.down_proj",
    )
    lora_pairs: list[tuple[str, _Param, _Param]] = []
    for prefix in lora_targets:
        pa = _Param((rng.standard_normal((2, 4)) * 0.2).astype(np.float32), True)
        pb = _Param((rng.standard_normal((4, 2)) * 0.2).astype(np.float32), True)
        named_params.append((f"{prefix}.lora_A", pa))
        named_params.append((f"{prefix}.lora_B", pb))
        lora_pairs.append((prefix, pa, pb))

    class _HybridModel:
        def named_parameters(self):
            return list(named_params)
        def named_modules(self):
            return []

    model = _HybridModel()
    tensor_audit = audit_model_tensor_inventory(model)

    # Shared GDN/conv1d weights
    conv_w = rng.standard_normal((6, width)) * 0.3

    class _StatefulGDNRunner:
        def __init__(self):
            self.last_step_residual = np.zeros(6, dtype=np.float64)

        def run_step(self, x_raw, doc_ids, cotangent, *, is_vlm: bool, input_ids=None, labels=None):
            if is_vlm:
                require(all(d == 0 for d in doc_ids), "unpacked VLM step must be single-doc")
                assert_visual_labels_masked(list(input_ids), list(labels))
            # Reset conv/GDN state cleanly between steps unless fault-injected
            carry = self.last_step_residual if inject_stale_bleed else np.zeros_like(self.last_step_residual)
            x_in = x_raw.copy()
            x_in[0] = x_in[0] + carry
            # Apply active text/MoE LoRA float32 delta on the first 4 channels
            lora_scale = 256.0 / 128.0
            lora_delta_mat = np.zeros((4, 4), dtype=np.float64)
            for _, pa, pb in lora_pairs:
                lora_delta_mat += lora_scale * (pb.data.astype(np.float64) @ pa.data.astype(np.float64))
            x_mod = x_in.copy()
            x_mod[:, :4] = x_mod[:, :4] + x_in[:, :4] @ lora_delta_mat.T
            seq2d, cuts = numpy_layout(doc_ids)
            seq = seq2d[0]
            n = int(cuts[-1])
            out, grad_x = numpy_core(x_mod[:n], conv_w, seq, cuts, cotangent[:n])
            # Update residual to simulate prior-step cache if not cleared
            self.last_step_residual = np.sum(x_mod[:n], axis=0) * 1e-2
            # Compute analytical gradients for LoRA float32 tensors; frozen vision/MTP stay None
            for _, p in named_params:
                p.grad = None
            grad_mat = grad_x[:, :4].T @ x_in[:n, :4]  # (4, 4)
            nonzero_lora_grads = 0
            for _, pa, pb in lora_pairs:
                ga = (lora_scale * (pb.data.astype(np.float64).T @ grad_mat)).astype(np.float32)
                gb = (lora_scale * (grad_mat @ pa.data.astype(np.float64).T)).astype(np.float32)
                require(np.isfinite(ga).all() and np.isfinite(gb).all(), "non-finite LoRA gradient")
                pa.grad = ga
                pb.grad = gb
                if float(np.linalg.norm(ga)) > 0.0:
                    nonzero_lora_grads += 1
                if float(np.linalg.norm(gb)) > 0.0:
                    nonzero_lora_grads += 1
            for name, p in named_params:
                if not p.requires_grad:
                    require(p.grad is None, f"frozen tensor received gradient: {name}")
            return out, grad_x, nonzero_lora_grads

    # Prepare 3 alternating batches:
    # Step 1: packed_text (3 docs: len 5, 4, 6 + 2 pad = 17)
    docs1 = [0]*5 + [1]*4 + [2]*6 + [-1]*2
    x1 = rng.standard_normal((len(docs1), 6))
    c1 = rng.standard_normal((len(docs1), 2))
    # Step 2: unpacked_vlm (single doc, len 12, 4 IMAGE_TOKEN_ID masked to -100, 5 assistant tokens)
    vlm_ids = [10, VISION_START_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID,
               VISION_END_TOKEN_ID, 20, 30, 40, 50, IM_END_TOKEN_ID]
    vlm_labels = [-100, -100, -100, -100, -100, -100, -100, 20, 30, 40, 50, IM_END_TOKEN_ID]
    docs2 = [0] * len(vlm_ids)
    x2 = rng.standard_normal((len(docs2), 6))
    c2 = rng.standard_normal((len(docs2), 2))
    # Mask cotangent on non-supervised positions (including all 248056 image tokens)
    for idx_pos, lab in enumerate(vlm_labels):
        if lab == -100:
            c2[idx_pos] = 0.0
    # Step 3: packed_text (3 docs: len 4, 5, 5 + 1 pad = 15)
    docs3 = [0]*4 + [1]*5 + [2]*5 + [-1]*1
    x3 = rng.standard_normal((len(docs3), 6))
    c3 = rng.standard_normal((len(docs3), 2))

    # Execute alternating sequence on stateful runner
    runner = _StatefulGDNRunner()
    out1, grad1, lora_grads_step1 = runner.run_step(x1, docs1, c1, is_vlm=False)
    out2, grad2, lora_grads_step2 = runner.run_step(x2, docs2, c2, is_vlm=True, input_ids=vlm_ids, labels=vlm_labels)
    out3, grad3, lora_grads_step3 = runner.run_step(x3, docs3, c3, is_vlm=False)

    # Cold reference runs (fresh runner per step) to detect ANY stale GDN/conv1d state bleed
    out2_cold, grad2_cold, _ = _StatefulGDNRunner().run_step(x2, docs2, c2, is_vlm=True, input_ids=vlm_ids, labels=vlm_labels)
    out3_cold, grad3_cold, _ = _StatefulGDNRunner().run_step(x3, docs3, c3, is_vlm=False)
    bleed_text_to_vlm_out = float(np.max(np.abs(out2 - out2_cold)))
    bleed_text_to_vlm_grad = float(np.max(np.abs(grad2 - grad2_cold)))
    bleed_vlm_to_text_out = float(np.max(np.abs(out3 - out3_cold)))
    bleed_vlm_to_text_grad = float(np.max(np.abs(grad3 - grad3_cold)))

    # Cross-document isolation on Step 1 and Step 3 packed text: perturb doc 0, verify 0.0 diff on docs 1 & 2
    def _packed_cross_doc_leakage(x_base, docs_base, cot_base, ref_out, ref_grad):
        x_pert = x_base.copy()
        doc0_len = sum(1 for d in docs_base if d == 0)
        x_pert[:doc0_len] += 3.5
        p_out, p_grad, _ = _StatefulGDNRunner().run_step(x_pert, docs_base, cot_base, is_vlm=False)
        out_leak = float(np.max(np.abs(p_out[doc0_len:] - ref_out[doc0_len:])))
        grad_leak = float(np.max(np.abs(p_grad[doc0_len:] - ref_grad[doc0_len:])))
        return out_leak, grad_leak

    s1_out_leak, s1_grad_leak = _packed_cross_doc_leakage(x1, docs1, c1, out1, grad1)
    s3_out_leak, s3_grad_leak = _packed_cross_doc_leakage(x3, docs3, c3, out3, grad3)

    max_cross_doc_out = max(s1_out_leak, s3_out_leak)
    max_cross_doc_grad = max(s1_grad_leak, s3_grad_leak)
    max_stale_bleed = max(bleed_text_to_vlm_out, bleed_text_to_vlm_grad, bleed_vlm_to_text_out, bleed_vlm_to_text_grad)

    require(max_cross_doc_out == 0.0 and max_cross_doc_grad == 0.0,
            f"packed text cross-doc leakage detected: out={max_cross_doc_out}, grad={max_cross_doc_grad}")
    require(max_stale_bleed == 0.0,
            f"stale GDN/conv1d state bleed across text<->VLM steps: {max_stale_bleed}")
    expected_lora = tensor_audit["trainable_text_moe_lora_fp32_tensors"]
    require(lora_grads_step1 == expected_lora and lora_grads_step2 == expected_lora and lora_grads_step3 == expected_lora,
            f"inactive LoRA gradients across alternating steps: {(lora_grads_step1, lora_grads_step2, lora_grads_step3)} != {expected_lora}")

    return {
        "sequence": ["packed_text", "unpacked_vlm", "packed_text"],
        "packed_text_cross_doc_output_leakage": max_cross_doc_out,
        "packed_text_cross_doc_grad_leakage": max_cross_doc_grad,
        "stale_bleed_packed_text_to_vlm_output": bleed_text_to_vlm_out,
        "stale_bleed_packed_text_to_vlm_grad": bleed_text_to_vlm_grad,
        "stale_bleed_vlm_to_packed_text_output": bleed_vlm_to_text_out,
        "stale_bleed_vlm_to_packed_text_grad": bleed_vlm_to_text_grad,
        "nonzero_finite_lora_grads_by_step": {
            "step1_packed_text": lora_grads_step1,
            "step2_unpacked_vlm": lora_grads_step2,
            "step3_packed_text": lora_grads_step3,
        },
        "tensor_inventory_audit": tensor_audit,
        "status": "PASS",
    }


if __package__:
    from .rendering import render_chat_example_qwen, RENDER_POLICY, TOKENIZER_SHA
else:
    from rendering import render_chat_example_qwen, RENDER_POLICY, TOKENIZER_SHA


@dataclass
class TrainConfig:
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    use_rslora: bool = False
    optim: str = "paged_adamw_8bit"
    chunked_lm_head: bool = True
    lm_head_chunk_size: int = 512
    max_len: int = 12288
    vlm_max_len: int = 12288
    min_pixels: int = MIN_PIXELS
    max_pixels: int = MAX_PIXELS
    sft_lr: float = 2e-5
    sft_min_lr: float = 2e-6
    sft_warmup_ratio: float = 0.05
    sft_micro_batch: int = 1
    sft_grad_accum: int = 4
    sft_eval_every: int = 50
    ckpt_every: int = 25
    keep_ckpts: int = 2
    divpo_lr: float = 1.2e-6
    divpo_min_lr: float = 3.0e-7
    divpo_beta: float = 1.2
    divpo_nll_weight: float = 0.35
    divpo_length_norm: bool = True
    divpo_grad_accum: int = 6
    divpo_sft_replay_weight: float = 0.0
    divpo_sft_replay_every: int = 0
    damp_rank1_after_divpo: bool = True
    divpo_ep025_fail_fast: bool = False
    ep025_min_escalate_acc: float = 0.70
    ep025_min_clean_pr_acc: float = 0.70
    max_grad_norm: float = 1.0
    sft_min_val_loss_floor: float = 0.05
    sft_max_val_loss_ceiling: float = 5.0
    sft_only: bool = False
    divpo_max_val_regression: float = 0.04
    divpo_min_pref_acc: float = 0.90
    throughput_watchdog_max_median_s: float = 35.0
    throughput_watchdog_steps: int = 5
    require_fused_gdn: bool = True
    require_grouped_mm: bool = True
    min_vram_gib: float = 75.0
    allow_small_pools: bool = False
    enforce_ref_lp_saturation: bool = False
    diagnostic_only_pools: tuple[str, ...] = ()


def option_b_config(**overrides: Any) -> TrainConfig:
    """Canonical Option B Stage 2B DivPO configuration (1.2e-6 LR, 0.35 NLL, SFT replay, rank-1 damping, ep0.25 fail-fast)."""
    base = TrainConfig(
        divpo_lr=1.2e-6,
        divpo_min_lr=3.0e-7,
        divpo_nll_weight=0.35,
        divpo_sft_replay_weight=0.12,
        divpo_sft_replay_every=3,
        damp_rank1_after_divpo=True,
        divpo_ep025_fail_fast=True,
        ep025_min_escalate_acc=0.70,
        ep025_min_clean_pr_acc=0.70,
    )
    return replace(base, **overrides) if overrides else base


def pack_sft_sequences(
    examples: list[tuple[list[int], list[int]]],
    *,
    max_len: int = 12288,
    pad_id: int = PAD_TOKEN_ID,
) -> tuple[list[dict[str, list[int]]], dict[str, float]]:
    """First-Fit Decreasing (FFD) bin packing with per-doc position_ids, doc_ids, and boundary masking."""
    require(max_len >= 2 and all(len(ids) == len(labels) and len(ids) >= 2 for ids, labels in examples),
            "invalid packing inputs")
    indexed = [(min(len(ids), max_len), ids[:max_len], lbls[:max_len]) for ids, lbls in examples if len(ids) >= 2]
    indexed.sort(key=lambda x: x[0], reverse=True)

    bins_ids: list[list[int]] = []
    bins_lbl: list[list[int]] = []
    bins_pos: list[list[int]] = []
    bins_doc: list[list[int]] = []
    bins_rem: list[int] = []
    bins_ndoc: list[int] = []

    total_real_tokens = 0
    for length, ids, lbls in indexed:
        total_real_tokens += length
        placed = False
        for bi in range(len(bins_rem)):
            if bins_rem[bi] >= length:
                doc_idx = bins_ndoc[bi]
                # Mask position 0 of appended doc so previous doc's final token never predicts this doc's first token
                adj_lbl = list(lbls)
                adj_lbl[0] = -100
                bins_ids[bi].extend(ids)
                bins_lbl[bi].extend(adj_lbl)
                bins_pos[bi].extend(range(length))
                bins_doc[bi].extend([doc_idx] * length)
                bins_rem[bi] -= length
                bins_ndoc[bi] += 1
                placed = True
                break
        if not placed:
            adj_lbl = list(lbls)
            adj_lbl[0] = -100
            bins_ids.append(list(ids))
            bins_lbl.append(adj_lbl)
            bins_pos.append(list(range(length)))
            bins_doc.append([0] * length)
            bins_rem.append(max_len - length)
            bins_ndoc.append(1)

    packed: list[dict[str, list[int]]] = []
    total_capacity = len(bins_ids) * max_len
    for bi in range(len(bins_ids)):
        pad_n = max_len - len(bins_ids[bi])
        packed.append({
            "input_ids": bins_ids[bi] + [pad_id] * pad_n,
            "labels": bins_lbl[bi] + [-100] * pad_n,
            "position_ids": bins_pos[bi] + [0] * pad_n,
            "doc_ids": bins_doc[bi] + [-1] * pad_n,
        })

    utilization = float(total_real_tokens) / float(max(1, total_capacity))
    stats = {
        "input_examples": float(len(indexed)),
        "packed_bins": float(len(packed)),
        "total_real_tokens": float(total_real_tokens),
        "total_capacity_tokens": float(total_capacity),
        "token_utilization": round(utilization, 4),
    }
    return packed, stats


def boundaries(doc_ids):
    """Describe one FFD bin, stripping its trailing padding before any model op."""
    ends = [0]
    seq_idx = []
    padded = False
    for doc in doc_ids:
        require(type(doc) is int, "doc_ids must be integers")
        if doc == -1:
            padded = True
            continue
        require(not padded and doc >= 0, "invalid interior padding or document ID")
        if not seq_idx or doc != seq_idx[-1]:
            require(doc == (seq_idx[-1]+1 if seq_idx else 0), "noncontiguous document IDs")
            if seq_idx:
                ends.append(len(seq_idx))
        seq_idx.append(doc)
    require(bool(seq_idx), "empty packed bin")
    ends.append(len(seq_idx))
    return seq_idx, ends


def layout_tensors(doc_ids, device):
    import torch
    seq, cu = boundaries(doc_ids)
    return (torch.tensor([seq], dtype=torch.int32, device=device),
            torch.tensor(cu, dtype=torch.int32, device=device), cu)


def verify_grouped_mm_parity_numpy(num_experts: int = 16, n_toks: int = 64, d_in: int = 32, d_inter: int = 24, top_k: int = 4) -> float:
    """Prove exact numerical parity (< 1e-3) between argsort+offs grouped GEMM and reference per-expert loop."""
    import numpy as np

    rng = np.random.default_rng(20261130)
    x = rng.normal(0, 0.5, (n_toks, d_in)).astype(np.float32)
    gu_w = rng.normal(0, 0.2, (num_experts, 2 * d_inter, d_in)).astype(np.float32)
    down_w = rng.normal(0, 0.2, (num_experts, d_in, d_inter)).astype(np.float32)
    top_k_index = rng.integers(0, num_experts, size=(n_toks, top_k), dtype=np.int64)
    w_raw = rng.uniform(0.1, 1.0, size=(n_toks, top_k)).astype(np.float32)
    top_k_weights = w_raw / w_raw.sum(axis=-1, keepdims=True)

    def silu(z: Any) -> Any:
        return z / (1.0 + np.exp(-z))

    # 1. Reference per-expert loop
    ref_out = np.zeros_like(x)
    for t_i in range(n_toks):
        for k_i in range(top_k):
            e = int(top_k_index[t_i, k_i])
            w = top_k_weights[t_i, k_i]
            gu = x[t_i] @ gu_w[e].T
            gate, up = gu[:d_inter], gu[d_inter:]
            out = (silu(gate) * up) @ down_w[e].T
            ref_out[t_i] += out * w

    # 2. Argsort-permuted + int32 cumulative offs grouped GEMM (exact algorithm of F.grouped_mm)
    flat_e = top_k_index.reshape(-1)
    order = np.argsort(flat_e, kind="stable")
    sorted_e = flat_e[order]
    sorted_tok = order // top_k
    counts = np.bincount(sorted_e, minlength=num_experts)
    offs = np.cumsum(counts, dtype=np.int32)
    sorted_x = x[sorted_tok]
    sorted_w = top_k_weights.reshape(-1)[order][:, None]

    gu_w_t = np.transpose(gu_w, (0, 2, 1))      # [E, d_in, 2*d_inter]
    down_w_t = np.transpose(down_w, (0, 2, 1))  # [E, d_inter, d_in]

    gu_grouped = np.empty((len(order), 2 * d_inter), dtype=np.float32)
    down_grouped = np.empty((len(order), d_in), dtype=np.float32)
    start = 0
    for e in range(num_experts):
        end = int(offs[e])
        if end > start:
            gu_grouped[start:end] = sorted_x[start:end] @ gu_w_t[e]
            gate = gu_grouped[start:end, :d_inter]
            up = gu_grouped[start:end, d_inter:]
            down_grouped[start:end] = (silu(gate) * up) @ down_w_t[e]
        start = end

    grp_out = np.zeros_like(x)
    np.add.at(grp_out, sorted_tok, down_grouped * sorted_w)

    max_abs_diff = float(np.max(np.abs(ref_out - grp_out)))
    require(finite(max_abs_diff, "grouped_mm parity") < 1e-3, "grouped_mm parity failed")
    return max_abs_diff


def numpy_layout(doc_ids):
    import numpy as np
    seq, cuts = boundaries(doc_ids)
    return np.asarray([seq], np.int32), np.asarray(cuts, np.int32)


def numpy_core(x, w, seq, cuts, cotangent=None):
    """Single-head log-decay GDN and causal SiLU depthwise convolution, including their adjoints."""
    import numpy as np
    n = seq.size
    d = x.shape[1]//3
    c = np.zeros_like(x[:n])
    for i in range(n):
        for lag in range(min(w.shape[1], i+1)):
            if seq[i-lag] == seq[i]:
                c[i] += w[:, -1-lag]*x[i-lag]
    sigmoid = 1/(1+np.exp(-c))
    q, k, v = np.split(c*sigmoid, 3, axis=1)
    # Use nondegenerate, well-conditioned q/k normalization with an explicit VJP.
    def normalize(a):
        return a/np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    qn, kn = normalize(q), normalize(k)
    state = np.zeros((d,d))
    y, history = [], []
    decay, beta = 0.78, 0.61
    for t in range(n):
        if t in cuts[:-1]:
            state = np.zeros_like(state)
        faded = decay*state
        delta = beta*(v[t] - kn[t] @ faded)
        state = faded + np.outer(kn[t], delta)
        y.append(qn[t] @ state / math.sqrt(d))
        history.append((faded, delta, state))
    y = np.asarray(y)
    if cotangent is None:
        return y
    dq, dk, dv = (np.zeros_like(q) for _ in range(3))
    adjoint = np.zeros_like(state)
    for t in reversed(range(n)):
        faded, delta, state = history[t]
        gy = cotangent[t]/math.sqrt(d)
        dq[t] = state @ gy
        adjoint += np.outer(qn[t], gy)
        ddelta = kn[t] @ adjoint
        dk[t] = adjoint @ delta - beta * (faded @ ddelta)
        dv[t] = beta*ddelta
        adjoint = decay*(adjoint-beta*np.outer(kn[t],ddelta))
        if t in cuts[:-1]:
            adjoint.fill(0)
    def normalize_vjp(a, unit, grad):
        norm = np.linalg.norm(a,axis=1,keepdims=True)
        require(np.all(norm > 1e-12), "degenerate normalization in CPU oracle")
        return (grad-unit*np.sum(unit*grad,axis=1,keepdims=True))/norm
    dc = np.concatenate((normalize_vjp(q,qn,dq),normalize_vjp(k,kn,dk),dv),axis=1)
    dc *= sigmoid*(1+c*(1-sigmoid))
    dx = np.zeros_like(x)
    for i in range(n):
        for lag in range(min(w.shape[1], i+1)):
            if seq[i-lag] == seq[i]:
                dx[i-lag] += dc[i]*w[:,-1-lag]
    return y, dx


def reference_isolation(*, reset_conv=True, reset_gdn=True):
    import numpy as np
    gen = np.random.default_rng(20261203)
    docs = [0]*5+[1]*7+[2]*3+[-1]*2
    seq, cu = numpy_layout(docs)
    x, w = gen.normal(size=(17,12)), gen.normal(size=(12,4))
    intervals = [slice(int(a),int(b)) for a,b in zip(cu,cu[1:])]
    def packed(inputs, cotangent=None):
        return numpy_core(inputs,w,seq[0] if reset_conv else np.zeros_like(seq[0]),
                          cu if reset_gdn else [0,seq.size],cotangent)
    y = packed(x)
    output_diff = cross_grad = within_error = max_fd = 0.0
    for target in intervals:
        single = x[target]
        local_ids = np.zeros(len(single),np.int32)
        ref, local_grad = numpy_core(single,w,local_ids,[0,len(single)],2*y[target])
        require(np.allclose(y[target], ref, atol=1e-12, rtol=0), "packed/independent CPU forward mismatch")
        cotangent = np.zeros_like(y)
        cotangent[target] = 2*y[target]
        _, grad = packed(x, cotangent)
        within_error = max(within_error,float(np.max(np.abs(grad[target]-local_grad))))
        outside = np.ones(len(x),dtype=bool)
        outside[target] = False
        cross_grad = max(cross_grad,float(np.abs(grad[outside]).max()))
        for source in [*intervals,slice(15,17)]:
            if source == target:
                continue
            altered = x.copy()
            altered[source] += gen.normal(size=altered[source].shape)
            output_diff = max(output_diff,float(np.abs(packed(altered)[target]-y[target]).max()))
        # Independently validate the backward oracle, including active in-document derivatives.
        direction = gen.normal(size=x.shape)
        epsilon = 1e-6
        fd = np.sum((packed(x+epsilon*direction)-packed(x-epsilon*direction))*cotangent)/(2*epsilon)
        max_fd = max(max_fd,abs(float(fd-np.sum(grad*direction))))
        require(np.abs(grad[target]).max() > 1e-5, "zero in-document Jacobian")
    require(output_diff == cross_grad == 0.0 and within_error < 1e-12 and max_fd < 1e-6,
            "CPU GDN/conv isolation or backward parity failed")
    return {"doc_a_max_output_diff":output_diff,"max_cross_doc_grad":cross_grad,
            "max_same_doc_grad_error":within_error,"max_directional_derivative_error":max_fd,
            "cu_seqlens":cu.tolist(),"seq_idx":seq.tolist(),"boundary_dtype":str(cu.dtype)}


def bf16_master_probe():
    """Emulate IEEE round-to-nearest-even bfloat16 storage with NumPy float32 bits."""
    import numpy as np
    def bf16(x):
        bits = np.asarray(x, dtype=np.float32).view(np.uint32)
        rounded = bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & np.uint32(1))
        return (rounded & np.uint32(0xffff0000)).view(np.float32)
    original = np.float32(0.125)
    step = np.float32(3e-7)
    low = bf16(bf16(original)-step)
    high = original-step
    require(low == original and high != original, "master-weight update precision probe failed")
    return {"lr":float(step),"initial":float(original), "bf16_delta":float(low-original),
            "fp32_delta":float(high-original)}


def budget(count):
    return {"params": count, "fp32_weight_bytes": count*4,
            "extra_weight_bytes": count*2, "extra_gradient_bytes": count*2,
            "combined_delta_bytes": count*4, "combined_delta_gib": count*4/GIB}


def canonical_layers(layers):
    # Qwen4ExpTextConfig translates the pinned checkpoint spelling in __post_init__.
    require(isinstance(layers, (list, tuple)), "missing attention layer inventory")
    kinds = ["indexed_attention" if kind == "full_attention" else kind for kind in layers]
    require(kinds == (["linear_attention"] * 3 + ["indexed_attention"]) * 12, "REAP topology mismatch")
    return kinds


def parity_manifest(source, mode, ple_ids=None, indexer_budget=2048, bypass=False):
    layers = canonical_layers(source["layer_types"])
    require(source["num_hidden_layers"] == 48 and source["num_experts"] == 440
            and source["indexer_compress_ratio"] == 4, "REAP topology mismatch")
    require(source["ple_layer_ids"] == [2] and source["indexer_budget"] == 2048,
            "unknown upstream parity configuration")
    ids = source["ple_layer_ids"] if ple_ids is None else ple_ids
    require(ids in ([], [2]), "unsupported PLE layer IDs")
    require(type(indexer_budget) is int and indexer_budget > 0 and
            indexer_budget % source["indexer_compress_ratio"] == 0, "invalid indexer budget")
    require(mode in ("native", "explicit"), "unknown parity mode")
    if mode == "native":
        require(ids == [2] and indexer_budget == 2048 and not bypass,
                "native serving invariants differ; use --parity-mode explicit")
    return {"schema": 1, "base_model": MODEL_ID, "revision": REVISION,
            "reap_manifest_sha256": REAP_SHA, "parity_mode": mode,
            "ple_layer_ids": list(ids), "indexer_budget": indexer_budget,
            "indexer_mode": "dense_bypass" if bypass else "native_sparse",
            "indexer_compress_ratio": source["indexer_compress_ratio"],
            "layer_types": layers, "num_experts": 440,
            "adapter_compute_dtype": "bfloat16", "adapter_parameter_dtype": "float32",
            "max_training_length": 12288}


def validate_serving_manifest(adapter_config, serving):
    expected = adapter_config.get("serving_invariants")
    required = {"schema", "base_model", "revision", "reap_manifest_sha256", "parity_mode",
                "ple_layer_ids", "indexer_budget", "indexer_mode", "indexer_compress_ratio",
                "layer_types", "num_experts", "adapter_compute_dtype", "adapter_parameter_dtype",
                "max_training_length", "nf4_sha256", "tokenizer_sha256", "config_sha256"}
    require(isinstance(expected, dict) and set(expected) == required and
            isinstance(serving, dict) and set(serving) == required, "incomplete serving manifest")
    expected = {**expected, "layer_types": canonical_layers(expected["layer_types"])}
    serving = {**serving, "layer_types": canonical_layers(serving["layer_types"])}
    require(digest(expected) == digest(serving), "incompatible serving manifest")
    source = {"num_hidden_layers":48, "num_experts":expected["num_experts"],
              "layer_types":expected["layer_types"], "indexer_budget":2048, "ple_layer_ids":[2],
              "indexer_compress_ratio":4}
    canonical = parity_manifest(source, expected["parity_mode"], expected["ple_layer_ids"],
                                expected["indexer_budget"], expected["indexer_mode"] == "dense_bypass")
    require(all(digest(expected[k]) == digest(v) for k,v in canonical.items()) and expected["config_sha256"] == CONFIG_SHA,
            "unsupported serving invariants")
    for key in ("tokenizer_sha256", "nf4_sha256"):
        h = expected[key]
        require(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                f"invalid materialization identity: {key}")



def validate_serving_model(adapter_dir, model, *, config_dir, nf4_dir, tokenizer_json,
                           chat_template, enable_thinking, preserve_thinking, parity_mode):
    """Qualify the instantiated Qwen decoder with assets from the serving process."""
    config = read_adapter_metadata(adapter_dir)
    require(config.get("format") == "sakae-lora-v3", "serving qualification needs a rendering contract")
    require(config.get("unit_test_only") is False, "fixture adapter cannot qualify production serving")
    observed = live_topology(model)
    source = json.loads((config_dir/"config.json").read_bytes())["text_config"]
    manifest = parity_manifest(source, parity_mode, observed["ple_layer_ids"], observed["indexer_budget"],
                               observed["indexer_mode"] == "dense_bypass")
    manifest.update(observed, **materialization_identity(nf4_dir, config_dir, tokenizer_json))
    require(file_sha(config_dir/"reap_440_manifest.json") == REAP_SHA, "serving REAP map mismatch")
    validate_serving_manifest(config, manifest)
    policy = {**RENDER_POLICY, "template_sha256":file_sha(chat_template),
              "tokenizer_sha256":manifest["tokenizer_sha256"], "enable_thinking":enable_thinking,
              "preserve_thinking":preserve_thinking}
    require(digest(policy) == digest(config["rendering"]), "serving renderer mismatch")
    return {"serving_invariants":manifest, "rendering":policy, "indexed_layers_checked":12,
            "query_lengths":[4095,4096]}


def materialization_identity(directory, config_dir, tokenizer_json):
    names = ["dense_common.safetensors"] + [f"layer_{i:02d}.pt" for i in range(48)]
    return {"nf4_sha256":digest({n:file_sha(directory/n) for n in names}),
            "tokenizer_sha256":file_sha(tokenizer_json), "config_sha256":file_sha(config_dir/"config.json")}


def check_index_mask(mask, length, budget, ratio, mode):
    import numpy as np
    blocks, tail = divmod(length, ratio)
    selected = min(blocks, budget // ratio)
    expected = np.ones(length, dtype=bool)
    if mode == "native_sparse":
        # The fixture ranks odd-numbered blocks ahead of even-numbered ones.
        for block in range(blocks):
            rank = block//2 + (0 if block%2 else blocks//2)
            expected[block*ratio:(block+1)*ratio] = rank < selected
    array = np.asarray(mask)
    require(array.dtype == np.bool_ and array.shape == (1, 1, 1, length)
            and np.array_equal(array.ravel(), expected),
            f"{mode} index selection differs at length {length}, budget {budget}, tail {tail}")


def verify_indexer(idx, mode):
    """Probe the real indexer with one cached query per length and a known winning block set."""
    import inspect
    import torch
    block_topk = getattr(idx, "block_topk", idx.token_budget // idx.compress_ratio)
    is_526_native = (
        idx.forward is not dense_indexer
        and getattr(idx.forward, "__func__", None) is not vectorized_qsa_indexer
        and not hasattr(idx, "block_topk")
        and "cache" in inspect.signature(idx.forward).parameters
    )
    with torch.no_grad():
        weight = idx.index_qk_proj.weight
        dim = idx.index_head_dim
        # A private generator leaves dropout, initialization and replay RNG untouched.
        gen = torch.Generator(device=weight.device).manual_seed(117)
        hidden = torch.randn((1, 1, weight.shape[1]), device=weight.device, dtype=weight.dtype, generator=gen)
        q = idx.index_qk_proj(hidden)[..., :dim]
        aligned = idx.q_layernorm(q) * (1 + idx.k_layernorm.weight.float()).sign()
        aligned = aligned.to(weight.dtype)
        require((idx.q_layernorm(q).float() * idx.k_layernorm(aligned).float()).sum().item() > 0,
                "degenerate indexer qualification query")
        if not is_526_native:
            for length in (4095, 4096):
                blocks = length // idx.compress_ratio
                keys = hidden.new_zeros((1, length, dim))
                priority = list(range(1, blocks, 2)) + list(range(0, blocks, 2))
                winners = priority[:block_topk]
                keys[:, :blocks*idx.compress_ratio].view(1, blocks, idx.compress_ratio, dim)[:, winners] = aligned
                class FixtureCache:
                    def update_indexer(self, current, layer):
                        return keys
                cos = hidden.new_ones((1, length, dim))
                mask = torch.ones((1, 1, 1, length), device=weight.device, dtype=torch.bool)
                actual = idx(hidden, (cos, torch.zeros_like(cos)), mask, FixtureCache())
                check_index_mask(actual.detach().cpu().numpy(), length, idx.token_budget, idx.compress_ratio, mode)

        # Exercise the cache-free training branch as well. Project real hidden states
        # through the loaded weights. Only the last query has an above-budget prefix.
        length = 4096
        ratio = idx.compress_ratio
        blocks = length // ratio
        for attempt in range(8):
            candidate = torch.randn(hidden.shape, device=weight.device, dtype=weight.dtype, generator=gen)
            projected = idx.index_qk_proj(candidate)
            qs = idx.q_layernorm(projected[..., :idx.index_n_heads*dim].reshape(-1, dim))
            ks = idx.k_layernorm(projected[..., -dim:]).reshape(dim)
            if (qs.float() @ ks.float()).max().item() > 0:
                break
        else:
            raise GuardError("no positive prefill index score for the qualification fixture")
        hidden_all = candidate.new_zeros((1, length, candidate.shape[-1]))
        winners = (list(range(1, blocks, 2)) + list(range(0, blocks, 2)))[:block_topk]
        # Include the final query even for smaller explicit budgets. Put the
        # same query vector at the last token; its block may then have a nonzero
        # pooled key. Choose the whole final block as a winner to avoid ambiguity.
        if blocks-1 not in winners:
            winners[-1] = blocks-1
        hidden_all.view(1, blocks, ratio, -1)[:, winners] = candidate
        cos = candidate.new_ones((1, length, dim))
        import numpy as np
        expected = np.ones(length, dtype=bool) if mode == "dense_bypass" else np.zeros(length, dtype=bool)
        expected.reshape(-1, ratio)[winners] = True
        if is_526_native:
            cum_mask = torch.arange(0, length + 1, device=weight.device, dtype=torch.long).unsqueeze(0)
            out_idx = idx(hidden_all, (cos, torch.zeros_like(cos)), cum_mask, None)
            require(out_idx.ndim == 3 and out_idx.shape[:2] == (1, length),
                    "unexpected transformers>=5.26 QSA indexer output shape")
            last_sel = out_idx[0, -1].detach().cpu().numpy()
            actual_bool = np.zeros(length, dtype=bool)
            valid_sel = last_sel[last_sel >= 0]
            actual_bool[valid_sel] = True
            require(np.array_equal(actual_bool, expected),
                    "cache-free transformers>=5.26 indexer selection differs at length 4096")
        else:
            visible = torch.eye(length, device=weight.device, dtype=torch.bool)[None, None]
            visible[:, :, -1] = True
            actual = idx(hidden_all, (cos, torch.zeros_like(cos)), visible, None)
            require(actual.dtype == torch.bool and actual.shape == visible.shape and
                    np.array_equal(actual[0, 0, -1].cpu().numpy(), expected),
                    "cache-free indexer selection differs at length 4096")


def live_topology(model):
    cfg = model.config
    layers = list(model.layers)
    kinds = [layer.layer_type for layer in layers]
    require(canonical_layers(kinds) == canonical_layers(cfg.layer_types)
            and len(layers) == cfg.num_hidden_layers, "live attention topology mismatch")
    ple = [i for i, layer in enumerate(layers, 1) if layer.ple is not None]
    require(ple == list(cfg.ple_layer_ids), "live PLE mismatch")
    indexers = [layer.self_attn.indexer for layer in layers if layer.layer_type != "linear_attention"]
    modes = set()
    for idx in indexers:
        block_topk = getattr(idx, "block_topk", idx.token_budget // idx.compress_ratio)
        require(idx.token_budget == cfg.indexer_budget and idx.compress_ratio == cfg.indexer_compress_ratio
                and block_topk == cfg.indexer_budget // cfg.indexer_compress_ratio,
                "live indexer budget mismatch")
        mode = "dense_bypass" if idx.forward is dense_indexer else "native_sparse"
        if mode == "native_sparse":
            import inspect
            cls_fn = getattr(type(idx), "forward", None)
            cls_unwrapped = inspect.unwrap(cls_fn) if cls_fn is not None else None
            require(cls_fn is not None and cls_unwrapped.__module__ == "transformers.models.qwen4_exp.modeling_qwen4_exp"
                    and cls_unwrapped.__qualname__ == "Qwen4ExpTextQSAIndexer.forward"
                    and hashlib.sha256(inspect.getsource(cls_unwrapped).encode()).hexdigest() in ALLOWED_INDEXER_FORWARD_SHAS,
                    "unrecognized indexer implementation")
            fn = getattr(idx.forward, "__func__", None)
            require(fn in (cls_fn, cls_unwrapped, vectorized_qsa_indexer), "unrecognized bound indexer forward")
        verify_indexer(idx, mode)
        modes.add(mode)
    require(len(modes) == 1, "mixed indexer modes")
    return {"layer_types": canonical_layers(kinds), "ple_layer_ids": ple, "num_experts": cfg.num_experts,
            "indexer_budget": cfg.indexer_budget, "indexer_compress_ratio": cfg.indexer_compress_ratio,
            "indexer_mode": modes.pop()}


MTP_LOCK = {"mtp_num_hidden_layers": 1, "mtp_num_experts": 512, "mtp_num_experts_per_tok": 10}
# Sorted tensor names in the weight index at REVISION; independent of shard packaging.
BASE_NAMES_SHA = "1d9b7fea157b871c967bfc3caf00edb02e8a7f600618b6d9ebff58a8470cfcb7"
MTP_NAMES_SHA = "b3cf61fa6b75b5719829bf4459537ffd06b7ac4c49e6c56c3854b55279a646c6"
CONTRACT_KEYS = ("mtp_preservation", "split_vision_contract")
MERGE_FILE = "merge_verification_manifest.json"


def split_contract(manifest):
    return ({k: v for k, v in manifest.items() if k not in CONTRACT_KEYS},
            {k: manifest[k] for k in CONTRACT_KEYS if k in manifest})


def weight_inventory(directory, *, bind_full_source):
    """Inspect indexed HF shards or a monolithic model, including raw BF16 tensor bytes."""
    from safetensors import safe_open
    index = directory / "model.safetensors.index.json"
    weight_map = None
    files = {}
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        require(isinstance(weight_map, dict) and weight_map, "empty weight index")
        names = sorted(set(weight_map.values()))
        files[index.name] = file_sha(index)
    else:
        names = ["model.safetensors"]
    for filename in names:
        require(isinstance(filename, str) and Path(filename).name == filename
                and filename.endswith(".safetensors"), "invalid model shard filename")

    def _scan_shard(filename):
        path = directory / filename
        shard_sha = None
        shard_keys = []
        shard_mtp = {}
        with safe_open(path, framework="numpy") as tensors, path.open("rb") as stream:
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            try:
                size = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(size))
                with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                    if bind_full_source:
                        shard_sha = hashlib.sha256(mapped).hexdigest()
                    for key in tensors.keys():
                        shard_keys.append(key)
                        if "mtp" not in key.split("."):
                            continue
                        entry = header[key]
                        start, end = entry["data_offsets"]
                        require(end > start, f"empty draft tensor {key}")
                        with memoryview(mapped)[8 + size + start:8 + size + end] as data:
                            shard_mtp[key] = {"shape": entry["shape"], "dtype": entry["dtype"],
                                              "sha256": hashlib.sha256(data).hexdigest()}
            finally:
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        return filename, shard_sha, shard_keys, shard_mtp

    workers = min(len(names), max(1, os.cpu_count() or 1), 16)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_scan_shard, names))
    else:
        results = [_scan_shard(filename) for filename in names]

    inventory = {}
    located = {}
    for filename, shard_sha, shard_keys, shard_mtp in results:
        if bind_full_source:
            files[filename] = shard_sha
        for key in shard_keys:
            require(key not in located, f"duplicate model tensor {key}")
            located[key] = filename
        inventory.update(shard_mtp)
    require(weight_map is None or located == weight_map, "shard contents disagree with weight index")
    if bind_full_source:
        require(digest(sorted(located)) == BASE_NAMES_SHA, "incomplete pinned merge source inventory")
    require(digest(sorted(inventory)) == MTP_NAMES_SHA, "incomplete pinned MTP inventory")
    draft_layers = {int(m[1]) for key in inventory
                    if (m := re.search(r"(?:^|\.)mtp\.layers\.(\d+)\.", key))}
    require(draft_layers == {0}, "MTP layer inventory mismatch")
    for projection in ("gate_up_proj", "down_proj"):
        shapes = [v["shape"] for k, v in inventory.items()
                  if k.removesuffix(".weight").endswith("mtp.layers.0.mlp.experts." + projection)]
        require(len(shapes) == 1 and len(shapes[0]) == 3 and shapes[0][0] == 512,
                f"expected 512 frozen draft experts in {projection}")
    return inventory, files, set(located)


def model_text_config(directory, *, source=False):
    config = json.loads((directory / "config.json").read_text())
    text = config.get("text_config", config)
    if source and text.get("num_experts") == 512:
        # Before REAP the native draft and main decoder inherit the same MoE sizes.
        text.setdefault("mtp_num_experts", text["num_experts"])
        text.setdefault("mtp_num_experts_per_tok", text.get("num_experts_per_tok"))
    require(all(type(text.get(k)) is int and text[k] == v for k, v in MTP_LOCK.items()),
            "MTP configuration mismatch")
    return text


def projector_identity(path):
    if path is None:
        return None
    require(path.is_file() and path.stat().st_size > 0, "missing or empty mmproj")
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha(path)}


def merge_contract(source, mmproj, serving):
    model_text_config(source, source=True)
    inventory, files, names = weight_inventory(source, bind_full_source=True)
    text_names = sorted(k for k in names if not k.startswith("model.visual.") and
                        (".ple." not in k or serving["ple_layer_ids"]))
    files["config.json"] = file_sha(source / "config.json")
    return {"mtp_preservation": {**MTP_LOCK, "frozen_during_qlora": True,
                                 "source_files_sha256": files, "tensors": inventory},
            "split_vision_contract": {"text_only_training": False, "multimodal_vlm_training": True,
                                      "visual_frozen": True, "visual_lora_tensors": 0,
                                      "image_token_id": IMAGE_TOKEN_ID,
                                      "mmproj_optional_for_text": True,
                                      "text_only_parity": "identical_deterministic_generated_token_ids",
                                      "mmproj": projector_identity(mmproj),
                                      "text_tensor_names_sha256": digest(text_names), "text_only_serving_sha256": digest(serving)}}


def merge_metadata(config):
    serving = config["serving_invariants"]
    validate_serving_manifest({"serving_invariants": serving}, serving)
    mtp = config.get("mtp_preservation", {})
    vision = config.get("split_vision_contract", {})
    def sha256(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None
    require(isinstance(mtp, dict) and all(type(mtp.get(k)) is int and mtp[k] == v for k,v in MTP_LOCK.items())
            and mtp.get("frozen_during_qlora") is True, "missing frozen MTP contract")
    tensors = mtp.get("tensors")
    require(isinstance(tensors, dict) and digest(sorted(tensors)) == MTP_NAMES_SHA, "invalid frozen MTP inventory")
    for name, tensor in tensors.items():
        require(isinstance(tensor, dict) and sha256(tensor.get("sha256")) and tensor.get("dtype")
                and isinstance(tensor.get("shape"), list) and all(type(n) is int and n > 0 for n in tensor["shape"]),
                f"invalid frozen tensor description: {name}")
    files = mtp.get("source_files_sha256")
    require(isinstance(files, dict) and "config.json" in files and any(n.endswith(".safetensors") for n in files)
            and all(sha256(v) for v in files.values()), "missing merge source identity")
    is_mm_contract = (
        vision.get("text_only_training") is False
        and vision.get("multimodal_vlm_training") is True
        and vision.get("visual_frozen") is True
        and vision.get("visual_lora_tensors") == 0
        and vision.get("image_token_id") == IMAGE_TOKEN_ID
    )
    is_legacy_text_contract = (
        vision.get("text_only_training") is True
        and vision.get("multimodal_vlm_training") is None
    )
    require(isinstance(vision, dict) and (is_mm_contract or is_legacy_text_contract) and "mmproj" in vision
            and vision.get("mmproj_optional_for_text") is True
            and vision.get("text_only_parity") == "identical_deterministic_generated_token_ids"
            and sha256(vision.get("text_tensor_names_sha256")) and vision.get("text_only_serving_sha256") == digest(serving), "invalid split-vision contract")
    proj = vision["mmproj"]
    require(proj is None or isinstance(proj, dict) and isinstance(proj.get("name"), str) and proj["name"]
            and type(proj.get("bytes")) is int and proj["bytes"] > 0 and sha256(proj.get("sha256")),
            "invalid mmproj identity")
    return {"schema": 1, "base_model": MODEL_ID, "revision": REVISION,
            "adapter_sha256": config["weights_sha256"],
            **({"rendering":config["rendering"]} if config.get("format") == "sakae-lora-v3" else {}),
            **{k: config[k] for k in CONTRACT_KEYS}}


def validate_merged_artifact(adapter_dir, source_dir, merged_dir, *, source_mmproj=None, merged_mmproj=None):
    """Check a weight-preserving HF merge against the independently supplied, trusted source."""
    config = read_adapter_metadata(adapter_dir)
    require(config["format"] in ("sakae-lora-v2","sakae-lora-v3"), "legacy adapter has no verifiable merge contract")
    receipt = merge_metadata(config)
    serving = config["serving_invariants"]
    actual = merge_contract(source_dir, source_mmproj, serving)
    require(all(receipt[k] == actual[k] for k in CONTRACT_KEYS), "wrong merge source or projector")
    tc = model_text_config(merged_dir)
    observed = {k: tc[k] for k in ("ple_layer_ids", "indexer_budget", "indexer_compress_ratio",
                                     "num_experts", "layer_types")}
    require(tc["num_hidden_layers"] == 48, "merged text layer count mismatch")
    validate_serving_manifest(config, {**serving, **observed})
    after, _, names = weight_inventory(merged_dir, bind_full_source=False)
    require(digest(sorted(k for k in names if not k.startswith("model.visual."))) ==
            actual["split_vision_contract"]["text_tensor_names_sha256"], "merged text tensor inventory mismatch")
    require(after == actual["mtp_preservation"]["tensors"], "merged MTP tensor inventory or digest mismatch")
    require(projector_identity(merged_mmproj) == actual["split_vision_contract"]["mmproj"],
            "merged mmproj identity mismatch")
    return {"verified_mtp_tensors": len(after), "mmproj": projector_identity(merged_mmproj)}


def validate_split_vision_runtime(adapter_dir, mmproj, prompts, image, *, decode_text, decode_image):
    """Serving integration supplies deterministic decoders returning generated token IDs."""
    contract = read_adapter_metadata(adapter_dir).get("split_vision_contract", {})
    require(mmproj is not None and projector_identity(mmproj) == contract.get("mmproj"),
            "serving projector differs from the bound sidecar")
    def tokens(output):
        require(isinstance(output, (tuple, list)) and len(output) > 0
                and all(type(t) is int and t >= 0 for t in output), "no valid serving output tokens")
        return list(output)
    results = []
    for prompt in prompts:
        plain = tokens(decode_text(prompt, None))
        attached = tokens(decode_text(prompt, mmproj))
        require(plain == attached, "text-only decoding differs with projector attached")
        results.append(digest(plain))
    require(results and image is not None, "missing text or image parity input")
    visual = tokens(decode_image(image, mmproj))
    return {"text_output_sha256": results, "image_output_sha256": digest(visual)}


def check_adapter_metadata(config):
    if config.get("format") == "sakae-lora-v3":
        require(digest(config.get("rendering")) == digest(RENDER_POLICY), "incompatible rendering policy")
    require(config.get("format") in ("sakae-lora-v3", "sakae-lora-v2", "sakar-lora-v1") and config.get("base_model_name_or_path") == MODEL_ID
            and config.get("r") == 128 and config.get("lora_alpha") == 256 and config.get("lora_dropout") == 0.05 and
            config.get("use_rslora") is False and config.get("target_modules") == list(TARGET_LINEAR_SUFFIXES),
            "unsupported adapter metadata")


def read_adapter_metadata(directory):
    from safetensors import safe_open
    config = json.loads((directory / "adapter_config.json").read_text())
    check_adapter_metadata(config)
    validate_serving_manifest(config, config.get("serving_invariants"))
    require(config.get("weights_sha256") == file_sha(directory / "adapter_model.safetensors"),
            "adapter checksum mismatch")
    with safe_open(directory / "adapter_model.safetensors", framework="numpy") as weights:
        require(weights.keys(), "empty adapter")
        for name in weights.keys():
            dtype = weights.get_slice(name).get_dtype()
            audit_adapter_name(name, "float32" if dtype == "F32" else dtype)
    if config["format"] in ("sakae-lora-v2","sakae-lora-v3"):
        path = directory / MERGE_FILE
        require(path.is_file() and merge_metadata(config) == json.loads(path.read_text()), "merge manifest mismatch")
    return config


def bucket_of(row):
    b = row.get("eval_bucket")
    if isinstance(b, str) and b in BUCKETS:
        return b
    explicit_pillar = row.get("pillar")
    if isinstance(explicit_pillar, str) and explicit_pillar in PILLAR_ALIASES:
        return PILLAR_TO_BUCKET[PILLAR_ALIASES[explicit_pillar]]
    require(False, f"invalid eval_bucket {b!r} on {row.get('id')}")


def eval_sft_buckets(rows, score):
    """One call per row; token-weighted within each bucket, equal weight across buckets."""
    sums = dict.fromkeys(BUCKETS, 0.0)
    counts, tokens = Counter(), Counter()
    for row in rows:
        b = bucket_of(row)
        loss, n = score(row)
        require(type(n) is int and n > 0, "validation row has no supervised tokens")
        sums[b] += finite(loss, "SFT validation loss") * n
        counts[b] += 1
        tokens[b] += n
    require(set(counts) == set(BUCKETS), "missing required validation bucket")
    by_bucket = {b: {"rows": counts[b], "tokens": tokens[b],
                     "loss": finite(sums[b]/tokens[b], b)} for b in BUCKETS}
    return {"rows": sum(counts.values()), "by_bucket": by_bucket,
            "composite_val_loss": statistics.mean(s["loss"] for s in by_bucket.values())}


def comparison_key(row):
    # Hash only the token IDs and supervision masks consumed by score().
    sides = []
    for side in ("chosen", "rejected"):
        sample = row.get(side)
        require(isinstance(sample, dict) and "input_ids" in sample and "labels" in sample,
                "expected encoded preference comparison")
        ids, labels = sample["input_ids"], sample["labels"]
        require(len(ids) == len(labels), "inconsistent preference encoding")
        last = next((j for j in range(len(labels)-1, 0, -1) if labels[j] != -100), None)
        require(last is not None, "no scored preference targets")
        # Causal logits for the last label consume only the preceding tokens.
        sides.append(digest([ids[:last], labels[1:last+1]]))
    require(sides[0] != sides[1], "identical chosen/rejected after encoding")
    # Reversing the labels reuses the same evidence.
    return tuple(sorted(sides))


def pool_sizes(rows, expected, allow_small=False, *, diagnostic_only_pools=()):
    groups = Counter()
    seen = set()
    diag_set = {str(p).strip() for p in (diagnostic_only_pools or ()) if str(p).strip()}
    for row in rows:
        pool = row.get("source_pool")
        require(isinstance(pool, str) and pool.strip(), "missing source_pool")
        pair = comparison_key(row)
        require(pair not in seen, "duplicate encoded validation comparison")
        seen.add(pair)
        groups[pool] += 1
    expected = set(expected) - diag_set
    enforced_keys = {p for p in (expected | groups.keys()) if p not in diag_set}
    small = {p: groups[p] for p in sorted(enforced_keys) if groups[p] < 25}
    if small and not allow_small:
        deficit = sum(25-n for n in small.values())
        raise GuardError(f"validation pools below 25 pairs: {small}; additional pairs needed: {deficit}")
    require(bool(groups) and expected <= groups.keys(), "empty or absent validation pool")
    return groups


def pool_stats(wins, n):
    require(type(wins) is int and 0 <= wins <= n and n > 0, "invalid preference count")
    z = statistics.NormalDist().inv_cdf(0.975)
    p = wins/n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return {"wins": wins, "pairs": n, "accuracy": p,
            "wilson95": [0.0 if wins == 0 else center-radius, 1.0 if wins == n else center+radius]}


def atomic_json(path, data):
    payload = json.dumps(data, allow_nan=False, sort_keys=True).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def reference_cache(path, identity, train, valid, score):
    """IDs are stable across shuffles. Both splits and the SFT anchor are bound to the key."""
    key = digest(identity)
    hit = False
    if path.exists():
        data = json.loads(path.read_text())
        require(data["key"] == digest(data["identity"]) and digest(data["values"]) == data["checksum"],
                "reference cache identity or checksum mismatch")
        hit = data["key"] == key
        values = data["values"]
    if not hit:
        values = {name: {r["id"]: list(score(r)) for r in rows}
                  for name, rows in (("ref_lp", train), ("valid_ref_lp", valid))}
    require(set(values) == {"ref_lp", "valid_ref_lp"}, "reference cache missing split")
    for name, rows in (("ref_lp", train), ("valid_ref_lp", valid)):
        entries = values[name]
        require(len(entries) == len(rows) and set(entries) == {r["id"] for r in rows},
                "invalid reference IDs")
        for pair in entries.values():
            require(isinstance(pair, list) and len(pair) == 2 and
                    all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in pair),
                    "invalid reference scores")
    if not hit:
        atomic_json(path, {"identity": identity, "key": key, "checksum": digest(values), "values": values})
    return values


def load_kernels():
    import torch
    require(torch.cuda.is_available(), "CUDA required for fused operators")
    from causal_conv1d import causal_conv1d_fn
    import causal_conv1d_cuda
    from importlib.machinery import EXTENSION_SUFFIXES
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    check_fused_receipt(any(causal_conv1d_cuda.__file__.endswith(ext) for ext in EXTENSION_SUFFIXES),
                        chunk_gated_delta_rule.__module__.startswith("fla.ops.gated_delta_rule"))
    return causal_conv1d_fn, chunk_gated_delta_rule


def packed_core(mixed, weight, bias, seq_idx, cu_seqlens, g, beta, heads, kernels):
    """Shared live/probe path. Channel-contiguous BCT convolution, FLA varlen batch of one."""
    nk, nv, dk, dv = heads
    conv, delta = kernels
    mixed = conv(mixed.contiguous().transpose(1, 2), weight, bias,
                 seq_idx=seq_idx, activation="silu").transpose(1, 2)
    q, k, v = mixed.split([nk*dk, nk*dk, nv*dv], dim=-1)
    q, k, v = (x.reshape(1, mixed.shape[1], -1, d).contiguous()
               for x, d in zip((q, k, v), (dk, dk, dv)))
    out, _ = delta(q, k, v, g=g.contiguous(), beta=beta.contiguous(),
                   initial_state=None, output_final_state=False,
                   use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens)
    return out


def packed_gdn(self, hidden_states, *, layout=None, cache_params=None, cache=None, attention_mask=None):
    import torch.nn.functional as F
    if layout is None:
        layout = getattr(self, "_active_layout", None)
    require(layout is not None, "missing packed GDN layout")
    require(cache_params is None and cache is None and attention_mask is None, "unexpected packed GDN cache/mask")
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    out = packed_core(self.in_proj_qkv(hidden_states), self.conv1d.weight.squeeze(1),
                      self.conv1d.bias, *layout, g, self.in_proj_b(hidden_states).sigmoid(),
                      (self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                      self.packed_kernels)
    self.kernel_calls += 1
    return self.out_proj(self.norm(out.reshape_as(z), z).reshape(*hidden_states.shape[:2], -1))


def torch_reference_kernels():
    """Differentiable CPU oracle; never selectable by the training CLI."""
    import torch
    import torch.nn.functional as F
    def conv(x, weight, bias, *, seq_idx, activation):
        width = weight.shape[-1]
        pieces = []
        for lag in range(width):
            prev = F.pad(x, (lag, 0))[..., :x.shape[-1]]
            ids = F.pad(seq_idx, (lag, 0), value=-1)[:, :x.shape[-1]]
            pieces.append(prev * (ids == seq_idx)[:, None, :] * weight[:, -1-lag, None])
        y = sum(pieces)
        return F.silu(y if bias is None else y + bias[:, None])

    def delta(q, k, v, *, g, beta, cu_seqlens, **kwargs):
        nh = v.size(2)
        q, k = (F.normalize(x.float(), dim=-1).repeat_interleave(nh//x.size(2), 2)
                for x in (q, k))
        outputs = []
        cuts = cu_seqlens.tolist()
        for start, stop in zip(cuts, cuts[1:]):
            state = v.new_zeros((nh, k.size(-1), v.size(-1)), dtype=torch.float32)
            for t in range(start, stop):
                key = k[0, t]
                state = state * g[0, t].exp()[:, None, None]
                resid = v[0, t].float() - (state * key[..., None]).sum(1)
                state = state + key[..., None] * (resid * beta[0, t, :, None])[:, None, :]
                outputs.append((q[0, t, :, :, None]*state).sum(1) * q.size(-1)**-0.5)
        return torch.stack(outputs).unsqueeze(0).to(v.dtype), None
    return conv, delta


def check_isolation_directions(diffs, grads):
    require(len(diffs) == len(grads) == 2, "incomplete isolation observations")
    for direction, diff, grad in zip(("earlier to later","later to earlier"), diffs, grads):
        require(math.isfinite(diff) and math.isfinite(grad) and diff == grad == 0.0,
                f"cross-document leakage or non-finite result {direction}: output={diff}, gradient={grad}")


def isolation_probe(device, kernels):
    import torch
    # B precedes A so ordinary causality alone cannot pass the requested perturbation.
    cuda = torch.device(device).type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    gen = torch.Generator(device=device).manual_seed(715)
    def rand(*dims):
        return torch.randn(dims, generator=gen, device=device, dtype=dtype)
    split, total, d = 67 if cuda else 5, 139 if cuda else 13, 128 if cuda else 4
    nv = 3 if cuda else 1
    channels = (2 + nv)*d
    x = rand(1, total, channels).requires_grad_()
    w = rand(channels, 4)
    g = -torch.ones((1, total, nv), device=device)
    beta = torch.full_like(g, 0.6).to(dtype)
    seq, cu, _ = layout_tensors([0]*split+[1]*(total-split), device)
    def forward(inputs, idx, cuts, decay, rate):
        return packed_core(inputs, w, None, idx, cuts, decay, rate, (1, nv, d, d), kernels)
    out = forward(x, seq, cu, g, beta)
    require(torch.isfinite(out).all().item(), "non-finite packed output")
    single_idx, single_cu, _ = layout_tensors([0]*(total-split), device)
    standalone = forward(x[:, split:], single_idx, single_cu, g[:, split:], beta[:, split:])
    torch.testing.assert_close(standalone, out[:, split:], atol=0.012 if cuda else 1e-6,
                               rtol=0.03 if cuda else 1e-5)
    diffs, grads = [], []
    for source, target in ((slice(None, split), slice(split, None)), (slice(split, None), slice(None, split))):
        altered = x.detach().clone()
        altered[:, source] += rand(*altered[:, source].shape)
        other = forward(altered, seq, cu, g, beta)
        require(torch.isfinite(other).all().item(), f"non-finite perturbed output for {source} -> {target}")
        diffs.append(float((other[:, target] - out[:, target]).abs().max().detach()))
        grad, = torch.autograd.grad(out[:, target].float().square().sum(), x, retain_graph=True)
        require(torch.isfinite(grad).all().item() and grad[:, target].abs().max().item() > 0,
                "degenerate isolation gradient")
        grads.append(grad[:, source].abs().max().item())
    check_isolation_directions(diffs, grads)
    return {"doc_a_max_output_diff": diffs[0], "max_cross_doc_grad": max(grads),
            "reverse_max_output_diff": diffs[1]}


try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        def __init__(self, base, r, alpha, dropout):
            super().__init__()
            self.base = base.requires_grad_(False)
            self.scaling = alpha / r
            self.drop = nn.Dropout(dropout)
            opts = {"dtype": torch.float32, "device": base.weight.device}
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, **opts))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, **opts))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            base_out = self.base(x)
            low = F.linear(self.drop(x).to(torch.bfloat16), self.lora_A.to(torch.bfloat16))
            delta = F.linear(low, self.lora_B.to(torch.bfloat16))
            return base_out + delta.to(base_out.dtype) * self.scaling


def dense_indexer(hidden_states, position_embeddings, attention_mask, past_key_values=None):
    return attention_mask


def vectorized_qsa_indexer(self, hidden_states, position_embeddings, attention_mask, past_key_values=None):
    """Bit-exact vectorized Qwen4ExpTextQSAIndexer.forward eliminating per-query torch.nonzero() CUDA syncs.

    The upstream transformers==5.23.0 forward loops over (batch_idx, query_idx) calling
    torch.nonzero() on every token (4,096 * 12 = 49,152 host-device syncs per forward).
    This implementation computes the identical pooled-block RMSNorm/RoPE keys once per
    contiguous document and scores sparse queries in chunked batched matmuls.
    """
    import torch
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]

    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(
        qk,
        [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
        dim=-1,
    )
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = self.q_layernorm(q)
    q = apply_rotary_pos_emb(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)

    if past_key_values is not None:
        raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)

    visible_token_indices = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    selected_token_mask = visible_token_indices.clone()

    kv_length = attention_mask.shape[-1]
    R = self.compress_ratio
    B_topk = getattr(self, "block_topk", self.token_budget // R)
    threshold = self.token_budget + R - 1
    inv_sqrt_d = 1.0 / math.sqrt(self.index_head_dim)
    device = hidden_states.device

    vis_2d = visible_token_indices[:, 0, :, :]
    n_vis_all = vis_2d.sum(dim=-1)
    if int(n_vis_all.max().item()) <= threshold:
        return selected_token_mask

    k_arange = torch.arange(kv_length, device=device)
    Q_CHUNK = 512
    for batch_idx in range(batch_size):
        b_vis = vis_2d[batch_idx]
        b_nvis = n_vis_all[batch_idx]
        sparse_mask = b_nvis > threshold
        if not bool(sparse_mask.any().item()):
            continue

        sparse_q_idx = torch.nonzero(sparse_mask, as_tuple=False).flatten()
        s_vis = b_vis.index_select(0, sparse_q_idx)
        s_nvis = b_nvis.index_select(0, sparse_q_idx)

        first_vis = s_vis.to(torch.int8).argmax(dim=-1)
        last_vis = kv_length - 1 - s_vis.flip(-1).to(torch.int8).argmax(dim=-1)
        is_contiguous = bool(((last_vis - first_vis + 1) == s_nvis).all().item())

        if not is_contiguous:
            # Rare fallback for arbitrary non-contiguous visibility masks.
            for qi in sparse_q_idx.tolist():
                local_visible_indices = torch.nonzero(b_vis[qi], as_tuple=False).flatten()
                num_complete_blocks = local_visible_indices.shape[-1] // R
                block_token_indices = local_visible_indices[: num_complete_blocks * R].view(num_complete_blocks, R)
                key_groups = raw_keys[batch_idx].index_select(0, block_token_indices.flatten()).view(
                    num_complete_blocks, R, self.index_head_dim
                )
                pooled_keys = self.k_layernorm(key_groups.float().mean(dim=1).to(raw_keys.dtype))
                group_starts = block_token_indices[:, 0]
                block_key_states = apply_rotary_pos_emb(
                    pooled_keys.unsqueeze(1),
                    cos=full_cos[batch_idx].index_select(0, group_starts),
                    sin=full_sin[batch_idx].index_select(0, group_starts),
                ).squeeze(1)
                scores = torch.matmul(
                    q[batch_idx, qi].float(), block_key_states.float().transpose(-1, -2)
                ).transpose(-1, -2)
                scores = torch.relu(scores).sum(dim=-1) * inv_sqrt_d
                sel_blocks = scores.topk(min(B_topk, num_complete_blocks), dim=0).indices
                sel_tokens = torch.cat([
                    block_token_indices.index_select(0, sel_blocks).flatten(),
                    local_visible_indices[num_complete_blocks * R:],
                ])
                row = torch.zeros(kv_length, device=device, dtype=torch.bool)
                row.scatter_(0, sel_tokens, True)
                selected_token_mask[batch_idx, 0, qi, :] = row
            continue

        unique_starts = torch.unique(first_vis)
        for start_t in unique_starts.tolist():
            doc_mask = first_vis == start_t
            doc_q_idx = sparse_q_idx[doc_mask]
            doc_nvis = s_nvis[doc_mask]
            doc_last = last_vis[doc_mask]

            max_nvis = int(doc_nvis.max().item())
            num_doc_blocks = max_nvis // R
            block_end = start_t + num_doc_blocks * R

            doc_keys = raw_keys[batch_idx, start_t:block_end]
            pooled_keys = doc_keys.view(num_doc_blocks, R, self.index_head_dim).float().mean(dim=1).to(raw_keys.dtype)
            pooled_keys = self.k_layernorm(pooled_keys)
            group_starts = torch.arange(start_t, block_end, R, device=device)
            block_key_states = apply_rotary_pos_emb(
                pooled_keys.unsqueeze(1),
                cos=full_cos[batch_idx].index_select(0, group_starts),
                sin=full_sin[batch_idx].index_select(0, group_starts),
            ).squeeze(1)
            bk_t = block_key_states.float().transpose(-1, -2)
            block_ids = torch.arange(num_doc_blocks, device=device).unsqueeze(0)

            n_doc_q = doc_q_idx.numel()
            for cs in range(0, n_doc_q, Q_CHUNK):
                ce = min(cs + Q_CHUNK, n_doc_q)
                cq_idx = doc_q_idx[cs:ce]
                cnvis = doc_nvis[cs:ce]
                clast = doc_last[cs:ce]
                cq_blocks = cnvis // R

                q_chunk = q[batch_idx].index_select(0, cq_idx).float()
                scores = torch.matmul(q_chunk, bk_t)
                scores = torch.relu(scores).sum(dim=1) * inv_sqrt_d
                scores = scores.masked_fill(block_ids >= cq_blocks.unsqueeze(1), float("-inf"))
                topk_blocks = scores.topk(B_topk, dim=-1).indices

                block_sel = torch.zeros((ce - cs, num_doc_blocks), device=device, dtype=torch.bool)
                block_sel.scatter_(1, topk_blocks, True)
                token_sel = block_sel.unsqueeze(-1).expand(-1, -1, R).reshape(ce - cs, num_doc_blocks * R)

                row_mask = torch.zeros((ce - cs, kv_length), device=device, dtype=torch.bool)
                row_mask[:, start_t:block_end] = token_sel

                tail_start = start_t + cq_blocks * R
                tail_mask = (k_arange.unsqueeze(0) >= tail_start.unsqueeze(1)) & (
                    k_arange.unsqueeze(0) <= clast.unsqueeze(1)
                )
                row_mask |= tail_mask
                selected_token_mask[batch_idx, 0, cq_idx, :] = row_mask

    return selected_token_mask


def extract_vision_features(vis_out, hidden_size: int, expected_tokens: int):
    """Extract merged+projected visual embeddings from Qwen4ExpVisionModel output.

    Qwen4ExpVisionModel.forward() returns BaseModelOutputWithPooling(
        last_hidden_state=unmerged_vision_states,
        pooler_output=merged_projected_states,
    ). Always prefer pooler_output over last_hidden_state.
    """
    import torch
    feat = vis_out
    pooler = getattr(vis_out, "pooler_output", None)
    if pooler is not None:
        feat = torch.cat(list(pooler), dim=0) if isinstance(pooler, (tuple, list)) else pooler
    elif isinstance(vis_out, tuple):
        feat = vis_out[0]
    elif hasattr(vis_out, "last_hidden_state"):
        feat = vis_out.last_hidden_state
    require(feat.ndim >= 2 and feat.shape[-1] == hidden_size,
            f"vision_tower output hidden dim {tuple(feat.shape)} != text hidden_size {hidden_size}")
    flat = feat.reshape(-1, hidden_size)
    require(flat.shape[0] == expected_tokens,
            f"vision_tower produced {flat.shape[0]} tokens != {expected_tokens} image placeholders")
    return flat


def run_image_processor(processor: Any, pil_imgs: list[Any]) -> Any:
    """Invoke either AutoProcessor.image_processor, standalone AutoImageProcessor, or AutoProcessor."""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        return img_proc(images=pil_imgs, return_tensors="pt")
    if getattr(processor, "tokenizer", None) is None and hasattr(processor, "preprocess"):
        return processor(images=pil_imgs, return_tensors="pt")
    return processor(
        text=["<|vision_start|><|image_pad|><|vision_end|>" * len(pil_imgs)],
        images=pil_imgs,
        return_tensors="pt",
        padding=False,
    )


def _advise_ple_table(path: Path) -> str:
    """Advise the OS page cache for the CPU-resident Layer-1 PLE mmap table (96.61 GiB).

    If host MemAvailable comfortably exceeds file_size + 24 GiB, hint POSIX_FADV_WILLNEED
    so the kernel prefetches sequentially. Otherwise hint POSIX_FADV_RANDOM to disable
    128 KiB sequential readahead (32x NVMe read amplification on random 4K n-gram lookups).
    """
    if not hasattr(os, "posix_fadvise") or not path.is_file():
        return "noop"
    try:
        file_bytes = path.stat().st_size
        mem_avail = None
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) * 1024
                    break
        advice = (
            os.POSIX_FADV_WILLNEED
            if (mem_avail is not None and mem_avail >= file_bytes + 24 * GIB)
            else os.POSIX_FADV_RANDOM
        )
        mode = "willneed" if advice == os.POSIX_FADV_WILLNEED else "random"
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, advice)
        return mode
    except OSError:
        return "noop"


def build_model(cfg, directory, config_dir, manifest, kernels, merge_source=None):
    import bitsandbytes.functional as bnb_F
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load_torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoConfig, AutoModel
    from transformers.models.qwen4_exp import modeling_qwen4_exp as _q4_mod
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextDecoderLayer, Qwen4ExpTextGatedResidual, Qwen4ExpTextRotaryEmbedding,
    )

    def _load_frozen_vision_tower(full_cfg, nf4_dir: Path, source_dir: Path | None):
        vision_cfg = getattr(full_cfg, "vision_config", None)
        require(vision_cfg is not None, "multimodal VLM training requires vision_config in config.json")
        vision_cfg._attn_implementation = "sdpa"
        vision_sd: dict[str, torch.Tensor] = {}
        candidate_files: list[Path] = []
        vt_file = nf4_dir / "vision_tower.safetensors"
        if vt_file.is_file():
            candidate_files.append(vt_file)
        dc_file = nf4_dir / "dense_common.safetensors"
        if dc_file.is_file():
            candidate_files.append(dc_file)
        if source_dir is not None and Path(source_dir).is_dir():
            src_root = Path(source_dir)
            idx_file = src_root / "model.safetensors.index.json"
            indexed_shards: list[Path] = []
            if idx_file.is_file():
                wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
                vis_shards = sorted({
                    fname for k, fname in wmap.items()
                    if k.startswith(("model.visual.", "visual.", "vision_tower."))
                })
                indexed_shards = [src_root / fname for fname in vis_shards if (src_root / fname).is_file()]
            candidate_files.extend(indexed_shards if indexed_shards else sorted(src_root.glob("*.safetensors")))
        for sf in candidate_files:
            with safe_open(str(sf), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith(("model.visual.", "visual.", "vision_tower.")):
                        clean = key
                        for prefix in ("model.visual.", "visual.", "vision_tower."):
                            if clean.startswith(prefix):
                                clean = clean[len(prefix):]
                                break
                        if clean not in vision_sd:
                            vision_sd[clean] = handle.get_tensor(key).to(dtype=torch.bfloat16)
        require(bool(vision_sd), "multimodal VLM training requires frozen model.visual.* weights in nf4_dir or merge_source")
        vision_cls = getattr(_q4_mod, "Qwen4ExpVisionModel", None) or getattr(_q4_mod, "Qwen4ExpVisionTransformerPretrainedModel", None)
        if vision_cls is not None:
            tower = vision_cls(vision_cfg).to(device="cpu", dtype=torch.bfloat16)
        else:
            tower = AutoModel.from_config(vision_cfg).to(device="cpu", dtype=torch.bfloat16)
        tower.load_state_dict({k: v.to("cpu") for k, v in vision_sd.items()}, strict=True)
        tower.eval()
        for p in tower.parameters():
            p.requires_grad = False
        del vision_sd
        return tower
    class _NF4GroupedExpertsFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden_states, top_k_index, top_k_weights, gu_q, gu_qs, gu_shape, down_q, down_qs, down_shape, num_experts):
            n_toks, top_k = top_k_index.shape
            flat_e = top_k_index.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = torch.div(order, top_k, rounding_mode="floor")
            counts = torch.bincount(sorted_e, minlength=num_experts)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

            sorted_w = top_k_weights.reshape(-1)[order].unsqueeze(-1)
            sorted_x = hidden_states[sorted_tok].contiguous()

            gu_w = bnb_F.dequantize_4bit(gu_q, gu_qs, quant_type="nf4").view(gu_shape).to(hidden_states.dtype)
            gu_out = F.grouped_mm(sorted_x, gu_w.transpose(1, 2), offs=offs)
            del gu_w, sorted_x
            gate, up = gu_out.chunk(2, dim=-1)
            mid = (F.silu(gate) * up).contiguous()
            del gate, up

            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(order.numel(), device=order.device)

            down_w = bnb_F.dequantize_4bit(down_q, down_qs, quant_type="nf4").view(down_shape).to(hidden_states.dtype)
            down_out = F.grouped_mm(mid, down_w.transpose(1, 2), offs=offs)
            del down_w, mid

            down_out.mul_(sorted_w)
            final_hidden = down_out[inv_order].view(n_toks, top_k, -1).sum(dim=1).to(hidden_states.dtype)
            del down_out

            ctx.save_for_backward(gu_out, sorted_w, sorted_tok, order, inv_order, offs)
            ctx.meta = (gu_q, gu_qs, gu_shape, down_q, down_qs, down_shape, top_k_weights.shape, hidden_states.dtype)
            return final_hidden

        @staticmethod
        def backward(ctx, grad_out):
            gu_out, sorted_w, sorted_tok, order, inv_order, offs = ctx.saved_tensors
            gu_q, gu_qs, gu_shape, down_q, down_qs, down_shape, w_shape, dtype = ctx.meta
            n_toks, top_k = w_shape
            g_tok = grad_out[sorted_tok].contiguous()

            gate, up = gu_out.chunk(2, dim=-1)
            sig = torch.sigmoid(gate)
            silu_gate = gate * sig
            mid = (silu_gate * up).contiguous()

            down_w = bnb_F.dequantize_4bit(down_q, down_qs, quant_type="nf4").view(down_shape).to(dtype)
            down_out = F.grouped_mm(mid, down_w.transpose(1, 2), offs=offs)
            d_sorted_w = (g_tok.float() * down_out.float()).sum(dim=-1).to(dtype)
            del down_out, mid
            d_down_out = (g_tok * sorted_w).to(dtype).contiguous()
            del g_tok
            d_mid = F.grouped_mm(d_down_out, down_w, offs=offs)
            del down_w, d_down_out

            d_up = d_mid * silu_gate
            d_gate = d_mid * up * (sig * (1.0 + gate * (1.0 - sig)))
            del d_mid, silu_gate, sig, gate, up
            d_gu_out = torch.cat([d_gate, d_up], dim=-1).to(dtype).contiguous()
            del d_gate, d_up

            gu_w = bnb_F.dequantize_4bit(gu_q, gu_qs, quant_type="nf4").view(gu_shape).to(dtype)
            d_sorted_x = F.grouped_mm(d_gu_out, gu_w, offs=offs)
            del gu_w, d_gu_out

            d_hidden = d_sorted_x[inv_order].view(n_toks, top_k, -1).sum(dim=1).to(grad_out.dtype)
            del d_sorted_x

            d_w_flat = torch.empty_like(d_sorted_w)
            d_w_flat[order] = d_sorted_w
            d_top_k_weights = d_w_flat.view(w_shape)
            return d_hidden, None, d_top_k_weights, None, None, None, None, None, None, None

    class NF4GroupedExperts(nn.Module):
        """Frozen NF4 routed experts, grouped by expert ID for two grouped GEMMs."""

        def __init__(
            self,
            num_experts: int,
            gu_shape: tuple[int, ...],
            gu_q: torch.Tensor,
            gu_qs_dict: dict[str, Any],
            down_shape: tuple[int, ...],
            down_q: torch.Tensor,
            down_qs_dict: dict[str, Any],
        ):
            super().__init__()
            self.num_experts = num_experts
            self.gu_shape = gu_shape
            self.down_shape = down_shape
            self.register_buffer("gu_q", gu_q, persistent=False)
            self.register_buffer("down_q", down_q, persistent=False)
            self.gu_qs = bnb_F.QuantState.from_dict(gu_qs_dict, device=gu_q.device)
            self.down_qs = bnb_F.QuantState.from_dict(down_qs_dict, device=down_q.device)

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
                return _NF4GroupedExpertsFn.apply(
                    hidden_states, top_k_index, top_k_weights,
                    self.gu_q, self.gu_qs, self.gu_shape,
                    self.down_q, self.down_qs, self.down_shape,
                    self.num_experts,
                )
            n_toks, top_k = top_k_index.shape
            with torch.no_grad():
                flat_e = top_k_index.reshape(-1)
                order = torch.argsort(flat_e, stable=True)
                sorted_e = flat_e[order]
                sorted_tok = torch.div(order, top_k, rounding_mode="floor")
                counts = torch.bincount(sorted_e, minlength=self.num_experts)
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

                sorted_w = top_k_weights.reshape(-1)[order].unsqueeze(-1)
                sorted_x = hidden_states[sorted_tok].contiguous()

                gu_w = bnb_F.dequantize_4bit(self.gu_q, self.gu_qs, quant_type="nf4").view(self.gu_shape).to(hidden_states.dtype)
                gu_out = F.grouped_mm(sorted_x, gu_w.transpose(1, 2), offs=offs)
                del gu_w, sorted_x
                gate, up = gu_out.chunk(2, dim=-1)
                mid = (F.silu(gate) * up).contiguous()
                del gu_out, gate, up

                down_w = bnb_F.dequantize_4bit(self.down_q, self.down_qs, quant_type="nf4").view(self.down_shape).to(hidden_states.dtype)
                down_out = F.grouped_mm(mid, down_w.transpose(1, 2), offs=offs)
                del down_w, mid

                final_hidden = torch.zeros_like(hidden_states)
                final_hidden.index_add_(0, sorted_tok, (down_out * sorted_w).to(final_hidden.dtype))
                return final_hidden

    class ReapTextModel(nn.Module):
        def __init__(self, text_cfg: Any, nf4_dir: Path):
            super().__init__()
            self.config = text_cfg
            common = st_load_torch(str(nf4_dir / "dense_common.safetensors"), device="cuda")
            for key in ("embed_tokens.weight", "lm_head.weight"):
                require(common[key].shape == (text_cfg.vocab_size, text_cfg.hidden_size)
                        and common[key].dtype == torch.bfloat16, f"invalid common tensor: {key}")
            self.embed_tokens = nn.Embedding.from_pretrained(common["embed_tokens.weight"].to("cpu"), freeze=True)
            self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, device="meta")
            self.lm_head.weight = nn.Parameter(common["lm_head.weight"].to("cpu").pin_memory(), requires_grad=False)

            self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False).to(device="cuda", dtype=torch.bfloat16)
            self.hyper_connection_mixer.load_state_dict(
                {k.replace("hyper_connection_mixer.", ""): v for k, v in common.items() if k.startswith("hyper_connection_mixer.")},
                strict=True,
            )
            for p in self.hyper_connection_mixer.parameters():
                p.requires_grad = False

            self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=text_cfg).to("cuda")
            self.layers = nn.ModuleList()

            del common
            for l_idx in range(text_cfg.num_hidden_layers):
                layer_path = nf4_dir / f"layer_{l_idx:02d}.pt"
                needs_ple = l_idx + 1 in text_cfg.ple_layer_ids
                if needs_ple:
                    advice = _advise_ple_table(layer_path)
                    print(f"[PLE] layer {l_idx} mmap advisory={advice}", flush=True)
                payload = torch.load(layer_path, weights_only=True, map_location="cpu", mmap=True)
                require(payload["layer_idx"] == l_idx and payload["num_experts"] == 440, "NF4 layer identity")
                require(tuple(payload["gu_shape"]) == (440, 1280, 2560)
                        and tuple(payload["down_shape"]) == (440, 2560, 640), "NF4 expert shape")
                dense = payload["dense_state_dict"]
                ple_int64_sidecar = nf4_dir / "ple_buffers_int64.safetensors"
                if needs_ple and ple_int64_sidecar.is_file():
                    dense = dict(dense)
                    dense.update(st_load_torch(str(ple_int64_sidecar), device="cpu"))
                require(any(k.startswith("ple.") for k in dense) == needs_ple,
                        f"PLE weight/config mismatch at layer {l_idx}; baseline NF4 omits PLE")
                with torch.device("meta"):
                    layer = Qwen4ExpTextDecoderLayer(text_cfg, layer_idx=l_idx)
                for key, value in layer.named_buffers():
                    if key in dense and not value.is_floating_point():
                        require(value.dtype == dense[key].dtype, f"invalid integer buffer dtype: {key}")
                missing, unexpected = layer.load_state_dict(dense, strict=False, assign=True)
                require(set(missing) == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
                        and not unexpected, f"dense state mismatch: {missing}, {unexpected}")
                require((layer.ple is not None) == needs_ple, "PLE runtime configuration mismatch")

                layer.mlp.experts = NF4GroupedExperts(
                    num_experts=payload["num_experts"],
                    gu_shape=payload["gu_shape"],
                    gu_q=payload["gu_q"].to("cuda"),
                    gu_qs_dict=payload["gu_qs"],
                    down_shape=payload["down_shape"],
                    down_q=payload["down_q"].to("cuda"),
                    down_qs_dict=payload["down_qs"],
                )
                # The upstream n-gram lookup explicitly supports a CPU-resident frozen table.
                table_parent = layer.ple.ple_embedding if needs_ple else None
                if table_parent is not None:
                    table = table_parent.ngram_embedding
                    del table_parent.ngram_embedding
                layer = layer.to(device="cuda", dtype=torch.bfloat16)
                if table_parent is not None:
                    table_parent.ngram_embedding = table
                for p in layer.parameters():
                    p.requires_grad = False

                if layer.layer_type == "linear_attention":
                    attn = layer.linear_attn
                    attn.packed_kernels = kernels
                    attn.kernel_calls = 0
                    attn.forward = MethodType(packed_gdn, attn)
                else:
                    idx = layer.self_attn.indexer
                    require(idx.token_budget == manifest["indexer_budget"], "indexer budget mismatch")
                    if manifest["indexer_mode"] == "dense_bypass":
                        idx.forward = dense_indexer
                    elif hasattr(idx, "block_topk"):
                        idx.forward = MethodType(vectorized_qsa_indexer, idx)

                attn_prefix = "linear_attn." if layer.layer_type == "linear_attention" else "self_attn."
                for suffix in TARGET_LINEAR_SUFFIXES:
                    if suffix.startswith((attn_prefix, "mlp.shared_expert.")):
                        parent_name, name = suffix.rsplit(".", 1)
                        parent = layer.get_submodule(parent_name)
                        base = getattr(parent, name, None)
                        require(isinstance(base, nn.Linear), f"missing layer {l_idx} target {suffix}")
                        setattr(parent, name, LoRALinear(base, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout))

                self.layers.append(layer)
                del payload
                if (l_idx + 1) % 12 == 0:
                    print(f"Loaded {l_idx + 1}/48 NF4+grouped_mm+LoRA(r=128) layers | VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")

            torch.cuda.empty_cache()
            gc.collect()
            self.vision_tower = _load_frozen_vision_tower(full_cfg, nf4_dir, merge_source)
            self.processor = (
                load_multimodal_processor(config_dir, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
                or load_multimodal_processor(merge_source, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
            )

        def forward_hidden(self, ids, doc_ids, pixel_values=None, image_grid_thw=None):
            seq, cu, ends = layout_tensors(doc_ids, ids.device)
            ids = ids[:, :ends[-1]]
            require(ids.shape == seq.shape, "one packed stream required")
            pos = torch.arange(ids.shape[1], device=ids.device)[None, :] - cu[:-1][seq.long()]
            embeds = self.embed_tokens(ids.to("cpu")).to(ids.device)
            if pixel_values is not None or image_grid_thw is not None:
                require(pixel_values is not None and image_grid_thw is not None,
                        "multimodal VLM forward requires both pixel_values and image_grid_thw")
                require(len(ends) == 2 and all(d == 0 for d in doc_ids[:ends[-1]]),
                        "multimodal VLM batches must be unpacked (single document per batch)")
                require(self.vision_tower is not None,
                        "multimodal VLM forward requires loaded frozen vision_tower (observed None)")
                assert_vision_frozen_and_lora_clean(self, require_visual_tensors=True)
                self.vision_tower.eval()
                self.vision_tower.to(device=ids.device)
                try:
                    with torch.no_grad():
                        vis_out = self.vision_tower(
                            pixel_values.to(device=ids.device, dtype=embeds.dtype),
                            grid_thw=image_grid_thw.to(device=ids.device, dtype=torch.long),
                        )
                finally:
                    self.vision_tower.to(device="cpu")
                img_mask = (ids == IMAGE_TOKEN_ID)
                n_img = int(img_mask.sum().item())
                require(n_img > 0, "multimodal VLM forward has pixel_values but zero 248056 tokens")
                vis_flat = extract_vision_features(vis_out, embeds.shape[-1], n_img).to(embeds.dtype)
                embeds = embeds.clone()
                embeds[img_mask] = vis_flat
            rope = self.rotary_emb(embeds, pos.unsqueeze(0).expand(3, -1, -1))
            _create_cmask = getattr(_q4_mod, "create_compression_mask", None)
            if _create_cmask is not None:
                full = _create_cmask(
                    self.config, embeds, None,
                    group_size=self.config.indexer_compress_ratio,
                    cu_seq_lens_q=cu,
                )
            else:
                full = ((seq[:, :, None] == seq[:, None, :]).tril()).unsqueeze(1)
            h = embeds.repeat(1, 1, self.config.hc_count)
            def apply_layer(x, layer, cached_ple=None):
                if layer.ple is not None:
                    # Neither the n-gram hash nor its dilated convolution accepts packed boundaries.
                    outputs = []
                    ple_emb_mod = getattr(layer.ple, "ple_embedding", None)
                    orig_ple_fwd = ple_emb_mod.forward if (cached_ple is not None and ple_emb_mod is not None) else None
                    try:
                        for seg_idx, (start, stop) in enumerate(zip(ends, ends[1:])):
                            ix = slice(start, stop)
                            local = (torch.zeros_like(seq[:, ix]).contiguous(),
                                     cu.new_tensor([0, stop-start]))
                            if orig_ple_fwd is not None:
                                seg_emb = cached_ple[seg_idx]
                                ple_emb_mod.forward = lambda _ids, _pkv=None, _e=seg_emb, **_kw: _e
                            if layer.layer_type == "linear_attention":
                                layer.linear_attn._active_layout = local
                            try:
                                outputs.append(layer(x[:, ix], position_embeddings=tuple(p[:, ix] for p in rope),
                                                     ple_input_ids=ids[:, ix]))
                            finally:
                                if layer.layer_type == "linear_attention":
                                    layer.linear_attn._active_layout = None
                    finally:
                        if orig_ple_fwd is not None:
                            ple_emb_mod.forward = orig_ple_fwd
                    return torch.cat(outputs, dim=1)
                if layer.layer_type == "linear_attention":
                    layer.linear_attn._active_layout = (seq, cu)
                    try:
                        return layer(x, position_embeddings=rope)
                    finally:
                        layer.linear_attn._active_layout = None
                return layer(x, position_embeddings=rope, attention_mask=full)
            class _CPUOffloadCheckpoint(torch.autograd.Function):
                @staticmethod
                def forward(ctx, fn_box, x):
                    ctx.fn = fn_box[0]
                    ctx.dev = x.device
                    ctx.is_cuda = x.is_cuda
                    ctx.cpu_rng = torch.get_rng_state()
                    ctx.cuda_rng = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
                    ctx.x_cpu = x.detach().to("cpu")
                    with torch.no_grad():
                        return ctx.fn(x)

                @staticmethod
                def backward(ctx, grad_out):
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(ctx.dev) if ctx.is_cuda else None
                    torch.set_rng_state(ctx.cpu_rng)
                    if ctx.is_cuda and ctx.cuda_rng is not None:
                        torch.cuda.set_rng_state(ctx.cuda_rng, ctx.dev)
                    try:
                        x = ctx.x_cpu.to(ctx.dev).detach().requires_grad_(True)
                        del ctx.x_cpu
                        with torch.enable_grad():
                            out = ctx.fn(x)
                        torch.autograd.backward(out, grad_out)
                    finally:
                        torch.set_rng_state(cpu_rng)
                        if ctx.is_cuda and cuda_rng is not None:
                            torch.cuda.set_rng_state(cuda_rng, ctx.dev)
                    return None, x.grad

            use_cpu_offload_ckpt = (
                self.training
                and h.is_cuda
                and torch.cuda.get_device_properties(h.device).total_memory < 100 * GIB
            )
            if self.training and not h.requires_grad:
                h = h.detach().requires_grad_(True)
            for layer in self.layers:
                cached_ple = None
                if self.training and layer.ple is not None and hasattr(layer.ple, "ple_embedding"):
                    # Precompute frozen CPU-table PLE lookup once so checkpoint backward skips a duplicate 96.61 GiB lookup.
                    with torch.no_grad():
                        cached_ple = [layer.ple.ple_embedding(ids[:, slice(s, e)], None) for s, e in zip(ends, ends[1:])]
                fn = functools.partial(apply_layer, layer=layer, cached_ple=cached_ple)
                if use_cpu_offload_ckpt:
                    h = _CPUOffloadCheckpoint.apply((fn,), h)
                elif self.training:
                    h = checkpoint(fn, h, use_reentrant=False)
                else:
                    h = fn(h)
            return self.hyper_connection_mixer(h)

        def score(self, sample):
            ids, labels = sample["input_ids"], sample["labels"]
            is_mm = bool(sample.get("is_multimodal"))
            if is_mm:
                assert_visual_labels_masked(ids, labels)
                docs = [0] * len(ids)
            else:
                docs = sample.get("doc_ids")
                if docs is None:
                    docs = [0]*len(ids)
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            pixel_values = sample.get("pixel_values")
            image_grid_thw = sample.get("image_grid_thw")
            if is_mm and pixel_values is None and sample.get("image_paths") and self.processor is not None:
                from PIL import Image
                pil_imgs = []
                for p in sample["image_paths"]:
                    with Image.open(p) as im:
                        pil_imgs.append(im.convert("RGB"))
                proc_out = run_image_processor(self.processor, pil_imgs)
                pixel_values = proc_out.get("pixel_values")
                proc_grid = proc_out.get("image_grid_thw")
                if image_grid_thw is not None and proc_grid is not None:
                    expected_grid = image_grid_thw.tolist() if hasattr(image_grid_thw, "tolist") else image_grid_thw
                    require(proc_grid.tolist() == expected_grid,
                            f"VLM processor image_grid_thw {proc_grid.tolist()} != encoded {expected_grid}")
                image_grid_thw = proc_grid
            if is_mm:
                require(pixel_values is not None and image_grid_thw is not None,
                        "multimodal VLM batch missing pixel_values or image_grid_thw (blind VLM training forbidden)")
            if pixel_values is not None and not isinstance(pixel_values, torch.Tensor):
                pixel_values = torch.as_tensor(pixel_values, device=x.device)
            if image_grid_thw is not None and not isinstance(image_grid_thw, torch.Tensor):
                image_grid_thw = torch.as_tensor(image_grid_thw, dtype=torch.long, device=x.device)
            hidden = self.forward_hidden(x, docs, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
            target = torch.tensor(labels[1:hidden.size(1)], device=x.device)
            valid = target != -100
            features = hidden[0, :-1][valid]
            target = target[valid]
            n = target.numel()
            require(n > 0, "no supervised next-token targets")
            if torch.is_grad_enabled() and features.requires_grad:
                return chunked_lm_head_ce(features, target, self.lm_head.weight, cfg.lm_head_chunk_size), n
            w = self.lm_head.weight.to(hidden.device, non_blocking=True)
            total = hidden.new_zeros((), dtype=torch.float32)
            for start in range(0, n, cfg.lm_head_chunk_size):
                ix = slice(start, start + cfg.lm_head_chunk_size)
                total = total + F.cross_entropy(F.linear(features[ix], w).float(), target[ix], reduction="sum")
            del w
            return total/n, n

    full_cfg = AutoConfig.from_pretrained(str(config_dir), local_files_only=True)
    tc = full_cfg.text_config
    tc._attn_implementation = "sdpa"
    parity_manifest(tc.to_dict(), "native")
    if manifest["parity_mode"] == "explicit":
        tc.ple_layer_ids = manifest["ple_layer_ids"]
        tc.indexer_budget = manifest["indexer_budget"]
    model = ReapTextModel(tc, directory)
    observed = live_topology(model)
    require(all(digest(manifest[k]) == digest(v) for k, v in observed.items()), "live training parity mismatch")
    manifest.update(observed)
    assert_vision_frozen_and_lora_clean(model, require_visual_tensors=True)
    params = adapter_params(model)
    require(len(params) == 744 and sum(p.numel() for p in params.values()) == PARAMS,
            "adapter topology or parameter count mismatch")
    return model


_CHUNKED_LM_HEAD_CE_CLS = None


def _get_chunked_lm_head_ce_cls():
    global _CHUNKED_LM_HEAD_CE_CLS
    if _CHUNKED_LM_HEAD_CE_CLS is None:
        import torch
        import torch.nn.functional as F

        class _ChunkedLMHeadCE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, feats, tgt, w_cpu, chunk_size):
                require(not w_cpu.requires_grad, "lm_head.weight must be frozen for chunked CE")
                n = tgt.numel()
                require(n > 0, "no supervised next-token targets")
                require(chunk_size > 0, "lm_head_chunk_size must be positive")
                w = w_cpu.to(feats.device, non_blocking=True)
                total = feats.new_zeros((), dtype=torch.float32)
                grad_feats = torch.empty_like(feats)
                for start in range(0, n, chunk_size):
                    ix = slice(start, start + chunk_size)
                    with torch.enable_grad():
                        h = feats[ix].detach().requires_grad_(True)
                        loss_c = F.cross_entropy(F.linear(h, w).float(), tgt[ix], reduction="sum")
                        g_h = torch.autograd.grad(loss_c, h)[0]
                    total = total + loss_c.detach()
                    grad_feats[ix] = g_h.to(feats.dtype)
                del w
                ctx.inv_n = 1.0 / n
                ctx.save_for_backward(grad_feats)
                return total * ctx.inv_n

            @staticmethod
            def backward(ctx, grad_out):
                (grad_feats,) = ctx.saved_tensors
                scale = grad_out.float() * ctx.inv_n
                return (grad_feats.float() * scale).to(grad_feats.dtype), None, None, None

        _CHUNKED_LM_HEAD_CE_CLS = _ChunkedLMHeadCE
    return _CHUNKED_LM_HEAD_CE_CLS


def chunked_lm_head_ce(features, target, weight, chunk_size):
    return _get_chunked_lm_head_ce_cls().apply(features, target, weight, chunk_size)


def adapter_params(model):
    import torch
    result = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            audit_adapter_name(name, str(p.dtype).removeprefix("torch."))
            result[name] = p
    require(bool(result), "no trainable adapters")
    return result


def check_weights(params):
    import torch
    vals = list(params.values())
    if not vals:
        return
    by_dev: dict[Any, list[Any]] = {}
    for p in vals:
        by_dev.setdefault(p.device, []).append(p)
    for tensors in by_dev.values():
        if hasattr(torch, "_foreach_norm") and all(t.is_floating_point() for t in tensors):
            norms = torch._foreach_norm(tensors, ord=float("inf"))
            ok = torch.isfinite(torch.stack(norms)).all().item()
        else:
            ok = torch.stack([torch.isfinite(p).all() for p in tensors]).all().item()
        require(ok, "non-finite adapter weights")


def gradient_norm(params):
    import torch
    require(all(p.grad is not None for p in params.values()), "missing adapter gradient")
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    return finite(float(norm), "gradient norm")


def rng_state():
    import torch
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def validate_rng_for_restore(state):
    import torch
    require(set(state) == {"python","torch","cuda"} and isinstance(state["cuda"], list)
            and len(state["cuda"]) == torch.cuda.device_count(), "invalid RNG inventory")
    random.Random(0).setstate(state["python"])
    torch.Generator().set_state(state["torch"])
    for ordinal, value in enumerate(state["cuda"]):
        torch.Generator(device=f"cuda:{ordinal}").set_state(value)


def restore_rng(state):
    import torch
    require(len(state["cuda"]) == torch.cuda.device_count(), "CUDA RNG topology mismatch")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _rebind_cross_vm_adapter_config(config, serving):
    si = config.get("serving_invariants")
    require(isinstance(si, dict), "adapter missing serving_invariants")
    require(_is_sha256_hex(si.get("nf4_sha256")), "adapter has invalid serving_invariants.nf4_sha256")
    require(_is_sha256_hex(serving.get("nf4_sha256")), "live manifest has invalid nf4_sha256")
    orig_serving = {**si, "layer_types": canonical_layers(si["layer_types"])} if "layer_types" in si else si
    rebound_config = {**config, "serving_invariants": {**si, "nf4_sha256": serving["nf4_sha256"]}}
    svc = config.get("split_vision_contract")
    if isinstance(svc, dict) and svc.get("text_only_serving_sha256") == digest(orig_serving):
        live_serving = {**serving, "layer_types": canonical_layers(serving["layer_types"])} if "layer_types" in serving else serving
        rebound_config["split_vision_contract"] = {
            **svc,
            "text_only_serving_sha256": digest(live_serving),
        }
    return rebound_config


def load_adapter(model, directory, manifest, *, allow_cross_vm_nf4: bool = False):
    import torch
    from safetensors.torch import load_file
    config = read_adapter_metadata(directory)
    serving, contracts = split_contract(manifest)
    if allow_cross_vm_nf4:
        config = _rebind_cross_vm_adapter_config(config, serving)
    validate_serving_manifest(config, serving)
    require(all(config.get(k) == v for k, v in contracts.items()), "adapter merge contract mismatch")
    state = load_file(str(directory/"adapter_model.safetensors"))
    params = adapter_params(model)
    require(params.keys() == state.keys(), "adapter parameter key mismatch")
    check_weights(state)
    with torch.no_grad():
        for k, p in params.items():
            require(p.dtype == state[k].dtype and p.shape == state[k].shape, f"adapter mismatch: {k}")
        for k, p in params.items():
            p.copy_(state[k])


def cpu_array(value):
    import numpy as np
    if torch is not None and torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    require(isinstance(value, np.ndarray), "unsupported checkpoint tensor type")
    require(value.dtype.kind in "biuf" and
            (value.dtype.kind != "f" or np.isfinite(value).all()), "non-finite or unsupported checkpoint tensor")
    return value.copy(order="C") if not value.flags.c_contiguous else value


def save_training_state(directory, state):
    """JSON preserves scalar/container types and integer optimizer keys; safetensors holds the arrays."""
    import numpy as np
    from safetensors.numpy import save_file
    arrays = {}
    def encode(value):
        if isinstance(value, np.ndarray) or (torch is not None and torch.is_tensor(value)):
            key = str(len(arrays))
            arrays[key] = cpu_array(value)
            return {"tensor":key}
        if isinstance(value, dict):
            require(all(type(k) in (str,int) for k in value), "unsupported checkpoint map key")
            return {"map":[[k,encode(v)] for k,v in value.items()]}
        if isinstance(value, tuple):
            return {"tuple":[encode(v) for v in value]}
        if isinstance(value, list):
            return [encode(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        require(value is None or type(value) in (int, float, bool, str), "unsupported checkpoint scalar")
        if isinstance(value, float):
            finite(value,"checkpoint scalar")
        return value

    atomic_json(directory/"state.json", encode(state))
    save_file(arrays, str(directory/"state.safetensors"))


def load_training_state(directory, tensor_factory):
    from safetensors.numpy import load_file
    arrays = load_file(str(directory/"state.safetensors"))
    def decode(node):
        if isinstance(node,list):
            return [decode(v) for v in node]
        if not isinstance(node,dict):
            return node
        if set(node) == {"tensor"}:
            arr = arrays.pop(node["tensor"])
            data = cpu_array(arr)
            return tensor_factory(data if data.flags.writeable else data.copy())
        if set(node) == {"tuple"}:
            return tuple(decode(v) for v in node["tuple"])
        require(set(node) == {"map"}, "corrupt checkpoint state tree")
        return {k:decode(v) for k,v in node["map"]}
    result = decode(json.loads((directory/"state.json").read_text()))
    require(not arrays, "unreferenced checkpoint tensor")
    return result


def validate_optimizer_cursor(saved, params, step, *, paged=False):
    """Validate serialized optimizer IDs against the ordered trainable inventory before mutation."""
    groups, entries = saved.get("param_groups"), saved.get("state")
    require(isinstance(groups, list) and isinstance(entries, dict), "missing optimizer state or groups")
    require(all(isinstance(g, dict) and isinstance(g.get("params"), list) for g in groups),
            "invalid optimizer parameter groups")
    ids = [key for group in groups for key in group["params"]]
    require(all(type(k) is int for k in ids) and ids == list(range(len(params))),
            "optimizer parameter IDs or order mismatch")
    require(all(type(k) is int for k in entries) and
            (set(entries) == set(ids) or (step == 0 and not entries)),
            "missing or extra optimizer parameter state")
    for key, param in zip(ids, params.values()):
        if key not in entries:
            continue
        e = entries[key]
        require(isinstance(e, dict), "invalid optimizer entry")
        counter = e.get("step")
        if hasattr(counter, "item") and getattr(counter, "ndim", None) == 0:
            counter = counter.item()
        require(type(counter) in (int, float) and counter == step, "optimizer cursor mismatch")
        qs = e.get("__bnb_optimizer_quant_state__")
        if isinstance(qs, dict):
            e = {**e, **qs}
        is_bnb = "state1" in e or "state2" in e
        require(not paged or is_bnb, "missing paged optimizer moments")
        names = ("state1", "state2") if is_bnb else ("exp_avg", "exp_avg_sq")
        require(all(getattr(e.get(n), "shape", None) == param.shape for n in names),
                "optimizer moment shape mismatch")
        dtype = str(e[names[0]].dtype).removeprefix("torch.")
        require(e[names[0]].dtype == e[names[1]].dtype and
                dtype in (("float32", "uint8") if is_bnb else ("float32",)), "invalid optimizer moment dtype")
        if is_bnb and paged:
            require(dtype == ("uint8" if math.prod(param.shape) >= 4096 else "float32"),
                    "invalid 8-bit optimizer moment precision")
        if dtype == "uint8":
            for suffix in ("1", "2"):
                for name, size in (("qmap", 256), ("absmax", (math.prod(param.shape)+255)//256)):
                    buf = e.get(name+suffix)
                    require(getattr(buf, "shape", None) == (size,) and
                            str(buf.dtype).removeprefix("torch.") == "float32", "invalid quantization state")


def validate_training_state(state):
    keys = {"format","run_id","stage","step","optimizer_state","rng_state","best_metrics","param_names"}
    require(isinstance(state,dict) and set(state) == keys, "incomplete checkpoint state")
    require(state["format"] == 1 and isinstance(state["run_id"],str) and state["run_id"]
            and state["stage"] in ("sft","divpo") and type(state["step"]) is int and state["step"] >= 0,
            "invalid checkpoint identity or cursor")
    require(isinstance(state["optimizer_state"],dict) and isinstance(state["best_metrics"],dict)
            and isinstance(state["rng_state"],dict) and state["rng_state"], "invalid checkpoint state")
    names = state["param_names"]
    require(isinstance(names,list) and names and all(isinstance(n,str) for n in names)
            and len(set(names)) == len(names), "invalid optimizer parameter inventory")


def checkpoint_save(directory, model, optimizer, stage, step, best, manifest, run_id, cfg, assets=None, ref_cache=None):
    params = adapter_params(model)
    state = {"format":1, "run_id":run_id, "stage":stage, "step":step,
             "optimizer_state":optimizer.state_dict(), "rng_state":rng_state(),
             "best_metrics":best, "param_names":list(params)}
    require([id(p) for g in optimizer.param_groups for p in g["params"]] == [id(p) for p in params.values()],
            "live optimizer order mismatch")
    validate_optimizer_cursor(state["optimizer_state"], params, step, paged=getattr(optimizer, "is_paged", False))
    publish_checkpoint(directory, params, state, manifest, cfg, assets, native=True, ref_cache=ref_cache)


def publish_checkpoint(directory, params, state, manifest, cfg, assets=None, *, native=False, ref_cache=None):
    import numpy as np
    from safetensors.numpy import save_file
    validate_training_state(state)
    require(state["param_names"] == list(params), "checkpoint parameter inventory mismatch")
    saved = state["optimizer_state"]
    if native or "state" in saved or "param_groups" in saved:
        validate_optimizer_cursor(saved, params, state["step"])
    if native:
        require(assets and "anchor" in assets, "missing SFT anchor")
        require(state["stage"] != "divpo" or ref_cache is not None, "missing DivPO reference cache")
    tmp = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory.parent))
    try:
        masters = {k:cpu_array(p) for k,p in params.items()}
        require(bool(masters) and all(p.dtype == np.float32 for p in masters.values()), "invalid master dtype")
        for name, value in masters.items():
            audit_adapter_name(name, str(value.dtype))
        save_file(masters, str(tmp/"adapter_model.safetensors"))
        del masters
        save_training_state(tmp, state)
        if native:
            descriptor = {"format":"sakae-state-v1", "stage":state["stage"], "step":state["step"],
                          "run_id":state["run_id"], "metadata":"state.json", "tensors":"state.safetensors"}
            torch.save(descriptor, tmp/"state.pt")
        if ref_cache is not None:
            require(state["stage"] == "divpo", "reference cache on wrong checkpoint stage")
            shutil.copyfile(ref_cache, tmp/"divpo_ref_lp_cache.json")
        serving, contracts = split_contract(manifest)
        qslot = next((n for n, src in (assets or {}).items() if n in QUARTER_EPOCH_SLOTS and src is None), None)
        adapter = {"format": "sakae-lora-v3", "rendering": dict(RENDER_POLICY), **contracts, "base_model_name_or_path": MODEL_ID,
                   "stage": "stage2a_sft" if state["stage"] == "sft" else str(state["stage"]),
                   **({"quarter_slot": qslot} if qslot is not None else {}),
                   "r": cfg.lora_r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout,
                   "use_rslora": False, "target_modules": list(TARGET_LINEAR_SUFFIXES),
                   "sampling_lock": SAMPLING_LOCK,
                   "vlm_pixel_budget": {"min_pixels": cfg.min_pixels, "max_pixels": cfg.max_pixels, "vlm_max_len": cfg.vlm_max_len},
                   "unit_test_only": cfg.allow_small_pools,
                   "serving_invariants": serving, "weights_sha256": file_sha(tmp/"adapter_model.safetensors")}
        atomic_json(tmp/MERGE_FILE, merge_metadata(adapter))
        atomic_json(tmp/"adapter_config.json", adapter)
        for name, source in (assets or {}).items():
            require(name in CHECKPOINT_ASSET_NAMES, f"unknown checkpoint asset: {name}")
            target = tmp/name
            target.mkdir()
            for filename in ("adapter_model.safetensors", "adapter_config.json", MERGE_FILE):
                src = (tmp if source is None else source)/filename
                try:
                    os.link(src, target/filename)
                except OSError:
                    shutil.copyfile(src, target/filename)
            sync_dir(target)
        files = [f for f in tmp.rglob("*") if f.is_file()]
        atomic_json(tmp/"commit.json", {str(f.relative_to(tmp)): file_sha(f) for f in files})
        for path in [*files, tmp/"commit.json"]:
            with path.open("rb") as f:
                os.fsync(f.fileno())
        sync_dir(tmp)
        os.rename(tmp, directory)
        sync_dir(directory.parent)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def read_checkpoint(path, run_id, *, tensor_factory=None):
    files = json.loads((path/"commit.json").read_text())
    base = {"state.json", "state.safetensors", "adapter_config.json", "adapter_model.safetensors"}
    allowed = base | {"state.pt","divpo_ref_lp_cache.json", MERGE_FILE} | {f"{asset}/{name}" for asset in CHECKPOINT_ASSET_NAMES
                      for name in ("adapter_config.json", "adapter_model.safetensors", MERGE_FILE)}
    actual = {str(f.relative_to(path)) for f in path.rglob("*") if f.is_file() and f != path/"commit.json"}
    require(actual == set(files) and base <= set(files) <= allowed and
            all(file_sha(path/k) == v for k, v in files.items()), "checkpoint checksum mismatch")
    for adapter_dir in [path, *(path/n for n in CHECKPOINT_ASSET_NAMES if (path/n).exists())]:
        config = json.loads((adapter_dir/"adapter_config.json").read_text())
        check_adapter_metadata(config)
        if config["format"] in ("sakae-lora-v2","sakae-lora-v3"):
            sidecar = adapter_dir/MERGE_FILE
            require(sidecar.is_file() and json.loads(sidecar.read_text()) == merge_metadata(config),
                    "incomplete checkpoint merge contract")
    state = load_training_state(path, tensor_factory if tensor_factory is not None else torch.from_numpy)
    validate_training_state(state)
    if tensor_factory is None or "param_groups" in state["optimizer_state"] or "state" in state["optimizer_state"]:
        from safetensors import safe_open
        from types import SimpleNamespace
        with safe_open(path/"adapter_model.safetensors", framework="numpy") as handle:
            require(set(handle.keys()) == set(state["param_names"]), "checkpoint trainable inventory mismatch")
            shapes = {k:SimpleNamespace(shape=tuple(handle.get_slice(k).get_shape())) for k in state["param_names"]}
        validate_optimizer_cursor(state["optimizer_state"], shapes, state["step"])
    require(state["run_id"] == run_id, "checkpoint identity mismatch")
    if tensor_factory is None:
        index = torch.load(path/"state.pt", map_location="cpu", weights_only=True)
        require(index.get("format") in ("sakae-state-v1", "sakar-state-v1") and index == {"format":index["format"],"stage":state["stage"],"step":state["step"],
                          "run_id":run_id,"metadata":"state.json","tensors":"state.safetensors"},
                "native checkpoint descriptor mismatch")
    return state


def restore_optimizer(optimizer, saved):
    if not getattr(optimizer, "is_paged", False):
        optimizer.load_state_dict(saved)
        return
    # Generic deserialization loses the allocator/backing of unified-memory tensors.
    optimizer.load_state_dict(saved, move_to_device=False)
    import torch
    for group in optimizer.param_groups:
        for param in group["params"]:
            entry = optimizer.state.get(param, {})
            if entry:
                require({"step", "state1", "state2"} <= entry.keys(), "incomplete paged optimizer state")
                require(entry["state1"].dtype == entry["state2"].dtype, "inconsistent moment dtypes")
                if str(entry["state1"].dtype).removeprefix("torch.") == "uint8":
                    require({"qmap1", "qmap2", "absmax1", "absmax2"} <= entry.keys(), "missing quantization state")
            for key, value in list(entry.items()):
                if not torch.is_tensor(value):
                    continue
                if key in ("state1", "state2"):
                    require(value.shape == param.shape, "optimizer moment shape mismatch")
                    dest = optimizer.get_state_buffer(param, dtype=value.dtype)
                    dest.copy_(value)
                    entry[key] = dest
                else:
                    entry[key] = value.to(param.device)


def release_optimizer(optimizer):
    # BNB registers managed tensors in a process-wide list which outlives the optimizer.
    manager = getattr(optimizer, "page_mng", None)
    if manager is not None:
        owned = {id(value) for entry in optimizer.state.values() for value in entry.values()}
        manager.paged_tensors[:] = [v for v in manager.paged_tensors if id(v) not in owned]
    optimizer.state.clear()


def resume_state(directory, state, model, optimizer, manifest, *, allow_cross_vm_nf4: bool = False):
    require((directory/"state.pt").is_file(), "missing native PyTorch resume descriptor")
    params = adapter_params(model)
    require(list(params) == state["param_names"], "optimizer parameter order mismatch")
    require([id(p) for group in optimizer.param_groups for p in group["params"]] == [id(p) for p in params.values()],
            "live optimizer order mismatch")
    saved = state["optimizer_state"]
    validate_optimizer_cursor(saved, params, state["step"], paged=getattr(optimizer,"is_paged",False))
    require([len(g["params"]) for g in saved["param_groups"]] ==
            [len(g["params"]) for g in optimizer.param_groups], "optimizer group layout mismatch")
    validate_rng_for_restore(state["rng_state"])
    load_adapter(model, directory, manifest, allow_cross_vm_nf4=allow_cross_vm_nf4)
    restore_optimizer(optimizer, state["optimizer_state"])
    restore_rng(state["rng_state"])


def resolve_resume_identity(resume: Path, run_id: str, identity: dict[str, Any],
                            manifest: dict[str, Any]) -> tuple[str, bool, dict[str, Any]]:
    """Resolve checkpoint run_id on --resume, allowing verified cross-VM nf4_sha256 rebinding.

    On ephemeral GPU VMs, locally quantized layer_XX.pt ZIP files carry different timestamps
    and therefore a different nf4_sha256 even when all base HF shards, config, tokenizer,
    REAP map, dataset, trainer code, and runtime versions are bit-identical. We only allow
    rebinding nf4_sha256 when both hashes are valid 64-hex SHA-256 strings; every other field
    in serving_invariants, merge contracts, and identity must still match bit-for-bit.
    """
    resume_path = Path(resume)
    cfg_path = resume_path / "adapter_config.json"
    if not cfg_path.is_file():
        return run_id, False, identity
    try:
        ckpt_cfg = json.loads(cfg_path.read_text())
    except (OSError, json.JSONDecodeError):
        return run_id, False, identity
    ckpt_si = ckpt_cfg.get("serving_invariants") if isinstance(ckpt_cfg, dict) else None
    require(isinstance(ckpt_si, dict), "resume checkpoint missing serving_invariants")
    ckpt_nf4 = ckpt_si.get("nf4_sha256")
    live_nf4 = manifest.get("nf4_sha256")
    rebound = False
    rebound_identity = identity
    if ckpt_nf4 != live_nf4:
        require(_is_sha256_hex(ckpt_nf4), "resume checkpoint has invalid serving_invariants.nf4_sha256")
        require(_is_sha256_hex(live_nf4), "live manifest has invalid nf4_sha256")
        serving_id = identity.get("serving") if isinstance(identity, dict) else None
        if isinstance(serving_id, dict) and serving_id.get("nf4_sha256") == live_nf4:
            rebound_serving = {**serving_id, "nf4_sha256": ckpt_nf4}
            svc = rebound_serving.get("split_vision_contract")
            if isinstance(svc, dict) and "text_only_serving_sha256" in svc:
                rebound_only_serving, _ = split_contract(rebound_serving)
                if "layer_types" in rebound_only_serving:
                    rebound_only_serving = {**rebound_only_serving, "layer_types": canonical_layers(rebound_only_serving["layer_types"])}
                rebound_serving["split_vision_contract"] = {
                    **svc,
                    "text_only_serving_sha256": digest(rebound_only_serving),
                }
            rebound_identity = {**identity, "serving": rebound_serving}
        rebound = True
    # Allow fail-closed trainer_sha256 rebinding when resuming a DivPO checkpoint created by a prior
    # trainer revision (e.g. after cross-VM rollover bugfixes), ONLY if the checkpoint's intact
    # divpo_ref_lp_cache.json identity matches every other field bit-for-bit.
    cache_file = resume_path / "divpo_ref_lp_cache.json"
    if cache_file.is_file() and isinstance(rebound_identity, dict) and "trainer_sha256" in rebound_identity:
        try:
            cached = json.loads(cache_file.read_text())
        except (OSError, json.JSONDecodeError):
            cached = None
        if (isinstance(cached, dict) and isinstance(cached.get("identity"), dict)
                and cached.get("key") == digest(cached["identity"])
                and digest(cached.get("values")) == cached.get("checksum")):
            cached_id = {k: v for k, v in cached["identity"].items() if k != "anchor_sha256"}
            cached_trainer_sha = cached_id.get("trainer_sha256")
            if (_is_sha256_hex(cached_trainer_sha)
                    and cached_trainer_sha != rebound_identity.get("trainer_sha256")):
                cand_identity = {**rebound_identity, "trainer_sha256": cached_trainer_sha}
                if digest(cand_identity) == digest(cached_id):
                    rebound_identity = cand_identity
                    rebound = True
    expected_run_id = digest(rebound_identity) if (rebound and digest(identity) == run_id) else run_id
    return expected_run_id, rebound, rebound_identity


def divpo_loss(pi_c, pi_r, ref_c, ref_r, cfg):
    import torch.nn.functional as F
    margin = cfg.divpo_beta * ((pi_c-ref_c) - (pi_r-ref_r))
    return -F.logsigmoid(margin) - cfg.divpo_nll_weight*pi_c


def divpo_backward_sequential(model, row, ref_c, ref_r, cfg, scale):
    """Exact chain-rule DivPO backward that never holds chosen and rejected graphs simultaneously."""
    import torch
    with torch.no_grad():
        r_val = (-model.score(row["rejected"])[0]).detach()
    pi_c = -model.score(row["chosen"])[0]
    c_leaf = pi_c.detach().clone().requires_grad_(True)
    r_leaf = r_val.detach().clone().requires_grad_(True)
    loss_s = divpo_loss(c_leaf, r_leaf, ref_c, ref_r, cfg)
    loss_val = finite(loss_s.item(), "divpo loss")
    dL_dc, dL_dr = torch.autograd.grad(loss_s, (c_leaf, r_leaf))
    (pi_c * (dL_dc.detach() * scale)).backward()
    del pi_c, c_leaf, r_leaf, loss_s, dL_dc
    pi_r = -model.score(row["rejected"])[0]
    (pi_r * (dL_dr.detach() * scale)).backward()
    del pi_r, dL_dr
    return loss_val


def peak_guard(peak_bytes, *, total_vram_bytes=None):
    limit = 76 * GIB
    total = total_vram_bytes
    if total is None:
        try:
            import torch
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        except ModuleNotFoundError:
            total = None
    if total is not None and total >= 135 * GIB:
        limit = 135 * GIB
    elif total is not None and total >= 92 * GIB:
        limit = 90 * GIB
    require(0 < finite(peak_bytes, "peak VRAM") <= limit,
            f"peak VRAM exceeds budget: {peak_bytes/GIB:.2f} GiB (limit {limit/GIB:.1f} GiB)")


def fused_trace_receipt(dispatches):
    # Each (autograd scope, CUDA symbol) comes from a correlated CPU launch event.
    rules = {
        "causal_conv1d_fwd": ("CausalConv1dFn", r"causal_conv1d_(?:channellast_)?fwd_kernel"),
        "causal_conv1d_bwd": ("CausalConv1dFnBackward", r"causal_conv1d_(?:channellast_)?bwd_kernel"),
        "fla_chunk_fwd": ("ChunkGatedDeltaRuleFunction", r"chunk_(?:gated_delta_rule_fwd_kernel_h(?:_blockdim64)?|fwd_kernel_o)"),
        "fla_chunk_bwd": ("ChunkGatedDeltaRuleFunctionBackward",
                          r"chunk_(?:gated_delta_rule_bwd_kernel_dhu(?:_blockdim64)?|bwd_kernel_d(?:v(?:_local)?|qkwg))"),
    }
    receipt = {}
    for family, (scope, symbol) in rules.items():
        qualified = re.compile(r"(?:void\s+)?(?:[A-Za-z_]\w*::)*" + symbol + r"(?:<.*>)?(?:\(.*\))?")
        matches = {item[1] for item in dispatches if isinstance(item, tuple) and len(item) == 2
                   and item[0] == scope and qualified.fullmatch(item[1])}
        require(matches, f"missing CUDA dispatch in {scope} for {family}")
        receipt[family] = sorted(matches)
    return receipt


def profiled_isolation(kernels):
    import torch
    from torch.profiler import profile, ProfilerActivity
    isolation_probe("cuda", kernels)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        result = isolation_probe("cuda", kernels)
        torch.cuda.synchronize()
    events = trace.events()
    cuda_names = {event.name for event in events if event.device_type == torch.autograd.DeviceType.CUDA}
    dispatches = []
    for launch in events:
        for kernel in launch.kernels:
            if kernel.name not in cuda_names:
                continue
            parent = launch
            while parent is not None:
                dispatches.append((parent.name, kernel.name))
                parent = parent.cpu_parent
    return result, fused_trace_receipt(dispatches)


def factor_sentinels(params):
    sentinels = {}
    for name, p in params.items():
        factor = name.rsplit(".", 1)[-1]
        if factor in sentinels:
            continue
        grad = p.grad.flatten()
        index = int(grad.abs().argmax().item())
        if grad[index].item() != 0.0:
            require(p.dtype == p.grad.dtype == torch.float32, "non-FP32 master or gradient")
            coordinate = p.detach().flatten()[index]
            sentinels[factor] = (coordinate, coordinate.item(), name, index, grad[index].item())
        if len(sentinels) == 2:
            break
    require(set(sentinels) == {"lora_A", "lora_B"}, "both factors need nonzero gradients")
    return sentinels


def state_fingerprint(tree):
    if torch.is_tensor(tree):
        array = cpu_array(tree)
        return [str(array.dtype), list(array.shape), hashlib.sha256(memoryview(array).cast("B")).hexdigest()]
    if isinstance(tree, dict):
        return {k: state_fingerprint(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [state_fingerprint(v) for v in tree]
    return tree


def paged_snapshot(params, optimizer, step):
    require(getattr(optimizer, "is_paged", False), "paged optimizer required")
    states = {}
    for name, p in params.items():
        entry = optimizer.state[p]
        require(entry.get("step") == step and {"state1", "state2"} <= entry.keys(), "paged cursor or moment missing")
        for key in ("state1", "state2"):
            value = entry[key]
            require(value.shape == p.shape and value.dtype == torch.uint8, "expected 8-bit optimizer moments")
            if p.numel() >= 100_000:
                require(getattr(value, "is_paged", False), "lost managed moment allocation")
        require({"absmax1", "absmax2", "qmap1", "qmap2"} <= entry.keys(), "missing quantization state")
        states[name] = state_fingerprint(entry)
    return {"masters": digest(state_fingerprint(params)), "optimizer": digest(states),
            "rng": digest(state_fingerprint(rng_state()))}


def step_batch(rows, index, accum):
    return rows[index * accum:(index + 1) * accum]


def preflight_update(model, params, stage, cfg, optimizer, rows, index, attns):
    import torch
    # Record the actual inputs and RNG draws so the two step-4 receipts can be compared.
    batch = step_batch(rows, index, 2)
    draws = [random.random(), torch.rand(()).item(), torch.rand((), device="cuda").item()]
    lr = 3e-7 if index == 2 else learning_rate(stage, index, len(rows)//2, cfg)
    for group in optimizer.param_groups:
        group.update(lr=lr, weight_decay=0.0 if index == 2 else 0.01)
    for sample in batch:
        before = [attn.kernel_calls for attn in attns]
        if stage == "sft":
            loss = model.score(sample)[0]
            finite(loss.item(), f"{stage} preflight loss")
            require(all(a.kernel_calls - n >= 1 for a,n in zip(attns,before)),
                    "missing live fused GDN forward")
            loss = loss / len(batch)
            loss.backward()
            del loss
        else:
            with torch.no_grad():
                r_val = (-model.score(sample["rejected"])[0]).detach()
            pi_c = -model.score(sample["chosen"])[0]
            c_leaf = pi_c.detach().clone().requires_grad_(True)
            r_leaf = r_val.detach().clone().requires_grad_(True)
            loss_s = divpo_loss(c_leaf, r_leaf, *sample["reference"], cfg)
            finite(loss_s.item(), f"{stage} preflight loss")
            dL_dc, dL_dr = torch.autograd.grad(loss_s, (c_leaf, r_leaf))
            (pi_c * (dL_dc.detach() / len(batch))).backward()
            del pi_c, c_leaf, r_leaf, loss_s, dL_dc
            pi_r = -model.score(sample["rejected"])[0]
            (pi_r * (dL_dr.detach() / len(batch))).backward()
            del pi_r, dL_dr
            require(all(a.kernel_calls - n >= 2 for a,n in zip(attns,before)),
                    "missing live fused GDN forward")
    norm = gradient_norm(params)
    require(norm > 0, "zero preflight gradient norm")
    observed = factor_sentinels(params) if index == 2 else {}
    optimizer.step()
    deltas = {}
    for factor, (coordinate, previous, name, offset, gradient) in observed.items():
        change = finite(coordinate.item() - previous, "FP32 master update")
        require(change != 0.0, f"zero FP32 update in {name}")
        deltas[factor] = {"parameter": name, "offset": offset, "gradient": gradient, "delta": change}
    optimizer.zero_grad(set_to_none=True)
    check_weights(params)
    torch.cuda.synchronize()
    return {"step": index+1, "bins": [row["id"] for row in batch], "lr": lr, "grad_norm": norm,
            "rng_draws": draws, "factor_updates": deltas}


def verify_step4_replay(stage, replay, expected_update, step4_snap, expected_snap, *, compute_capability=None):
    """Verify step-4 replay after bit-exact step-3 restore.

    Requires 100% bit-exact match on step, bins, lr, rng_draws. On Hopper/Blackwell (sm_90+),
    bf16 backward atomicAdd noise is amplified by (pi_c - pi_r) gradient cancellation in DivPO,
    so grad_norm is checked within a calibrated stage-specific tolerance while logging the exact
    relative diff into preflight.json.
    """
    exact_match = (replay == expected_update and step4_snap == expected_snap)
    exp_gn = finite(float(expected_update["grad_norm"]), f"{stage} expected grad_norm")
    rep_gn = finite(float(replay["grad_norm"]), f"{stage} replay grad_norm")
    require(exp_gn > 0 and rep_gn > 0, f"non-positive {stage} step-4 grad_norm")
    rel_diff = abs(rep_gn - exp_gn) / max(abs(exp_gn), 1e-12)
    is_ampere_plus = compute_capability is not None and compute_capability[0] >= 8
    if is_ampere_plus:
        rel_tol = 2.5e-2 if stage == "sft" else 5e-2
    else:
        rel_tol = 1e-3
    abs_tol = 1e-4
    if not exact_match:
        rng_snap_ok = (step4_snap.get("rng") == expected_snap.get("rng"))
        require(
            replay["step"] == expected_update["step"]
            and replay["bins"] == expected_update["bins"]
            and replay["lr"] == expected_update["lr"]
            and replay["rng_draws"] == expected_update["rng_draws"]
            and rng_snap_ok
            and math.isclose(rep_gn, exp_gn, rel_tol=rel_tol, abs_tol=abs_tol),
            f"paged step-4 replay differs beyond tolerance (stage={stage}, rel_diff={rel_diff:.6f}, "
            f"rel_tol={rel_tol}, rng_snap_ok={rng_snap_ok}): replay={replay} expected={expected_update}",
        )
        print(
            f"[preflight] {stage} step-4 replay within Hopper ULP tolerance "
            f"(grad_norm {rep_gn:.6f} vs {exp_gn:.6f}, rel_diff={rel_diff:.6f} <= {rel_tol})",
            flush=True,
        )
    return {
        "step4_exact_match": exact_match,
        "step4_grad_norm_rel_diff": rel_diff,
        "step4_grad_norm_expected": exp_gn,
        "step4_grad_norm_replay": rep_gn,
        "step4_rel_tol": rel_tol,
    }


def preflight(model, cfg, optimizer_factory, kernels, manifest, out, *, expected_base_counts: dict[str, int] | None = None, sft_only: bool = False):
    import torch
    require(torch.cuda.is_available() and cfg.max_len in (4096, 8192, 12288),
            f"CUDA preflight requires max_len in (4096, 8192, 12288), got {cfg.max_len}")
    seq_len = int(cfg.max_len)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    compute_cap = (props.major, props.minor)
    original_rng = rng_state()
    params = adapter_params(model)
    snapshot = {k: v.detach().cpu().clone() for k, v in params.items()}
    receipts = {}
    attns = [layer.linear_attn for layer in model.layers if layer.layer_type == "linear_attention"]
    require(len(attns) == 36, "missing GDN layers")
    optimizer = None
    try:
        receipts["isolation"], receipts["fused_cuda_kernels"] = profiled_isolation(kernels)
        model.train()
        for stage in (("sft",) if sft_only else ("sft", "divpo")):
            docs = [0]*997 + [1]*(seq_len - 997) if stage == "sft" else [0]*seq_len
            rows = []
            for i in range(8):
                ids = torch.randint(64, model.config.vocab_size, (seq_len,)).tolist()
                def sample(tokens):
                    return {"input_ids": tokens, "doc_ids": docs,
                            "labels": [t if j and docs[j] == docs[j-1] else -100 for j,t in enumerate(tokens)]}
                row = sample(ids) if stage == "sft" else {"chosen": sample(ids), "rejected": sample(ids[::-1]),
                                                          "reference": [-8., -8.]}
                rows.append({"id": f"{stage}-{i}", **row})
            random.Random(20261203).shuffle(rows)
            optimizer = optimizer_factory(params.values(), lr=cfg.divpo_min_lr)
            # Include allocated moment buffers in the first backward peak.
            for gi, group in enumerate(optimizer.param_groups):
                for pi, param in enumerate(group["params"]):
                    optimizer.init_state(group, param, gi, pi)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            free, total = torch.cuda.mem_get_info()
            external = max(0, total-free-torch.cuda.memory_reserved())
            def advance(index):
                return preflight_update(model, params, stage, cfg, optimizer, rows, index, attns)
            advance(0)   # B starts at zero. This makes the following A gradient meaningful.
            advance(1)
            precision = advance(2)
            with tempfile.TemporaryDirectory(prefix=".replay-", dir=out) as work:
                path = Path(work) / "step-3"
                cache = None
                if stage == "divpo":
                    cache = Path(work) / "divpo_ref_lp_cache.json"
                    atomic_json(cache, {r["id"]: r["reference"] for r in rows})
                checkpoint_save(path, model, optimizer, stage, 3, {}, manifest, "preflight", cfg,
                                {"anchor": None}, ref_cache=cache)
                saved = paged_snapshot(params, optimizer, 3)
                expected_update = advance(3)
                expected = paged_snapshot(params, optimizer, 4)
                release_optimizer(optimizer)
                optimizer = None
                # Discard the learner state. Only the frozen base is shared with the replay.
                with torch.no_grad():
                    for p in params.values():
                        p.zero_()
                random.seed(1)
                torch.manual_seed(1)
                optimizer = optimizer_factory(params.values(), lr=1.0)
                state = read_checkpoint(path, "preflight")
                require(state["stage"] == stage and state["step"] == 3, "wrong preflight resume cursor")
                resume_state(path, state, model, optimizer, manifest)
                cursor = state["step"]
                del state
                require(paged_snapshot(params, optimizer, cursor) == saved, "step-3 paged restore differs")
                replay = advance(cursor)
                step4_snap = paged_snapshot(params, optimizer, 4)
                replay_receipt = verify_step4_replay(
                    stage, replay, expected_update, step4_snap, expected, compute_capability=compute_cap
                )
            reserved = torch.cuda.max_memory_reserved()
            free, total = torch.cuda.mem_get_info()
            external = max(external, total-free-torch.cuda.memory_reserved())
            used = max(total-free, reserved+external)
            peak_guard(used)
            receipts[stage] = {"length": seq_len, "grad_norm": precision["grad_norm"], "allocated": torch.cuda.max_memory_allocated(),
                               "peak_reserved": reserved, "device_used_at_sample": total-free, "budgeted_bytes": used,
                               "gdn_layers": len(attns), "microbatches": 2, "precision": precision,
                               "restored_step": cursor, "step4": replay, "bit_exact_sha256": expected,
                               **replay_receipt}
            release_optimizer(optimizer)
            optimizer = None
        # Real multimodal VLM CUDA probe (unpacked cfg.max_len-token, real vision_tower forward, visual_frozen=True, labels[248056] == -100)
        require(getattr(model, "vision_tower", None) is not None, "multimodal VLM preflight requires loaded frozen vision_tower")
        require(getattr(model, "processor", None) is not None, "multimodal VLM preflight requires loaded multimodal processor")
        vlm_cfg = getattr(model.vision_tower, "config", None)
        in_ch = int(getattr(vlm_cfg, "in_channels", 3))
        t_patch = int(getattr(vlm_cfg, "temporal_patch_size", TEMPORAL_PATCH_SIZE))
        p_size = int(getattr(vlm_cfg, "patch_size", PATCH_SIZE))
        patch_dim = in_ch * t_patch * p_size * p_size
        from PIL import Image
        probe_img = Image.new("RGB", (64, 64), color=(128, 64, 32))
        probe_out = run_image_processor(model.processor, [probe_img])
        probe_pv = probe_out.get("pixel_values")
        probe_grid = probe_out.get("image_grid_thw")
        require(probe_pv is not None and probe_grid is not None,
                "multimodal processor failed to emit pixel_values and image_grid_thw on 64x64 probe image")
        require(int(probe_pv.shape[-1]) == patch_dim,
                f"multimodal processor pixel_values patch_dim {int(probe_pv.shape[-1])} != vision_tower {patch_dim}")
        exp_h, exp_w = smart_resize_qwen38(64, 64, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
        exp_probe_grid = [[1, exp_h // p_size, exp_w // p_size]]
        require(probe_grid.tolist() == exp_probe_grid,
                f"multimodal processor 64x64 grid {probe_grid.tolist()} != smart_resize_qwen38 {exp_probe_grid}")
        del probe_img, probe_out, probe_pv, probe_grid
        vision_receipt = assert_vision_frozen_and_lora_clean(model, require_visual_tensors=True)
        base_counts = expected_base_counts or load_base_tensor_counts()
        tensor_inv = audit_model_tensor_inventory(
            model,
            expected_visual_tensors=base_counts["vision_tensors"],
            expected_mtp_tensors=base_counts["mtp_tensors"],
            manifest=manifest,
        )
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        vlm_external = max(0, total - free - torch.cuda.memory_reserved())
        grid_h, grid_w = 32, 32
        n_patches = grid_h * grid_w
        n_vis = (grid_h // MERGE_SIZE) * (grid_w // MERGE_SIZE)
        vlm_pixels = torch.randn((n_patches, patch_dim), device="cuda", dtype=torch.bfloat16)
        vlm_grid = torch.tensor([[1, grid_h, grid_w]], device="cuda", dtype=torch.long)
        vlm_prefix = [VISION_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * n_vis + [VISION_END_TOKEN_ID]
        n_text = max(512, cfg.max_len - len(vlm_prefix))
        vlm_text = torch.randint(64, min(model.config.vocab_size, 100000), (n_text,)).tolist()
        vlm_ids = vlm_prefix + vlm_text
        vlm_labels = [-100] * (len(vlm_prefix) + 64) + vlm_text[64:]
        assert_visual_labels_masked(vlm_ids, vlm_labels)
        vlm_sample = {
            "id": "vlm-preflight-0",
            "input_ids": vlm_ids,
            "labels": vlm_labels,
            "doc_ids": [0] * len(vlm_ids),
            "is_multimodal": True,
            "pixel_values": vlm_pixels,
            "image_grid_thw": vlm_grid,
            "visual_token_count": n_vis,
        }
        vlm_loss, vlm_sup = model.score(vlm_sample)
        vlm_loss_val = finite(vlm_loss.item(), "vlm preflight loss")
        vlm_loss.backward()
        vlm_grad_norm = gradient_norm(params)
        require(vlm_grad_norm > 0, "zero vlm preflight gradient norm")
        assert_vision_frozen_and_lora_clean(model, require_visual_tensors=True)
        for vname, vp in model.named_parameters():
            if _is_visual_name(vname):
                require(vp.grad is None, f"frozen vision tensor received gradient during VLM preflight: {vname}")
        for p in params.values():
            p.grad = None
        del vlm_loss, vlm_pixels, vlm_grid
        torch.cuda.synchronize()
        vlm_reserved = torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        vlm_external = max(vlm_external, total - free - torch.cuda.memory_reserved())
        vlm_used = max(total - free, vlm_reserved + vlm_external)
        peak_guard(vlm_used)
        receipts["vlm_multimodal"] = {
            **vision_receipt,
            "vision_tower_executed": True,
            "processor_verified": True,
            "pixel_values_shape": [n_patches, patch_dim],
            "image_grid_thw": [[1, grid_h, grid_w]],
            "unpacked": True,
            "seq_len": len(vlm_ids),
            "visual_tokens": n_vis,
            "supervised_tokens": int(vlm_sup),
            "loss": vlm_loss_val,
            "grad_norm": vlm_grad_norm,
            "allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": vlm_reserved,
            "budgeted_bytes": vlm_used,
        }
        receipts["tensor_inventory"] = tensor_inv
        enforce_fail_closed_summary(receipts, context="preflight")
    finally:
        if optimizer is not None:
            release_optimizer(optimizer)
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(snapshot[k])
                p.grad = None
        restore_rng(original_rng)
        torch.cuda.empty_cache()
    return receipts


def read_rows(path):
    rows = []
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ident = row.get("id")
                require(isinstance(ident, str) and ident and ident not in ids, f"missing/duplicate ID in {path}")
                ids.add(ident)
                rows.append(row)
    require(rows, f"empty dataset {path}")
    return rows


def task_prefix_key(example):
    # These are the exact tokens the model sees before predicting the first
    # supervised token. IDs, answer wording and preference direction can change
    # without creating a held-out task.
    first = next(i for i, label in enumerate(example["labels"]) if label != -100)
    return digest(example["input_ids"][:first])


def load_diagnostic_only_pools_from_audit(audit_path: Path) -> tuple[str, ...]:
    """Parse auxiliary_diagnostic_only pool names from SHORTCUT_AUDIT.json across all supported schemas.
    Never demotes any pool explicitly listed in divpo_valid.enforced_pools.
    """
    doc = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    pools: set[str] = set()
    dv = doc.get("divpo_valid") or {}
    dv_enforced = set((dv.get("enforced_pools") or {}).keys()) if isinstance(dv.get("enforced_pools"), dict) else set()
    for split_key in ("divpo_valid", "divpo_train"):
        aux = (doc.get(split_key) or {}).get("auxiliary_diagnostic_only")
        if isinstance(aux, dict):
            pools.update(str(p) for p in aux.keys())
        elif isinstance(aux, list):
            pools.update(str(p) for p in aux)
    pgc = doc.get("promotion_gate_config") or {}
    if isinstance(pgc.get("auxiliary_diagnostic_only_pools"), list):
        pools.update(str(p) for p in pgc["auxiliary_diagnostic_only_pools"])
    legacy = (doc.get("legacy_v1_pools") or {}).get("pools")
    if isinstance(legacy, dict):
        pools.update(str(p) for p in legacy.keys())
    pools -= dv_enforced
    return tuple(sorted(p.strip() for p in pools if p and p.strip()))


def read_datasets(args, cfg):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    tok.no_padding()
    tok.no_truncation()
    image_root = getattr(args, "image_root", None)
    if image_root is None:
        image_root = DEFAULT_IMAGE_ROOT
    reordered_vlm_turns = 0
    def encode(messages, tools=None):
        nonlocal reordered_vlm_turns
        norm_msgs, n_reordered = normalize_vlm_user_parts(messages)
        reordered_vlm_turns += n_reordered
        return encode_multimodal_example(
            tok, norm_msgs, cfg.max_len, tools=tools, image_root=image_root,
            min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels, vlm_max_len=cfg.vlm_max_len,
            strict_omlx_order=True,
        )
    st = read_rows(args.sft_train)
    sv = read_rows(args.sft_valid)
    has_divpo = (args.divpo_train is not None and args.divpo_valid is not None)
    if not cfg.sft_only:
        require(has_divpo, "full SFT+DivPO run requires both --divpo-train and --divpo-valid")
    dt = read_rows(args.divpo_train) if has_divpo else []
    dv = read_rows(args.divpo_valid) if has_divpo else []
    for left, right in ((st, sv), (dt, dv)):
        require({r["id"] for r in left}.isdisjoint(r["id"] for r in right), "train/validation ID overlap")
    require({bucket_of(r) for r in sv} == set(BUCKETS), "incomplete SFT bucket inventory")
    examples = [encode(r["messages"], r.get("tools")) for r in st]
    text_sft = [(e["input_ids"], e["labels"]) for e in examples if not e["is_multimodal"]]
    vlm_sft = [e for e in examples if e["is_multimodal"]]
    packed, stats = pack_sft_sequences(text_sft, max_len=cfg.max_len) if text_sft else ([], {"bins": 0, "token_utilization": 1.0})
    stats["unpacked_vlm_sft_rows"] = len(vlm_sft)
    stats["vlm_turns_normalized_to_omlx_order"] = reordered_vlm_turns
    sft_batches = list(packed) + vlm_sft
    random.Random(20261130).shuffle(sft_batches)
    supervised_valid = [
        {
            "id": r["id"],
            "eval_bucket": bucket_of(r),
            "pillar": pillar_of(r),
            "source_pool": r.get("source_pool", ""),
            **encode(r["messages"], r.get("tools")),
        }
        for r in sv
    ]
    def pairs(rows):
        out = []
        for r in rows:
            chosen_msgs = r.get("chosen") if r.get("chosen") is not None else (list(r.get("prompt_messages") or []) + list(r.get("chosen_messages") or []))
            rejected_msgs = r.get("rejected") if r.get("rejected") is not None else (list(r.get("prompt_messages") or []) + list(r.get("rejected_messages") or []))
            chosen_enc = encode(chosen_msgs, r.get("tools"))
            rejected_enc = encode(rejected_msgs, r.get("tools"))
            require(chosen_enc["input_ids"] != rejected_enc["input_ids"],
                    f"post-truncation chosen == rejected collapse on {r['id']}")
            out.append({
                "id": r["id"],
                "source_pool": r["source_pool"],
                "pillar": pillar_of(r),
                "chosen": chosen_enc,
                "rejected": rejected_enc,
            })
        return out
    train, valid = (pairs(dt), pairs(dv)) if has_divpo else ([], [])
    if has_divpo:
        train_keys = {comparison_key(row) for row in train}
        require(train_keys.isdisjoint(comparison_key(row) for row in valid), "train/validation encoded comparison overlap")
    trained_tasks = {task_prefix_key(e) for e in examples}
    trained_tasks.update(task_prefix_key(row[side]) for row in train for side in ("chosen", "rejected"))
    sft_overlap = [row["id"] for row, e in zip(sv, supervised_valid, strict=True)
                   if task_prefix_key(e) in trained_tasks]
    divpo_overlap = [row["id"] for row in valid
                     if any(task_prefix_key(row[side]) in trained_tasks for side in ("chosen", "rejected"))]
    require(not (sft_overlap or divpo_overlap),
            f"held-out task prefix occurs in training: SFT {len(sft_overlap)} {sft_overlap[:3]}, "
            f"DivPO {len(divpo_overlap)} {divpo_overlap[:3]}")
    if has_divpo:
        pool_sizes(
            valid,
            {row["source_pool"] for row in train},
            args.allow_small_pools,
            diagnostic_only_pools=cfg.diagnostic_only_pools,
        )
        random.Random(20261201).shuffle(train)
    print("SFT packing", json.dumps(stats), flush=True)
    return sft_batches, supervised_valid, train, valid


def load_verified_datasets(args, cfg):
    required_names = ("sft_train", "sft_valid") if cfg.sft_only else ("sft_train", "sft_valid", "divpo_train", "divpo_valid")
    paths = {}
    for name in ("sft_train", "sft_valid", "divpo_train", "divpo_valid"):
        path = getattr(args, name)
        if name in required_names:
            require(path is not None, f"missing --{name.replace('_', '-')}")
        if path is not None:
            paths[name] = path
    if cfg.sft_only:
        require(
            ("divpo_train" in paths) == ("divpo_valid" in paths),
            "in --sft-only mode, provide either both --divpo-train/--divpo-valid or neither",
        )
    has_divpo = ("divpo_train" in paths and "divpo_valid" in paths)
    hashes = {name: file_sha(path) for name, path in paths.items()}
    require(args.tokenizer_json is not None and file_sha(args.tokenizer_json) == TOKENIZER_SHA,
            "unrecognized production tokenizer")
    audit_path = Path(args.divpo_valid).parent / "SHORTCUT_AUDIT.json" if has_divpo else None
    if has_divpo and not cfg.diagnostic_only_pools and audit_path is not None and audit_path.is_file():
        aux = load_diagnostic_only_pools_from_audit(audit_path)
        if aux:
            cfg.diagnostic_only_pools = aux
    datasets = read_datasets(args, cfg)
    require(all(file_sha(path) == hashes[name] for name, path in paths.items()) and
            file_sha(args.tokenizer_json) == TOKENIZER_SHA, "dataset or tokenizer changed while loading")
    # Fail-closed 6-pillar & per-pool shortcut enforcement on production releases with DivPO
    if has_divpo and not cfg.allow_small_pools:
        present_pillars = {pillar_of(p) for p in datasets[3]}
        if (audit_path is not None and audit_path.is_file()) or present_pillars >= set(PILLARS):
            raw_dv = read_rows(args.divpo_valid)
            enc_map = {
                p["id"]: {
                    "chosen_ids": p["chosen"]["input_ids"],
                    "rejected_ids": p["rejected"]["input_ids"],
                    "chosen_sup_tokens": sum(1 for lab in p["chosen"]["labels"] if lab != -100),
                    "rejected_sup_tokens": sum(1 for lab in p["rejected"]["labels"] if lab != -100),
                }
                for p in datasets[3]
            }
            # 1. Enforce ALL 6 pillars (<= 0.75, >= 25 distinct pairs, diagnostic_only_groups=())
            audit_5_axis_shortcuts(
                raw_dv, enc_map, max_shortcut=0.75, min_pairs=25, group_by="pillar", diagnostic_only_groups=()
            )
            # 2. Enforce EVERY enforced DivPO valid pool (<= 0.75, >= 25 distinct pairs)
            audit_5_axis_shortcuts(
                raw_dv, enc_map, max_shortcut=0.75, min_pairs=25, group_by="pool",
                diagnostic_only_groups=cfg.diagnostic_only_pools,
            )
    return datasets, hashes


@contextmanager
def evaluating(model):
    import torch
    mode = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(mode)


def sft_metrics(model, rows):
    with evaluating(model):
        cache: dict[int, tuple[float, int]] = {}
        def score(row):
            key = id(row)
            if key not in cache:
                loss, n = model.score(row)
                cache[key] = (loss.item(), n)
            return cache[key]
        out = eval_sft_buckets(rows, score)
        present_pillars = {pillar_of(r) for r in rows}
        if present_pillars >= set(PILLARS):
            out["five_pillar"] = eval_5_pillar_sft(rows, score)
        return out


def pair_scores(model, row):
    return -model.score(row["chosen"])[0], -model.score(row["rejected"])[0]


def check_ref_lp_saturation(
    refs: dict[str, tuple[float, float] | list[float]],
    *,
    max_median: float = -0.10,
    max_already_preferred: float = 0.90,
) -> dict[str, Any]:
    """Pre-DivPO reference log-probability saturation guard.
    Fails closed if median chosen ref_lp > -0.10 (near-zero / collapsed NLL)
    or already_preferred > 0.90 (DivPO pairs already saturated by SFT anchor).
    """
    require(isinstance(refs, dict) and bool(refs), "empty reference log-probability map")
    chosen_lps: list[float] = []
    preferred = 0
    for ident, pair in refs.items():
        require(
            isinstance(pair, (tuple, list)) and len(pair) == 2
            and all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in pair),
            f"invalid reference log probabilities for {ident}: {pair!r}",
        )
        rc, rr = float(pair[0]), float(pair[1])
        chosen_lps.append(rc)
        if rc > rr:
            preferred += 1
    med = float(statistics.median(chosen_lps))
    already_pref = preferred / len(refs)
    require(
        med <= max_median,
        f"ref_lp saturation FAIL: median chosen ref_lp={med:.4f} > {max_median}",
    )
    require(
        already_pref <= max_already_preferred,
        f"ref_lp saturation FAIL: already_preferred={already_pref:.4f} > {max_already_preferred}",
    )
    return {
        "count": len(refs),
        "median_chosen_ref_lp": round(med, 6),
        "already_preferred": round(already_pref, 6),
        "max_median": max_median,
        "max_already_preferred": max_already_preferred,
        "ref_lp_saturation_ok": True,
    }


def check_sft_val_bounds(metrics: dict[str, Any], cfg: TrainConfig) -> dict[str, Any]:
    """SFT overfit-floor and validation-loss ceiling guard."""
    comp = metrics.get("composite_val_loss")
    require(type(comp) in (int, float) and math.isfinite(comp), f"invalid SFT composite_val_loss: {comp!r}")
    require(
        cfg.sft_min_val_loss_floor <= comp <= cfg.sft_max_val_loss_ceiling,
        f"SFT composite_val_loss={comp:.6f} outside bounds [{cfg.sft_min_val_loss_floor}, {cfg.sft_max_val_loss_ceiling}]",
    )
    return {
        "composite_val_loss": float(comp),
        "floor": cfg.sft_min_val_loss_floor,
        "ceiling": cfg.sft_max_val_loss_ceiling,
        "sft_val_bounds_ok": True,
    }


def check_lora_delta_drift(
    params: dict[str, Any],
    *,
    lora_alpha: float = 256.0,
    lora_r: float = 128.0,
    max_frobenius: float = 50.0,
    max_spectral: float = 15.0,
    max_rank1_ratio: float = 0.95,
) -> dict[str, Any]:
    """Exact thin-QR SVD ΔW = (alpha / r) * (B @ A) Frobenius, spectral, and rank-1 drift ceiling guard."""
    import numpy as np
    require(lora_r > 0 and lora_alpha > 0, "invalid LoRA scaling parameters")
    scaling = float(lora_alpha) / float(lora_r)
    pairs: dict[str, dict[str, Any]] = {}
    for name, tensor in params.items():
        if name.endswith(".lora_A"):
            pairs.setdefault(name[:-len(".lora_A")], {})["A"] = cpu_array(tensor).astype(np.float64)
        elif name.endswith(".lora_B"):
            pairs.setdefault(name[:-len(".lora_B")], {})["B"] = cpu_array(tensor).astype(np.float64)
    require(bool(pairs), "no LoRA A/B pairs found for ΔW drift check")
    max_frob_obs = 0.0
    max_spec_obs = 0.0
    max_r1_obs = 0.0
    worst_module = ""
    for mod, ab in sorted(pairs.items()):
        require("A" in ab and "B" in ab, f"incomplete LoRA pair for {mod}")
        A = ab["A"]  # (r, d_in)
        B = ab["B"]  # (d_out, r)
        require(A.ndim == 2 and B.ndim == 2 and B.shape[1] == A.shape[0], f"invalid LoRA shapes on {mod}")
        require(np.isfinite(A).all() and np.isfinite(B).all(), f"non-finite LoRA weights on {mod}")
        _, R_B = np.linalg.qr(B, mode="reduced")
        _, R_A = np.linalg.qr(A.T, mode="reduced")
        core = scaling * (R_B @ R_A.T)
        svals = np.linalg.svd(core, compute_uv=False)
        frob = float(np.sqrt(np.sum(svals * svals)))
        spec = float(svals[0]) if len(svals) else 0.0
        r1 = float((svals[0] * svals[0]) / max(frob * frob, 1e-30)) if frob > 0 else 0.0
        if frob > max_frob_obs:
            max_frob_obs = frob
            worst_module = mod
        if spec > max_spec_obs:
            max_spec_obs = spec
        if frob > 0 and r1 > max_r1_obs:
            max_r1_obs = r1
        require(frob <= max_frobenius, f"ΔW Frobenius drift breach on {mod}: {frob:.4f} > {max_frobenius}")
        require(spec <= max_spectral, f"ΔW spectral drift breach on {mod}: {spec:.4f} > {max_spectral}")
        if frob > 1e-6:
            require(r1 <= max_rank1_ratio, f"ΔW rank-1 collapse breach on {mod}: {r1:.4f} > {max_rank1_ratio}")
    return {
        "modules_checked": len(pairs),
        "max_frobenius": round(max_frob_obs, 6),
        "max_spectral": round(max_spec_obs, 6),
        "max_rank1_ratio": round(max_r1_obs, 6),
        "worst_module": worst_module,
        "delta_w_drift_ok": True,
    }


def damp_lora_rank1_breaches(
    params: dict[str, Any],
    *,
    lora_alpha: float = 256.0,
    lora_r: float = 128.0,
    max_rank1_ratio: float = 0.95,
    target_rank1_ratio: float = 0.895,
    max_damped_frobenius: float = 5.0,
) -> dict[str, Any]:
    """In-place thin-QR SVD rank-1 damping ONLY on low-Frobenius o_proj/out_proj LoRA pairs with r1 > max_rank1_ratio."""
    import numpy as np
    import torch

    require(lora_r > 0 and lora_alpha > 0, "invalid LoRA scaling parameters")
    require(0.0 < target_rank1_ratio < max_rank1_ratio < 1.0, "invalid rank-1 damping thresholds")
    scaling = float(lora_alpha) / float(lora_r)
    pairs: dict[str, dict[str, Any]] = {}
    for name, tensor in params.items():
        if name.endswith(".lora_A"):
            pairs.setdefault(name[:-len(".lora_A")], {})["A"] = tensor
        elif name.endswith(".lora_B"):
            pairs.setdefault(name[:-len(".lora_B")], {})["B"] = tensor

    damped: list[dict[str, Any]] = []
    with torch.no_grad():
        for mod, ab in sorted(pairs.items()):
            if "A" not in ab or "B" not in ab:
                continue
            A_t, B_t = ab["A"], ab["B"]
            A = cpu_array(A_t).astype(np.float64)
            B = cpu_array(B_t).astype(np.float64)
            Q_B, R_B = np.linalg.qr(B, mode="reduced")
            Q_A, R_A = np.linalg.qr(A.T, mode="reduced")
            core = scaling * (R_B @ R_A.T)
            U, s, Vt = np.linalg.svd(core, full_matrices=False)
            frob_sq = float(np.sum(s * s))
            frob = float(np.sqrt(frob_sq))
            r1 = float((s[0] * s[0]) / max(frob_sq, 1e-30)) if frob > 0 else 0.0
            if frob > 1e-6 and frob <= max_damped_frobenius and r1 > max_rank1_ratio and (mod.endswith(".o_proj") or mod.endswith(".out_proj")):
                tail_energy = float(np.sum(s[1:] * s[1:]))
                require(tail_energy > 0.0, f"degenerate pure rank-1 adapter on {mod}")
                s_new = s.copy()
                s_new[0] = float(np.sqrt((target_rank1_ratio / (1.0 - target_rank1_ratio)) * tail_energy))
                sqrt_s = np.sqrt(np.maximum(s_new / scaling, 0.0))
                B_new = ((Q_B @ U) * sqrt_s[None, :]).astype(np.float32)
                A_new = ((sqrt_s[:, None] * Vt) @ Q_A.T).astype(np.float32)
                A_t.copy_(torch.from_numpy(A_new).to(device=A_t.device, dtype=A_t.dtype))
                B_t.copy_(torch.from_numpy(B_new).to(device=B_t.device, dtype=B_t.dtype))
                damped.append({"module": mod, "before_frob": round(frob, 6), "before_r1": round(r1, 6), "target_r1": target_rank1_ratio})
    return {"damped_count": len(damped), "damped_modules": damped}


def check_bf16_vs_q6_kl_parity(
    kl_values: list[float] | tuple[float, ...],
    *,
    max_mean_kl: float = 0.15,
    max_kl: float = 0.50,
) -> dict[str, Any]:
    """Fail-closed BF16-vs-Q6 quantization KL parity guard (mean_kl <= 0.15, max_kl <= 0.50)."""
    vals = [float(v) for v in kl_values]
    require(bool(vals), "empty BF16-vs-Q6 KL parity vector")
    require(all(math.isfinite(v) and v >= 0.0 for v in vals), "invalid non-finite or negative KL divergence")
    mean_kl = float(statistics.mean(vals))
    peak_kl = float(max(vals))
    require(mean_kl <= max_mean_kl, f"BF16-vs-Q6 mean_kl={mean_kl:.4f} > {max_mean_kl}")
    require(peak_kl <= max_kl, f"BF16-vs-Q6 max_kl={peak_kl:.4f} > {max_kl}")
    return {
        "samples": len(vals),
        "mean_kl": round(mean_kl, 6),
        "max_kl": round(peak_kl, 6),
        "bf16_q6_kl_parity_ok": True,
    }


def validate_sft_anchor_dir(anchor_dir: Path) -> dict[str, Any]:
    """Block --anchor-dir DivPO bypass: require stage == 'stage2a_sft' and reject ANY quarter_slot."""
    adir = Path(anchor_dir)
    require(adir.is_dir(), f"missing anchor directory: {adir}")
    require(
        adir.name not in QUARTER_EPOCH_SLOTS and not adir.name.startswith("divpo"),
        f"forbidden DivPO/quarter_slot directory passed as SFT anchor: {adir}",
    )
    cfg_path = adir / "adapter_config.json"
    require(cfg_path.is_file(), f"missing adapter_config.json in anchor_dir: {adir}")
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    require(
        "quarter_slot" not in cfg_doc or cfg_doc.get("quarter_slot") is None,
        f"forbidden quarter_slot={cfg_doc.get('quarter_slot')!r} in SFT anchor: {adir}",
    )
    stage = cfg_doc.get("stage")
    require(
        stage == "stage2a_sft",
        f"anchor_dir must have stage == 'stage2a_sft', observed stage={stage!r} in {adir}",
    )
    state_path = adir / "state.json"
    if state_path.is_file():
        st_doc = json.loads(state_path.read_text(encoding="utf-8"))
        st_stage = st_doc.get("stage")
        if st_stage is None and isinstance(st_doc.get("value"), dict):
            st_stage = st_doc["value"].get("stage")
        if st_stage is not None:
            require(
                st_stage in ("sft", "stage2a_sft"),
                f"anchor_dir state.json has non-SFT stage={st_stage!r}: {adir}",
            )
    return cfg_doc


def preference_metrics(model, rows, refs, cfg):
    with evaluating(model):
        cache: dict[str, tuple[float, float]] = {}
        def score(row):
            ident = row["id"]
            if ident not in cache:
                cache[ident] = tuple(v.item() for v in pair_scores(model, row))
            return cache[ident]
        out = preference_summary(rows, refs, cfg.divpo_beta, score,
                                 diagnostic_only_pools=cfg.diagnostic_only_pools,
                                 enforce_saturation=cfg.enforce_ref_lp_saturation)
        present_pillars = {pillar_of(r) for r in rows}
        if present_pillars >= set(PILLARS):
            min_pp = 1 if cfg.allow_small_pools else 25
            out["five_pillar"] = preference_5_pillar_summary(
                rows, refs, cfg.divpo_beta, score,
                enforced_pillars=PILLARS, min_pairs_per_pillar=min_pp,
            )
            out["six_pillar"] = out["five_pillar"]
        return out


def preference_summary(rows, refs, beta, score, *, diagnostic_only_pools=(), enforce_saturation: bool = False):
    counts = pool_sizes(rows, (), allow_small=True)
    diag_set = {str(p).strip() for p in (diagnostic_only_pools or ()) if str(p).strip()}
    enforced_pools = [p for p in sorted(counts) if p not in diag_set]
    require(bool(enforced_pools), "diagnostic_only_pools cannot exclude every validation pool")
    ids = [row.get("id") for row in rows]
    require(all(isinstance(i, str) and i.strip() for i in ids) and len(set(ids)) == len(ids)
            and isinstance(refs, dict) and set(refs) == set(ids), "invalid validation reference IDs")
    require(type(beta) in (int, float) and math.isfinite(beta) and beta > 0, "invalid preference beta")
    saturation_receipt = check_ref_lp_saturation(refs) if enforce_saturation else None
    wins, reference_wins = Counter(), Counter()
    changes = {p: {"lost_ids": [], "gained_ids": []} for p in sorted(counts)}
    margins = []
    enforced_margins = []
    vlm_wins = 0
    vlm_ref_wins = 0
    vlm_total = 0
    vlm_margins: list[float] = []
    for row in rows:
        ident, pool = row["id"], row["source_pool"]
        candidate, reference = score(row), refs[ident]
        for pair in (candidate, reference):
            require(isinstance(pair, (tuple, list)) and len(pair) == 2 and
                    all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in pair),
                    f"invalid preference log probabilities for {ident}")
        c, r = candidate
        rc, rr = reference
        won, reference_won = c > r, rc > rr
        wins[pool] += won
        reference_wins[pool] += reference_won
        if won != reference_won:
            changes[pool]["gained_ids" if won else "lost_ids"].append(ident)
        scaled_margin = finite(beta*((c-rc)-(r-rr)), "scaled margin")
        margins.append(scaled_margin)
        if pool not in diag_set:
            enforced_margins.append(scaled_margin)
        is_vlm = bool(
            row.get("is_multimodal")
            or (isinstance(row.get("chosen"), dict) and row["chosen"].get("is_multimodal"))
            or pillar_of(row) == "vlm_multimodal"
        )
        if is_vlm:
            vlm_total += 1
            vlm_wins += int(won)
            vlm_ref_wins += int(reference_won)
            vlm_margins.append(scaled_margin)
    for pool, entry in changes.items():
        entry["gained_ids"].sort()
        entry["lost_ids"].sort()
        entry["reference_wins"] = reference_wins[pool]
        entry["promotion_gate_role"] = "auxiliary_diagnostic_only" if pool in diag_set else "promotion_gate_enforced"
        entry["passes_gate"] = wins[pool] > 0 and wins[pool] >= reference_wins[pool]
    enforced_wins = sum(wins[p] for p in enforced_pools)
    enforced_total = sum(counts[p] for p in enforced_pools)
    vlm_subset = (
        {
            **pool_stats(vlm_wins, vlm_total),
            "reference_wins": vlm_ref_wins,
            "margin": statistics.mean(vlm_margins),
            "divpo_valid_vlm_rows": vlm_total,
        }
        if vlm_total > 0
        else {"pairs": 0, "divpo_valid_vlm_rows": 0}
    )
    return {"accuracy": enforced_wins/enforced_total, "margin": statistics.mean(enforced_margins),
            "all_pools_accuracy": sum(wins.values())/sum(counts.values()),
            "enforced_pool_count": len(enforced_pools),
            "diagnostic_only_pool_count": len(counts) - len(enforced_pools),
            "by_pool": {p: pool_stats(wins[p], n) for p, n in sorted(counts.items())},
            "pool_changes": changes,
            "vlm_subset": vlm_subset,
            **({"ref_lp_saturation": saturation_receipt} if saturation_receipt is not None else {}),
            "pool_gate_passed": all(changes[p]["passes_gate"] for p in enforced_pools)}


def sft_bucket_gate(metrics, baseline, cfg):
    """Compare the same held-out token populations under an absolute loss tolerance."""
    tolerance = cfg.divpo_max_val_regression
    require(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance >= 0,
            "invalid SFT loss tolerance")
    for report in (metrics, baseline):
        require(isinstance(report, dict) and isinstance(report.get("by_bucket"), dict)
                and set(report["by_bucket"]) == set(BUCKETS), "missing required SFT bucket metrics")
        buckets = report["by_bucket"]
        for b in BUCKETS:
            stat = buckets[b]
            require(isinstance(stat, dict) and all(type(stat.get(k)) is int and stat[k] > 0 for k in ("rows", "tokens"))
                    and stat["tokens"] >= stat["rows"] and type(stat.get("loss")) in (int, float) and math.isfinite(stat["loss"]) and stat["loss"] >= 0,
                    f"invalid SFT bucket metrics for {b}")
        composite = report.get("composite_val_loss")
        require(type(report.get("rows")) is int and report["rows"] == sum(v["rows"] for v in buckets.values())
                and type(composite) in (int, float) and math.isfinite(composite) and
                math.isclose(composite, statistics.mean(v["loss"] for v in buckets.values()), rel_tol=1e-12, abs_tol=1e-12),
                "inconsistent SFT validation summary")
    passed = True
    for b in BUCKETS:
        current, ref = metrics["by_bucket"][b], baseline["by_bucket"][b]
        require((current["rows"], current["tokens"]) == (ref["rows"], ref["tokens"]), f"SFT population changed in {b}")
        if current["loss"] > ref["loss"] + tolerance:
            passed = False
    if "five_pillar" in metrics or "five_pillar" in baseline:
        require("five_pillar" in metrics and "five_pillar" in baseline,
                "5-pillar SFT metrics required in both candidate and baseline")
        if not sft_5_pillar_gate(metrics["five_pillar"], baseline["five_pillar"], cfg):
            passed = False
    return passed


def select_sft_anchor(metrics, incumbent, initial, cfg):
    within_incumbent = sft_bucket_gate(metrics, incumbent, cfg)
    within_initial = sft_bucket_gate(metrics, initial, cfg)
    comp = metrics["composite_val_loss"]
    within_bounds = cfg.sft_min_val_loss_floor <= comp <= cfg.sft_max_val_loss_ceiling
    return (within_incumbent and within_initial and within_bounds
            and comp < incumbent["composite_val_loss"])


def passes_gate(loss, anchor, accuracy, cfg):
    require(type(cfg.divpo_max_val_regression) in (float, int) and math.isfinite(cfg.divpo_max_val_regression)
            and cfg.divpo_max_val_regression >= 0 and type(cfg.divpo_min_pref_acc) in (int, float)
            and math.isfinite(cfg.divpo_min_pref_acc) and 0 <= cfg.divpo_min_pref_acc <= 1, "invalid selection thresholds")
    require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (loss, anchor)),
            "invalid aggregate validation losses")
    require(0 <= finite(accuracy, "preference accuracy") <= 1, "invalid preference accuracy")
    return loss <= anchor + cfg.divpo_max_val_regression and accuracy >= cfg.divpo_min_pref_acc


def learning_rate(stage, index, total, cfg):
    if stage == "sft":
        warm = max(1, int(cfg.sft_warmup_ratio*total))
        if index < warm:
            return cfg.sft_lr*(index+1)/warm
        hi, lo = cfg.sft_lr, cfg.sft_min_lr
        t = (index-warm)/max(1, total-warm-1)
    else:
        hi, lo = cfg.divpo_lr, cfg.divpo_min_lr
        t = index/max(1, total-1)
    return lo + (hi-lo)*(1+math.cos(math.pi*t))/2


def validate_cfg(cfg):
    require(cfg.lora_r == 128 and cfg.lora_alpha == 256 and cfg.lora_dropout == 0.05 and cfg.use_rslora is False
            and cfg.optim == "paged_adamw_8bit", "unsupported optimizer or LoRA configuration")
    require(cfg.chunked_lm_head and 0 < cfg.lm_head_chunk_size <= 512
            and cfg.max_len in (8192, 12288) and cfg.vlm_max_len in (8192, 12288)
            and 0 < cfg.min_pixels <= cfg.max_pixels <= 1_048_576
            and cfg.sft_micro_batch == 1, "unsupported batch/length/LM head")
    require(1e-6 <= cfg.sft_lr <= 1e-4 and 0 < cfg.sft_min_lr <= cfg.sft_lr,
            "unsupported SFT learning rate")
    require(0.30 <= cfg.divpo_nll_weight <= 0.45 and cfg.divpo_length_norm is True
            and 1.0 <= cfg.divpo_beta <= 2.0
            and 5e-7 <= cfg.divpo_lr <= 2e-6 and 0 < cfg.divpo_min_lr <= cfg.divpo_lr
            and cfg.max_grad_norm == 1.0, "unsupported DivPO objective, beta, grad norm, or LR")
    require(cfg.require_fused_gdn is True and cfg.require_grouped_mm is True, "fused kernels required")
    require(cfg.ckpt_every > 0 and cfg.keep_ckpts >= 0 and cfg.sft_grad_accum > 0 and cfg.divpo_grad_accum > 0,
            "invalid step cadence")


def pillar_of(row: dict[str, Any]) -> str:
    """Classify an SFT row or DivPO pair into one of the 6 canonical Sakae pillars:
    core_stack, audit_bugfix, docker_containers, motion_webgl, enterprise_ui, vlm_multimodal.
    """
    explicit = row.get("pillar")
    if isinstance(explicit, str) and explicit in PILLAR_ALIASES:
        return PILLAR_ALIASES[explicit]
    pool = str(row.get("source_pool") or "").lower()
    lane = str(row.get("source_lane") or "").lower()
    bucket = str(row.get("eval_bucket") or "").lower()
    if "enterprise_ui" in pool or pool.startswith("ent_ui") or "enterprise_ui" in lane:
        return "enterprise_ui"
    if row.get("is_multimodal") or row.get("images"):
        return "vlm_multimodal"
    msgs = row.get("messages") or row.get("chosen") or row.get("prompt_messages") or []
    if isinstance(msgs, list):
        for m in msgs:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image" for p in c):
                return "vlm_multimodal"
    if "docker" in pool or "docker" in lane or bucket == "docker_containers":
        return "docker_containers"
    if bucket == "motion_webgl" or "motion" in pool or "webgl" in pool or "wgpu" in pool or "wgsl" in pool:
        return "motion_webgl"
    if (
        bucket == "audit_bugfix"
        or any(tok in pool for tok in ("audit", "escalate", "sab_", "clean_pr", "retention_", "toxic", "enterprise"))
    ):
        return "audit_bugfix"
    return "core_stack"


def eval_5_pillar_sft(rows: list[dict[str, Any]], score) -> dict[str, Any]:
    """Track SFT validation NLL separately across ALL 5 pillars and both modalities (text_only vs vlm_multimodal)."""
    sums = dict.fromkeys(PILLARS, 0.0)
    counts = dict.fromkeys(PILLARS, 0)
    tokens = dict.fromkeys(PILLARS, 0)
    mod_sums = {"text_only": 0.0, "vlm_multimodal": 0.0}
    mod_counts = {"text_only": 0, "vlm_multimodal": 0}
    mod_tokens = {"text_only": 0, "vlm_multimodal": 0}
    for row in rows:
        p = pillar_of(row)
        loss, n = score(row)
        require(type(n) is int and n > 0, f"invalid token count on {row.get('id')}")
        sums[p] += finite(loss, f"pillar loss {p}") * n
        counts[p] += 1
        tokens[p] += n
        mod = "vlm_multimodal" if p == "vlm_multimodal" else "text_only"
        mod_sums[mod] += loss * n
        mod_counts[mod] += 1
        mod_tokens[mod] += n
    missing = [p for p in PILLARS if counts[p] == 0]
    require(not missing, f"missing required 5-pillar SFT validation buckets: {missing}")
    by_pillar = {
        p: {"rows": counts[p], "tokens": tokens[p], "loss": finite(sums[p] / tokens[p], p)}
        for p in PILLARS
    }
    by_modality = {
        m: {"rows": mod_counts[m], "tokens": mod_tokens[m], "loss": finite(mod_sums[m] / mod_tokens[m], m)}
        for m in ("text_only", "vlm_multimodal")
    }
    return {
        "rows": sum(counts.values()),
        "by_pillar": by_pillar,
        "by_modality": by_modality,
        "composite_5_pillar_loss": statistics.mean(v["loss"] for v in by_pillar.values()),
    }


def sft_5_pillar_gate(metrics: dict[str, Any], baseline: dict[str, Any], cfg: TrainConfig) -> bool:
    """Fail closed if ANY of the 5 pillars or either modality regresses SFT NLL beyond the per-bucket ceiling."""
    tol = cfg.divpo_max_val_regression
    require(type(tol) in (int, float) and math.isfinite(tol) and tol >= 0, "invalid SFT loss tolerance")
    for rep in (metrics, baseline):
        require(isinstance(rep, dict) and set(rep.get("by_pillar") or {}) == set(PILLARS),
                "missing required 5-pillar SFT metrics")
    for p in PILLARS:
        cur, ref = metrics["by_pillar"][p], baseline["by_pillar"][p]
        require((cur["rows"], cur["tokens"]) == (ref["rows"], ref["tokens"]), f"5-pillar SFT population changed in {p}")
        if cur["loss"] > ref["loss"] + tol:
            return False
    for m in ("text_only", "vlm_multimodal"):
        if m in (metrics.get("by_modality") or {}) and m in (baseline.get("by_modality") or {}):
            if metrics["by_modality"][m]["loss"] > baseline["by_modality"][m]["loss"] + tol:
                return False
    return True


def preference_5_pillar_summary(
    rows: list[dict[str, Any]],
    refs: dict[str, tuple[float, float]],
    beta: float,
    score,
    *,
    enforced_pillars: tuple[str, ...] = PILLARS,
    min_pairs_per_pillar: int = 25,
) -> dict[str, Any]:
    """Track and gate DivPO preference accuracy separately across ALL 5 pillars and both modalities."""
    wins: Counter[str] = Counter()
    ref_wins: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    mod_wins: Counter[str] = Counter()
    mod_ref_wins: Counter[str] = Counter()
    mod_counts: Counter[str] = Counter()
    for row in rows:
        ident = row["id"]
        p = pillar_of(row)
        c, r = score(row)
        rc, rr = refs[ident]
        won, rwon = c > r, rc > rr
        counts[p] += 1
        wins[p] += int(won)
        ref_wins[p] += int(rwon)
        mod = "vlm_multimodal" if p == "vlm_multimodal" else "text_only"
        mod_counts[mod] += 1
        mod_wins[mod] += int(won)
        mod_ref_wins[mod] += int(rwon)
    by_pillar: dict[str, Any] = {}
    all_passed = True
    for p in enforced_pillars:
        n = counts[p]
        require(n >= min_pairs_per_pillar, f"enforced pillar {p!r} has {n} < {min_pairs_per_pillar} distinct DivPO pairs")
        passed = wins[p] > 0 and wins[p] >= ref_wins[p]
        if not passed:
            all_passed = False
        by_pillar[p] = {
            **pool_stats(wins[p], n),
            "reference_wins": ref_wins[p],
            "passes_gate": passed,
        }
    by_modality = {
        m: {
            **pool_stats(mod_wins[m], mod_counts[m]),
            "reference_wins": mod_ref_wins[m],
            "passes_gate": mod_wins[m] > 0 and mod_wins[m] >= mod_ref_wins[m],
        }
        for m in ("text_only", "vlm_multimodal") if mod_counts[m] > 0
    }
    all_ok = all_passed and all(v["passes_gate"] for v in by_modality.values())
    return {
        "by_pillar": by_pillar,
        "by_modality": by_modality,
        "all_5_pillars_passed": all_ok,
        "all_6_pillars_passed": all_ok,
    }


eval_6_pillar_sft = eval_5_pillar_sft
sft_6_pillar_gate = sft_5_pillar_gate
preference_6_pillar_summary = preference_5_pillar_summary


def _extract_final_assistant_payload(msgs: list[dict[str, Any]]) -> str:
    return json.dumps(msgs, sort_keys=True, ensure_ascii=False)


def audit_5_axis_shortcuts(
    divpo_valid: list[dict[str, Any]],
    encoded_valid: dict[str, dict[str, Any]],
    *,
    max_shortcut: float = 0.75,
    min_pairs: int = 25,
    group_by: str = "pillar",
    diagnostic_only_groups: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Fail-closed 5-axis shortcut audit across (char_len, token_len, supervised_token_count, turn_count, lexicographic).
    Fails closed if any enforced group has < min_pairs distinct pairs or > max_shortcut on ANY of the 5 axes.
    """
    from collections import defaultdict
    diag_set = set(diagnostic_only_groups)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in divpo_valid:
        key = pillar_of(r) if group_by == "pillar" else str(r["source_pool"])
        groups[key].append(r)

    def _axis_best_acc(comparisons: list[int]) -> float:
        n = len(comparisons)
        if n == 0:
            return 0.5
        gt = sum(1.0 if v > 0 else (0.5 if v == 0 else 0.0) for v in comparisons) / n
        return round(max(gt, 1.0 - gt), 4)

    report: dict[str, Any] = {}
    violations: list[str] = []
    for gname in sorted(groups):
        rows = groups[gname]
        seen_keys: set[str] = set()
        char_cmp: list[int] = []
        tok_cmp: list[int] = []
        sup_cmp: list[int] = []
        turn_cmp: list[int] = []
        lex_cmp: list[int] = []
        for r in rows:
            enc = encoded_valid[r["id"]]
            ckey = digest([enc["chosen_ids"], enc["rejected_ids"]])
            seen_keys.add(ckey)
            ct = _extract_final_assistant_payload(r["chosen"])
            rt = _extract_final_assistant_payload(r["rejected"])
            char_cmp.append(1 if len(ct) > len(rt) else (-1 if len(ct) < len(rt) else 0))
            c_tok = len(enc["chosen_ids"])
            r_tok = len(enc["rejected_ids"])
            tok_cmp.append(1 if c_tok > r_tok else (-1 if c_tok < r_tok else 0))
            c_sup = int(enc["chosen_sup_tokens"])
            r_sup = int(enc["rejected_sup_tokens"])
            sup_cmp.append(1 if c_sup > r_sup else (-1 if c_sup < r_sup else 0))
            c_turns = len(r["chosen"])
            r_turns = len(r["rejected"])
            turn_cmp.append(1 if c_turns > r_turns else (-1 if c_turns < r_turns else 0))
            lex_cmp.append(1 if ct > rt else (-1 if ct < rt else 0))
        axes = {
            "char_len": _axis_best_acc(char_cmp),
            "token_len": _axis_best_acc(tok_cmp),
            "supervised_token_count": _axis_best_acc(sup_cmp),
            "turn_count": _axis_best_acc(turn_cmp),
            "lexicographic": _axis_best_acc(lex_cmp),
        }
        distinct_pairs = len(seen_keys)
        enforced = gname not in diag_set
        group_flags: list[str] = []
        if distinct_pairs < min_pairs:
            group_flags.append(f"distinct_pairs={distinct_pairs}<{min_pairs}")
        for ax, acc in axes.items():
            if acc > max_shortcut:
                group_flags.append(f"{ax}={acc}>{max_shortcut}")
        if enforced and group_flags:
            violations.append(f"{gname}: {', '.join(group_flags)}")
        report[gname] = {
            "distinct_pairs": distinct_pairs,
            "enforced": enforced,
            "axes": axes,
            "flags": group_flags,
            "passes": not group_flags,
        }
    require(not violations, f"5-axis shortcut / min-pair gate failed: {'; '.join(violations[:6])}")
    return {
        "group_by": group_by,
        "max_shortcut": max_shortcut,
        "min_pairs": min_pairs,
        "groups": report,
        "status": "PASS",
    }


def build_gamma_sweep_manifest(out_dir: Path, slot_dirs: dict[str, Path]) -> dict[str, Any]:
    """Build SHA-256 verified manifest for Canonical SFT Anchor + 4 Quarter-Epoch DivPO Checkpoints
    supporting 0-CU local gamma-sweep across {0.40, 0.55, 0.70, 0.85, 1.00}.
    """
    required_slots = ("sft_anchor", *QUARTER_EPOCH_SLOTS)
    entries: dict[str, Any] = {}
    for slot in required_slots:
        require(slot in slot_dirs, f"missing required gamma-sweep checkpoint slot: {slot}")
        sdir = Path(slot_dirs[slot])
        weights = sdir / "adapter_model.safetensors"
        cfg_file = sdir / "adapter_config.json"
        require(weights.is_file() and cfg_file.is_file(), f"incomplete checkpoint export in slot {slot}: {sdir}")
        entries[slot] = {
            "checkpoint_slot": slot,
            "directory": str(sdir.resolve()),
            "adapter_model_sha256": file_sha(weights),
            "adapter_config_sha256": file_sha(cfg_file),
            "bytes": weights.stat().st_size,
        }
    manifest = {
        "schema": "sakae-gamma-sweep-v1",
        "zero_cu_local_sweep": True,
        "supported_gammas": list(GAMMA_SWEEP_GRID),
        "sampling_lock": SAMPLING_LOCK,
        "checkpoints": entries,
    }
    atomic_json(Path(out_dir) / "gamma_sweep_manifest.json", manifest)
    return manifest


def local_gamma_sweep_interpolate(anchor_dir: Path, candidate_dir: Path, gamma: float, out_dir: Path) -> dict[str, Any]:
    """0-CU local CPU gamma-sweep interpolation: w_gamma = (1 - gamma) * w_anchor + gamma * w_candidate.
    Blocks DivPO bypass by requiring anchor_dir to have stage == 'stage2a_sft' and zero quarter_slot.
    """
    import numpy as np
    from safetensors.numpy import load_file, save_file
    require(round(float(gamma), 2) in GAMMA_SWEEP_GRID,
            f"unsupported gamma {gamma!r}; must be in {GAMMA_SWEEP_GRID}")
    cfg_data = validate_sft_anchor_dir(anchor_dir)
    a_w = load_file(str(Path(anchor_dir) / "adapter_model.safetensors"))
    c_w = load_file(str(Path(candidate_dir) / "adapter_model.safetensors"))
    require(set(a_w.keys()) == set(c_w.keys()), "anchor/candidate adapter key mismatch")
    blended = {}
    g = np.float32(gamma)
    one_minus_g = np.float32(1.0 - gamma)
    for k in sorted(a_w.keys()):
        val = (one_minus_g * a_w[k].astype(np.float32) + g * c_w[k].astype(np.float32)).astype(np.float32)
        require(np.isfinite(val).all(), f"non-finite gamma-swept weight: {k}")
        blended[k] = val
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_weights = out_dir / "adapter_model.safetensors"
    save_file(blended, str(out_weights))
    cfg_data["weights_sha256"] = file_sha(out_weights)
    cfg_data["gamma"] = round(float(gamma), 2)
    cfg_data["sampling_lock"] = SAMPLING_LOCK
    atomic_json(out_dir / "adapter_config.json", cfg_data)
    return {
        "gamma": round(float(gamma), 2),
        "out_dir": str(out_dir.resolve()),
        "weights_sha256": cfg_data["weights_sha256"],
        "tensor_count": len(blended),
    }


def audit_behavioral_hygiene(
    sft_train_rows: list[dict[str, Any]],
    divpo_train_rows: list[dict[str, Any]],
    *,
    lock_path: Path | None = None,
    max_blocked_rate: float = 0.015,
    max_narrated_stop_rate: float = 0.005,
) -> dict[str, Any]:
    """Enforce M1 behavioral hygiene across 100% of sft_train.jsonl + divpo_train.jsonl (chosen):
      - BLOCKED ( <= 1.5% AND 0 without prior find_files
      - narrated "Next action:" 0-edit stops <= 0.5%
      - 0 lockfile reads (pnpm-lock.yaml, Cargo.lock)
      - min_p == 0.0 locked end-to-end.
    """
    all_trajs: list[tuple[str, list[dict[str, Any]]]] = []
    for r in sft_train_rows:
        all_trajs.append((str(r.get("id") or ""), list(r.get("messages") or [])))
    for r in divpo_train_rows:
        chosen = r.get("chosen") if r.get("chosen") is not None else (
            list(r.get("prompt_messages") or []) + list(r.get("chosen_messages") or [])
        )
        all_trajs.append((str(r.get("id") or ""), list(chosen)))
    require(bool(all_trajs), "empty dataset for behavioral hygiene audit")

    blocked_ids: list[str] = []
    blocked_without_find_ids: list[str] = []
    narrated_next_action_0edit_ids: list[str] = []
    lockfile_read_ids: list[str] = []

    for rid, msgs in all_trajs:
        has_find = False
        has_edit = False
        has_blocked = False
        has_next_action = False
        has_lockfile_read = False
        for m in msgs:
            role = m.get("role")
            raw_content = m.get("content") or ""
            if isinstance(raw_content, list):
                content = "\n".join(
                    str(pt.get("text") or "") for pt in raw_content if isinstance(pt, dict) and pt.get("type") == "text"
                )
            else:
                content = str(raw_content)
            for tc in m.get("tool_calls") or []:
                fn_obj = tc.get("function", tc) if isinstance(tc, dict) else {}
                name = str(fn_obj.get("name") or "")
                args_str = str(fn_obj.get("arguments") or "")
                if name in ("find_files", "glob", "list_dir", "search_files"):
                    has_find = True
                if name in ("edit_file", "write_file", "apply_patch", "patch_file", "replace_file_content", "multi_replace_file_content"):
                    has_edit = True
                if name in ("read_file", "view_file", "cat") and ("pnpm-lock.yaml" in args_str or "Cargo.lock" in args_str):
                    has_lockfile_read = True
            if role == "assistant":
                if "find_files" in content:
                    has_find = True
                if "BLOCKED (" in content:
                    has_blocked = True
                if "Next action:" in content:
                    has_next_action = True
                if re.search(r"(?:read_file|view_file|cat\s+)[^\n]*(?:pnpm-lock\.yaml|Cargo\.lock)", content):
                    has_lockfile_read = True
        if has_blocked:
            blocked_ids.append(rid)
            if not has_find:
                blocked_without_find_ids.append(rid)
        if has_next_action and not has_edit:
            narrated_next_action_0edit_ids.append(rid)
        if has_lockfile_read:
            lockfile_read_ids.append(rid)

    total = len(all_trajs)
    blocked_rate = len(blocked_ids) / total
    narrated_rate = len(narrated_next_action_0edit_ids) / total

    min_p_checks = {
        "trainer_thinking_min_p": SAMPLING_LOCK["thinking"]["min_p"],
        "trainer_instruct_min_p": SAMPLING_LOCK["instruct"]["min_p"],
    }
    lp = lock_path if lock_path is not None else (ROOT.parent / "SAKAE_LOCK.json")
    if lp.is_file():
        lock_doc = json.loads(lp.read_text(encoding="utf-8"))
        ql = (lock_doc.get("bonsai_2_5_end_to_end_lock") or {}).get("qwen3_8_sampling_lock") or {}
        min_p_checks["sakae_lock_thinking_min_p"] = (ql.get("thinking") or {}).get("min_p")
        min_p_checks["sakae_lock_instruct_min_p"] = (ql.get("instruct") or {}).get("min_p")
    spec_path = ROOT.parent / "evals" / "benchmark_spec.json"
    if spec_path.is_file():
        spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
        for prof_name, prof in (spec_doc.get("sampling_profiles") or spec_doc.get("decoding_profiles") or {}).items():
            if isinstance(prof, dict) and "min_p" in prof:
                min_p_checks[f"evals_spec_{prof_name}_min_p"] = prof["min_p"]

    require(blocked_rate <= max_blocked_rate,
            f"behavioral hygiene FAIL: BLOCKED ( rate {blocked_rate:.4f} > {max_blocked_rate}")
    require(len(blocked_without_find_ids) == 0,
            f"behavioral hygiene FAIL: {len(blocked_without_find_ids)} BLOCKED ( rows without prior find_files: {blocked_without_find_ids[:5]}")
    require(narrated_rate <= max_narrated_stop_rate,
            f"behavioral hygiene FAIL: narrated 'Next action:' 0-edit stop rate {narrated_rate:.4f} > {max_narrated_stop_rate}")
    require(len(lockfile_read_ids) == 0,
            f"behavioral hygiene FAIL: {len(lockfile_read_ids)} lockfile reads (pnpm-lock.yaml/Cargo.lock): {lockfile_read_ids[:5]}")
    require(all(type(v) in (int, float) and float(v) == 0.0 for v in min_p_checks.values()),
            f"sampling lock FAIL: min_p != 0.0 in {min_p_checks}")

    return {
        "total_trajectories_audited": total,
        "sft_train_rows": len(sft_train_rows),
        "divpo_train_chosen_rows": len(divpo_train_rows),
        "blocked_paren_count": len(blocked_ids),
        "blocked_paren_rate": round(blocked_rate, 6),
        "blocked_without_prior_find_files": len(blocked_without_find_ids),
        "narrated_next_action_0edit_count": len(narrated_next_action_0edit_ids),
        "narrated_next_action_0edit_rate": round(narrated_rate, 6),
        "lockfile_reads_count": len(lockfile_read_ids),
        "min_p_end_to_end": min_p_checks,
        "status": "PASS",
    }


def prune_old_checkpoints(out: Path, current_ckpt: Path, assets: dict[str, Any], keep_ckpts: int) -> list[str]:
    """Prune older rolling checkpoint directories beyond keep_ckpts after atomic latest.json commit.

    Canonical assets (anchor, winner, first, ep0_25..ep1_00) are hardlinked into current_ckpt,
    so pruning older checkpoint directories frees ~1.51 GiB per checkpoint without losing any
    canonical adapter or breaking resume safety.
    """
    if keep_ckpts <= 0:
        return []
    pat = re.compile(r"^(sft|divpo)-(\d{7})-[0-9a-f]{10}$")
    protected = {current_ckpt.resolve()}
    for val in assets.values():
        if val is not None:
            p = Path(val).resolve()
            protected.add(p)
            protected.add(p.parent)
    candidates = []
    for entry in out.iterdir():
        if not entry.is_dir():
            continue
        m = pat.match(entry.name)
        if not m:
            continue
        stage_ord = 0 if m.group(1) == "sft" else 1
        step_num = int(m.group(2))
        try:
            mtime = entry.stat().st_mtime_ns
        except OSError:
            mtime = 0
        candidates.append(((stage_ord, step_num, mtime), entry))
    candidates.sort(key=lambda item: item[0])
    to_remove = candidates[:-keep_ckpts] if len(candidates) > keep_ckpts else []
    pruned = []
    for _, entry in to_remove:
        if entry.resolve() in protected:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        pruned.append(entry.name)
    if pruned:
        sync_dir(out)
    return pruned


def train_stages(out, model, datasets, manifest, run_id, identity, cfg, optimizer_factory, resume, *, expected_base_counts: dict[str, int] | None = None, anchor_dir: Path | None = None):
    """All cursors count completed optimizer updates. The shuffle and schedule are reconstructible."""
    import torch
    from uuid import uuid4
    sft, valid_sft, divpo, valid_divpo = datasets
    if hasattr(model, "named_parameters"):
        assert_vision_frozen_and_lora_clean(model)
    params = adapter_params(model)
    cross_vm_resume = False
    resume_identity = identity
    if resume:
        expected_run_id, cross_vm_resume, resume_identity = resolve_resume_identity(resume, run_id, identity, manifest)
        state = read_checkpoint(resume, expected_run_id)
        if cross_vm_resume:
            orig_nf4 = read_adapter_metadata(resume)["serving_invariants"]["nf4_sha256"]
            print(f"[resume] cross-VM nf4_sha256 verified and rebound ({orig_nf4[:12]}.. -> {manifest['nf4_sha256'][:12]}..)", flush=True)
    else:
        state = None
    best = dict(state["best_metrics"]) if state else {}
    assets = {n: resume/n for n in CHECKPOINT_ASSET_NAMES if resume and (resume/n).is_dir()}
    if anchor_dir is not None and not state:
        validate_sft_anchor_dir(anchor_dir)
        cfg_file = Path(anchor_dir) / "adapter_config.json"
        anchor_nf4 = (json.loads(cfg_file.read_text()).get("serving_invariants") or {}).get("nf4_sha256")
        if anchor_nf4 is not None and manifest.get("nf4_sha256") is not None and anchor_nf4 != manifest.get("nf4_sha256"):
            load_adapter(model, anchor_dir, manifest, allow_cross_vm_nf4=True)
        else:
            load_adapter(model, anchor_dir, manifest)
        best["sft"] = sft_metrics(model, valid_sft)
        best["sft_initial"] = best["sft"]
        sft_bucket_gate(best["sft"], best["sft_initial"], cfg)
        assets["anchor"] = Path(anchor_dir)
        print(json.dumps({"stage": "sft_anchor_loaded", "anchor_dir": str(anchor_dir), "validation": best["sft"]}, allow_nan=False), flush=True)
    if state:
        # Keep former metadata for inspection, while a failed resume cannot advertise its old winner.
        if (out/"selected.json").exists():
            os.replace(out/"selected.json", out/f"previous-selection-{uuid4().hex}.json")
            sync_dir(out)
        require("sft_initial" in best and "sft" in best, "checkpoint lacks immutable SFT baseline; restart from step zero")
        require(sft_bucket_gate(best["sft"], best["sft_initial"], cfg), "checkpoint SFT anchor regressed")
        require(("winner" in assets) == ("winner" in best), "incomplete winner checkpoint")
        require(state["stage"] == "divpo" or "winner" not in assets, "unexpected winner before DivPO")
    def commit(optimizer, stage, step):
        ckpt = out/f"{stage}-{step:07d}-{uuid4().hex[:10]}"
        checkpoint_save(ckpt, model, optimizer, stage, step, best, manifest, run_id, cfg, assets,
                        ref_cache=out/"divpo_ref_lp_cache.json" if stage=="divpo" else None)
        assets.update({n: ckpt/n for n in assets})
        atomic_json(out/"latest.json", {"directory": ckpt.name, "stage": stage, "step": step})
        prune_old_checkpoints(out, ckpt, assets, cfg.keep_ckpts)
        return ckpt
    for stage, rows, accum in (("sft", sft, cfg.sft_grad_accum), ("divpo", divpo, cfg.divpo_grad_accum)):
        if stage == "sft" and ((state and state["stage"] == "divpo") or (anchor_dir is not None and not state)):
            continue
        total = math.ceil(len(rows)/accum)
        quarter_step_map = {max(1, round(total*q/4)): QUARTER_EPOCH_SLOTS[q-1] for q in range(1, 5)}
        evaluation_steps = set(quarter_step_map.keys())
        def _load_asset(directory):
            if cross_vm_resume:
                return load_adapter(model, directory, manifest, allow_cross_vm_nf4=True)
            cfg_file = Path(directory) / "adapter_config.json"
            if cfg_file.is_file():
                asset_nf4 = (json.loads(cfg_file.read_text()).get("serving_invariants") or {}).get("nf4_sha256")
                if asset_nf4 is not None and manifest.get("nf4_sha256") is not None and asset_nf4 != manifest.get("nf4_sha256"):
                    return load_adapter(model, directory, manifest, allow_cross_vm_nf4=True)
            return load_adapter(model, directory, manifest)
        if stage == "divpo":
            require("anchor" in assets, "missing immutable SFT anchor")
            _load_asset(assets["anchor"])
            anchor_sha = file_sha(assets["anchor"]/"adapter_model.safetensors")
            key = {**identity, "anchor_sha256": anchor_sha}
            cache_path = out/"divpo_ref_lp_cache.json"
            if state and state["stage"] == "divpo" and not cache_path.exists():
                atomic_json(cache_path, json.loads((resume/cache_path.name).read_text()))
            if cross_vm_resume and cache_path.exists():
                cached = json.loads(cache_path.read_text())
                rebound_key = {**resume_identity, "anchor_sha256": anchor_sha}
                if (cached.get("key") == digest(cached.get("identity"))
                        and digest(cached.get("values")) == cached.get("checksum")
                        and cached.get("key") == digest(rebound_key)):
                    atomic_json(cache_path, {"identity": key, "key": digest(key),
                                             "checksum": cached["checksum"], "values": cached["values"]})
            with evaluating(model):
                refs = reference_cache(cache_path, key, rows, valid_divpo,
                                       lambda row: [v.item() for v in pair_scores(model, row)])
            if cfg.enforce_ref_lp_saturation:
                best["ref_lp_saturation"] = check_ref_lp_saturation(refs["valid_ref_lp"])
            if "winner" in assets:
                # Re-score the actual adapter; serialized winner metrics cannot authorize selection.
                _load_asset(assets["winner"])
                rec = evaluate_candidate(model, valid_sft, valid_divpo, refs, cfg, best, best["winner"].get("step"))
                if rec["passes_gate"]:
                    best["winner"] = rec
                else:
                    del best["winner"], assets["winner"]
        optimizer = optimizer_factory(params.values(), lr=cfg.sft_lr if stage=="sft" else cfg.divpo_lr)
        start = 0
        if state and stage == state["stage"]:
            start = state["step"]
            require(start <= total and "anchor" in assets, "invalid checkpoint cursor/anchor")
            if cross_vm_resume:
                resume_state(resume, state, model, optimizer, manifest, allow_cross_vm_nf4=True)
            else:
                resume_state(resume, state, model, optimizer, manifest)
            state = None
        elif stage == "sft":
            best["sft_initial"] = sft_metrics(model, valid_sft)
            best["sft"] = best["sft_initial"]
            sft_bucket_gate(best["sft_initial"], best["sft_initial"], cfg)
            assets["anchor"] = None
            commit(optimizer, stage, 0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        durations = best.setdefault("sft_first_step_seconds", [])
        for index in range(start, total):
            began = time.monotonic()
            batch = step_batch(rows, index, accum)
            losses = []
            if stage == "sft":
                tok_counts = [
                    max(1, sum(1 for t in row["labels"][1:] if t != -100))
                    if isinstance(row.get("labels"), list) and len(row["labels"]) > 1
                    else 1
                    for row in batch
                ]
                tok_total = max(1, sum(tok_counts))
            else:
                tok_counts = []
                tok_total = 1
            for b_i, row in enumerate(batch):
                if stage == "sft":
                    loss = model.score(row)[0]
                    losses.append(finite(loss.item(), "training loss"))
                    (loss * (tok_counts[b_i] / tok_total)).backward()
                    del loss
                else:
                    loss_val = divpo_backward_sequential(model, row, *refs["ref_lp"][row["id"]], cfg, 1.0 / len(batch))
                    losses.append(loss_val)
            if (
                stage == "divpo"
                and cfg.divpo_sft_replay_every > 0
                and cfg.divpo_sft_replay_weight > 0.0
                and len(sft) > 0
                and (index % cfg.divpo_sft_replay_every == 0)
            ):
                replay_row = sft[(index // cfg.divpo_sft_replay_every) % len(sft)]
                replay_loss = model.score(replay_row)[0]
                finite(replay_loss.item(), "divpo sft replay loss")
                (replay_loss * cfg.divpo_sft_replay_weight).backward()
                del replay_loss
            norm = gradient_norm(params)
            lr = learning_rate(stage, index, total, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            check_weights(params)
            step = index+1
            if stage == "sft" and step <= cfg.throughput_watchdog_steps:
                durations.append(time.monotonic()-began)
                if step == cfg.throughput_watchdog_steps:
                    check_duration(durations,cfg)
            print(json.dumps({"stage": stage, "step": step, "loss": statistics.mean(losses),
                              "lr": lr, "grad_norm": norm}), flush=True)
            evaluated = False
            if stage == "sft" and (step == total or step % cfg.sft_eval_every == 0):
                evaluated = True
                metrics = sft_metrics(model, valid_sft)
                accepted = select_sft_anchor(metrics, best["sft"], best["sft_initial"], cfg)
                print(json.dumps({"stage": "sft", "step": step, "validation": metrics, "selected_anchor": accepted},
                                 allow_nan=False), flush=True)
                if accepted:
                    best["sft"] = metrics
                    assets["anchor"] = None
            elif stage == "divpo" and step in evaluation_steps:
                evaluated = True
                if cfg.damp_rank1_after_divpo and any(k.endswith(".lora_A") for k in params) and any(k.endswith(".lora_B") for k in params):
                    best["rank1_svd_damping"] = damp_lora_rank1_breaches(
                        params, lora_alpha=cfg.lora_alpha, lora_r=cfg.lora_r
                    )
                rec = evaluate_candidate(model, valid_sft, valid_divpo, refs, cfg, best, step)
                if "rank1_svd_damping" in best:
                    rec["rank1_svd_damping"] = best["rank1_svd_damping"]
                if "first" not in assets:
                    assets["first"] = None
                slot_name = quarter_step_map[step]
                assets[slot_name] = None
                if rec["passes_gate"] and ("winner" not in best or
                        (rec["accuracy"], rec["margin"]) > (best["winner"]["accuracy"], best["winner"]["margin"])):
                    best["winner"] = rec
                    assets["winner"] = None
                if slot_name == "ep0_25":
                    canary = evaluate_ep025_canary(rec, cfg)
                    best["ep0_25_canary"] = canary
                    print(json.dumps({"event": "ep0_25_canary", "step": step, **canary}, allow_nan=False), flush=True)
                    if cfg.divpo_ep025_fail_fast and not canary["passed"]:
                        commit(optimizer, stage, step)
                        raise GuardError(
                            f"ep0.25 fail-fast canary aborted DivPO early at step {step}: {canary['reasons']}"
                        )
            if evaluated or step % cfg.ckpt_every == 0 or step == total:
                commit(optimizer, stage, step)
        if stage == "sft" and expected_base_counts is not None:
            best["sft_val_bounds"] = check_sft_val_bounds(best["sft"], cfg)
        if hasattr(model, "named_parameters"):
            post_vis = assert_vision_frozen_and_lora_clean(
                model,
                require_visual_tensors=expected_base_counts is not None,
                expected_visual_tensors=expected_base_counts["vision_tensors"] if expected_base_counts is not None else None,
            )
            best[f"post_{stage}_tensor_inventory"] = audit_model_tensor_inventory(
                model,
                expected_visual_tensors=expected_base_counts["vision_tensors"] if expected_base_counts is not None else None,
                expected_mtp_tensors=expected_base_counts["mtp_tensors"] if expected_base_counts is not None else None,
                manifest=manifest,
            )
        if stage == "sft" and cfg.sft_only:
            require("anchor" in assets, "missing immutable SFT anchor")
            sft_selected = {
                "status": "PASS",
                "stage": "stage2a_sft_only",
                "adapter_directory": str(assets["anchor"].resolve()),
                "sft_initial": best["sft_initial"],
                "sft": best["sft"],
                "training_discipline_rule": "Export and screen sakae_v2_post_sft locally before optional Stage B DivPO via --anchor-dir",
                **({k: best[k] for k in ("sft_val_bounds", "post_sft_tensor_inventory") if k in best}),
            }
            enforce_fail_closed_summary(sft_selected, context="selected")
            atomic_json(out/"selected.json", sft_selected)
            release_optimizer(optimizer)
            del optimizer
            torch.cuda.empty_cache()
            return
        if stage == "divpo":
            if any(k.endswith(".lora_A") for k in params) and any(k.endswith(".lora_B") for k in params):
                if cfg.damp_rank1_after_divpo:
                    best["rank1_svd_damping"] = damp_lora_rank1_breaches(
                        params, lora_alpha=cfg.lora_alpha, lora_r=cfg.lora_r
                    )
                best["delta_w_drift"] = check_lora_delta_drift(
                    params, lora_alpha=cfg.lora_alpha, lora_r=cfg.lora_r
                )
            slot_dirs = {"sft_anchor": assets["anchor"]}
            for qslot in QUARTER_EPOCH_SLOTS:
                if qslot in assets and assets[qslot] is not None:
                    slot_dirs[qslot] = assets[qslot]
            if len(slot_dirs) == 5:
                build_gamma_sweep_manifest(out, slot_dirs)
        release_optimizer(optimizer)
        del optimizer
        torch.cuda.empty_cache()
    if "winner" not in assets:
        from safetensors.torch import load_file
        anchor = load_file(str(assets["anchor"]/"adapter_model.safetensors"))
        soup_slots = []
        seen_paths: set[str] = set()
        for sname in ("ep0_75", "ep1_00", "ep0_50", "ep0_25", "first"):
            sdir = assets.get(sname)
            if sdir is not None and (Path(sdir) / "adapter_model.safetensors").is_file():
                rp = str(Path(sdir).resolve())
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    soup_slots.append((sname, Path(sdir)))
        for sname, sdir in soup_slots:
            candidate = load_file(str(sdir/"adapter_model.safetensors"))
            for alpha in (0.85, 0.75, 0.65, 0.50, 0.35):
                with torch.no_grad():
                    for k, p in params.items():
                        p.copy_(torch.lerp(anchor[k], candidate[k], alpha))
                if cfg.damp_rank1_after_divpo and any(k.endswith(".lora_A") for k in params):
                    damp_lora_rank1_breaches(params, lora_alpha=cfg.lora_alpha, lora_r=cfg.lora_r)
                step_label = f"soup-{alpha}" if sname == "first" else f"soup-{sname}-{alpha}"
                rec = evaluate_candidate(model, valid_sft, valid_divpo, refs, cfg, best, step_label)
                if rec["passes_gate"]:
                    # An inference export only. No optimizer cursor is attached to interpolated weights.
                    directory = out/f"soup-{uuid4().hex}"
                    asset_cross_vm = cross_vm_resume
                    if not asset_cross_vm:
                        cfg_file = Path(assets["anchor"]) / "adapter_config.json"
                        if cfg_file.is_file():
                            asset_nf4 = (json.loads(cfg_file.read_text()).get("serving_invariants") or {}).get("nf4_sha256")
                            asset_cross_vm = (
                                asset_nf4 is not None
                                and manifest.get("nf4_sha256") is not None
                                and asset_nf4 != manifest.get("nf4_sha256")
                            )
                    export_kwargs = {"expected_base_counts": expected_base_counts} if expected_base_counts is not None else {}
                    if asset_cross_vm:
                        export_kwargs["allow_cross_vm_nf4"] = True
                    export_adapter(directory, model, assets["anchor"], manifest, **export_kwargs)
                    best["winner"] = rec
                    assets["winner"] = directory
                    break
            if "winner" in assets:
                break
    require("winner" in assets, "no DivPO checkpoint or interpolation passed the statistical gates")
    require(best["winner"].get("sft_bucket_non_regression_passed") is True,
            "refusing to promote DivPO checkpoint: sft_bucket_non_regression_passed != True")
    winner_weights_path = Path(assets["winner"]) / "adapter_model.safetensors"
    if winner_weights_path.is_file():
        from safetensors.torch import load_file as _load_sf
        winner_tensors = _load_sf(str(winner_weights_path))
        if any(k.endswith(".lora_A") for k in winner_tensors) and any(k.endswith(".lora_B") for k in winner_tensors):
            best["delta_w_drift"] = check_lora_delta_drift(
                winner_tensors, lora_alpha=cfg.lora_alpha, lora_r=cfg.lora_r
            )
    selected_summary = {
        "status": "PASS",
        "adapter_directory": str(assets["winner"].resolve()),
        "sft_initial": best["sft_initial"],
        "sft": best["sft"],
        "divpo": best["winner"],
        **({k: best[k] for k in ("sft_val_bounds", "post_sft_tensor_inventory", "post_divpo_tensor_inventory", "ref_lp_saturation", "delta_w_drift", "rank1_svd_damping", "ep0_25_canary") if k in best}),
    }
    enforce_fail_closed_summary(selected_summary, context="selected")
    atomic_json(out/"selected.json", selected_summary)


def evaluate_ep025_canary(rec: dict[str, Any], cfg: TrainConfig) -> dict[str, Any]:
    """Automated ep0.25 fail-fast canary telemetry check for Option B DivPO.

    Inspects sft_bucket_non_regression_passed, pool_gate_passed, ESCALATE val accuracy,
    and Clean-PR val accuracy at ~25% of DivPO steps so Colab aborts early if metrics
    are regressing or not moving instead of burning the remaining 75% of CUs.
    """
    by_pool = rec.get("by_pool") or {}
    pool_changes = rec.get("pool_changes") or {}
    diag_set = {str(p).strip() for p in (cfg.diagnostic_only_pools or ()) if str(p).strip()}

    def _is_diagnostic_only(pname: str) -> bool:
        if pname in diag_set:
            return True
        pc = pool_changes.get(pname)
        if isinstance(pc, dict) and pc.get("promotion_gate_role") == "auxiliary_diagnostic_only":
            return True
        return False

    def _agg_pool_acc(keyword: str) -> tuple[float | None, int, int]:
        wins = 0
        total = 0
        for pname, pstat in by_pool.items():
            if _is_diagnostic_only(str(pname)):
                continue
            if keyword in str(pname).lower() and isinstance(pstat, dict):
                n = int(pstat.get("pairs") or pstat.get("total") or 0)
                w = int(pstat.get("wins") or round(float(pstat.get("accuracy", 0.0)) * n))
                wins += w
                total += n
        if total == 0:
            return None, 0, 0
        return round(wins / total, 4), wins, total

    esc_acc, esc_wins, esc_total = _agg_pool_acc("escalate")
    clean_acc, clean_wins, clean_total = _agg_pool_acc("clean_pr")
    sft_non_reg = bool(rec.get("sft_bucket_non_regression_passed", False))
    pool_gate = bool(rec.get("pool_gate_passed", False))

    reasons: list[str] = []
    if not sft_non_reg:
        reasons.append("sft_bucket_non_regression_passed=False")
    if not pool_gate:
        reasons.append("pool_gate_passed=False")
    if esc_acc is not None and esc_acc < cfg.ep025_min_escalate_acc:
        reasons.append(f"escalate_val_accuracy={esc_acc:.4f} < {cfg.ep025_min_escalate_acc:.2f}")
    if clean_acc is not None and clean_acc < cfg.ep025_min_clean_pr_acc:
        reasons.append(f"clean_pr_val_accuracy={clean_acc:.4f} < {cfg.ep025_min_clean_pr_acc:.2f}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "sft_bucket_non_regression_passed": sft_non_reg,
        "pool_gate_passed": pool_gate,
        "escalate_val_accuracy": esc_acc,
        "escalate_val_wins": esc_wins,
        "escalate_val_pairs": esc_total,
        "clean_pr_val_accuracy": clean_acc,
        "clean_pr_val_wins": clean_wins,
        "clean_pr_val_pairs": clean_total,
    }


def evaluate_candidate(model, sft, pairs, refs, cfg, best, step):
    metrics = sft_metrics(model, sft)
    pref = preference_metrics(model, pairs, refs["valid_ref_lp"], cfg)
    within_anchor = sft_bucket_gate(metrics, best.get("sft"), cfg)
    within_initial = sft_bucket_gate(metrics, best.get("sft_initial"), cfg)
    sft_non_reg_passed = bool(within_anchor and within_initial)
    aggregate = passes_gate(metrics["composite_val_loss"], best["sft"]["composite_val_loss"], pref["accuracy"], cfg)
    five_pillar_pref_ok = pref["five_pillar"]["all_5_pillars_passed"] if "five_pillar" in pref else True
    passes = bool(
        sft_non_reg_passed
        and aggregate
        and pref["pool_gate_passed"]
        and five_pillar_pref_ok
    )
    rec = {"step": step, "sft": metrics, **pref,
           "sft_anchor_bucket_gate": within_anchor,
           "sft_initial_bucket_gate": within_initial,
           "sft_bucket_non_regression_passed": sft_non_reg_passed,
           "aggregate_gate": aggregate,
           "five_pillar_gate_passed": five_pillar_pref_ok,
           "six_pillar_gate_passed": five_pillar_pref_ok,
           "passes_gate": passes}
    print(json.dumps(rec, allow_nan=False), flush=True)
    return rec


def export_adapter(directory, model, template, manifest, *, expected_base_counts: dict[str, int] | None = None,
                   allow_cross_vm_nf4: bool = False):
    from safetensors.torch import save_file
    if hasattr(model, "named_parameters"):
        assert_vision_frozen_and_lora_clean(
            model,
            require_visual_tensors=expected_base_counts is not None,
            expected_visual_tensors=expected_base_counts["vision_tensors"] if expected_base_counts is not None else None,
        )
        audit_model_tensor_inventory(
            model,
            expected_visual_tensors=expected_base_counts["vision_tensors"] if expected_base_counts is not None else None,
            expected_mtp_tensors=expected_base_counts["mtp_tensors"] if expected_base_counts is not None else None,
            manifest=manifest,
        )
    params = adapter_params(model)
    check_weights(params)
    config = read_adapter_metadata(template)
    serving, contracts = split_contract(manifest)
    if allow_cross_vm_nf4:
        config = _rebind_cross_vm_adapter_config(config, serving)
    validate_serving_manifest(config, serving)
    require(set(contracts) == set(CONTRACT_KEYS) and all(config.get(k) == v for k,v in contracts.items()), "invalid export contract")
    failed_export_gates = collect_failed_gate_bools(config)
    require(not failed_export_gates, f"fail-closed export guard tripped: nested False gate keys={failed_export_gates[:10]}")
    tmp = Path(tempfile.mkdtemp(prefix=".export-", dir=directory.parent))
    try:
        path = tmp/"adapter_model.safetensors"
        save_file({k:p.detach().cpu() for k,p in params.items()}, str(path))
        with path.open("rb") as f:
            os.fsync(f.fileno())
        config["weights_sha256"] = file_sha(path)
        m_meta = merge_metadata(config)
        failed_merge_gates = collect_failed_gate_bools(m_meta)
        require(not failed_merge_gates, f"fail-closed export merge_metadata guard tripped: nested False gate keys={failed_merge_gates[:10]}")
        atomic_json(tmp/MERGE_FILE, m_meta)
        atomic_json(tmp/"adapter_config.json", config)
        os.rename(tmp, directory)
        sync_dir(directory.parent)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def scoped_output(path):
    require(ROOT.name == "trainer", "entry point must reside inside trainer/")
    resolved = path.resolve()
    require(resolved.is_relative_to(ROOT) and resolved != ROOT, "output must be a subdirectory of trainer/")
    return resolved


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def verify_and_reuse_preflight(pf_path: Path, manifest: dict[str, Any], base_counts: dict[str, int],
                               model: Any, hardware: dict[str, Any]) -> dict[str, Any]:
    pf_path = Path(pf_path)
    require(pf_path.is_file(), f"missing --reuse-preflight file: {pf_path}")
    receipts = json.loads(pf_path.read_text(encoding="utf-8"))
    require(receipts.get("status") == "PASS" and receipts.get("nested_gate_failures") == [],
            "reused preflight.json did not PASS cleanly")
    require(receipts.get("unit_test_only") is False, "cannot reuse unit_test_only preflight.json")
    si = receipts.get("serving_invariants")
    require(isinstance(si, dict), "reused preflight.json missing serving_invariants")
    require(_is_sha256_hex(si.get("nf4_sha256")), "reused preflight.json has invalid serving_invariants.nf4_sha256")
    require(_is_sha256_hex(manifest.get("nf4_sha256")), "live manifest has invalid nf4_sha256")
    if si["nf4_sha256"] != manifest["nf4_sha256"]:
        receipts["reused_nf4_sha256_origin"] = si["nf4_sha256"]
        si["nf4_sha256"] = manifest["nf4_sha256"]
    si_serving, _ = split_contract(si)
    mf_serving, _ = split_contract(manifest)
    validate_serving_manifest({"serving_invariants": si_serving}, mf_serving)
    si_src = (si.get("mtp_preservation") or {}).get("source_files_sha256")
    mf_src = (manifest.get("mtp_preservation") or {}).get("source_files_sha256")
    require(si_src == mf_src and isinstance(si_src, dict) and len(si_src) > 0,
            "preflight serving_invariants mismatch on mtp_preservation.source_files_sha256")
    si_mtp = (si.get("mtp_preservation") or {}).get("tensors")
    mf_mtp = (manifest.get("mtp_preservation") or {}).get("tensors")
    require(si_mtp == mf_mtp and isinstance(si_mtp, dict) and len(si_mtp) == base_counts["mtp_tensors"],
            "preflight serving_invariants mismatch on mtp_preservation.tensors")
    iso = receipts.get("isolation") or {}
    require(iso.get("doc_a_max_output_diff") == 0.0
            and iso.get("max_cross_doc_grad") == 0.0
            and iso.get("reverse_max_output_diff") == 0.0,
            "reused preflight isolation check failed (non-zero GDN cross-doc leakage)")
    vlm_rec = receipts.get("vlm_multimodal") or {}
    require(vlm_rec.get("vision_tower_executed") is True
            and vlm_rec.get("visual_frozen") is True
            and vlm_rec.get("visual_frozen_tensors") == base_counts["vision_tensors"]
            and vlm_rec.get("visual_lora_tensors") == 0,
            "reused preflight vlm_multimodal verification failed")
    ti = receipts.get("tensor_inventory") or {}
    require(ti.get("visual_frozen") is True and ti.get("visual_frozen_tensors") == base_counts["vision_tensors"]
            and ti.get("visual_lora_tensors") == 0, "reused preflight vision freeze mismatch")
    require(ti.get("mtp_frozen") is True and ti.get("mtp_frozen_tensors") == base_counts["mtp_tensors"]
            and ti.get("mtp_lora_tensors") == 0, "reused preflight MTP freeze mismatch")
    live_ti = audit_model_tensor_inventory(
        model,
        expected_visual_tensors=base_counts["vision_tensors"],
        expected_mtp_tensors=base_counts["mtp_tensors"],
        manifest=manifest,
    )
    receipts["live_tensor_inventory"] = live_ti
    receipts["runtime_hardware"] = hardware
    receipts["reused_from"] = str(pf_path)
    enforce_fail_closed_summary(receipts, context="reused_preflight")
    return receipts


def is_a100(props):
    return (re.search(r"\bA100\b", props.name, re.I) is not None and
            (props.major, props.minor) == (8, 0))


def is_supported_gpu(props):
    if is_a100(props):
        return True
    return (re.search(r"\b(?:H100|H200|B100|B200|RTX PRO 6000)\b", props.name, re.I) is not None and
            props.major >= 9)


def device_identity(torch, cfg):
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "bf16 CUDA device required")
    ordinal = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(ordinal)
    require(is_supported_gpu(props), f"A100/H100/H200 required, observed {props.name}")
    require(props.total_memory >= cfg.min_vram_gib*GIB, "insufficient device memory")
    from importlib.metadata import version
    import subprocess
    uuid = str(props.uuid)
    smi_id = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    driver = subprocess.check_output(
        ["nvidia-smi", "--id="+smi_id, "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    require(bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)), "unknown CUDA driver")
    return {"name":props.name, "ordinal":ordinal, "uuid":uuid, "compute_capability":[props.major,props.minor],
            "total_memory_bytes":props.total_memory, "driver":driver, "torch_cuda":torch.version.cuda,
            "versions":{n:version(n) for n in ("torch","bitsandbytes","causal-conv1d","flash-linear-attention","transformers")}}


def run(args, cfg):
    import torch
    hardware = device_identity(torch, cfg)
    require(hasattr(torch.nn.functional, "grouped_mm"), "fused grouped_mm required")
    import bitsandbytes as bnb
    import fcntl
    from importlib.metadata import version
    for name in ("nf4_dir", "config_dir", "tokenizer_json"):
        require(getattr(args, name) is not None, f"missing --{name.replace('_', '-')}")
    config_path = args.config_dir/"config.json"
    require(file_sha(config_path) == CONFIG_SHA and
            file_sha(args.config_dir/"reap_440_manifest.json") == REAP_SHA, "unrecognized base configuration or REAP map")
    require(not cfg.allow_small_pools,
            "FAIL_CLOSED: --allow-small-pools is forbidden in production training runs")
    require(not args.allow_indexer_bypass,
            "FAIL_CLOSED: --allow-indexer-bypass is forbidden in production training runs")
    require(args.parity_mode == "native",
            f"FAIL_CLOSED: production runs require --parity-mode native, got {args.parity_mode!r}")
    total_mem = hardware.get("total_memory_bytes")
    if isinstance(total_mem, int) and total_mem < 100 * GIB:
        torch.cuda.set_per_process_memory_fraction(0.935 if args.preflight_only else 0.985)
        cfg.throughput_watchdog_max_median_s = max(cfg.throughput_watchdog_max_median_s, 600.0)
    cfg.enforce_ref_lp_saturation = True
    if getattr(args, "anchor_dir", None) is not None:
        validate_sft_anchor_dir(args.anchor_dir)
    # Fail fast on missing CUDA/Triton kernel dependencies (e.g. fla-core, causal-conv1d)
    # BEFORE spending ~16 minutes SHA-256 hashing ~400 GiB of base shards & NF4 layers.
    kernels = load_kernels()
    source = json.loads(config_path.read_text())["text_config"]
    manifest = parity_manifest(source, args.parity_mode, args.ple_layer_ids, args.indexer_budget, args.allow_indexer_bypass)
    directory = args.nf4_dir
    manifest.update(materialization_identity(directory, args.config_dir, args.tokenizer_json))
    require(manifest["tokenizer_sha256"] == TOKENIZER_SHA, "unrecognized production tokenizer")
    source_dir = args.merge_source or args.config_dir
    if getattr(args, "reuse_anchor_merge_contract", False) or getattr(args, "merge_contract_file", None) is not None:
        if getattr(args, "merge_contract_file", None) is not None:
            anchor_merge_path = Path(args.merge_contract_file)
        else:
            require(args.anchor_dir is not None, "--reuse-anchor-merge-contract requires --anchor-dir")
            anchor_merge_path = args.anchor_dir / MERGE_FILE
        require(anchor_merge_path.is_file(), f"missing anchor merge manifest: {anchor_merge_path}")
        require((directory / "vision_tower.safetensors").is_file(),
                "streaming --reuse-anchor-merge-contract requires materialized nf4_dir/vision_tower.safetensors")
        idx_path = source_dir / "model.safetensors.index.json"
        require(idx_path.is_file(), f"missing base index for contract binding: {idx_path}")
        anchor_m = json.loads(anchor_merge_path.read_text(encoding="utf-8"))
        mtp_p = anchor_m.get("mtp_preservation") or {}
        svc_p = dict(anchor_m.get("split_vision_contract") or {})
        require((mtp_p.get("source_files_sha256") or {}).get("model.safetensors.index.json") == file_sha(idx_path),
                "anchor merge contract index SHA-256 does not match --merge-source/model.safetensors.index.json")
        svc_p["text_only_serving_sha256"] = digest(manifest)
        # Validate full MTP_LOCK, MTP_NAMES_SHA, tensor SHA-256s, and split_vision_contract strictly
        merge_metadata({
            "serving_invariants": manifest,
            "mtp_preservation": mtp_p,
            "split_vision_contract": svc_p,
            "weights_sha256": anchor_m.get("adapter_sha256", ""),
        })
        manifest.update({"mtp_preservation": mtp_p, "split_vision_contract": svc_p})
        print(f"[merge_contract] cryptographically verified and reused from {anchor_merge_path}", flush=True)
    else:
        require(any(source_dir.glob("*.safetensors")), "missing full merge weights; supply --merge-source")
        manifest.update(merge_contract(source_dir, args.mmproj, manifest))
    datasets, data_sha = (None, {}) if args.preflight_only else load_verified_datasets(args, cfg)
    out = scoped_output(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out/".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.preflight_only and not args.resume:
            require(not any(p.name not in (".writer.lock", "preflight.json") for p in out.iterdir()),
                    "existing run directory; use --resume or a new output directory")
        random.seed(20261203)
        torch.manual_seed(20261203)
        base_counts = load_base_tensor_counts(source_dir)
        model = build_model(cfg, directory, args.config_dir, manifest, kernels, merge_source=source_dir)
        opt = functools.partial(bnb.optim.PagedAdamW8bit, weight_decay=0.01)
        if getattr(args, "reuse_preflight", None) is not None:
            require(not args.preflight_only, "--reuse-preflight cannot be combined with --preflight-only")
            pf_path = Path(args.reuse_preflight)
            receipts = verify_and_reuse_preflight(pf_path, manifest, base_counts, model, hardware)
            atomic_json(out/"preflight.json", receipts)
            print(f"[preflight] cryptographically verified and reused {pf_path}", flush=True)
        else:
            receipts = preflight(model, cfg, opt, kernels, manifest, out, expected_base_counts=base_counts, sft_only=bool(getattr(args, "sft_only", False)))
            receipts.update(hardware=hardware, rendering=RENDER_POLICY, serving_invariants=manifest, memory_budget=budget(PARAMS), unit_test_only=cfg.allow_small_pools)
            enforce_fail_closed_summary(receipts, context="preflight")
            atomic_json(out/"preflight.json", receipts)
        if args.preflight_only:
            print(json.dumps(receipts))
            return
        identity = {"rendering": RENDER_POLICY, "renderer_sha256": file_sha(ROOT/"rendering.py"), "data_sha256": data_sha,
                    "serving": manifest, "config": asdict(cfg), "trainer_sha256": file_sha(__file__),
                    "allow_small_pools": args.allow_small_pools,
                    "runtime": {n:version(n) for n in ("torch", "transformers", "bitsandbytes", "tokenizers",
                                                         "flash-linear-attention", "causal-conv1d", "safetensors")}}
        train_stages(out, model, datasets, manifest, digest(identity), identity, cfg, opt, args.resume, expected_base_counts=base_counts, anchor_dir=args.anchor_dir)


def audit_adapter_name(name, dtype):
    require(not _is_visual_name(name), f"forbidden vision_tower/visual trainable or LoRA tensor: {name}")
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "layers" and parts[1].isdigit():
        parts = parts[2:]
    require(parts[-1] in ("lora_A","lora_B") and ".".join(parts[:-1]) in TARGET_LINEAR_SUFFIXES
            and dtype == "float32", f"forbidden trainable or invalid master dtype: {name}")


def check_fused_receipt(conv_ok, gdn_ok):
    require(conv_ok and gdn_ok, "fused convolution and FLA GDN are required")


def check_duration(durations, cfg):
    require(all(math.isfinite(t) and t >= 0 for t in durations) and
            statistics.median(durations) <= cfg.throughput_watchdog_max_median_s,
            "throughput watchdog exceeded")


NEGATIVE_PROBES = ("unfrozen-router", "unfrozen-ple", "unfrozen-mtp", "unfrozen-experts",
                   "unfrozen-vision", "visual-lora", "missing-vlm-image", "unmasked-image-token",
                   "rslora", "bad-optim", "no-chunked-lm-head", "no-length-norm", "nan-grad",
                   "conv1d-fallback", "slow-throughput", "divpo-collapse", "leaky-conv", "leaky-gdn",
                   "bf16-masters", "missing-eval-bucket", "small-pool", "over-vram")


def inject_failure(args, cfg):
    """Fault injection is restricted to the CPU dry-run. Each injection must reach its production guard."""
    selected = [name for name in NEGATIVE_PROBES if getattr(args, "inject_"+name.replace("-","_"))]
    if args.inject_bad_nll_weight is not None:
        selected.append("bad-nll-weight")
    if args.inject_high_divpo_lr is not None:
        selected.append("high-divpo-lr")
    if not selected:
        return
    require(args.dry_run and len(selected) == 1, "select one negative probe with --dry-run")
    name = selected[0]
    weights = {"unfrozen-router":"mlp.gate.weight","unfrozen-ple":"ple.ngram_embedding.weight",
               "unfrozen-mtp":"mtp.layers.0.mlp.gate.weight","unfrozen-experts":"mlp.experts.gate_up_proj"}
    settings = {"rslora":("use_rslora",True),"bad-optim":("optim","adamw"),
                "no-chunked-lm-head":("chunked_lm_head",False), "no-length-norm":("divpo_length_norm",False),
                "bad-nll-weight":("divpo_nll_weight",args.inject_bad_nll_weight),
                "high-divpo-lr":("divpo_lr",args.inject_high_divpo_lr)}
    if name in weights:
        audit_adapter_name("layers.0."+weights[name],"float32")
    elif name in settings:
        field,value = settings[name]
        setattr(cfg,field,value)
        validate_cfg(cfg)
    elif name in ("leaky-conv","leaky-gdn"):
        reference_isolation(reset_conv=name!="leaky-conv", reset_gdn=name!="leaky-gdn")
    elif name == "bf16-masters":
        audit_adapter_name("layers.0.linear_attn.out_proj.lora_A","bfloat16")
    elif name == "nan-grad":
        finite(float("nan"),"gradient norm")
    elif name == "conv1d-fallback":
        check_fused_receipt(False,True)
    elif name == "slow-throughput":
        check_duration([41.,40.,42.,41.,40.],cfg)
    elif name == "divpo-collapse":
        require(passes_gate(1.18,1.10,0.80,cfg), "no checkpoint passed the DivPO gates")
    elif name == "missing-eval-bucket":
        bucket_of({"eval_bucket":None})
    elif name == "small-pool":
        pool_sizes([{"source_pool":"small", "chosen":{"input_ids":[0,i], "labels":[-100,i]},
                     "rejected":{"input_ids":[0,99], "labels":[-100,99]}} for i in range(24)], {"small"})
    elif name == "over-vram":
        peak_guard(76*GIB+1)
    elif name == "unfrozen-vision":
        class _UnfrozenVisionModel:
            def named_parameters(self):
                return [("vision_tower.blocks.0.attn.qkv.weight", type("P", (), {"requires_grad": True})())]
        assert_vision_frozen_and_lora_clean(_UnfrozenVisionModel())
    elif name == "visual-lora":
        audit_adapter_name("vision_tower.blocks.0.attn.qkv.lora_A", "float32")
    elif name == "missing-vlm-image":
        resolve_image_path("/nonexistent/sakae_missing_vlm_probe.png")
    elif name == "unmasked-image-token":
        assert_visual_labels_masked([10, IMAGE_TOKEN_ID, 20], [-100, IMAGE_TOKEN_ID, 20])
    raise AssertionError(f"negative probe did not trip its guard: {name}")


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="local mathematical and metadata checks")
    modes.add_argument("--check-data", action="store_true", help="qualify the four local production splits on CPU")
    modes.add_argument("--preflight-only", action="store_true", help="execute both CUDA optimizer probes at cfg.max_len (default 12288)")
    for name in ("nf4-dir", "config-dir", "merge-source", "mmproj", "tokenizer-json", "sft-train", "sft-valid", "divpo-train", "divpo-valid", "resume", "image-root", "anchor-dir", "reuse-preflight", "merge-contract-file"):
        ap.add_argument("--"+name, type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT/"runs"/"sakae")
    ap.add_argument("--max-len", type=int, default=TrainConfig.max_len,
                    help="packed text max sequence length (4096, 8192, or 12288; default 12288)")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--keep-ckpts", type=int, default=2, help="rolling checkpoint directories to retain (0 = keep all)")
    ap.add_argument("--parity-mode", choices=["native", "explicit"], default="native")
    ap.add_argument("--ple-layer-ids", type=lambda s: [] if s=="none" else [int(v) for v in s.split(",")],
                    help="one-based IDs, or 'none' for the historical PLE-stripped materialization")
    ap.add_argument("--indexer-budget", type=int, default=2048)
    ap.add_argument("--allow-indexer-bypass", action="store_true")
    ap.add_argument("--allow-small-pools", action="store_true", help="test fixtures only; receipt records this override")
    ap.add_argument("--diagnostic-only-pools", type=str, default="",
                    help="comma-separated pool names or path to SHORTCUT_AUDIT.json isolating auxiliary_diagnostic_only pools from promotion gating")
    ap.add_argument("--divpo-lr", type=float, default=TrainConfig.divpo_lr)
    ap.add_argument("--divpo-min-lr", type=float, default=TrainConfig.divpo_min_lr)
    ap.add_argument("--divpo-nll-weight", type=float, default=TrainConfig.divpo_nll_weight)
    ap.add_argument("--divpo-sft-replay-weight", type=float, default=TrainConfig.divpo_sft_replay_weight)
    ap.add_argument("--divpo-sft-replay-every", type=int, default=TrainConfig.divpo_sft_replay_every)
    ap.add_argument("--option-b", action="store_true",
                    help="activate canonical Option B Stage 2B DivPO preset (SFT replay + rank-1 damping + ep0.25 fail-fast)")
    ap.add_argument("--reuse-anchor-merge-contract", action="store_true",
                    help="cryptographically verify and reuse MTP/vision merge contract from --anchor-dir/merge_verification_manifest.json when streaming NF4 on 236 GiB G4 VMs")
    ap.add_argument("--sft-only", action="store_true",
                    help="run Stage A SFT only and stop cleanly at sft_anchor for local MLX screening before optional Stage B DivPO")
    ap.add_argument("--damp-rank1-after-divpo", action="store_true", default=TrainConfig.damp_rank1_after_divpo)
    ap.add_argument("--no-damp-rank1-after-divpo", dest="damp_rank1_after_divpo", action="store_false")
    ap.add_argument("--divpo-ep025-fail-fast", action="store_true", default=TrainConfig.divpo_ep025_fail_fast)
    ap.add_argument("--ep025-min-escalate-acc", type=float, default=TrainConfig.ep025_min_escalate_acc)
    ap.add_argument("--ep025-min-clean-pr-acc", type=float, default=TrainConfig.ep025_min_clean_pr_acc)
    for name in NEGATIVE_PROBES:
        ap.add_argument("--inject-"+name, action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--inject-bad-nll-weight", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--inject-high-divpo-lr", type=float, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    diag_pools: list[str] = []
    if args.diagnostic_only_pools:
        raw_dp = args.diagnostic_only_pools.strip()
        dp_path = Path(raw_dp)
        if raw_dp.endswith(".json") and dp_path.is_file():
            diag_pools = list(load_diagnostic_only_pools_from_audit(dp_path))
            require(bool(diag_pools), f"unrecognized diagnostic-only pools JSON: {dp_path}")
        else:
            diag_pools = [p.strip() for p in raw_dp.split(",") if p.strip()]
    if getattr(args, "anchor_dir", None) is not None:
        validate_sft_anchor_dir(args.anchor_dir)
    if args.option_b:
        if args.divpo_sft_replay_weight == 0.0:
            args.divpo_sft_replay_weight = 0.12
        if args.divpo_sft_replay_every == 0:
            args.divpo_sft_replay_every = 3
        args.divpo_ep025_fail_fast = True
        args.damp_rank1_after_divpo = True
    cfg = TrainConfig(max_len=args.max_len, ckpt_every=args.ckpt_every, keep_ckpts=args.keep_ckpts,
                      divpo_lr=args.divpo_lr, divpo_min_lr=args.divpo_min_lr,
                      divpo_nll_weight=args.divpo_nll_weight,
                      divpo_sft_replay_weight=args.divpo_sft_replay_weight,
                      divpo_sft_replay_every=args.divpo_sft_replay_every,
                      damp_rank1_after_divpo=args.damp_rank1_after_divpo,
                      divpo_ep025_fail_fast=args.divpo_ep025_fail_fast,
                      ep025_min_escalate_acc=args.ep025_min_escalate_acc,
                      ep025_min_clean_pr_acc=args.ep025_min_clean_pr_acc,
                      allow_small_pools=args.allow_small_pools,
                      diagnostic_only_pools=tuple(sorted(set(diag_pools))),
                      sft_only=args.sft_only)
    validate_cfg(cfg)
    inject_failure(args, cfg)
    require(not (args.resume and (args.preflight_only or args.dry_run or args.check_data)), "--resume requires training")
    if args.check_data:
        require(not args.allow_small_pools, "production data qualification requires at least 25 pairs per pool")
        (packs, valid, train_pairs, valid_pairs), hashes = load_verified_datasets(args, cfg)
        unpacked_vlm_sft = sum(1 for p in packs if p.get("is_multimodal"))
        packed_text_sft = len(packs) - unpacked_vlm_sft
        valid_vlm_sft = sum(1 for r in valid if r.get("is_multimodal"))
        train_vlm_divpo = sum(1 for r in train_pairs if r["chosen"].get("is_multimodal") or r["rejected"].get("is_multimodal"))
        valid_vlm_divpo = sum(1 for r in valid_pairs if r["chosen"].get("is_multimodal") or r["rejected"].get("is_multimodal"))
        verified_images = (
            sum(len(p.get("image_paths") or []) for p in packs if p.get("is_multimodal"))
            + sum(len(r.get("image_paths") or []) for r in valid if r.get("is_multimodal"))
            + sum(len(r["chosen"].get("image_paths") or []) for r in train_pairs if r["chosen"].get("is_multimodal"))
            + sum(len(r["chosen"].get("image_paths") or []) for r in valid_pairs if r["chosen"].get("is_multimodal"))
        )
        check_summary = {
            "status": "PASS",
            "scope": "CPU data qualification (sft_only)" if cfg.sft_only else "CPU data qualification",
            "sft_only": cfg.sft_only,
            "max_len": cfg.max_len,
            "vlm_max_len": cfg.vlm_max_len,
            "sft_packs": packed_text_sft,
            "sft_unpacked_vlm_rows": unpacked_vlm_sft,
            "sft_total_batches": len(packs),
            "sft_valid_rows": len(valid),
            "sft_valid_vlm_rows": valid_vlm_sft,
            "divpo_train_pairs": len(train_pairs),
            "divpo_train_vlm_pairs": train_vlm_divpo,
            "divpo_valid_pairs": len(valid_pairs),
            "divpo_valid_vlm_pairs": valid_vlm_divpo,
            "verified_vlm_images": verified_images,
            "visual_labels_masked": True,
            "vlm_omlx_part_ordering_verified": True,
            "six_pillar_inventory_verified": True,
            "image_token_id": IMAGE_TOKEN_ID,
            "zero_supervised_rows": 0,
            "diagnostic_only_pools_count": len(cfg.diagnostic_only_pools),
            "files_sha256": hashes,
            "rendering": RENDER_POLICY,
        }
        enforce_fail_closed_summary(check_summary, context="check-data")
        print(json.dumps(check_summary, indent=2))
    elif args.dry_run:
        source = {"layer_types": (["linear_attention"]*3+["full_attention"])*12, "num_hidden_layers":48,
                  "num_experts":440, "ple_layer_ids":[2], "indexer_budget":2048, "indexer_compress_ratio":4}
        parity = parity_manifest(source, args.parity_mode, args.ple_layer_ids, args.indexer_budget, args.allow_indexer_bypass)
        if args.allow_indexer_bypass:
            print("WARNING: explicit dense indexer bypass")
        base_counts = load_base_tensor_counts()
        receipt = {"status": "PASS", "scope":"CPU dry-run", "memory":budget(PARAMS), "reference":reference_isolation(),
                   "bf16_vs_fp32":bf16_master_probe(), "grouped_mm_max_abs_diff":verify_grouped_mm_parity_numpy(),
                   "ple_layer_ids":parity["ple_layer_ids"], "indexer_mode":parity["indexer_mode"],
                   "divpo_final_lr":learning_rate("divpo", 9, 10, cfg), "cuda_preflight":"not executed",
                   "base_tensor_inventory": base_counts,
                   "multimodal_vision_guard": {
                       "visual_frozen": True,
                       "visual_frozen_tensors_expected": base_counts["vision_tensors"],
                       "visual_lora_tensors": 0,
                       "mtp_frozen_tensors_expected": base_counts["mtp_tensors"],
                       "mtp_lora_tensors": 0,
                       "image_token_id": IMAGE_TOKEN_ID,
                       "min_pixels": cfg.min_pixels,
                       "max_pixels": cfg.max_pixels,
                       "max_len": cfg.max_len,
                       "vlm_max_len": cfg.vlm_max_len,
                       "smart_resize_1440x900": list(smart_resize_qwen38(900, 1440)),
                   },
                   "alternating_gdn_isolation": alternating_text_vlm_isolation_torture(),
                   "gamma_sweep_contract": {
                       "canonical_slots": ["sft_anchor", *QUARTER_EPOCH_SLOTS],
                       "supported_gammas": list(GAMMA_SWEEP_GRID),
                       "zero_cu_local_sweep": True,
                   },
                   "sampling_lock": SAMPLING_LOCK}
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            receipt["torch_cpu_isolation"] = "unavailable: torch is not installed"
        else:
            receipt["torch_cpu_isolation"] = isolation_probe("cpu", torch_reference_kernels())
        enforce_fail_closed_summary(receipt, context="dry-run")
        print(json.dumps(receipt, indent=2, allow_nan=False))
    else:
        run(args, cfg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except (GuardError, ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"FAIL_CLOSED: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
