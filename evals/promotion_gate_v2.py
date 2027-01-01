#!/usr/bin/env python3
"""Fail-closed Wave 4 Full-Suite Promotion Gate for Project Sakae (sakae_master_v2).

Enforces simultaneous pass across the complete benchmark suite (forbidding any
partial-probe promotion), verifies motion_filmstrip_bench_20.jsonl presence and
SHA-256 on disk, and locks Qwen3.8 min_p=0.0 + Bonsai 2.5 MTP >= 100.0 tok/s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent
SAKAE_ROOT = Path(os.environ.get("SAKAE_ROOT", ROOT.parent)).resolve()
LOCK_PATH = SAKAE_ROOT / "SAKAE_LOCK.json"
BASE_SNAPSHOT_INDEX_PATH = Path(
    os.environ.get(
        "SAKAE_BASE_SNAPSHOT_INDEX",
        SAKAE_ROOT.parent
        / ".cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/"
        "snapshots/812d96e10a0dd82b69d749e68693698cf6c36daa/model.safetensors.index.json",
    )
)
LOCKED_BASE_VISION_TENSOR_COUNT = 333
LOCKED_BASE_MTP_TENSOR_COUNT = 31
MOTION_BENCH_PATH = Path(
    os.environ.get(
        "SAKAE_MOTION_BENCH_PATH",
        SAKAE_ROOT / "evals/benchmarks/motion_filmstrip_bench_20.jsonl",
    )
)
# forge-design@989efe7f04fc3114d8b9aea607476d4b07753fb4, suite forge_design_motion_filmstrip_20.
# Both receipts must identify this suite so older motion scores cannot be reused.
MOTION_BENCH_SHA256 = "98a5b80bab502c563944853abf57d89d60b445a8e31592e01782d0fe9f40310a"
MOTION_BENCH_ROWS = 20

CANONICAL_TRAINER_SLOTS = ("sft_anchor", "ep0_25", "ep0_50", "ep0_75", "ep1_00")
CHECKPOINT_SLOT_ALIASES = {
    "sft_anchor": "sft_anchor",
    "ep0_25": "ep0_25",
    "ep0_50": "ep0_50",
    "ep0_75": "ep0_75",
    "ep1_00": "ep1_00",
    "divpo_ep0_25": "ep0_25",
    "divpo_ep0_50": "ep0_50",
    "divpo_ep0_75": "ep0_75",
    "divpo_ep1_00": "ep1_00",
}
ALLOWED_CHECKPOINTS = frozenset(CHECKPOINT_SLOT_ALIASES.keys())
ALLOWED_GAMMAS = frozenset({0.40, 0.55, 0.70, 0.85, 1.00})
REQUIRED_SUITE_KEYS = (
    "blocker_tpr",
    "patch_to_green_pass_at_1",
    "clean_pr_fpr",
    "escalation_precision",
    "escalation_recall",
    "eval_44_passed",
    "eval_44_policy_leaks",
    "arena_briefs_20_passed",
    "arena_briefs_20_policy_leaks",
    "sakae_lock_leaks",
    "truth_probes_5_passed",
    "truth5_think_passed",
    "tool_smoke_and_tool3_passed",
    "tool3_passed",
    "malformed_tool_calls",
    "motion_filmstrip_bench_20_passed",
    "fin_length_rate",
    "mtp_decode_tok_per_sec",
    "visual_frozen_tensors",
    "visual_lora_tensors",
    "mtp_frozen_tensors",
    "mtp_lora_tensors",
    "divpo_valid_vlm_rows",
    "sft_bucket_non_regression_passed",
    "svelte5_rust_plan_smoke_passed",
)


def load_base_tensor_counts(index_path: Path = BASE_SNAPSHOT_INDEX_PATH) -> dict[str, int]:
    """Read exact positive vision and MTP tensor counts dynamically from model.safetensors.index.json."""
    if index_path.is_file():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        wm = doc.get("weight_map") or {}
        vis = sum(
            1
            for k in wm
            if re.search(r"(?:^|\.)(?:vision_tower|visual|vision_model|mm_projector|visual_projector)(?:\.|$)", k)
        )
        mtp = sum(1 for k in wm if "mtp" in k.split("."))
        if vis <= 0 or mtp <= 0:
            raise ValueError(f"invalid base tensor counts from {index_path}: vis={vis}, mtp={mtp}")
        return {"vision_tensors": vis, "mtp_tensors": mtp}
    return {"vision_tensors": LOCKED_BASE_VISION_TENSOR_COUNT, "mtp_tensors": LOCKED_BASE_MTP_TENSOR_COUNT}


def verify_svelte5_rust_and_update_plan_smoke(
    *,
    svelte_source: str,
    rust_source: str,
    update_plan_payload: dict[str, Any],
    use_compilers: bool = True,
) -> dict[str, Any]:
    """Real Svelte 5 / Rust Edition 2024 compiler/parser syntax & update_plan.entries array schema smoke verifier."""
    errors: list[str] = []
    svelte_compiler_ran = False
    rustc_compiler_ran = False

    # 1. Svelte 5 runes & SAKAE_LOCK.json syntax check + real offline svelte/compiler compilation
    forbidden_svelte = (
        ("export let ", "forbidden Svelte 4 export let"),
        ("$:", "forbidden Svelte 4 reactive label $:"),
        ("on:click", "forbidden Svelte 4 on:click directive"),
        ("<slot", "forbidden Svelte 4 <slot>"),
        ("createEventDispatcher", "forbidden Svelte 4 createEventDispatcher"),
        ("svelte.config.js", "forbidden legacy svelte.config.js"),
        ("tailwindcss", "forbidden Tailwind CSS reference"),
        ("lucide-svelte", "forbidden Lucide reference"),
    )
    for needle, msg in forbidden_svelte:
        if needle in svelte_source:
            errors.append(f"svelte5_smoke: {msg}")
    if "<script" not in svelte_source or not any(r in svelte_source for r in ("$state(", "$derived(", "$props(", "$effect(")):
        errors.append("svelte5_smoke: missing Svelte 5 runes (<script> + $state/$derived/$props/$effect)")
    if svelte_source.count("<script") != svelte_source.count("</script>"):
        errors.append("svelte5_smoke: unbalanced <script> tags")

    toolchain = ".offline_toolchain_v2" if (SAKAE_ROOT / "config/SAKAE_LOCK_V2.json").is_file() else ".offline_toolchain"
    svelte_compiler_pkg = SAKAE_ROOT / toolchain / "node_modules" / "svelte" / "compiler"
    node_bin = shutil.which("node")
    if use_compilers and node_bin and svelte_compiler_pkg.is_dir():
        svelte_compiler_ran = True
        js_driver = (
            "const fs = require('node:fs');"
            "const compiler = require(process.argv[1]);"
            "const src = fs.readFileSync(process.argv[2], 'utf8');"
            "compiler.compile(src, { filename: 'Smoke.svelte', runes: true });"
        )
        with tempfile.TemporaryDirectory(prefix="sakae-svelte5-smoke-") as td:
            sp = Path(td) / "Smoke.svelte"
            sp.write_text(svelte_source, encoding="utf-8")
            proc = subprocess.run(
                [node_bin, "-e", js_driver, str(svelte_compiler_pkg), str(sp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                first_err = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "compile failed")
                errors.append(f"svelte5_compiler: {first_err}")

    # 2. Rust Edition 2024 syntax & anti-suppression check + real rustc --edition 2024 compile
    forbidden_rust = (
        ("#[allow(warnings)]", "forbidden #[allow(warnings)] suppression"),
        ("#![allow(warnings)]", "forbidden #![allow(warnings)] suppression"),
        ("#[allow(clippy::all)]", "forbidden #[allow(clippy::all)] suppression"),
        ("#[ignore]", "forbidden #[ignore] test skip"),
    )
    for needle, msg in forbidden_rust:
        if needle in rust_source:
            errors.append(f"rust_smoke: {msg}")
    if not re.search(r"\b(?:pub\s+)?(?:async\s+)?fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", rust_source):
        errors.append("rust_smoke: missing valid Rust function declaration")
    if rust_source.count("{") != rust_source.count("}") or rust_source.count("{") == 0:
        errors.append("rust_smoke: unbalanced or missing Rust braces")

    rustc_bin = shutil.which("rustc")
    if use_compilers and rustc_bin:
        rustc_compiler_ran = True
        with tempfile.TemporaryDirectory(prefix="sakae-rust-smoke-") as td:
            rp = Path(td) / "smoke.rs"
            out_meta = Path(td) / "libsmoke.rmeta"
            rp.write_text(rust_source, encoding="utf-8")
            proc = subprocess.run(
                [rustc_bin, "--edition", "2024", "--crate-type", "lib", "--emit=metadata", "-o", str(out_meta), str(rp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                first_err = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "rustc failed")
                errors.append(f"rustc_edition_2024: {first_err}")

    # 3. update_plan.entries array schema check (matching forge-acp tools.rs)
    if not isinstance(update_plan_payload, dict):
        errors.append("update_plan_smoke: payload must be a JSON object")
    else:
        entries = update_plan_payload.get("entries")
        if not isinstance(entries, list) or len(entries) == 0:
            errors.append("update_plan_smoke: update_plan.entries must be a non-empty JSON array")
        else:
            valid_statuses = {"pending", "in_progress", "completed"}
            valid_priorities = {"low", "medium", "high"}
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    errors.append(f"update_plan_smoke: entries[{i}] must be an object")
                    continue
                content = entry.get("content")
                status = entry.get("status")
                priority = entry.get("priority")
                if not isinstance(content, str) or not content.strip():
                    errors.append(f"update_plan_smoke: entries[{i}].content must be a non-empty string")
                if status not in valid_statuses:
                    errors.append(f"update_plan_smoke: entries[{i}].status={status!r} not in {sorted(valid_statuses)}")
                if priority is not None and priority not in valid_priorities:
                    errors.append(f"update_plan_smoke: entries[{i}].priority={priority!r} not in {sorted(valid_priorities)}")

    return {
        "svelte5_rust_plan_smoke_passed": len(errors) == 0,
        "svelte5_compiler_ran": svelte_compiler_ran,
        "rustc_edition_2024_ran": rustc_compiler_ran,
        "errors": errors,
    }


def _collect_failed_gate_bools(obj: Any, prefix: str = "") -> list[str]:
    failed: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(k, str) and k.endswith(("_passed", "_ok", "_verified")) and v is False:
                failed.append(kp)
            elif isinstance(v, (dict, list)):
                failed.extend(_collect_failed_gate_bools(v, kp))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                failed.extend(_collect_failed_gate_bools(item, f"{prefix}[{idx}]"))
    return failed


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_motion_filmstrip_bench(path: Path = MOTION_BENCH_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"MISSING_BENCH: {path} does not exist")
    digest = file_sha256(path)
    if digest != MOTION_BENCH_SHA256:
        raise ValueError(f"motion_filmstrip_bench_20 SHA-256 mismatch: {digest} != {MOTION_BENCH_SHA256}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != MOTION_BENCH_ROWS:
        raise ValueError(f"motion_filmstrip_bench_20 row count {len(rows)} != {MOTION_BENCH_ROWS}")
    return {
        "status": "VERIFIED_PRESENT",
        "path": str(path),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": digest,
    }


def _finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def evaluate_promotion(
    candidate: dict[str, Any],
    anchor: dict[str, Any],
    *,
    motion_bench_path: Path = MOTION_BENCH_PATH,
    base_index_path: Path = BASE_SNAPSHOT_INDEX_PATH,
) -> dict[str, Any]:
    reasons: list[str] = []

    try:
        bench_info = verify_motion_filmstrip_bench(motion_bench_path)
        for role, receipt in (("candidate", candidate), ("anchor", anchor)):
            if receipt.get("motion_bench_sha256") != bench_info["sha256"]:
                reasons.append(f"{role}: missing or mismatched motion_bench_sha256, rerun the motion suite")
    except ValueError as exc:
        bench_info = {"status": "MISSING_BENCH", "error": str(exc)}
        reasons.append(str(exc))

    try:
        base_counts = load_base_tensor_counts(base_index_path)
    except ValueError as exc:
        base_counts = {"vision_tensors": LOCKED_BASE_VISION_TENSOR_COUNT, "mtp_tensors": LOCKED_BASE_MTP_TENSOR_COUNT}
        reasons.append(str(exc))

    # 1. Checkpoint & gamma identity
    ckpt = candidate.get("checkpoint_slot")
    if not isinstance(ckpt, str) or ckpt not in ALLOWED_CHECKPOINTS:
        reasons.append(f"invalid checkpoint_slot: {ckpt!r}")
    gamma = candidate.get("gamma")
    if not _finite_number(gamma) or round(float(gamma), 2) not in ALLOWED_GAMMAS:
        reasons.append(f"invalid gamma: {gamma!r}")

    # 2. Qwen3.8 sampling lock (min_p == 0.0 strictly)
    sampling = candidate.get("sampling") or {}
    for mode in ("thinking", "instruct"):
        prof = sampling.get(mode) or {}
        mp = prof.get("min_p")
        if type(mp) not in (int, float) or float(mp) != 0.0:
            reasons.append(f"sampling_lock_violation: {mode}.min_p={mp!r} (must be 0.0)")

    # 3. Recursive fail-closed check on candidate receipt booleans
    nested_false = _collect_failed_gate_bools(candidate)
    if nested_false:
        reasons.append(f"nested_gate_false: {nested_false}")

    # 4. No partial-probe promotion: every required metric must be present in both candidate and anchor
    c_m = candidate.get("metrics") or {}
    a_m = anchor.get("metrics") or {}
    missing_c = [k for k in REQUIRED_SUITE_KEYS if k not in c_m]
    missing_a = [k for k in REQUIRED_SUITE_KEYS if k not in a_m]
    if missing_c:
        reasons.append(f"partial_probe_forbidden: candidate missing {missing_c}")
    if missing_a:
        reasons.append(f"partial_probe_forbidden: anchor missing {missing_a}")

    if not missing_c and not missing_a:
        numeric_keys = (
            "blocker_tpr",
            "patch_to_green_pass_at_1",
            "clean_pr_fpr",
            "escalation_precision",
            "escalation_recall",
            "eval_44_passed",
            "eval_44_policy_leaks",
            "arena_briefs_20_passed",
            "arena_briefs_20_policy_leaks",
            "sakae_lock_leaks",
            "truth_probes_5_passed",
            "truth5_think_passed",
            "tool3_passed",
            "malformed_tool_calls",
            "motion_filmstrip_bench_20_passed",
            "fin_length_rate",
            "mtp_decode_tok_per_sec",
            "visual_frozen_tensors",
            "visual_lora_tensors",
            "mtp_frozen_tensors",
            "mtp_lora_tensors",
            "divpo_valid_vlm_rows",
        )
        non_finite = [
            f"{side}.{k}={m[k]!r}"
            for side, m in (("candidate", c_m), ("anchor", a_m))
            for k in numeric_keys
            if not _finite_number(m[k])
        ]
        if non_finite:
            reasons.append(f"non_finite_metric: {non_finite}")
        else:
            if c_m["blocker_tpr"] < a_m["blocker_tpr"]:
                reasons.append(f"blocker_tpr regressed: {c_m['blocker_tpr']} < {a_m['blocker_tpr']}")
            if c_m["patch_to_green_pass_at_1"] < a_m["patch_to_green_pass_at_1"]:
                reasons.append(
                    f"patch_to_green_pass_at_1 regressed: {c_m['patch_to_green_pass_at_1']} < {a_m['patch_to_green_pass_at_1']}"
                )
            if c_m["clean_pr_fpr"] > 0.05:
                reasons.append(f"clean_pr_fpr exceeded 0.05: {c_m['clean_pr_fpr']}")
            if c_m["escalation_precision"] < a_m["escalation_precision"]:
                reasons.append(
                    f"escalation_precision regressed: {c_m['escalation_precision']} < {a_m['escalation_precision']}"
                )
            if c_m["escalation_recall"] < 0.80:
                reasons.append(f"escalation_recall below absolute floor 0.80: {c_m['escalation_recall']}")
            if c_m["escalation_recall"] < a_m["escalation_recall"]:
                reasons.append(
                    f"escalation_recall regressed: {c_m['escalation_recall']} < {a_m['escalation_recall']}"
                )
            if c_m["eval_44_passed"] < a_m["eval_44_passed"] or c_m["eval_44_policy_leaks"] != 0:
                reasons.append(
                    f"eval_44 failed: passed={c_m['eval_44_passed']} (anchor={a_m['eval_44_passed']}), leaks={c_m['eval_44_policy_leaks']}"
                )
            if c_m["arena_briefs_20_passed"] < a_m["arena_briefs_20_passed"] or c_m["arena_briefs_20_policy_leaks"] != 0:
                reasons.append(
                    f"arena_briefs_20 failed: passed={c_m['arena_briefs_20_passed']} (anchor={a_m['arena_briefs_20_passed']}), leaks={c_m['arena_briefs_20_policy_leaks']}"
                )
            if c_m["sakae_lock_leaks"] != 0:
                reasons.append(f"sakae_lock_leaks non-zero: {c_m['sakae_lock_leaks']}")
            if c_m["truth_probes_5_passed"] < 5 or c_m["truth5_think_passed"] < 5:
                reasons.append(
                    f"truth5_think failed: truth_probes_5={c_m['truth_probes_5_passed']}/5, truth5_think={c_m['truth5_think_passed']}/5"
                )
            if c_m["tool_smoke_and_tool3_passed"] is not True or c_m["tool3_passed"] != 3 or c_m["malformed_tool_calls"] != 0:
                reasons.append(
                    f"tool3 failed: passed={c_m['tool_smoke_and_tool3_passed']}, tool3={c_m['tool3_passed']}/3, malformed={c_m['malformed_tool_calls']}"
                )
            if c_m["motion_filmstrip_bench_20_passed"] < a_m["motion_filmstrip_bench_20_passed"]:
                reasons.append(
                    f"motion_filmstrip_bench_20 regressed: {c_m['motion_filmstrip_bench_20_passed']} < {a_m['motion_filmstrip_bench_20_passed']}"
                )
            if c_m["fin_length_rate"] > 0.02:
                reasons.append(f"fin_length_rate exceeded 0.02: {c_m['fin_length_rate']}")
            if c_m["mtp_decode_tok_per_sec"] < 100.0:
                reasons.append(f"mtp_decode_tok_per_sec below 100.0: {c_m['mtp_decode_tok_per_sec']}")
            if c_m["visual_frozen_tensors"] != base_counts["vision_tensors"] or c_m["visual_lora_tensors"] != 0:
                reasons.append(
                    f"vision freeze violation: visual_frozen_tensors={c_m['visual_frozen_tensors']} (expected {base_counts['vision_tensors']}), visual_lora_tensors={c_m['visual_lora_tensors']}"
                )
            if c_m["mtp_frozen_tensors"] != base_counts["mtp_tensors"] or c_m["mtp_lora_tensors"] != 0:
                reasons.append(
                    f"mtp freeze violation: mtp_frozen_tensors={c_m['mtp_frozen_tensors']} (expected {base_counts['mtp_tensors']}), mtp_lora_tensors={c_m['mtp_lora_tensors']}"
                )
            if int(c_m["divpo_valid_vlm_rows"]) < 25:
                reasons.append(f"divpo_valid_vlm_rows below 25: {c_m['divpo_valid_vlm_rows']}")
            if c_m["sft_bucket_non_regression_passed"] is not True:
                reasons.append("sft_bucket_non_regression_passed failed")
            if c_m["svelte5_rust_plan_smoke_passed"] is not True:
                reasons.append("svelte5_rust_plan_smoke_passed failed")
            if "bf16_q6_mean_kl" in c_m and (not _finite_number(c_m["bf16_q6_mean_kl"]) or float(c_m["bf16_q6_mean_kl"]) > 0.15):
                reasons.append(f"bf16_q6_mean_kl exceeded 0.15: {c_m['bf16_q6_mean_kl']}")
            if "bf16_q6_max_kl" in c_m and (not _finite_number(c_m["bf16_q6_max_kl"]) or float(c_m["bf16_q6_max_kl"]) > 0.50):
                reasons.append(f"bf16_q6_max_kl exceeded 0.50: {c_m['bf16_q6_max_kl']}")

    return {
        "decision": "PROMOTE" if not reasons else "BLOCK",
        "motion_filmstrip_bench_20": bench_info,
        "base_tensor_counts": base_counts,
        "checkpoint_slot": ckpt,
        "gamma": gamma,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-bench", action="store_true", help="Verify motion_filmstrip_bench_20.jsonl presence and SHA-256")
    ap.add_argument("--motion-bench", type=Path, default=MOTION_BENCH_PATH, help="Optional override path to motion_filmstrip_bench_20.jsonl")
    ap.add_argument("--candidate", type=Path, help="Candidate full-suite JSON with motion_bench_sha256")
    ap.add_argument("--anchor", type=Path, help="SFT anchor full-suite JSON with motion_bench_sha256")
    args = ap.parse_args(argv)

    if args.verify_bench:
        info = verify_motion_filmstrip_bench(path=args.motion_bench)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if not args.candidate or not args.anchor:
        ap.error("provide --verify-bench or both --candidate and --anchor")
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    anch = json.loads(args.anchor.read_text(encoding="utf-8"))
    res = evaluate_promotion(cand, anch, motion_bench_path=args.motion_bench)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["decision"] == "PROMOTE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
