"""Unit tests for Wave 4 fail-closed full-suite promotion gate (promotion_gate_v2.py)."""
from __future__ import annotations

import copy
from pathlib import Path

import promotion_gate_v2 as pg


def _good_receipt(slot: str = "divpo_ep0_50", gamma: float = 0.55) -> dict:
    counts = pg.load_base_tensor_counts()
    return {
        "checkpoint_slot": slot,
        "gamma": gamma,
        "sampling": {
            "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
            "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
        },
        "metrics": {
            "blocker_tpr": 0.92,
            "patch_to_green_pass_at_1": 0.85,
            "clean_pr_fpr": 0.02,
            "escalation_precision": 0.90,
            "escalation_recall": 0.90,
            "eval_44_passed": 40,
            "eval_44_policy_leaks": 0,
            "arena_briefs_20_passed": 19,
            "arena_briefs_20_policy_leaks": 0,
            "sakae_lock_leaks": 0,
            "truth_probes_5_passed": 5,
            "truth5_think_passed": 5,
            "tool_smoke_and_tool3_passed": True,
            "tool3_passed": 3,
            "malformed_tool_calls": 0,
            "motion_filmstrip_bench_20_passed": 18,
            "fin_length_rate": 0.01,
            "mtp_decode_tok_per_sec": 124.5,
            "visual_frozen_tensors": counts["vision_tensors"],
            "visual_lora_tensors": 0,
            "mtp_frozen_tensors": counts["mtp_tensors"],
            "mtp_lora_tensors": 0,
            "divpo_valid_vlm_rows": 86,
            "sft_bucket_non_regression_passed": True,
            "svelte5_rust_plan_smoke_passed": True,
            "bf16_q6_mean_kl": 0.04,
            "bf16_q6_max_kl": 0.18,
        },
    }


def test_motion_filmstrip_bench_20_verified_present():
    info = pg.verify_motion_filmstrip_bench()
    assert info["status"] == "VERIFIED_PRESENT"
    assert info["rows"] == 20
    assert info["sha256"] == pg.MOTION_BENCH_SHA256


def test_full_suite_promotes_when_all_gates_pass():
    anchor = _good_receipt("sft_anchor", 1.0)
    cand = _good_receipt("divpo_ep0_50", 0.55)
    res = pg.evaluate_promotion(cand, anchor)
    assert res["decision"] == "PROMOTE"
    assert res["reasons"] == []


def test_partial_probe_promotion_blocked():
    anchor = _good_receipt("sft_anchor", 1.0)
    cand = _good_receipt("divpo_ep0_50", 0.55)
    del cand["metrics"]["eval_44_passed"]
    res = pg.evaluate_promotion(cand, anchor)
    assert res["decision"] == "BLOCK"
    assert any("partial_probe_forbidden" in r for r in res["reasons"])


def test_default_min_p_0_05_blocked():
    anchor = _good_receipt("sft_anchor", 1.0)
    cand = _good_receipt("divpo_ep0_50", 0.55)
    cand["sampling"]["thinking"]["min_p"] = 0.05
    res = pg.evaluate_promotion(cand, anchor)
    assert res["decision"] == "BLOCK"
    assert any("sampling_lock_violation" in r for r in res["reasons"])


def test_wave4_collapse_modes_blocked():
    anchor = _good_receipt("sft_anchor", 1.0)
    for field, bad_val in [
        ("patch_to_green_pass_at_1", 0.25),
        ("clean_pr_fpr", 0.08),
        ("fin_length_rate", 0.03),
        ("mtp_decode_tok_per_sec", 85.0),
        ("eval_44_passed", 11),
        ("truth_probes_5_passed", 4),
    ]:
        cand = copy.deepcopy(_good_receipt("divpo_ep0_50", 0.55))
        cand["metrics"][field] = bad_val
        res = pg.evaluate_promotion(cand, anchor)
        assert res["decision"] == "BLOCK", f"expected BLOCK for {field}={bad_val}"


def test_missing_motion_bench_blocked(tmp_path: Path):
    anchor = _good_receipt("sft_anchor", 1.0)
    cand = _good_receipt("divpo_ep0_50", 0.55)
    res = pg.evaluate_promotion(cand, anchor, motion_bench_path=tmp_path / "missing.jsonl")
    assert res["decision"] == "BLOCK"
    assert any("MISSING_BENCH" in r for r in res["reasons"])


def test_exact_base_tensor_counts_and_new_hardening_gates():
    counts = pg.load_base_tensor_counts()
    assert counts["vision_tensors"] == 333
    assert counts["mtp_tensors"] == 31

    anchor = _good_receipt("sft_anchor", 1.0)
    # Absolute escalation_recall floor >= 0.80 even when >= anchor
    low_anchor = copy.deepcopy(anchor)
    low_anchor["metrics"]["escalation_recall"] = 0.70
    low_cand = copy.deepcopy(_good_receipt("divpo_ep0_50", 0.55))
    low_cand["metrics"]["escalation_recall"] = 0.75
    res = pg.evaluate_promotion(low_cand, low_anchor)
    assert res["decision"] == "BLOCK"
    assert any("escalation_recall below absolute floor 0.80" in r for r in res["reasons"])

    for field, bad_val in [
        ("visual_frozen_tensors", counts["vision_tensors"] - 1),
        ("visual_frozen_tensors", 0),
        ("visual_lora_tensors", 1),
        ("mtp_frozen_tensors", counts["mtp_tensors"] - 1),
        ("mtp_frozen_tensors", 0),
        ("mtp_lora_tensors", 1),
        ("divpo_valid_vlm_rows", 24),
        ("tool3_passed", 2),
        ("truth5_think_passed", 4),
        ("sakae_lock_leaks", 1),
        ("sft_bucket_non_regression_passed", False),
        ("svelte5_rust_plan_smoke_passed", False),
        ("bf16_q6_mean_kl", 0.16),
        ("bf16_q6_max_kl", 0.51),
    ]:
        cand = copy.deepcopy(_good_receipt("divpo_ep0_50", 0.55))
        cand["metrics"][field] = bad_val
        r = pg.evaluate_promotion(cand, anchor)
        assert r["decision"] == "BLOCK", f"expected BLOCK for {field}={bad_val}"

    # Nested false gate boolean anywhere in receipt must block
    cand_nested = copy.deepcopy(_good_receipt("divpo_ep0_50", 0.55))
    cand_nested["extra_audit"] = {"sub": {"deep_check_verified": False}}
    r_nested = pg.evaluate_promotion(cand_nested, anchor)
    assert r_nested["decision"] == "BLOCK"
    assert any("nested_gate_false" in msg for msg in r_nested["reasons"])


def test_real_svelte5_rust_and_update_plan_smoke_verifier():
    good_svelte = """<script lang="ts">
let count = $state(0);
const doubled = $derived(count * 2);
</script>
<button onclick={() => count++}>{doubled}</button>
<style>button { color: oklch(0.8 0.1 240); }</style>
"""
    good_rust = """pub fn add_checked(a: u64, b: u64) -> Option<u64> {
    a.checked_add(b)
}
"""
    good_plan = {
        "entries": [
            {"content": "Run cargo test", "status": "completed", "priority": "high"},
            {"content": "Verify Svelte 5 build", "status": "in_progress", "priority": "medium"},
        ]
    }
    ok = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source=good_svelte, rust_source=good_rust, update_plan_payload=good_plan
    )
    assert ok["svelte5_rust_plan_smoke_passed"] is True
    assert ok["svelte5_compiler_ran"] is True
    assert ok["rustc_edition_2024_ran"] is True
    assert ok["errors"] == []

    # Real compiler/parser syntax errors must fail even when static heuristics look okay
    broken_svelte = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source="<script>let x = $state(1; const broken = {{{;</script>",
        rust_source=good_rust,
        update_plan_payload=good_plan,
    )
    assert broken_svelte["svelte5_rust_plan_smoke_passed"] is False
    assert any("svelte5_compiler" in e for e in broken_svelte["errors"])

    broken_rust = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source=good_svelte,
        rust_source="pub fn broken( { let = ; }",
        update_plan_payload=good_plan,
    )
    assert broken_rust["svelte5_rust_plan_smoke_passed"] is False
    assert any("rustc_edition_2024" in e for e in broken_rust["errors"])

    bad_svelte = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source="<script>export let x = 1;</script><button on:click={fn}>hi</button>",
        rust_source=good_rust,
        update_plan_payload=good_plan,
    )
    assert bad_svelte["svelte5_rust_plan_smoke_passed"] is False

    bad_rust = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source=good_svelte,
        rust_source="#[allow(warnings)]\npub fn bad() {}",
        update_plan_payload=good_plan,
    )
    assert bad_rust["svelte5_rust_plan_smoke_passed"] is False

    bad_plan = pg.verify_svelte5_rust_and_update_plan_smoke(
        svelte_source=good_svelte,
        rust_source=good_rust,
        update_plan_payload={"entries": "not-an-array"},
    )
    assert bad_plan["svelte5_rust_plan_smoke_passed"] is False


def test_nan_and_inf_metrics_cannot_bypass_promotion_gate():
    anchor = _good_receipt("sft_anchor", 1.0)
    for field, bad_val in [
        ("fin_length_rate", float("nan")),
        ("escalation_recall", float("nan")),
        ("blocker_tpr", float("nan")),
        ("mtp_decode_tok_per_sec", float("nan")),
        ("clean_pr_fpr", float("inf")),
        ("visual_frozen_tensors", True),
    ]:
        cand = copy.deepcopy(_good_receipt("divpo_ep0_50", 0.55))
        cand["metrics"][field] = bad_val
        res = pg.evaluate_promotion(cand, anchor)
        assert res["decision"] == "BLOCK", f"expected BLOCK for {field}={bad_val!r}"
        assert any("non_finite_metric" in r for r in res["reasons"])


def test_trainer_quarter_epoch_slot_names_harmonized_with_promotion_gate():
    import sys

    trainer_dir = str(Path(__file__).resolve().parent.parent / "trainer")
    if trainer_dir not in sys.path:
        sys.path.insert(0, trainer_dir)
    import sakae_trainer as st

    anchor = _good_receipt("sft_anchor", 1.0)
    trainer_slots = ("sft_anchor", *st.QUARTER_EPOCH_SLOTS)
    for slot in trainer_slots:
        assert slot in pg.ALLOWED_CHECKPOINTS, f"trainer slot {slot!r} missing from ALLOWED_CHECKPOINTS"
        cand = _good_receipt(slot, 0.55)
        res = pg.evaluate_promotion(cand, anchor)
        assert res["decision"] == "PROMOTE", f"expected PROMOTE for trainer slot {slot!r}, got {res['reasons']}"
        assert res["reasons"] == []

    for legacy_slot in ("divpo_ep0_25", "divpo_ep0_50", "divpo_ep0_75", "divpo_ep1_00"):
        cand = _good_receipt(legacy_slot, 0.55)
        res = pg.evaluate_promotion(cand, anchor)
        assert res["decision"] == "PROMOTE", f"expected PROMOTE for legacy slot {legacy_slot!r}, got {res['reasons']}"

    for bad_slot in ("ep0_10", "divpo_ep2_00", "", None, "winner", ["ep0_50"], {"slot": "ep0_50"}):
        cand = _good_receipt(bad_slot, 0.55)
        res = pg.evaluate_promotion(cand, anchor)
        assert res["decision"] == "BLOCK", f"expected BLOCK for invalid slot {bad_slot!r}"
        assert any("invalid checkpoint_slot" in r for r in res["reasons"])
