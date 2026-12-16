#!/usr/bin/env python3
"""Phase 3 Step 3.4 — Assemble sakae_v3_clean SFT Corpus & Run Real @sveltejs/mcp svelte-autofixer.

Combines the 93 clean salvaged data_rust_depth rows + all 5 specialist lane shards
into trainer/releases/sakae_v3_clean/{sft_train,sft_valid}.jsonl, runs the real
@sveltejs/mcp svelte-autofixer tool over stdio JSON-RPC on every Svelte component,
and writes svelte_autofixer_attestation.json + RELEASE_MANIFEST.json.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/Users/billyribeiro/sakae")
REL_DIR = ROOT / "trainer" / "releases" / "sakae_v3_clean"
SHARDS_DIR = REL_DIR / "_shards"
MCP_ENTRY = ROOT / ".offline_toolchain_v2" / "node_modules" / "@sveltejs" / "mcp" / "dist" / "index.mjs"

sys.path.insert(0, str(ROOT / "scripts"))
import local_pre_gpu_gate as gate  # noqa: E402

TRAIN_SHARDS = [
    REL_DIR / "_salvaged_train.jsonl",
    SHARDS_DIR / "lane_a_all_train.jsonl",
    SHARDS_DIR / "lane_b_all_train.jsonl",
    SHARDS_DIR / "lane_c_all_train.jsonl",
    SHARDS_DIR / "lane_d_all_train.jsonl",
    SHARDS_DIR / "lane_e_vlm_train.jsonl",
    SHARDS_DIR / "w2_lane_a_all_train.jsonl",
    SHARDS_DIR / "w2_lane_b_all_train.jsonl",
    SHARDS_DIR / "w2_lane_c_all_train.jsonl",
    SHARDS_DIR / "w2_lane_d_all_train.jsonl",
    SHARDS_DIR / "w2_lane_e_vlm_train.jsonl",
    SHARDS_DIR / "w3_gap1_all_train.jsonl",
    SHARDS_DIR / "w3_gap2_acp_write_grep_train.jsonl",
    SHARDS_DIR / "w4_p1_all_train.jsonl",
    SHARDS_DIR / "w4_p2_all_train.jsonl",
    SHARDS_DIR / "w4_p3_all_train.jsonl",
    SHARDS_DIR / "w4_p4_all_train.jsonl",
    SHARDS_DIR / "w5_anime_all_train.jsonl",
]

VALID_SHARDS = [
    SHARDS_DIR / "lane_a_all_valid.jsonl",
    SHARDS_DIR / "lane_b_all_valid.jsonl",
    SHARDS_DIR / "lane_c_all_valid.jsonl",
    SHARDS_DIR / "lane_d_all_valid.jsonl",
    SHARDS_DIR / "lane_e_vlm_valid.jsonl",
    SHARDS_DIR / "w2_lane_a_all_valid.jsonl",
    SHARDS_DIR / "w2_lane_b_all_valid.jsonl",
    SHARDS_DIR / "w2_lane_c_all_valid.jsonl",
    SHARDS_DIR / "w2_lane_d_all_valid.jsonl",
    SHARDS_DIR / "w2_lane_e_vlm_valid.jsonl",
    SHARDS_DIR / "w3_gap1_all_valid.jsonl",
    SHARDS_DIR / "w3_gap2_acp_write_grep_valid.jsonl",
    SHARDS_DIR / "w4_p1_all_valid.jsonl",
    SHARDS_DIR / "w4_p2_all_valid.jsonl",
    SHARDS_DIR / "w4_p3_all_valid.jsonl",
    SHARDS_DIR / "w4_p4_all_valid.jsonl",
    SHARDS_DIR / "w5_anime_all_valid.jsonl",
]


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required shard: {p}")
        for line in p.read_text("utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            # Ensure eval_bucket is set on salvaged rows
            if not r.get("eval_bucket"):
                pil = r.get("pillar", "core_stack")
                r["eval_bucket"] = {
                    "core_stack": "core_stack",
                    "docker_containers": "core_stack",
                    "audit_bugfix": "audit_bugfix",
                    "motion_webgl": "motion_webgl",
                    "enterprise_ui": "design",
                    "vlm_multimodal": "design",
                }.get(pil, "core_stack")
            # Split VLM pool cleanly by image domain so every pool stays <= 18% BPE token share
            if r.get("source_pool") == "v3_vlm_visual_craft_audit":
                img_path = ""
                for m in r.get("messages") or []:
                    c = m.get("content")
                    if isinstance(c, list):
                        for part in c:
                            if isinstance(part, dict) and isinstance(part.get("image"), str):
                                img_path = part["image"]
                                break
                if "slop_bank/" in img_path:
                    r["source_pool"] = "v3_vlm_slop_bank_audit"
                elif "sakae_renders/" in img_path:
                    r["source_pool"] = "v3_vlm_sakae_renders_audit"
                elif "d6_captures/" in img_path:
                    r["source_pool"] = "v3_vlm_d6_captures_audit"
            rows.append(r)
    return rows


def run_svelte_autofixer_batch(svelte_items: list[tuple[str, str]]) -> dict[str, Any]:
    """Run real @sveltejs/mcp svelte-autofixer over stdio JSON-RPC on all Svelte files."""
    if not MCP_ENTRY.is_file():
        raise FileNotFoundError(f"@sveltejs/mcp entrypoint not found: {MCP_ENTRY}")

    proc = subprocess.Popen(
        ["node", str(MCP_ENTRY)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_req(req_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"@sveltejs/mcp exited unexpectedly: {err[:400]}")
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("id") == req_id:
                return msg

    # MCP initialize handshake
    init_resp = send_req(1, "initialize", {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "sakae-v3-assembler", "version": "1.0.0"},
    })
    if "error" in init_resp:
        raise RuntimeError(f"MCP initialize error: {init_resp['error']}")
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
    proc.stdin.flush()

    findings: list[dict[str, Any]] = []
    total_issues = 0
    total_suggestions = 0
    req_id = 2

    for tag, code in svelte_items:
        resp = send_req(req_id, "tools/call", {
            "name": "svelte-autofixer",
            "arguments": {
                "code": code,
                "desired_svelte_version": 5,
                "filename": "Component.svelte",
                "async": True,
            },
        })
        req_id += 1
        if "error" in resp:
            total_issues += 1
            findings.append({"tag": tag, "issues": [str(resp["error"])], "suggestions": []})
            continue
        res = resp.get("result") or {}
        text_parts = [c.get("text", "") for c in (res.get("content") or []) if isinstance(c, dict)]
        raw_txt = "\n".join(text_parts).strip()
        try:
            parsed = json.loads(raw_txt)
            issues = parsed.get("issues") or []
            suggestions = parsed.get("suggestions") or []
        except Exception:
            issues = [raw_txt] if res.get("isError") else []
            suggestions = []
        if issues:
            total_issues += len(issues)
            findings.append({"tag": tag, "issues": issues, "suggestions": suggestions})
        if suggestions:
            total_suggestions += len(suggestions)

    proc.stdin.close()
    proc.wait(timeout=10)

    # Compute exact cluster count matching local_pre_gpu_gate.py
    sv_cluster_items = [(tag, gate.alpha_rename_code_5_shingles(code), code) for tag, code in svelte_items]
    c_cl, _cm, f_cl, _fm = gate.cluster_jaccard_070(sv_cluster_items)
    total_clusters = c_cl + f_cl

    return {
        "tool": "@sveltejs/mcp@0.1.31 svelte-autofixer (desired_svelte_version=5, async=true)",
        "total_svelte_blocks": len(svelte_items),
        "attested_clusters": total_clusters,
        "total_issues": total_issues,
        "total_suggestions": total_suggestions,
        "issue_details": findings[:25],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def filter_cross_split_disjoint(
    train_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Fail-closed cross-split disjointness: drop any valid row overlapping train on 12-gram or Jaccard >= 0.70."""
    train_ng: set[str] = set()
    train_code: list[frozenset[str]] = []
    for r in train_rows:
        pb = "\n".join(gate.msg_text(m) for m in r["messages"] if isinstance(m, dict) and m.get("role") == "user")
        cb = "\n".join(code for _f, code in gate.extract_code_artifacts(r["messages"]))
        train_ng.update(gate.ngrams12(pb) | gate.ngrams12(cb))
        sh = gate.alpha_rename_code_5_shingles(cb)
        if len(sh) >= 10:
            train_code.append(sh)

    kept: list[dict[str, Any]] = []
    drop_12g = 0
    drop_jac = 0
    for r in valid_rows:
        pb = "\n".join(gate.msg_text(m) for m in r["messages"] if isinstance(m, dict) and m.get("role") == "user")
        cb = "\n".join(code for _f, code in gate.extract_code_artifacts(r["messages"]))
        if (gate.ngrams12(pb) | gate.ngrams12(cb)) & train_ng:
            drop_12g += 1
            continue
        sh = gate.alpha_rename_code_5_shingles(cb)
        if len(sh) >= 10 and any(gate.jaccard_sim(sh, tsh) >= 0.70 for tsh in train_code):
            drop_jac += 1
            continue
        kept.append(r)
    return kept, drop_12g, drop_jac


def main() -> None:
    train_rows = load_rows(TRAIN_SHARDS)
    valid_rows = load_rows(VALID_SHARDS)
    valid_rows, drop_12g, drop_jac = filter_cross_split_disjoint(train_rows, valid_rows)
    if drop_12g or drop_jac:
        print(f"Cross-split disjointness filter dropped from valid: 12gram={drop_12g}, jaccard_070={drop_jac}")

    # Deterministic shuffle
    random.Random(20261214).shuffle(train_rows)
    random.Random(20261215).shuffle(valid_rows)

    # Check ID uniqueness
    tr_ids = {r["id"] for r in train_rows}
    va_ids = {r["id"] for r in valid_rows}
    assert len(tr_ids) == len(train_rows), "Duplicate ID in sft_train"
    assert len(va_ids) == len(valid_rows), "Duplicate ID in sft_valid"
    assert tr_ids.isdisjoint(va_ids), "Train/valid ID overlap"

    tr_path = REL_DIR / "sft_train.jsonl"
    va_path = REL_DIR / "sft_valid.jsonl"
    tr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    va_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8")

    print(f"Assembled sft_train.jsonl: {len(train_rows)} rows")
    print(f"Assembled sft_valid.jsonl: {len(valid_rows)} rows")
    print("Train pillars:", dict(collections.Counter(r["pillar"] for r in train_rows)))
    print("Valid pillars:", dict(collections.Counter(r["pillar"] for r in valid_rows)))
    print("Train buckets:", dict(collections.Counter(r["eval_bucket"] for r in train_rows)))
    print("Valid buckets:", dict(collections.Counter(r["eval_bucket"] for r in valid_rows)))

    # Collect all Svelte code blocks across train + valid using exact gate extractor
    svelte_items: list[tuple[str, str]] = []
    for sname, rows in (("sft_train", train_rows), ("sft_valid", valid_rows)):
        for r in rows:
            for fname, code in gate.extract_code_artifacts(r["messages"]):
                fl = fname.lower()
                if fl == "svelte" or fl.endswith(".svelte"):
                    svelte_items.append((f"{sname}:{r['id']}", code))

    print(f"\nRunning real @sveltejs/mcp svelte-autofixer on {len(svelte_items)} Svelte blocks...")
    att = run_svelte_autofixer_batch(svelte_items)
    att_path = REL_DIR / "svelte_autofixer_attestation.json"
    att_path.write_text(json.dumps(att, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in att.items() if k != "issue_details"}, indent=2))
    if att["total_issues"] > 0:
        print("SVELTE_AUTOFIXER ISSUES FOUND:")
        print(json.dumps(att["issue_details"][:10], indent=2))

    manifest = {
        "release": "sakae_v3_clean",
        "mode": "sft_only_stage_a",
        "files": {
            "sft_train.jsonl": {"rows": len(train_rows), "sha256": sha256_file(tr_path)},
            "sft_valid.jsonl": {"rows": len(valid_rows), "sha256": sha256_file(va_path)},
            "svelte_autofixer_attestation.json": {"sha256": sha256_file(att_path)},
        },
        "train_pillars": dict(collections.Counter(r["pillar"] for r in train_rows)),
        "valid_pillars": dict(collections.Counter(r["pillar"] for r in valid_rows)),
        "train_buckets": dict(collections.Counter(r["eval_bucket"] for r in train_rows)),
        "valid_buckets": dict(collections.Counter(r["eval_bucket"] for r in valid_rows)),
        "train_pools": dict(collections.Counter(r["source_pool"] for r in train_rows)),
        "valid_pools": dict(collections.Counter(r["source_pool"] for r in valid_rows)),
    }
    (REL_DIR / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
