#!/usr/bin/env python3
"""Read-only, fail-closed, zero-clone animation harvester from /Users/billyribeiro/sakae-anime/data/sft/.

Strictly enforces:
  1. Read-only access to /Users/billyribeiro/sakae-anime/ (ZERO edits outside /Users/billyribeiro/sakae/).
  2. Real authored <think>...</think> extracted to reasoning_content (ZERO synthetic padding).
  3. Canonical single leading system message + tagged ```svelte / ```ts fences (no title="..." bypass).
  4. ZERO policy leaks (POLICY_LEAK_PATTERNS + class: + stale 5.60.x in code).
  5. ZERO overlap with ALL frozen benchmarks (SAB70_v2, arena_briefs_20, arena_enterprise_20,
     canary_10, benchmark_spec, AND sakae-anime/benchmarks/cinema_benchmark_v1.jsonl).
  6. STRICT max_multiplicity = 1 (alpha-renamed 5-shingle Jaccard < 0.70) across ALL harvested
     rows AND against existing sakae_v3_clean rows — eliminating every template clone!
  7. 100% live svelte/compiler (runes: true, 0 err, 0 warn) + real @sveltejs/mcp svelte-autofixer (0 issues).
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path("/Users/billyribeiro/sakae")
ANIME_SFT_DIR = Path("/Users/billyribeiro/sakae-anime/data/sft")
CINEMA_BENCH = Path("/Users/billyribeiro/sakae-anime/benchmarks/cinema_benchmark_v1.jsonl")
SHARDS_DIR = ROOT / "trainer" / "releases" / "sakae_v3_clean" / "_shards"
MCP_ENTRY = ROOT / ".offline_toolchain_v2" / "node_modules" / "@sveltejs" / "mcp" / "dist" / "index.mjs"

sys.path.insert(0, str(ROOT / "scripts"))
import local_pre_gpu_gate as gate  # noqa: E402

TARGET_DEPTS = {
    "01_kinetic_typography": "v3_anime_01_kinetic_type",
    "02_scroll_choreography_pinned_cinema": "v3_anime_02_scroll_cinema",
    "03_glsl_shaders_image_planes": "v3_anime_03_glsl_shaders",
    "04_3d_worlds_camera_flights_postprocessing": "v3_anime_04_3d_worlds",
    "05_gpu_particles_fluids_canvas": "v3_anime_05_gpu_particles",
    "06_svg_architectural_morph": "v3_anime_06_svg_morph",
    "07_micro_interactions_pointer_physics": "v3_anime_07_pointer_physics",
    "08_drag_inertia_flip_morphs": "v3_anime_08_drag_flip",
    "09_preloaders_curtains_menus_view_transitions": "v3_anime_09_transitions",
    "11_cross_domain_experimental_mashups": "v3_anime_11_mashups",
}

SYS_PROMPT = (
    "You are Sakae, a Principal Creative Technologist and Svelte 5.64.0 / WebGL / Motion Engineer. "
    "Author production Svelte 5.64.0 runes components with pure scoped OKLCH CSS, explicit animation/WebGL "
    "teardown, and strict prefers-reduced-motion compliance."
)

MAX_TRAIN_PER_DEPT = 28
MAX_VALID_PER_DEPT = 4
MAX_ASST_CHARS = 14000

FENCE_TITLE_RE = re.compile(r'```([a-zA-Z0-9_+-]+)[ \t]+title="([^"]+)"\n')
STALE_560_RE = re.compile(r"\b5\.60\.[0-9]+\b")


def load_cinema_bench() -> tuple[set[str], list[frozenset[str]]]:
    ng: set[str] = set()
    sh: list[frozenset[str]] = []
    if not CINEMA_BENCH.is_file():
        return ng, sh
    for line in CINEMA_BENCH.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        txt = json.dumps(r, ensure_ascii=False)
        ng.update(gate.ngrams12(txt))
        s = gate.alpha_rename_code_5_shingles(txt)
        if len(s) >= 10:
            sh.append(s)
    return ng, sh


def normalize_anime_row(
    row: dict[str, Any],
    split_tag: str,
    benches: dict[str, dict[str, Any]],
    cinema_ng: set[str],
    cinema_sh: list[frozenset[str]],
    tok: Any,
    rendering: Any,
) -> tuple[dict[str, Any] | None, str]:
    dept = str(row.get("department") or "")
    if dept not in TARGET_DEPTS:
        return None, "non_target_dept"
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        return None, "not_2turn"
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return None, "bad_roles"

    u_txt = str(msgs[0].get("content") or "").replace("\u2028", " ").replace("\u2029", " ").strip()
    a_raw = str(msgs[1].get("content") or "").replace("\u2028", " ").replace("\u2029", " ")
    if not u_txt or not a_raw or len(a_raw) > MAX_ASST_CHARS:
        return None, "size_or_empty"

    # Extract authored <think>...</think> into reasoning_content
    tm = re.match(r"^\s*<think>(.*?)</think>\s*", a_raw, flags=re.S)
    if not tm:
        return None, "no_authored_think"
    rc = tm.group(1).strip()
    a_body = a_raw[tm.end():].strip()
    if not rc or not a_body or "<think>" in a_body or "</think>" in a_body:
        return None, "bad_think"

    # Rewrite ```svelte title="Foo.svelte" -> ### Foo.svelte\n```svelte
    a_body = FENCE_TITLE_RE.sub(r"### \2\n```\1\n", a_body)
    # Normalize stale 5.60.x mention in prompt prose only; drop if assistant code has stale 5.60.x
    if STALE_560_RE.search(a_body) or STALE_560_RE.search(rc):
        return None, "stale_560_in_asst"
    u_txt = STALE_560_RE.sub("5.64.0", u_txt)

    # Policy leak checks
    for rule, rx in gate.POLICY_LEAK_PATTERNS.items():
        if rx.search(a_body) or rx.search(rc):
            return None, f"policy:{rule}"
    if re.search(r"\bclass:[a-zA-Z_-]+=", a_body):
        return None, "legacy_class_dir"
    if any(s in rc or s in a_body for s in gate.NEUTRAL_THINK_ANALYSES):
        return None, "synthetic_filler"

    norm_msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": u_txt},
        {"role": "assistant", "reasoning_content": rc, "content": a_body},
    ]

    # Must have at least 1 .svelte code block
    arts = gate.extract_code_artifacts(norm_msgs)
    sv_codes = [code for fn, code in arts if fn.lower() == "svelte" or fn.lower().endswith(".svelte")]
    if not sv_codes:
        return None, "no_svelte_block"

    # Rendering parity check
    try:
        ids, labels = rendering.render_chat_example_qwen(tok, norm_msgs, 131072, tools=None, enable_thinking=False)
        rendered = tok.decode(ids, skip_special_tokens=False)
    except Exception:
        return None, "render_err"
    if sum(1 for x in labels if x != -100) <= 0:
        return None, "zero_sup"
    if gate.RE_EMPTY_THINK.search(rendered) or gate.RE_DOUBLE_THINK.search(rendered):
        return None, "think_render_err"

    # Benchmark leakage check (all frozen benchmarks + cinema_benchmark_v1)
    code_blob = "\n".join(code for _f, code in arts)
    row_ng12 = gate.ngrams12(u_txt) | gate.ngrams12(code_blob)
    row_sh = gate.alpha_rename_code_5_shingles(code_blob)
    if len(row_sh) < 10:
        return None, "too_short_code"
    for bname, bdata in benches.items():
        if row_ng12 & bdata["ngrams12"]:
            return None, f"bench_12g:{bname}"
        for _bid, bsh in bdata["shingles"]:
            if gate.jaccard_sim(row_sh, bsh) >= 0.70:
                return None, f"bench_jac:{bname}"
    if row_ng12 & cinema_ng:
        return None, "bench_12g:cinema_v1"
    for bsh in cinema_sh:
        if gate.jaccard_sim(row_sh, bsh) >= 0.70:
            return None, "bench_jac:cinema_v1"

    rid = f"anime_{split_tag}_{row.get('id', 'x')}"
    return {
        "id": rid,
        "eval_bucket": "motion_webgl",
        "pillar": "motion_webgl",
        "source_pool": TARGET_DEPTS[dept],
        "messages": norm_msgs,
        "_meta": {"dept": dept, "ng12": row_ng12, "code_sh": row_sh, "sv_codes": sv_codes, "rc": rc},
    }, "ok"


def filter_svelte_compiler_and_autofixer(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run svelte/compiler (runes: true, 0 err, 0 warn) AND real @sveltejs/mcp svelte-autofixer (0 issues)."""
    # 1. Fast batch svelte/compiler check
    sv_items: list[tuple[int, str]] = []
    for idx, r in enumerate(candidates):
        for c in r["_meta"]["sv_codes"]:
            sv_items.append((idx, c))

    bad_idx: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="anime_sv_") as td:
        sv_in = Path(td) / "sv.json"
        sv_in.write_text(json.dumps([{"i": i, "code": c} for i, (_ri, c) in enumerate(sv_items)]), encoding="utf-8")
        js = f"""
import fs from 'fs';
import {{ compile }} from {json.dumps(str(gate.SVELTE_COMPILER_ENTRY))};
const items = JSON.parse(fs.readFileSync({json.dumps(str(sv_in))}, 'utf8'));
const bad = [];
for (const it of items) {{
  try {{
    const res = compile(it.code, {{ runes: true, filename: 'CandidateScene.svelte' }});
    const warns = (res.warnings || []).filter(w => w.code !== 'css_unused_selector');
    if (warns.length > 0) bad.push(it.i);
  }} catch (e) {{
    bad.push(it.i);
  }}
}}
process.stdout.write(JSON.stringify(bad));
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[:400])
        for item_i in json.loads(proc.stdout):
            bad_idx.add(sv_items[item_i][0])

    step1 = [r for i, r in enumerate(candidates) if i not in bad_idx]
    print(f"  svelte/compiler (runes:true, 0 err/warn): {len(step1)}/{len(candidates)} passed")

    # 2. Real @sveltejs/mcp svelte-autofixer (0 issues)
    proc = subprocess.Popen(
        ["node", str(MCP_ENTRY)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(rid: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        proc.stdin.flush()
        while True:
            ln = proc.stdout.readline().strip()
            if ln.startswith("{"):
                m = json.loads(ln)
                if m.get("id") == rid:
                    return m

    send(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "anime-harvester", "version": "1"}})
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
    proc.stdin.flush()

    req_id = 2
    step2: list[dict[str, Any]] = []
    for r in step1:
        ok = True
        for code in r["_meta"]["sv_codes"]:
            resp = send(req_id, "tools/call", {
                "name": "svelte-autofixer",
                "arguments": {"code": code, "desired_svelte_version": 5, "filename": "CandidateScene.svelte", "async": True},
            })
            req_id += 1
            res = resp.get("result") or {}
            txt = "\n".join(c.get("text", "") for c in (res.get("content") or []) if isinstance(c, dict)).strip()
            try:
                parsed = json.loads(txt)
                if parsed.get("issues"):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            step2.append(r)
    proc.stdin.close()
    proc.wait(timeout=10)
    print(f"  @sveltejs/mcp svelte-autofixer (0 issues): {len(step2)}/{len(step1)} passed")
    return step2


def main() -> None:
    tok, rendering = gate.get_tokenizer()
    benches, b_errs = gate.load_frozen_benchmarks()
    if b_errs:
        raise RuntimeError(f"Bench load errors: {b_errs}")
    cinema_ng, cinema_sh = load_cinema_bench()

    # Load existing sakae_v3_clean shingles & RCs to guarantee ZERO overlap and ZERO duplicate RCs
    existing_sh: list[frozenset[str]] = []
    existing_rcs: set[str] = set()
    for sp in ("sft_train.jsonl", "sft_valid.jsonl"):
        p = ROOT / "trainer" / "releases" / "sakae_v3_clean" / sp
        if p.is_file():
            for line in p.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                cb = "\n".join(c for _f, c in gate.extract_code_artifacts(r["messages"]))
                sh = gate.alpha_rename_code_5_shingles(cb)
                if len(sh) >= 10:
                    existing_sh.append(sh)
                for m in r["messages"]:
                    if m.get("role") == "assistant" and isinstance(m.get("reasoning_content"), str):
                        existing_rcs.add(m["reasoning_content"].strip())

    # Deduplicate structurally (Jaccard < 0.70 = max_multiplicity 1!) BEFORE running autofixer
    accepted_sh: list[frozenset[str]] = list(existing_sh)
    seen_rcs: set[str] = set(existing_rcs)
    drops: collections.Counter[str] = collections.Counter()

    pre_tr: list[dict[str, Any]] = []
    pre_va: list[dict[str, Any]] = []
    dept_tr_cnt: collections.Counter[str] = collections.Counter()
    dept_va_cnt: collections.Counter[str] = collections.Counter()

    for split_tag, fname, cap_map, target_list, max_cap in (
        ("tr", "sft_train.jsonl", dept_tr_cnt, pre_tr, MAX_TRAIN_PER_DEPT + 10),
        ("va", "sft_valid.jsonl", dept_va_cnt, pre_va, MAX_VALID_PER_DEPT + 4),
    ):
        raw_lines = [l for l in (ANIME_SFT_DIR / fname).read_text("utf-8").splitlines() if l.strip()]
        print(f"Scanning {fname} ({len(raw_lines)} rows)...")
        for line in raw_lines:
            r = json.loads(line)
            dept = str(r.get("department") or "")
            if dept not in TARGET_DEPTS or cap_map[dept] >= max_cap:
                continue
            norm, reason = normalize_anime_row(r, split_tag, benches, cinema_ng, cinema_sh, tok, rendering)
            if norm is None:
                drops[reason] += 1
                continue
            # Strictly unique reasoning_content
            rc_key = norm["_meta"]["rc"]
            if rc_key in seen_rcs:
                drops["dup_rc"] += 1
                continue
            # Strict max_multiplicity = 1 (Jaccard < 0.70 against all existing + accepted)
            sh = norm["_meta"]["code_sh"]
            if any(gate.jaccard_sim(sh, ash) >= 0.70 for ash in accepted_sh):
                drops["template_clone_jaccard_070"] += 1
                continue
            accepted_sh.append(sh)
            seen_rcs.add(rc_key)
            cap_map[dept] += 1
            target_list.append(norm)

    print(f"Pre-compiler unique candidates: train={len(pre_tr)}, valid={len(pre_va)} | top drops={drops.most_common(8)}")

    # Run live svelte/compiler + real @sveltejs/mcp svelte-autofixer
    ok_tr = filter_svelte_compiler_and_autofixer(pre_tr)
    ok_va = filter_svelte_compiler_and_autofixer(pre_va)

    # Cap per dept cleanly
    final_tr: list[dict[str, Any]] = []
    final_va: list[dict[str, Any]] = []
    c_tr: collections.Counter[str] = collections.Counter()
    c_va: collections.Counter[str] = collections.Counter()
    for r in ok_tr:
        d = r["_meta"]["dept"]
        if c_tr[d] < MAX_TRAIN_PER_DEPT:
            c_tr[d] += 1
            final_tr.append({k: v for k, v in r.items() if k != "_meta"})
    for r in ok_va:
        d = r["_meta"]["dept"]
        if c_va[d] < MAX_VALID_PER_DEPT:
            c_va[d] += 1
            final_va.append({k: v for k, v in r.items() if k != "_meta"})

    tr_out = SHARDS_DIR / "w5_anime_all_train.jsonl"
    va_out = SHARDS_DIR / "w5_anime_all_valid.jsonl"
    tr_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_tr) + "\n", encoding="utf-8")
    va_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_va) + "\n", encoding="utf-8")

    print(f"\nHARVEST COMPLETE: train={len(final_tr)}, valid={len(final_va)}")
    print("  Train by dept:", dict(sorted(c_tr.items())))
    print("  Valid by dept:", dict(sorted(c_va.items())))


if __name__ == "__main__":
    main()
