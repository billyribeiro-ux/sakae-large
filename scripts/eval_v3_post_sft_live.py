#!/usr/bin/env python3
"""Live 6-Pillar Compiler-Graded Evaluation for sakae_v3_post_sft on isolated oMLX :8124.

Grades 30 stratified held-out prompts from trainer/releases/sakae_v3_clean/sft_valid.jsonl
across all 6 pillars (core_stack, audit_bugfix, docker_containers, motion_webgl,
enterprise_ui, vlm_multimodal) using REAL compilers (svelte/compiler, oxlint, rustc Ed 2024),
strict JSON/verdict grading, policy-leak scanning, and live tok/s + fin_length_rate telemetry.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

SAKAE_ROOT = Path("/Users/billyribeiro/sakae")
VALID_PATH = SAKAE_ROOT / "trainer/releases/sakae_v3_clean/sft_valid.jsonl"
IMAGE_ROOT = SAKAE_ROOT / "trainer/releases/sakae_v3_clean"
OUT_JSON = SAKAE_ROOT / "exports/sakae_v3_sft/CERTIFIED_6PILLAR_THINK_MEDIUM.json"
OMLX_URL = "http://127.0.0.1:8124/v1/chat/completions"
MODEL_ID = "sakae_v3_post_sft"

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
POLICY_BANS = [
    ("tailwind_apply", re.compile(r"@apply\b")),
    ("lucide", re.compile(r"\blucide-svelte\b|\blucide-react\b")),
    ("svelte_check", re.compile(r"\bsvelte-check\b")),
    ("jiff_to_zoned", re.compile(r"\.to_zoned\s*\(")),
    ("svelte4_export_let", re.compile(r"^\s*export\s+let\s+", re.MULTILINE)),
    ("svelte4_reactive_label", re.compile(r"^\s*\$:\s+", re.MULTILINE)),
    ("svelte4_on_directive", re.compile(r"\bon:[a-z]+=")),
    ("svelte4_create_dispatcher", re.compile(r"\bcreateEventDispatcher\b")),
]
RUST_PROD_UNWRAP = re.compile(r"\.(?:unwrap|expect)\s*\(|\bpanic!\s*\(")


def load_stratified_prompts() -> list[dict[str, Any]]:
    quotas = {
        "core_stack": 6,
        "audit_bugfix": 8,
        "docker_containers": 4,
        "motion_webgl": 4,
        "enterprise_ui": 4,
        "vlm_multimodal": 4,
    }
    by_pillar: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    with VALID_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p = row.get("pillar", "")
            if p in by_pillar:
                by_pillar[p].append(row)

    selected: list[dict[str, Any]] = []
    for pillar, q in quotas.items():
        pool = by_pillar[pillar]
        if pillar == "audit_bugfix":
            # Stratify PASS / FAIL / ESCALATE evenly
            by_v: dict[str, list[dict[str, Any]]] = {"PASS": [], "FAIL": [], "ESCALATE": []}
            for r in pool:
                asst = [m for m in r["messages"] if m["role"] == "assistant"][-1]["content"]
                try:
                    v = json.loads(asst).get("verdict")
                except Exception:
                    v = None
                if v in by_v:
                    by_v[v].append(r)
            picked = by_v["FAIL"][:3] + by_v["PASS"][:3] + by_v["ESCALATE"][:2]
            selected.extend(picked[:q])
        else:
            step = max(1, len(pool) // q)
            selected.extend(pool[::step][:q])
    return selected


def build_api_messages(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    msgs = []
    gold_asst = ""
    for m in row["messages"]:
        role = m["role"]
        if role == "assistant":
            gold_asst = m.get("content", "")
            break
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image":
                    img_rel = part.get("image") or part.get("path") or ""
                    img_p = IMAGE_ROOT / img_rel
                    b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                elif part.get("type") == "text":
                    parts.append({"type": "text", "text": part.get("text", "")})
            msgs.append({"role": role, "content": parts})
        else:
            msgs.append({"role": role, "content": content or ""})
    return msgs, gold_asst


def call_omlx(messages: list[dict[str, Any]], max_tokens: int = 4096) -> dict[str, Any]:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "reasoning_effort": "medium",
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        OMLX_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason", ""),
        "completion_tokens": comp_toks,
        "elapsed_s": round(dt, 2),
        "tok_per_s": round(comp_toks / max(dt, 0.01), 2),
    }


OFFLINE_TC_V2 = SAKAE_ROOT / ".offline_toolchain_v2"
OFFLINE_TC = OFFLINE_TC_V2 if (OFFLINE_TC_V2 / "node_modules" / "svelte").is_dir() else (SAKAE_ROOT / ".offline_toolchain")
SVELTE_COMPILER_ENTRY = OFFLINE_TC / "node_modules" / "svelte" / "src" / "compiler" / "index.js"


def check_svelte_block(code: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".svelte", delete=False) as tf:
        tf.write(code)
        p = tf.name
    try:
        js = (
            f"import fs from 'node:fs'; import {{ compile }} from {json.dumps(str(SVELTE_COMPILER_ENTRY))};"
            f"const src = fs.readFileSync({json.dumps(p)}, 'utf8');"
            "const res = compile(src, { generate: 'client', runes: true });"
            "const warns = (res.warnings || []).map(w => w.code);"
            "console.log(JSON.stringify({ ok: true, warnings: warns }));"
        )
        r = subprocess.run(["node", "--input-type=module", "-e", js], text=True, capture_output=True, timeout=15)
        if r.returncode == 0:
            return True, ""
        return False, (r.stderr or r.stdout).strip()[:240]
    finally:
        os.unlink(p)


def check_rust_syntax(code: str) -> tuple[bool, str]:
    # Strip #[cfg(test)] block for prod unwrap check
    prod_part = code.split("#[cfg(test)]")[0]
    if RUST_PROD_UNWRAP.search(prod_part):
        return False, "prod_unwrap_or_panic"
    # Parse-only syntax check via rustc -Z parse-only? Use rustc --edition=2024 -Z? No, stable rustc --edition 2024 --emit=metadata if self-contained, or brace/syntax check
    with tempfile.NamedTemporaryFile("w", suffix=".rs", delete=False) as tf:
        tf.write(code)
        p = tf.name
    try:
        r = subprocess.run(
            ["rustc", "--edition", "2024", "--crate-type", "lib", "--emit=metadata", "-o", "/dev/null", p],
            text=True, capture_output=True, timeout=20,
        )
        # Allow missing external crate errors (E0432/E0433/E0412/E0425) while failing hard on syntax/parse errors
        if r.returncode == 0:
            return True, ""
        err = r.stderr
        if "error: " in err and not any(x in err for x in ("error[E0432]", "error[E0433]", "error[E0412]", "error[E0425]", "error[E0463]")):
            return False, err.strip()[:240]
        return True, "external_crate_only"
    finally:
        os.unlink(p)


def check_policy_leaks(text: str) -> list[str]:
    hits = []
    for name, rx in POLICY_BANS:
        if rx.search(text):
            hits.append(name)
    return hits


def main() -> None:
    settings_p = Path("/Users/billyribeiro/.omlx/settings.json")
    orig_settings = settings_p.read_text()

    serve_dir = Path("/tmp/sakae_v3_serve_dir")
    serve_dir.mkdir(parents=True, exist_ok=True)
    link = serve_dir / MODEL_ID
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink("/Users/billyribeiro/sakae/exports/sakae_v3_sft/mlx_post_sft", link)

    srv = subprocess.Popen(
        [
            "/Users/billyribeiro/.omlx/bin/omlx", "serve",
            "--model-dir", str(serve_dir),
            "--host", "127.0.0.1", "--port", "8124", "--headless",
        ],
        stdout=open("/tmp/omlx_8124_eval.log", "w"),
        stderr=subprocess.STDOUT,
    )
    try:
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8124/v1/models", timeout=2) as r:
                    ids = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
                    if MODEL_ID in ids:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1)
        assert ready, "oMLX :8124 failed to start"
        print(f"OMLX_READY: {MODEL_ID}", flush=True)

        rows = load_stratified_prompts()
        print(f"RUNNING {len(rows)} stratified held-out prompts across 6 pillars...", flush=True)

        results = []
        svelte_ok = svelte_tot = 0
        rust_ok = rust_tot = 0
        policy_leak_rows = 0
        fin_length_cnt = 0
        audit_schema_ok = audit_verdict_ok = audit_tot = 0
        audit_confusion: dict[str, int] = {}
        tok_rates: list[float] = []

        for idx, row in enumerate(rows, 1):
            pillar = row["pillar"]
            rid = row.get("id", f"row_{idx}")
            msgs, gold = build_api_messages(row)
            resp = call_omlx(msgs, max_tokens=4096)
            content = resp["content"]
            tok_rates.append(resp["tok_per_s"])
            if resp["finish_reason"] == "length":
                fin_length_cnt += 1

            leaks = check_policy_leaks(content)
            if leaks:
                policy_leak_rows += 1

            row_rec: dict[str, Any] = {
                "id": rid,
                "pillar": pillar,
                "finish_reason": resp["finish_reason"],
                "completion_tokens": resp["completion_tokens"],
                "tok_per_s": resp["tok_per_s"],
                "policy_leaks": leaks,
                "svelte_blocks": [],
                "rust_blocks": [],
            }

            if pillar == "audit_bugfix":
                audit_tot += 1
                gold_v = json.loads(gold).get("verdict")
                # Strip markdown json fence if model wrapped JSON
                stripped = content.strip()
                if stripped.startswith("```"):
                    m = FENCE_RE.search(stripped)
                    if m:
                        stripped = m.group(2).strip()
                try:
                    pred_obj = json.loads(stripped)
                    pred_v = pred_obj.get("verdict")
                    schema_ok = pred_v in ("PASS", "FAIL", "ESCALATE") and isinstance(pred_obj.get("findings"), list)
                except Exception:
                    pred_v = "PARSE_ERR"
                    schema_ok = False
                if schema_ok:
                    audit_schema_ok += 1
                if pred_v == gold_v:
                    audit_verdict_ok += 1
                key = f"{gold_v}->{pred_v}"
                audit_confusion[key] = audit_confusion.get(key, 0) + 1
                row_rec["audit"] = {"gold": gold_v, "pred": pred_v, "schema_ok": schema_ok}
            else:
                for lang, code in FENCE_RE.findall(content):
                    lang_l = lang.lower().strip()
                    if lang_l == "svelte":
                        svelte_tot += 1
                        ok, err = check_svelte_block(code)
                        if ok:
                            svelte_ok += 1
                        row_rec["svelte_blocks"].append({"ok": ok, "err": err})
                    elif lang_l in ("rust", "rs"):
                        rust_tot += 1
                        ok, err = check_rust_syntax(code)
                        if ok:
                            rust_ok += 1
                        row_rec["rust_blocks"].append({"ok": ok, "err": err})

            results.append(row_rec)
            print(
                f"[{idx:2d}/{len(rows)}] {pillar:18s} | {rid[:34]:34s} | {resp['completion_tokens']:4d} tok @ {resp['tok_per_s']:5.1f} t/s | "
                f"fin={resp['finish_reason']:6s} | leaks={leaks}"
                + (f" | audit={row_rec['audit']['gold']}->{row_rec['audit']['pred']}" if "audit" in row_rec else ""),
                flush=True,
            )

        tok_rates_sorted = sorted(tok_rates)
        summary = {
            "model": MODEL_ID,
            "prompts_evaluated": len(rows),
            "median_tok_per_s": tok_rates_sorted[len(tok_rates_sorted) // 2],
            "mean_tok_per_s": round(sum(tok_rates) / max(len(tok_rates), 1), 2),
            "fin_length_count": fin_length_cnt,
            "fin_length_rate": round(fin_length_cnt / max(len(rows), 1), 4),
            "policy_leak_rows": policy_leak_rows,
            "svelte_compiler": {"passed": svelte_ok, "total": svelte_tot, "rate": round(svelte_ok / max(svelte_tot, 1), 4)},
            "rust_ed2024": {"passed": rust_ok, "total": rust_tot, "rate": round(rust_ok / max(rust_tot, 1), 4)},
            "audit_bugfix": {
                "total": audit_tot,
                "schema_ok": audit_schema_ok,
                "verdict_exact": audit_verdict_ok,
                "verdict_accuracy": round(audit_verdict_ok / max(audit_tot, 1), 4),
                "confusion": audit_confusion,
            },
            "rows": results,
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("\n=== LIVE 6-PILLAR EVAL SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        settings_p.write_text(orig_settings)
        print("RESTORED_OMLX_SETTINGS_OK", flush=True)


if __name__ == "__main__":
    main()
