#!/usr/bin/env python3
"""Sakae v2 ($0.00) Local Pre-GPU Qualification Gate.

Modular 5-stage fail-closed local gate before any cloud GPU spend:
  1. --check-parity    : rendering.py + chat_template.jinja vs forge-acp/{omlx,acp,tools}.rs
                         + 0 empty/double <think>, 0 stripped active-loop rc, 0 parallel bursts,
                         0 blind edits, 0 unknown/legacy tools, 0 VLM [image, text] inversions.
  2. --check-compilers : svelte/compiler 5.64.0 (runes: true, 0 warnings), tsc 7.1.2 / Node 26
                         stripTypeScriptTypes, oxlint 1.96, rustc --edition 2024 --test + exec,
                         SAKAE_LOCK policy leaks, and svelte-autofixer cluster attestation.
  3. --check-leakage   : 0% leakage vs frozen benchmarks (SAB70, eval_44, arena_briefs_20,
                         motion_filmstrip_bench_20, evals/benchmark_spec.json) at 12-gram &
                         Jaccard >= 0.70, <= 3x max cluster multiplicity, single-pool token
                         share cap, and exact (wins + 0.5*ties)/n 5-axis symmetry over BPE.
  4. --check-mlx       : Apple Silicon MLX (omlx-cluster-python) & Forge-Models-Archive/forgev1
                         + sft_anchor_damped probe (fails closed if qwen4_exp unsupported or
                         oMLX :8123 offline / blobs unmaterialized).
  5. --check-acp-live  : Multi-turn forge-acp dry-run against local oMLX :8123 (fails closed
                         if :8123 is offline).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

SAKAE_ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = SAKAE_ROOT / "trainer"
FORGE_ACP_SRC = Path("/Users/billyribeiro/forge-acp/src")
FORGE_ACP_BIN = Path("/Users/billyribeiro/.cargo/bin/forge-acp")
TOKENIZER_PATH = Path(os.environ.get("SAKAE_TOKENIZER_PATH", SAKAE_ROOT / "exports/forgev1_base/tokenizer.json"))
LOCK_PATH = SAKAE_ROOT / "SAKAE_LOCK.json"
LOCK_V2_PATH = SAKAE_ROOT / "config" / "SAKAE_LOCK_V2.json"
OFFLINE_TC_V2 = SAKAE_ROOT / ".offline_toolchain_v2"
OFFLINE_TC = OFFLINE_TC_V2 if (OFFLINE_TC_V2 / "node_modules" / "svelte").is_dir() else (SAKAE_ROOT / ".offline_toolchain")
TSC_BIN = OFFLINE_TC / "node_modules" / ".bin" / "tsc"
OXLINT_BIN = (
    OFFLINE_TC / "node_modules" / ".bin" / "oxlint"
    if (OFFLINE_TC / "node_modules" / ".bin" / "oxlint").is_file()
    else OFFLINE_TC / "node_modules" / ".pnpm" / "node_modules" / ".bin" / "oxlint"
)
SVELTE_COMPILER_ENTRY = OFFLINE_TC / "node_modules" / "svelte" / "src" / "compiler" / "index.js"
OMLX_PYTHON = Path("/Users/billyribeiro/.omlx/bin/omlx-cluster-python")
FORGEV1_DIR = Path("/Users/billyribeiro/Library/CloudStorage/GoogleDrive-willribeirodrums@gmail.com/My Drive/Forge-Models-Archive/forgev1")
SFT_ANCHOR_DIR = SAKAE_ROOT / "exports/sakae_v2_unified_run/mlx_candidates/u2_ep1_00_g075"

FROZEN_BENCHMARKS = {
    "SAB70_v2": Path("/Users/billyribeiro/sakae-small/evals/benchmarks/ship_auditor_bench_v2_2026.jsonl"),
    "arena_briefs_20": Path("/Users/billyribeiro/forge-design-27b/evals/arena_briefs_20.jsonl"),
    "arena_enterprise_20": Path("/Users/billyribeiro/forge-design-27b/evals/arena_enterprise_20.jsonl"),
    "canary_10": Path("/Users/billyribeiro/forge-design-27b/evals/canary_10.jsonl"),
    "benchmark_spec": SAKAE_ROOT / "evals/benchmark_spec.json",
    "motion_filmstrip_bench_20": SAKAE_ROOT / "evals/benchmarks/motion_filmstrip_bench_20.jsonl",
}
MOTION_BENCH_SHA256 = "98a5b80bab502c563944853abf57d89d60b445a8e31592e01782d0fe9f40310a"

CANONICAL_TOOLS = frozenset({
    "read_file",
    "edit_file",
    "write_file",
    "find_files",
    "grep_files",
    "run_command",
    "css_seo_engine",
    "verify_browser",
    "propose_plan",
    "update_plan",
})

NEUTRAL_THINK_ANALYSES = (
    "Checking parameter bounds, null-safety invariants, and explicit error-handling paths across the modified scope.",
    "Reviewing callers, type contracts, and potential side effects against the service runtime assumptions.",
    "Verifying whether the change stays strictly within local module invariants or impacts external consumers.",
    "Confirming serialization shapes, schema constraints, and cleanup lifecycle semantics for the submitted files.",
    "Cross-checking concurrency safety, resource limits, and deterministic behavior under edge-case inputs.",
    "Inspecting security boundaries, tenant scoping, and configuration defaults referenced by the diff.",
    "Evaluating whether any concrete runtime defect is provable strictly from the visible lines in context.",
    "Validating that the final response structure and emitted artifacts strictly satisfy all stated constraints.",
)

RE_EMPTY_THINK = re.compile(r"<think>\s*</think>")
RE_DOUBLE_THINK = re.compile(r"<think>\s*</think>\s*<think>")
RE_CODE_BLOCK = re.compile(r"```([a-zA-Z0-9_.:/+~-]*)[ \t]*\n(.*?)```", re.S)
RE_DIFF_BLOCK = re.compile(r"```(?:diff|patch)\s*\n.*?\n```", re.S)
RE_TOOL_CALL_XML = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
RE_XML_FUNC = re.compile(r"<function=([a-zA-Z0-9_.-]+)>\s*(.*?)\s*</function>", re.S)
RE_XML_PARAM = re.compile(r"<parameter=([a-zA-Z0-9_.-]+)>\s*(.*?)\s*</parameter>", re.S)

PRESERVED_KEYWORDS = frozenset({
    "import", "export", "from", "const", "let", "var", "function", "async", "await",
    "return", "if", "else", "for", "of", "in", "while", "try", "catch", "finally",
    "throw", "new", "type", "interface", "as", "true", "false", "null", "undefined",
    "fn", "pub", "struct", "enum", "impl", "trait", "match", "use", "mod", "crate",
    "mut", "ref", "self", "Self", "Result", "Option", "Ok", "Err", "Some", "None",
    "script", "style", "lang", "ts", "div", "section", "main", "aside", "nav", "header",
    "footer", "article", "table", "thead", "tbody", "tr", "th", "td", "button", "input",
    "select", "option", "form", "label", "dialog", "canvas", "svg", "path", "span",
    "$state", "$derived", "$effect", "$props", "$bindable", "$inspect",
    "@layer", "@media", "@container", "@starting-style", "@property", "@keyframes",
    "display", "grid", "flex", "oklch", "var", "minmax", "repeat", "clamp", "calc",
    "FROM", "RUN", "WORKDIR", "COPY", "USER", "ENV", "ARG", "EXPOSE", "CMD", "ENTRYPOINT",
})
TOKEN_RE = re.compile(
    r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|\$[a-zA-Z_][a-zA-Z0-9_]*|@[a-zA-Z_-]+|[a-zA-Z_][a-zA-Z0-9_-]*|[0-9]+(?:\.[0-9]+)?|[{}()\[\];:,.<>!=+\-*/&|?]+"
)
LINE_COMMENT_RE = re.compile(r"//[^\n]*")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

POLICY_LEAK_PATTERNS = {
    "svelte4_export_let": re.compile(r"(?m)^\s*export\s+let\s+[a-zA-Z_$][\w$]*"),
    "svelte4_reactive_label": re.compile(r"(?m)^\s*\$:\s+"),
    "svelte4_on_directive": re.compile(r"\bon:(?:click|submit|input|change|keydown|keyup|keypress|mousedown|mouseup|mouseenter|mouseleave|focus|blur|scroll|resize|wheel|pointerdown|pointerup|pointermove)\b"),
    "svelte4_slot": re.compile(r"<slot(?:\s|>|/)"),
    "svelte4_dispatcher": re.compile(r"\bcreateEventDispatcher\b"),
    "svelte4_after_update": re.compile(r"\b(?:afterUpdate|beforeUpdate)\s*\("),
    "tailwind_pkg": re.compile(r"(?<![\w-])(?:tailwindcss|@tailwindcss/vite|tailwind-variants|tailwind-merge)(?![\w-])", re.I),
    "tailwind_css": re.compile(r"@(?:tailwind|apply|utility|custom-variant|theme|reference)\b|--tw-[\w-]+", re.I),
    "lucide_pkg": re.compile(r"(?<![\w-])(?:lucide-svelte|@lucide/svelte|lucide-react|lucide)(?![\w-])", re.I),
    "vitest_direct_import": re.compile(r"""from\s+['"]vitest['"]"""),
    "sk_legacy_app_stores": re.compile(r"""['"]\$app/stores['"]"""),
    "sk_legacy_app_environment": re.compile(r"""['"]\$app/environment['"]"""),
    "sk_legacy_env_module": re.compile(r"""['"]\$env/(?:static|dynamic)/(?:public|private)['"]"""),
    "svelte5_banned_const_tag": re.compile(r"\{@const\b"),
    "sk_legacy_svelte_config_js": re.compile(r"\bsvelte\.config\.(?:js|ts|mjs)\b"),
    "sk_legacy_dollar_lib": re.compile(r"""['"]\$lib/"""),
    "plain_vite_define_config": re.compile(r"""import\s+\{[^}]*\bdefineConfig\b[^}]*\}\s+from\s+['"]vite['"]"""),
    "rust_banned_chrono": re.compile(r"\bchrono::"),
    "rust_banned_jiff_to_zoned": re.compile(r"\.to_zoned\s*\("),
    "sk_banned_svelte_check": re.compile(r"\bsvelte-check\b"),
    "sk_legacy_invalidate_all": re.compile(r"\binvalidateAll\s*\("),
    "deprecated_valibot_v0": re.compile(r"\bv\.(?:string|number|boolean|array)\s*\(\s*\["),
    "pkg_mgr_forbidden_cli": re.compile(r"(?<![\w/.-])(?:npm\s+(?:install|run|test|exec|ci)|npx\s+|yarn\s+(?:add|install|run|test)|bun\s+(?:add|install|run|test))"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def resolve_splits(args: argparse.Namespace) -> dict[str, Path]:
    splits: dict[str, Path] = {}
    allowed = ("sft_train", "sft_valid") if getattr(args, "sft_only", False) else ("sft_train", "sft_valid", "divpo_train", "divpo_valid")
    if args.dataset_dir:
        ddir = Path(args.dataset_dir).resolve()
        for name in allowed:
            cand = ddir / f"{name}.jsonl"
            if cand.is_file():
                splits[name] = cand
    for name in allowed:
        val = getattr(args, name, None)
        if val:
            splits[name] = Path(val).resolve()
    return splits


def msg_text(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and isinstance(x.get("text"), str))
    return ""


def iter_branches(split_name: str, row: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]], Any]]:
    if split_name.startswith("divpo_") or ("chosen" in row and "rejected" in row):
        out = []
        for side in ("chosen", "rejected"):
            val = row.get(side)
            if isinstance(val, list):
                out.append((side, val, row.get("tools")))
            elif isinstance(val, dict) and isinstance(val.get("messages"), list):
                out.append((side, val["messages"], val.get("tools", row.get("tools"))))
        return out
    msgs = row.get("messages")
    if isinstance(msgs, list):
        return [("sft", msgs, row.get("tools"))]
    return []


def extract_msg_tool_calls(m: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    """Extract (tool_name, args_dict, origin) from structured tool_calls and XML <tool_call> blocks."""
    out: list[tuple[str, dict[str, Any], str]] = []
    for tc in m.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", tc)
        name = str(fn.get("name") or "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if name:
            out.append((name, args, "structured"))

    txt = msg_text(m)
    if "<tool_call>" in txt:
        for match in RE_TOOL_CALL_XML.findall(txt):
            xm = match.strip()
            fm = RE_XML_FUNC.search(xm)
            if fm:
                fname = fm.group(1)
                body = fm.group(2)
                args_d: dict[str, Any] = {}
                for pk, pv in RE_XML_PARAM.findall(body):
                    args_d[pk] = pv.strip("\n")
                out.append((fname, args_d, "xml"))
            else:
                try:
                    obj = json.loads(xm)
                    if isinstance(obj, dict):
                        fname = str(obj.get("name") or (obj.get("function") or {}).get("name") or "")
                        raw_a = obj.get("arguments") if "arguments" in obj else (obj.get("function") or {}).get("arguments")
                        if isinstance(raw_a, str):
                            try:
                                raw_a = json.loads(raw_a)
                            except json.JSONDecodeError:
                                raw_a = {}
                        if fname and isinstance(raw_a, dict):
                            out.append((fname, raw_a, "xml"))
                except json.JSONDecodeError:
                    pass
    return out


def extract_code_artifacts(msgs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract (filename_or_lang, code) from tool_calls (structured/XML write_file/edit_file) and assistant fences."""
    out: list[tuple[str, str]] = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for name, args, _origin in extract_msg_tool_calls(m):
            path = args.get("path") or args.get("file_path")
            if name == "write_file" and isinstance(args.get("content"), str) and isinstance(path, str):
                out.append((path, args["content"]))
            elif name == "edit_file" and isinstance(path, str):
                rep = args.get("replace") if isinstance(args.get("replace"), str) else args.get("replacement")
                if isinstance(rep, str):
                    out.append((path, rep))
        txt = msg_text(m)
        if txt:
            cleaned = RE_DIFF_BLOCK.sub("", txt)
            cleaned = RE_TOOL_CALL_XML.sub("", cleaned)
            for match in RE_CODE_BLOCK.finditer(cleaned):
                lang = match.group(1).strip().lower()
                body = match.group(2)
                if not lang:
                    pre = cleaned[max(0, match.start() - 160):match.start()]
                    fm = re.findall(r"([a-zA-Z0-9_./-]+\.(?:svelte|rs|ts|mts|js|mjs))\b", pre)
                    if fm:
                        lang = fm[-1].lower()
                    elif "<script" in body and ("$state(" in body or "$props(" in body or "$derived(" in body):
                        lang = "svelte"
                    elif re.search(r"(?m)^\s*(?:pub\s+)?(?:async\s+)?fn\s+\w+|^\s*use\s+[a-z_][a-z0-9_]*::", body):
                        lang = "rust"
                out.append((lang, body))
    return out


def alpha_rename_code_5_shingles(code: str) -> frozenset[str]:
    if not code or len(code) < 40:
        return frozenset()
    cleaned = BLOCK_COMMENT_RE.sub(" ", code)
    cleaned = HTML_COMMENT_RE.sub(" ", cleaned)
    cleaned = LINE_COMMENT_RE.sub(" ", cleaned)
    raw_tokens = TOKEN_RE.findall(cleaned)
    if len(raw_tokens) < 5:
        return frozenset()
    id_map: dict[str, str] = {}
    norm: list[str] = []
    for tok in raw_tokens:
        if tok[0] in ('"', "'"):
            norm.append("STR")
        elif tok[0].isdigit():
            norm.append("NUM")
        elif tok in PRESERVED_KEYWORDS or not (tok[0].isalpha() or tok[0] == "_"):
            norm.append(tok)
        else:
            mapped = id_map.get(tok)
            if mapped is None:
                mapped = f"V{len(id_map)}"
                id_map[tok] = mapped
            norm.append(mapped)
    shingles = set()
    for i in range(len(norm) - 4):
        shingles.add(hashlib.blake2b(" ".join(norm[i : i + 5]).encode("utf-8"), digest_size=8).hexdigest())
    return frozenset(shingles)


def jaccard_sim(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def extract_fallback_text(msgs: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    verdict_only_pass = False
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        c = msg_text(m)
        c_no_think = re.sub(r"<think>.*?</think>", "", c, flags=re.S).strip()
        c_no_think = RE_TOOL_CALL_XML.sub("", c_no_think).strip()
        if c_no_think:
            parts.append(c_no_think)
            if c_no_think.startswith("{") and '"verdict"' in c_no_think and '"PASS"' in c_no_think and '"findings": []' in c_no_think.replace('":[]', '": []'):
                verdict_only_pass = True
                rc = m.get("reasoning_content")
                if isinstance(rc, str) and rc.strip():
                    parts.append(rc.strip())
        for tname, targs, _origin in extract_msg_tool_calls(m):
            parts.append(f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False)}")
    if verdict_only_pass:
        # Canonical 5-key PASS JSON is identical across all clean PRs; cluster by the PR diff + reasoning.
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                ut = msg_text(m).strip()
                if ut:
                    parts.append(ut)
    return re.sub(r"\s+", " ", "\n".join(parts).strip().lower())


def fallback_shingles(norm_text: str) -> frozenset[str]:
    toks = re.findall(r"[a-z0-9_]+", norm_text)
    if len(toks) < 4:
        return frozenset({hashlib.blake2b(norm_text.encode("utf-8"), digest_size=8).hexdigest()})
    return frozenset(
        hashlib.blake2b(" ".join(toks[i : i + 4]).encode("utf-8"), digest_size=8).hexdigest()
        for i in range(len(toks) - 3)
    )


def _cluster_shingle_list(shingles_list: list[frozenset[str]], threshold: float = 0.70) -> tuple[int, int]:
    if not shingles_list:
        return 0, 0
    unique_map: dict[frozenset[str], int] = {}
    unique_sh: list[frozenset[str]] = []
    unique_weights: list[int] = []
    for sh in shingles_list:
        idx = unique_map.get(sh)
        if idx is None:
            idx = len(unique_sh)
            unique_map[sh] = idx
            unique_sh.append(sh)
            unique_weights.append(1)
        else:
            unique_weights[idx] += 1
    u = len(unique_sh)
    parent = list(range(u))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    postings: dict[str, list[int]] = defaultdict(list)
    prefixes: list[tuple[str, ...]] = []
    for i, sh in enumerate(unique_sh):
        pref = tuple(sorted(sh)[:64])
        prefixes.append(pref)
        for h in pref:
            postings[h].append(i)

    for i in range(u):
        sh_i = unique_sh[i]
        len_i = len(sh_i)
        cands: set[int] = set()
        for h in prefixes[i]:
            for j in postings[h]:
                if j > i:
                    cands.add(j)
        for j in cands:
            if find(i) == find(j):
                continue
            sh_j = unique_sh[j]
            if min(len_i, len(sh_j)) / float(max(len_i, len(sh_j))) < threshold:
                continue
            if jaccard_sim(sh_i, sh_j) >= threshold:
                union(i, j)

    comp_sizes: Counter[int] = Counter()
    for i in range(u):
        comp_sizes[find(i)] += unique_weights[i]
    return len(comp_sizes), (max(comp_sizes.values()) if comp_sizes else 0)


def cluster_jaccard_070(items: list[tuple[str, frozenset[str], str]]) -> tuple[int, int, int, int]:
    """Cluster items by Jaccard >= 0.70 for >=10 code shingles, plus Jaccard >= 0.70 fallback shingles."""
    code_sh: list[frozenset[str]] = []
    fb_sh: list[frozenset[str]] = []
    for _row_id, sh, fb_text in items:
        if len(sh) >= 10:
            code_sh.append(sh)
        else:
            fb_sh.append(fallback_shingles(fb_text))
    c_cl, c_max = _cluster_shingle_list(code_sh, 0.70)
    f_cl, f_max = _cluster_shingle_list(fb_sh, 0.70)
    return c_cl, c_max, f_cl, f_max


def get_tokenizer():
    sys.path.insert(0, str(TRAINER_DIR))
    import rendering  # noqa: E402
    from tokenizers import Tokenizer  # noqa: E402

    tok_bytes = TOKENIZER_PATH.read_bytes()
    sha = hashlib.sha256(tok_bytes).hexdigest()
    if sha != rendering.TOKENIZER_SHA:
        raise ValueError(f"Tokenizer SHA mismatch: {sha} != {rendering.TOKENIZER_SHA}")
    rendering.template()  # verifies TEMPLATE_SHA
    return Tokenizer.from_file(str(TOKENIZER_PATH)), rendering


# ---------------------------------------------------------------------------
# Stage 1: --check-parity
# ---------------------------------------------------------------------------

def run_check_parity(splits: dict[str, Path]) -> dict[str, Any]:
    t0 = time.time()
    from transformers.utils.chat_template_utils import render_jinja_template

    tok, rendering = get_tokenizer()
    tmpl = rendering.template()

    # 1. Source parity checks against forge-acp
    wire_issues: list[str] = []
    omlx_rs = (FORGE_ACP_SRC / "omlx.rs").read_text(encoding="utf-8") if (FORGE_ACP_SRC / "omlx.rs").is_file() else ""
    acp_rs = (FORGE_ACP_SRC / "acp.rs").read_text(encoding="utf-8") if (FORGE_ACP_SRC / "acp.rs").is_file() else ""
    rend_py = (TRAINER_DIR / "rendering.py").read_text(encoding="utf-8")

    # PARITY-01: omlx.rs "high" vs template ('xhigh','medium','low')
    omlx_sends_high = bool(re.search(r'ThinkingLevel::High\s*=>[\s\S]{0,120}?json!\("high"\)', omlx_rs))
    high_raises = False
    try:
        render_jinja_template(
            [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]],
            chat_template=tmpl, enable_thinking=True, reasoning_effort="high",
        )
    except Exception:
        high_raises = True
    if omlx_sends_high and high_raises:
        wire_issues.append("PARITY-01: forge-acp/src/omlx.rs sends reasoning_effort='high', which crashes chat_template.jinja")

    # PARITY-02: acp.rs Plan mode second system message
    m_om = re.search(r"fn outbound_messages_for_mode\b[\s\S]*?\n\}", acp_rs)
    om_body = m_om.group(0) if m_om else ""
    acp_second_sys = bool("out.push(ChatMessage::system(" in om_body)
    second_sys_raises = False
    try:
        render_jinja_template(
            [[{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "hi"}]],
            chat_template=tmpl, enable_thinking=False,
        )
    except Exception:
        second_sys_raises = True
    if acp_second_sys and second_sys_raises:
        wire_issues.append("PARITY-02: forge-acp/src/acp.rs Plan-mode injects 2nd system message, crashing chat_template.jinja")

    # PARITY-03: rendering.py preserve_thinking=True vs omlx.rs stripping idx <= last_user_idx
    if '"preserve_thinking": True' in rend_py or "preserve_thinking=True" in rend_py:
        wire_issues.append("PARITY-03: trainer/rendering.py hardcodes preserve_thinking=True while omlx.rs strips idx <= last_user_idx")

    # 2. Row-level rendering & agentic wire checks
    per_split: dict[str, Any] = {}
    total_defects = 0
    for sname, spath in splits.items():
        rows = load_jsonl(spath)
        counts: Counter[str] = Counter()
        for row in rows:
            for side, msgs, tools in iter_branches(sname, row):
                if side == "rejected":
                    continue
                counts["rows_checked"] += 1
                try:
                    ids, _labels = rendering.render_chat_example_qwen(tok, msgs, 131072, tools=tools, enable_thinking=False)
                    rendered = tok.decode(ids, skip_special_tokens=False)
                except Exception:
                    counts["render_errors"] += 1
                    continue

                if RE_EMPTY_THINK.search(rendered):
                    counts["rows_empty_think"] += 1
                    counts["turns_empty_think"] += len(RE_EMPTY_THINK.findall(rendered))
                if RE_DOUBLE_THINK.search(rendered):
                    counts["rows_double_think"] += 1

                # Single leading system message invariant (STACK_AND_ARCHITECTURE.md)
                sys_indices = [idx for idx, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "system"]
                if sys_indices != [0]:
                    counts["rows_missing_or_multi_system"] += 1

                # Declared tool schema parity invariant (forge-acp 10 canonical tools)
                if isinstance(tools, list):
                    for tdef in tools:
                        if not isinstance(tdef, dict):
                            counts["legacy_or_unknown_tool_schemas"] += 1
                            continue
                        fn = tdef.get("function") if isinstance(tdef.get("function"), dict) else tdef
                        tname = str(fn.get("name") or "")
                        if tname not in CANONICAL_TOOLS:
                            counts["legacy_or_unknown_tool_schemas"] += 1
                        elif tname == "edit_file":
                            props = ((fn.get("parameters") or {}).get("properties") or {})
                            if any(k in props for k in ("start_line", "end_line", "old_str", "new_str")) or not (
                                {"path", "search", "replace"} <= set(props.keys())
                            ):
                                counts["legacy_edit_file_tool_schemas"] += 1

                last_user_idx = -1
                for idx, m in enumerate(msgs):
                    if isinstance(m, dict) and m.get("role") == "user":
                        last_user_idx = idx
                        if isinstance(m.get("content"), list):
                            seen_img = False
                            for part in m["content"]:
                                if isinstance(part, dict):
                                    if "image" in part or "image_url" in part or part.get("type") == "image":
                                        seen_img = True
                                    elif "text" in part and seen_img:
                                        counts["vlm_image_before_text_violations"] += 1
                                        break

                read_paths: set[str] = set()
                has_blind_edit = False
                has_parallel_burst = False
                has_filler = False
                for idx, m in enumerate(msgs):
                    if not isinstance(m, dict) or m.get("role") != "assistant":
                        continue
                    rc = m.get("reasoning_content")
                    rc_str = rc.strip() if isinstance(rc, str) else ""
                    if idx > last_user_idx and not rc_str:
                        counts["stripped_or_missing_active_rc_turns"] += 1
                    txt = msg_text(m)
                    if any(s in rc_str or s in txt for s in NEUTRAL_THINK_ANALYSES):
                        has_filler = True

                    turn_tools: list[str] = []
                    for tname, args, origin in extract_msg_tool_calls(m):
                        turn_tools.append(tname)
                        if origin == "xml":
                            counts["xml_tool_calls"] += 1
                        if tname not in CANONICAL_TOOLS:
                            counts["unknown_or_legacy_tool_calls"] += 1
                        if tname == "read_file" and isinstance(args.get("path"), str):
                            read_paths.add(args["path"])
                        elif tname == "edit_file":
                            if "start_line" in args or "old_str" in args or "search" not in args or "replace" not in args:
                                counts["legacy_edit_file_calls"] += 1
                            if isinstance(args.get("path"), str) and args["path"] not in read_paths:
                                has_blind_edit = True
                        elif tname == "verify_browser" and "url" not in args:
                            counts["canonical_param_mismatches"] += 1

                    if ("edit_file" in turn_tools or "write_file" in turn_tools) and "run_command" in turn_tools:
                        has_parallel_burst = True

                if has_blind_edit:
                    counts["rows_blind_edit_file"] += 1
                if has_parallel_burst:
                    counts["rows_parallel_write_edit_run_bursts"] += 1
                if has_filler:
                    counts["rows_synthetic_think_filler"] += 1

        split_defects = (
            counts["render_errors"]
            + counts["rows_empty_think"]
            + counts["rows_double_think"]
            + counts["stripped_or_missing_active_rc_turns"]
            + counts["rows_blind_edit_file"]
            + counts["rows_parallel_write_edit_run_bursts"]
            + counts["unknown_or_legacy_tool_calls"]
            + counts["legacy_edit_file_calls"]
            + counts["canonical_param_mismatches"]
            + counts["vlm_image_before_text_violations"]
            + counts["rows_synthetic_think_filler"]
            + counts["rows_missing_or_multi_system"]
            + counts["legacy_or_unknown_tool_schemas"]
            + counts["legacy_edit_file_tool_schemas"]
        )
        total_defects += split_defects
        per_split[sname] = dict(counts)

    passed = (len(wire_issues) == 0) and (total_defects == 0)
    return {
        "gate": "parity",
        "passed": passed,
        "wire_parity_issues": wire_issues,
        "total_dataset_defects": total_defects,
        "splits": per_split,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 2: --check-compilers
# ---------------------------------------------------------------------------

RE_MOD_FILE_DECL = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+[a-zA-Z_][a-zA-Z0-9_]*\s*;", re.M)
RE_TEST_SUMMARY = re.compile(r"test result:\s*(?:ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;")
RE_PANIC_CALL = re.compile(r"\bpanic!\s*\(")
RE_RUST_ATTR = re.compile(r"#!?\[(?:[^\[\]]|\[[^\]]*\])*\]")
RE_INDEX_CAND = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*|\))\s*\[([^\[\]\n]+)\]")
TS_AMBIENT_UNRESOLVED_CODES = {"TS2307", "TS7016"}
TS_DIAG_RE = re.compile(r"^(.+?)\((\d+),(\d+)\):\s+error\s+(TS\d+):\s*(.*)$")
SVELTE_KIT_LOAD_PARAMS = {
    "url", "params", "fetch", "locals", "request", "cookies", "event", "parent",
    "depends", "setHeaders", "platform", "getClientAddress", "route", "isDataRequest", "isSubRequest",
}


def lex_rust_mask_strings_comments(code: str) -> str:
    """Mask Rust string/char literals (preserving lifetimes) and comments with spaces."""
    n = len(code)
    out = list(code)
    i = 0
    while i < n:
        ch = code[i]
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if code[i] == "/" and i + 1 < n and code[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if code[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        if ch in ("r", "b", "c"):
            j = i
            if code[j] in ("b", "c") and j + 1 < n and code[j + 1] == "r":
                j += 1
            if code[j] == "r":
                k = j + 1
                hashes = 0
                while k < n and code[k] == "#":
                    hashes += 1
                    k += 1
                if k < n and code[k] == '"' and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
                    for p in range(i, k + 1):
                        if out[p] != "\n":
                            out[p] = " " if p > i else '"'
                    p = k + 1
                    closing = '"' + ("#" * hashes)
                    end_idx = code.find(closing, p)
                    end_idx = n if end_idx == -1 else end_idx + len(closing)
                    for q in range(p, min(end_idx, n)):
                        if out[q] != "\n":
                            out[q] = " "
                    i = end_idx
                    continue
        if ch == '"' or (ch in ("b", "c") and i + 1 < n and code[i + 1] == '"'):
            if ch in ("b", "c"):
                out[i] = " "
                i += 1
            out[i] = '"'
            i += 1
            while i < n:
                c = code[i]
                if c == "\\":
                    if out[i] != "\n":
                        out[i] = " "
                    i += 1
                    if i < n:
                        if out[i] != "\n":
                            out[i] = " "
                        i += 1
                    continue
                if c == '"':
                    out[i] = '"'
                    i += 1
                    break
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if ch == "'":
            if i + 2 < n and code[i + 1] != "\\" and code[i + 2] == "'" and code[i + 1] != "'":
                out[i + 1] = " "
                i += 3
                continue
            if i + 1 < n and code[i + 1] == "\\":
                j = i + 2
                while j < n and j < i + 12 and code[j] != "'" and code[j] != "\n":
                    j += 1
                if j < n and code[j] == "'":
                    for p in range(i + 1, j):
                        out[p] = " "
                    i = j + 1
                    continue
        i += 1
    return "".join(out)


def split_prod_and_test_masked(masked_code: str) -> tuple[str, str]:
    """Split masked Rust code into (prod_code, test_code) excluding #[cfg(test)], #[test], and mod tests { ... }."""
    spans: list[tuple[int, int]] = []
    n = len(masked_code)
    attr_re = re.compile(r"#\s*\[\s*(?:cfg\s*\(\s*test\s*\)|(?:[\w:]+::)?test(?:\([^)]*\))?)\s*\]")
    for m in attr_re.finditer(masked_code):
        pos = m.end()
        while pos < n:
            if masked_code[pos] == "{":
                depth = 1
                pos += 1
                while pos < n and depth > 0:
                    if masked_code[pos] == "{":
                        depth += 1
                    elif masked_code[pos] == "}":
                        depth -= 1
                    pos += 1
                spans.append((m.start(), pos))
                break
            if masked_code[pos] == ";":
                spans.append((m.start(), pos + 1))
                break
            pos += 1

    for m in re.finditer(r"(?m)\bmod\s+tests?\s*\{", masked_code):
        pos = m.end()
        depth = 1
        while pos < n and depth > 0:
            if masked_code[pos] == "{":
                depth += 1
            elif masked_code[pos] == "}":
                depth -= 1
            pos += 1
        spans.append((m.start(), pos))

    if not spans:
        return masked_code, ""

    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    prod_parts: list[str] = []
    test_parts: list[str] = []
    cur = 0
    for s, e in merged:
        if s > cur:
            prod_parts.append(masked_code[cur:s])
        test_parts.append(masked_code[s:e])
        cur = e
    if cur < n:
        prod_parts.append(masked_code[cur:])
    return "\n".join(prod_parts), "\n".join(test_parts)


def count_unchecked_indexing(masked_code: str) -> int:
    """Count unchecked indexing expr[idx] while excluding attributes, vec![...], [T; N], &[T], [..], and patterns."""
    cleaned = RE_RUST_ATTR.sub(" ", masked_code)
    count = 0
    for m in RE_INDEX_CAND.finditer(cleaned):
        base = m.group(1)
        inner = m.group(2).strip()
        if not inner or inner == ".." or ";" in inner:
            continue
        start = m.start()
        if base != ")" and start > 0:
            if base in ("return", "let", "in", "match", "if", "else", "while", "for", "mut", "ref", "const", "type", "as", "where", "Some", "Ok", "Err"):
                continue
        between = cleaned[m.start(1) + len(base) : m.start(2) - 1]
        if "!" in between:
            continue
        prefix = cleaned[max(0, start - 20) : start].rstrip()
        if prefix.endswith((":", "->", "&", "&mut", "<", "impl", "type")):
            continue
        count += 1
    return count


def syntax_check_external_rust(code: str, tmp_path: Path) -> tuple[bool, str]:
    """Syntax-only check via rustc --edition 2024 --crate-type lib --emit=metadata for external-crate snippets."""
    src = tmp_path.with_suffix(".rs")
    rmeta = tmp_path.with_suffix(".rmeta")
    src.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        [
            "rustc", "--edition", "2024", "--crate-type", "lib",
            "--emit=metadata", "--error-format=json", "-o", str(rmeta), str(src),
        ],
        capture_output=True, text=True, timeout=20,
    )
    if proc.returncode == 0:
        return True, ""
    ext_attr_msgs = (
        "cannot find attribute",
        "cannot find derive macro",
        "cannot find macro",
        "unresolved import",
        "use of unresolved module or unlinked crate",
    )
    syntax_errs: list[str] = []
    other_errs: list[str] = []
    saw_ext_err = False
    for line in proc.stderr.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("level") != "error":
            continue
        msg = d.get("message") or ""
        if msg.startswith("aborting due to"):
            continue
        ec = (d.get("code") or {}).get("code") or "SYNTAX"
        if ec in ("E0432", "E0433", "E0463") or any(sub in msg for sub in ext_attr_msgs):
            saw_ext_err = True
            continue
        if ec == "SYNTAX" or any(k in msg for k in ("expected ", "unclosed", "mismatched", "unexpected", "unterminated")):
            syntax_errs.append(f"{ec}: {msg}")
        else:
            other_errs.append(f"{ec}: {msg}")
    if syntax_errs:
        return False, "; ".join(syntax_errs[:2])[:300]
    if not saw_ext_err and other_errs:
        return False, "; ".join(other_errs[:2])[:300]
    return True, ""


def build_composite_node_modules(nm_dir: Path) -> list[str]:
    """Build symlinked node_modules from .offline_toolchain, sandbox_deps, and @types/node."""
    nm_dir.mkdir(parents=True, exist_ok=True)
    sandbox_nm = SAKAE_ROOT / "data_sveltekit_fullstack_v2" / ".sandbox_deps" / "node_modules"
    audit_node_types = SAKAE_ROOT / "data_audit" / "toolchain" / "node_modules" / "@types" / "node"
    for src_dir in (OFFLINE_TC / "node_modules", sandbox_nm):
        if not src_dir.is_dir():
            continue
        for item in src_dir.iterdir():
            if item.name.startswith(".") or item.name == "@types":
                continue
            dst = nm_dir / item.name
            if not dst.exists():
                dst.symlink_to(item)
    types_dir = nm_dir / "@types"
    types_dir.mkdir(exist_ok=True)
    if audit_node_types.is_dir() and not (types_dir / "node").exists():
        (types_dir / "node").symlink_to(audit_node_types)
    avail_types: list[str] = []
    if (types_dir / "node").exists():
        avail_types.append("node")
    if (nm_dir / "@sveltejs" / "kit").exists():
        avail_types.append("@sveltejs/kit")
    return avail_types


def run_check_compilers(splits: dict[str, Path], attestation_path: Path | None) -> dict[str, Any]:
    t0 = time.time()
    svelte_files: list[tuple[str, str]] = []
    ts_files: list[tuple[str, str]] = []
    rust_files: list[tuple[str, str]] = []
    policy_leaks: Counter[str] = Counter()

    for sname, spath in splits.items():
        for idx, row in enumerate(load_jsonl(spath)):
            rid = str(row.get("id") or f"{sname}_{idx}")
            for side, msgs, _tools in iter_branches(sname, row):
                if side == "rejected":
                    continue
                full_asst = "\n".join(msg_text(m) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant")
                arts = extract_code_artifacts(msgs)
                combined = full_asst + "\n" + "\n".join(code for _f, code in arts)
                for rule, rx in POLICY_LEAK_PATTERNS.items():
                    if rx.search(combined):
                        policy_leaks[rule] += 1
                for fname, code in arts:
                    fl = fname.lower()
                    if fl.endswith(".svelte") or fl == "svelte":
                        svelte_files.append((f"{rid}:{fname}", code))
                    elif fl.endswith((".ts", ".mts")) or fl in ("ts", "typescript"):
                        ts_files.append((f"{rid}:{fname}", code))
                    elif fl.endswith(".rs") or fl in ("rs", "rust"):
                        rust_files.append((f"{rid}:{fname}", code))

    # 1. Batched Svelte 5.64.0 compiler (runes: true, 0 warnings)
    sv_res = {"total": len(svelte_files), "compile_ok": 0, "zero_warn_ok": 0, "errors": 0, "warnings": 0}
    if svelte_files:
        with tempfile.TemporaryDirectory(prefix="sakae_gate_sv_") as td:
            td_p = Path(td)
            manifest = []
            for i, (tag, code) in enumerate(svelte_files):
                fp = td_p / f"c_{i}.svelte"
                fp.write_text(code, encoding="utf-8")
                manifest.append({"tag": tag, "path": str(fp)})
            mfile = td_p / "manifest.json"
            mfile.write_text(json.dumps(manifest), encoding="utf-8")
            js = f"""
import fs from 'node:fs';
import {{ compile }} from {json.dumps(str(SVELTE_COMPILER_ENTRY))};
const items = JSON.parse(fs.readFileSync({json.dumps(str(mfile))}, 'utf8'));
let compile_ok = 0, zero_warn_ok = 0, errors = 0, warnings = 0;
for (const it of items) {{
  const src = fs.readFileSync(it.path, 'utf8');
  try {{
    const r = compile(src, {{ generate: 'client', runes: true, experimental: {{ async: true }} }});
    compile_ok++;
    if (!r.warnings || r.warnings.length === 0) zero_warn_ok++;
    else warnings += r.warnings.length;
  }} catch (e) {{
    errors++;
  }}
}}
console.log(JSON.stringify({{ compile_ok, zero_warn_ok, errors, warnings }}));
"""
            out = subprocess.check_output(["node", "--input-type=module", "-e", js], text=True, timeout=180)
            sv_res.update(json.loads(out.strip().splitlines()[-1]))

    # 2. Node 26 stripTypeScriptTypes + tsc 7.1.2 (--noEmit --strict) + oxlint
    ts_res: dict[str, Any] = {
        "total": len(ts_files),
        "strip_ok": 0,
        "tsc_strict_ok": 0,
        "tsc_zero_errors": 0,
        "tsc_failed": 0,
        "tsc_sample_errors": [],
        "oxlint_ok": 0,
    }
    if ts_files:
        with tempfile.TemporaryDirectory(prefix="sakae_gate_ts_") as td:
            td_p = Path(td)
            src_dir = td_p / "src"
            src_dir.mkdir(parents=True, exist_ok=True)
            manifest: list[str] = []
            ts_items: list[dict[str, Any]] = []
            for i, (tag, code) in enumerate(ts_files):
                ext = ".mts" if tag.lower().endswith(".mts") else ".ts"
                fp = src_dir / f"f_{i}{ext}"
                fp.write_text(code, encoding="utf-8")
                manifest.append(str(fp))
                ts_items.append({"idx": i, "tag": tag, "fname": fp.name, "code": code})
            mfile = td_p / "ts_manifest.json"
            mfile.write_text(json.dumps(manifest), encoding="utf-8")
            js = f"""
import fs from 'node:fs';
import {{ stripTypeScriptTypes }} from 'node:module';
const files = JSON.parse(fs.readFileSync({json.dumps(str(mfile))}, 'utf8'));
const ok_list = [];
for (const f of files) {{
  try {{
    stripTypeScriptTypes(fs.readFileSync(f, 'utf8'), {{ mode: 'strip' }});
    ok_list.push(true);
  }} catch {{
    ok_list.push(false);
  }}
}}
console.log(JSON.stringify({{ ok_list }}));
"""
            out = subprocess.check_output(["node", "--input-type=module", "-e", js], text=True, timeout=120)
            strip_flags: list[bool] = json.loads(out.strip().splitlines()[-1])["ok_list"]
            ts_res["strip_ok"] = sum(1 for x in strip_flags if x)

            if TSC_BIN.is_file():
                nm_dir = td_p / "node_modules"
                avail_types = build_composite_node_modules(nm_dir)
                tsconfig_obj = {
                    "compilerOptions": {
                        "target": "ESNext",
                        "module": "ESNext",
                        "moduleDetection": "force",
                        "moduleResolution": "bundler",
                        "strict": True,
                        "noEmit": True,
                        "skipLibCheck": True,
                        "allowImportingTsExtensions": True,
                        "verbatimModuleSyntax": True,
                        "types": avail_types,
                    }
                }

                def _run_tsc_batch(batch_indices: list[int], btag: str) -> dict[int, list[tuple[str, str]]]:
                    b_dir = td_p / f"tsc_{btag}"
                    b_dir.mkdir(parents=True, exist_ok=True)
                    (b_dir / "node_modules").symlink_to(nm_dir)
                    name_to_idx: dict[str, int] = {}
                    for idx_item in batch_indices:
                        it = ts_items[idx_item]
                        fn = it["fname"]
                        (b_dir / fn).write_text(it["code"], encoding="utf-8")
                        name_to_idx[fn] = idx_item
                    (b_dir / "tsconfig.json").write_text(json.dumps(tsconfig_obj), encoding="utf-8")
                    proc = subprocess.run(
                        [str(TSC_BIN), "-p", str(b_dir / "tsconfig.json"), "--pretty", "false"],
                        capture_output=True, text=True, timeout=120,
                    )
                    diags_by_idx: dict[int, list[tuple[str, str]]] = defaultdict(list)
                    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
                        m = TS_DIAG_RE.match(line.strip())
                        if not m:
                            continue
                        fpath, _ln, _col, code, msg = m.groups()
                        hit = name_to_idx.get(Path(fpath).name)
                        if hit is not None:
                            diags_by_idx[hit].append((code, msg))
                    return diags_by_idx

                def _classify_tsc(idx_item: int, diags: list[tuple[str, str]]) -> None:
                    it = ts_items[idx_item]
                    code_txt = it["code"]
                    is_svelte_ts = ".svelte." in it["tag"].lower()
                    has_dollar_types = "./$types" in code_txt or "../$types" in code_txt
                    non_ambient: list[str] = []
                    for code, msg in diags:
                        is_ambient = (
                            code in TS_AMBIENT_UNRESOLVED_CODES
                            or (is_svelte_ts and code == "TS2304" and any(r in msg for r in ("$state", "$derived", "$effect", "$props", "$bindable")))
                            or (has_dollar_types and code in ("TS7031", "TS7006") and any(f"'{p}'" in msg for p in SVELTE_KIT_LOAD_PARAMS))
                        )
                        if not is_ambient:
                            non_ambient.append(f"{code}: {msg[:160]}")
                    if len(diags) == 0:
                        ts_res["tsc_zero_errors"] += 1
                    if len(non_ambient) == 0:
                        ts_res["tsc_strict_ok"] += 1
                    else:
                        ts_res["tsc_failed"] += 1
                        if len(ts_res["tsc_sample_errors"]) < 10:
                            ts_res["tsc_sample_errors"].append({"tag": it["tag"], "errors": non_ambient[:3]})

                bad_idxs = [i for i, ok in enumerate(strip_flags) if not ok]
                clean_idxs = [i for i, ok in enumerate(strip_flags) if ok]
                for i in range(0, len(bad_idxs), 50):
                    chunk = bad_idxs[i : i + 50]
                    dmap = _run_tsc_batch(chunk, f"bad_{i}")
                    for idx_item in chunk:
                        _classify_tsc(idx_item, dmap.get(idx_item, []))
                for i in range(0, len(clean_idxs), 100):
                    chunk = clean_idxs[i : i + 100]
                    dmap = _run_tsc_batch(chunk, f"clean_{i}")
                    ts1_idxs = {idx_item for idx_item, ds in dmap.items() if any(c.startswith("TS1") for c, _ in ds)}
                    if ts1_idxs and len(ts1_idxs) < len(chunk):
                        for idx_item in ts1_idxs:
                            _classify_tsc(idx_item, dmap.get(idx_item, []))
                        rem = [idx_item for idx_item in chunk if idx_item not in ts1_idxs]
                        dmap = _run_tsc_batch(rem, f"clean_{i}_retry")
                        for idx_item in rem:
                            _classify_tsc(idx_item, dmap.get(idx_item, []))
                    else:
                        for idx_item in chunk:
                            _classify_tsc(idx_item, dmap.get(idx_item, []))

            if OXLINT_BIN.is_file():
                ox_p = subprocess.run([str(OXLINT_BIN), "--format", "json", str(src_dir)], capture_output=True, text=True, timeout=120)
                try:
                    ox_data = json.loads(ox_p.stdout or "{}")
                    diags = ox_data.get("diagnostics", [])
                    err_files = {d.get("filename") for d in diags if d.get("severity") == "error"}
                    ts_res["oxlint_ok"] = max(0, len(ts_files) - len(err_files))
                except json.JSONDecodeError:
                    ts_res["oxlint_ok"] = len(ts_files) if ox_p.returncode == 0 else 0

    # 3. Rust Edition 2024 standalone --test + exec, external syntax check & prod safety check
    rust_res: dict[str, Any] = {
        "total": len(rust_files),
        "std_compiled_and_passed": 0,
        "std_failed": 0,
        "std_missing_tests": 0,
        "external_total": 0,
        "external_syntax_ok": 0,
        "external_failed": 0,
        "prod_unwrap_or_expect": 0,
        "prod_panic": 0,
        "prod_indexing": 0,
        "sample_failures": [],
    }
    if rust_files:
        with tempfile.TemporaryDirectory(prefix="sakae_gate_rs_") as td:
            td_p = Path(td)
            for i, (tag, code) in enumerate(rust_files):
                masked = lex_rust_mask_strings_comments(code)
                prod_masked, _test_masked = split_prod_and_test_masked(masked)
                if re.search(r"\.(?:unwrap|expect)\s*\(", prod_masked):
                    rust_res["prod_unwrap_or_expect"] += 1
                if RE_PANIC_CALL.search(prod_masked):
                    rust_res["prod_panic"] += 1
                idx_hits = count_unchecked_indexing(prod_masked)
                if idx_hits > 0:
                    rust_res["prod_indexing"] += idx_hits

                is_external = bool(
                    re.search(
                        r"^\s*(?:use|extern\s+crate)\s+(?!std\b|core\b|alloc\b|crate\b|super\b|self\b)[a-zA-Z_]",
                        masked,
                        re.M,
                    )
                    or RE_MOD_FILE_DECL.search(masked)
                )
                if is_external:
                    rust_res["external_total"] += 1
                    syn_ok, syn_err = syntax_check_external_rust(code, td_p / f"ext_{i}")
                    if syn_ok:
                        rust_res["external_syntax_ok"] += 1
                    else:
                        rust_res["external_failed"] += 1
                        if len(rust_res["sample_failures"]) < 10:
                            rust_res["sample_failures"].append({"tag": tag, "stage": "external_syntax", "error": syn_err})
                    continue

                src = td_p / f"r_{i}.rs"
                exe = td_p / f"r_{i}"
                src.write_text(code, encoding="utf-8")
                c = subprocess.run(["rustc", "--edition", "2024", "--test", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=30)
                if c.returncode != 0:
                    rust_res["std_failed"] += 1
                    if len(rust_res["sample_failures"]) < 10:
                        rust_res["sample_failures"].append({"tag": tag, "stage": "rustc_test_compile", "error": c.stderr[:300]})
                    continue
                r = subprocess.run([str(exe), "--nocapture"], capture_output=True, text=True, timeout=15)
                combined_out = (r.stdout or "") + "\n" + (r.stderr or "")
                m_sum = RE_TEST_SUMMARY.search(combined_out)
                tests_passed = int(m_sum.group(1)) if m_sum else 0
                tests_failed = int(m_sum.group(2)) if m_sum else 0
                if r.returncode != 0 or tests_failed > 0:
                    rust_res["std_failed"] += 1
                    if len(rust_res["sample_failures"]) < 10:
                        rust_res["sample_failures"].append({"tag": tag, "stage": "test_exec", "error": combined_out.strip()[:300]})
                else:
                    rust_res["std_compiled_and_passed"] += 1
                    if "#[test]" not in masked and tests_passed == 0:
                        rust_res["std_missing_tests"] += 1

    # 4. svelte-autofixer cluster attestation check
    sv_items = [(tag, alpha_rename_code_5_shingles(code), code) for tag, code in svelte_files]
    c_cl, _cm, f_cl, _fm = cluster_jaccard_070(sv_items)
    total_sv_clusters = c_cl + f_cl
    autofixer_res: dict[str, Any] = {"unique_svelte_clusters": total_sv_clusters, "attested": 0, "unattested": total_sv_clusters, "issues": 0}
    if attestation_path and attestation_path.is_file():
        att = json.loads(attestation_path.read_text(encoding="utf-8"))
        attested_n = int(att.get("attested_clusters", 0))
        issues_n = int(att.get("total_issues", 0))
        autofixer_res["attested"] = attested_n
        autofixer_res["unattested"] = max(0, total_sv_clusters - attested_n)
        autofixer_res["issues"] = issues_n

    passed = (
        sv_res["errors"] == 0
        and sv_res["warnings"] == 0
        and ts_res["strip_ok"] == ts_res["total"]
        and (TSC_BIN.is_file() or ts_res["total"] == 0)
        and ts_res["tsc_strict_ok"] == ts_res["total"]
        and ts_res["oxlint_ok"] == ts_res["total"]
        and rust_res["std_failed"] == 0
        and rust_res["std_missing_tests"] == 0
        and rust_res["external_failed"] == 0
        and rust_res["prod_unwrap_or_expect"] == 0
        and rust_res["prod_panic"] == 0
        and rust_res["prod_indexing"] == 0
        and sum(policy_leaks.values()) == 0
        and autofixer_res["unattested"] == 0
        and autofixer_res["issues"] == 0
    )
    return {
        "gate": "compilers",
        "passed": passed,
        "tools_present": {"tsc_7_0_2": TSC_BIN.is_file(), "oxlint": OXLINT_BIN.is_file(), "svelte_compiler": SVELTE_COMPILER_ENTRY.is_file()},
        "svelte": sv_res,
        "typescript_and_oxlint": ts_res,
        "rust_std_2024": rust_res,
        "policy_leaks": dict(policy_leaks),
        "svelte_autofixer": autofixer_res,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 3: --check-leakage (Benchmarks + Multiplicity + Token Share + 5-Axis Symmetry)
# ---------------------------------------------------------------------------

def ngrams12(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if len(toks) < 12:
        return set()
    return {" ".join(toks[i : i + 12]) for i in range(len(toks) - 11)}


def load_frozen_benchmarks() -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    out: dict[str, dict[str, Any]] = {}
    for bname, bpath in FROZEN_BENCHMARKS.items():
        if not bpath.is_file():
            errors.append(f"Missing frozen benchmark: {bpath}")
            continue
        if bname == "motion_filmstrip_bench_20":
            sha = hashlib.sha256(bpath.read_bytes()).hexdigest()
            if sha != MOTION_BENCH_SHA256:
                errors.append(f"SHA256 mismatch on {bname}: {sha}")
        ng12: set[str] = set()
        shingles: list[tuple[str, frozenset[str]]] = []
        if bpath.suffix == ".json":
            doc = json.loads(bpath.read_text(encoding="utf-8"))
            for t in doc.get("tasks", []):
                tid = t.get("id", "task")
                blob = json.dumps(t, ensure_ascii=False)
                ng12 |= ngrams12(t.get("prompt", ""))
                sh = alpha_rename_code_5_shingles(blob)
                if len(sh) >= 10:
                    shingles.append((tid, sh))
        else:
            for idx, r in enumerate(load_jsonl(bpath)):
                rid = str(r.get("id") or f"{bname}_{idx}")
                p_txt = r.get("prompt") or ""
                if not p_txt and isinstance(r.get("messages"), list):
                    p_txt = "\n".join(msg_text(m) for m in r["messages"] if m.get("role") == "user")
                ng12 |= ngrams12(p_txt)
                sh = alpha_rename_code_5_shingles(json.dumps(r, ensure_ascii=False))
                if len(sh) >= 10:
                    shingles.append((rid, sh))
        out[bname] = {"ngrams12": ng12, "shingles": shingles}
    return out, errors


def run_check_leakage(
    splits: dict[str, Path],
    max_cluster_mult: int,
    max_pool_token_share: float,
    max_symmetry_ceiling: float,
) -> dict[str, Any]:
    t0 = time.time()
    tok, rendering = get_tokenizer()
    benches, bench_errors = load_frozen_benchmarks()

    split_reports: dict[str, Any] = {}
    split_row_sigs: dict[str, list[dict[str, Any]]] = {}
    leak_hits = 0
    mult_violations = 0
    share_violations = 0
    sym_violations = 0
    leakage_render_errors = 0

    for sname, spath in splits.items():
        rows = load_jsonl(spath)
        cluster_items: list[tuple[str, frozenset[str], str]] = []
        row_sigs: list[dict[str, Any]] = []
        pool_tokens: Counter[str] = Counter()
        total_sup_tokens = 0
        divpo_by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        bench_hits: Counter[str] = Counter()

        for idx, row in enumerate(rows):
            rid = str(row.get("id") or f"{sname}_{idx}")
            spool = str(row.get("source_pool") or row.get("pool") or "unknown")
            branches = iter_branches(sname, row)

            # Leakage check on prompts + code
            prompt_blob = ""
            code_blob = ""
            for side, msgs, _tools in branches:
                if side == "rejected":
                    continue
                prompt_blob += "\n".join(msg_text(m) for m in msgs if isinstance(m, dict) and m.get("role") == "user")
                code_blob += "\n".join(code for _f, code in extract_code_artifacts(msgs))

            row_ng12 = ngrams12(prompt_blob) | ngrams12(code_blob)
            row_sh = alpha_rename_code_5_shingles(code_blob)
            for bname, bdata in benches.items():
                if row_ng12 & bdata["ngrams12"]:
                    bench_hits[f"{bname}:12gram"] += 1
                if len(row_sh) >= 10:
                    for _bid, bsh in bdata["shingles"]:
                        if jaccard_sim(row_sh, bsh) >= 0.70:
                            bench_hits[f"{bname}:jaccard_070"] += 1
                            break

            # Cluster input (gold/sft/chosen)
            fb_txt = ""
            for side, msgs, _tools in branches:
                if side != "rejected":
                    fb_txt = extract_fallback_text(msgs)
                    break
            cluster_items.append((rid, row_sh, fb_txt))
            fb_sh = fallback_shingles(fb_txt) if (len(row_sh) < 10 and len(fb_txt) >= 40) else frozenset()
            row_sigs.append({"id": rid, "ng12": row_ng12, "code_sh": row_sh, "fb_sh": fb_sh})

            # BPE token & symmetry scoring
            if sname.startswith("divpo_") and len(branches) == 2:
                pair_metrics: dict[str, dict[str, Any]] = {}
                for side, msgs, tools in branches:
                    try:
                        ids, labels = rendering.render_chat_example_qwen(tok, msgs, 131072, tools=tools, enable_thinking=False)
                        rtxt = tok.decode(ids, skip_special_tokens=False)
                        sup_n = sum(1 for x in labels if x != -100)
                        asst_turns = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant")
                        pair_metrics[side] = {
                            "char_len": len(rtxt),
                            "token_len": len(ids),
                            "supervised_token_count": sup_n,
                            "turn_count": asst_turns,
                            "text": rtxt,
                        }
                        total_sup_tokens += sup_n
                        pool_tokens[spool] += sup_n
                    except Exception:
                        leakage_render_errors += 1
                if "chosen" in pair_metrics and "rejected" in pair_metrics:
                    divpo_by_pool[spool].append(pair_metrics)
            else:
                for side, msgs, tools in branches:
                    if side == "rejected":
                        continue
                    try:
                        _ids, labels = rendering.render_chat_example_qwen(tok, msgs, 131072, tools=tools, enable_thinking=False)
                        sup_n = sum(1 for x in labels if x != -100)
                        total_sup_tokens += sup_n
                        pool_tokens[spool] += sup_n
                    except Exception:
                        leakage_render_errors += 1

        c_cl, c_max, f_cl, f_max = cluster_jaccard_070(cluster_items)
        max_mult = max(c_max, f_max)
        if max_mult > max_cluster_mult:
            mult_violations += 1
        leak_hits += sum(bench_hits.values())

        top_pool, top_tok = (pool_tokens.most_common(1)[0] if pool_tokens else ("none", 0))
        top_share = (top_tok / total_sup_tokens) if total_sup_tokens > 0 else 0.0
        if top_share > max_pool_token_share and len(pool_tokens) > 1:
            share_violations += 1

        # Exact 5-axis symmetry per DivPO pool: (wins + 0.5 * ties) / n
        failing_sym_pools: dict[str, float] = {}
        for pname, pairs in divpo_by_pool.items():
            n = len(pairs)
            if n == 0:
                continue
            axes: dict[str, float] = {}
            for ax in ("char_len", "token_len", "supervised_token_count", "turn_count"):
                w = sum(1 for p in pairs if p["chosen"][ax] > p["rejected"][ax])
                t = sum(1 for p in pairs if p["chosen"][ax] == p["rejected"][ax])
                axes[ax] = round((w + 0.5 * t) / n, 6)
            lw = sum(1 for p in pairs if p["chosen"]["text"] > p["rejected"]["text"])
            lt = sum(1 for p in pairs if p["chosen"]["text"] == p["rejected"]["text"])
            axes["lexicographic"] = round((lw + 0.5 * lt) / n, 6)
            mx = max(axes.values())
            if mx > max_symmetry_ceiling:
                failing_sym_pools[pname] = mx
        if failing_sym_pools:
            sym_violations += len(failing_sym_pools)

        split_row_sigs[sname] = row_sigs
        split_reports[sname] = {
            "rows": len(rows),
            "unique_clusters": c_cl + f_cl,
            "code_clusters": c_cl,
            "code_max_multiplicity": c_max,
            "fallback_clusters": f_cl,
            "fallback_max_multiplicity": f_max,
            "max_multiplicity": max_mult,
            "total_supervised_bpe_tokens": total_sup_tokens,
            "top_source_pool": top_pool,
            "top_source_pool_share": round(top_share, 4),
            "benchmark_leakage_hits": dict(bench_hits),
            "divpo_pools_exceeding_symmetry_ceiling": failing_sym_pools,
        }

    # Cross-split train-vs-valid disjointness (12-gram AND Jaccard >= 0.70)
    train_splits = [s for s in ("sft_train", "divpo_train") if s in split_row_sigs]
    valid_splits = [s for s in ("sft_valid", "divpo_valid") if s in split_row_sigs]
    cross_12gram = 0
    cross_jaccard = 0
    cross_samples: list[dict[str, str]] = []
    checked_pairs: list[str] = []

    if train_splits and valid_splits:
        train_ng_index: dict[str, tuple[str, str]] = {}
        train_code_items: list[tuple[str, str, frozenset[str]]] = []
        train_fb_items: list[tuple[str, str, frozenset[str]]] = []
        code_postings: dict[str, list[int]] = defaultdict(list)
        fb_postings: dict[str, list[int]] = defaultdict(list)

        for tr_name in train_splits:
            for item in split_row_sigs[tr_name]:
                for g in item["ng12"]:
                    if g not in train_ng_index:
                        train_ng_index[g] = (tr_name, item["id"])
                if len(item["code_sh"]) >= 10:
                    ti = len(train_code_items)
                    train_code_items.append((tr_name, item["id"], item["code_sh"]))
                    for h in sorted(item["code_sh"])[:64]:
                        code_postings[h].append(ti)
                elif item["fb_sh"]:
                    fi = len(train_fb_items)
                    train_fb_items.append((tr_name, item["id"], item["fb_sh"]))
                    for h in sorted(item["fb_sh"])[:64]:
                        fb_postings[h].append(fi)

        for va_name in valid_splits:
            for tr_name in train_splits:
                checked_pairs.append(f"{tr_name}<->{va_name}")
            for item in split_row_sigs[va_name]:
                hit_12: tuple[str, str] | None = None
                for g in item["ng12"]:
                    if g in train_ng_index:
                        hit_12 = train_ng_index[g]
                        break
                if hit_12 is not None:
                    cross_12gram += 1
                    if len(cross_samples) < 10:
                        cross_samples.append({
                            "kind": "12gram",
                            "train": f"{hit_12[0]}:{hit_12[1]}",
                            "valid": f"{va_name}:{item['id']}",
                        })

                if len(item["code_sh"]) >= 10:
                    vsh = item["code_sh"]
                    vlen = len(vsh)
                    cands: set[int] = set()
                    for h in sorted(vsh)[:64]:
                        cands.update(code_postings.get(h, ()))
                    for ci in cands:
                        tr_name, tr_id, tsh = train_code_items[ci]
                        if min(vlen, len(tsh)) / float(max(vlen, len(tsh))) < 0.70:
                            continue
                        if jaccard_sim(vsh, tsh) >= 0.70:
                            cross_jaccard += 1
                            if len(cross_samples) < 10:
                                cross_samples.append({
                                    "kind": "jaccard_070_code",
                                    "train": f"{tr_name}:{tr_id}",
                                    "valid": f"{va_name}:{item['id']}",
                                })
                            break
                elif item["fb_sh"]:
                    vsh = item["fb_sh"]
                    vlen = len(vsh)
                    cands_f: set[int] = set()
                    for h in sorted(vsh)[:64]:
                        cands_f.update(fb_postings.get(h, ()))
                    for fi in cands_f:
                        tr_name, tr_id, tsh = train_fb_items[fi]
                        if min(vlen, len(tsh)) / float(max(vlen, len(tsh))) < 0.70:
                            continue
                        if jaccard_sim(vsh, tsh) >= 0.70:
                            cross_jaccard += 1
                            if len(cross_samples) < 10:
                                cross_samples.append({
                                    "kind": "jaccard_070_fallback",
                                    "train": f"{tr_name}:{tr_id}",
                                    "valid": f"{va_name}:{item['id']}",
                                })
                            break

    cross_split_leak_hits = cross_12gram + cross_jaccard
    passed = (
        len(bench_errors) == 0
        and leak_hits == 0
        and cross_split_leak_hits == 0
        and mult_violations == 0
        and share_violations == 0
        and sym_violations == 0
        and leakage_render_errors == 0
    )
    return {
        "gate": "leakage_and_bloat",
        "passed": passed,
        "benchmark_errors": bench_errors,
        "render_errors": leakage_render_errors,
        "total_leakage_hits": leak_hits,
        "cross_split_leakage": {
            "checked_pairs": checked_pairs,
            "12gram_overlaps": cross_12gram,
            "jaccard_070_overlaps": cross_jaccard,
            "total_overlaps": cross_split_leak_hits,
            "sample_leaks": cross_samples,
        },
        "multiplicity_violations": mult_violations,
        "token_share_violations": share_violations,
        "symmetry_violations": sym_violations,
        "splits": split_reports,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 4: --check-mlx
# ---------------------------------------------------------------------------

def probe_omlx_http(omlx_url: str) -> dict[str, Any]:
    url = omlx_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id") for m in body.get("data", []) if isinstance(m, dict)]
            return {"reachable": True, "status": resp.status, "models": models}
    except Exception as exc:
        return {"reachable": False, "error": str(exc), "models": []}


MLX_PROBE_PROMPTS = (
    {
        "name": "svelte5_runes_counter",
        "prompt": "Write a minimal Svelte 5 component using $state and $derived runes with a button onclick handler.",
    },
    {
        "name": "rust2024_checked_add",
        "prompt": "Write a Rust edition 2024 function checked_total(a: u64, b: u64) -> Option<u64> using checked_add.",
    },
)


def _run_omlx_logprob_probe(omlx_url: str, model_id: str) -> dict[str, Any]:
    """Execute deterministic logprob/perplexity probes against live oMLX /chat/completions or /completions."""
    base = omlx_url.rstrip("/")
    sample_results: list[dict[str, Any]] = []
    all_ok = True
    for item in MLX_PROBE_PROMPTS:
        lps: list[float] = []
        endpoint_used = "chat/completions"
        err_msg = ""
        try:
            payload = json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 24,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 1,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if choices:
                lp_obj = (choices[0].get("logprobs") or {})
                content_lps = lp_obj.get("content") or []
                lps = [
                    float(tok["logprob"])
                    for tok in content_lps
                    if isinstance(tok, dict) and isinstance(tok.get("logprob"), (int, float))
                ]
        except Exception as exc:
            err_msg = str(exc)

        if not lps:
            endpoint_used = "completions"
            try:
                payload = json.dumps({
                    "model": model_id,
                    "prompt": item["prompt"],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "logprobs": 1,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if choices:
                    lp_obj = (choices[0].get("logprobs") or {})
                    tok_lps = lp_obj.get("token_logprobs") or []
                    lps = [float(x) for x in tok_lps if isinstance(x, (int, float))]
                err_msg = ""
            except Exception as exc2:
                err_msg = err_msg or str(exc2)

        if not lps:
            all_ok = False
            sample_results.append({
                "name": item["name"],
                "endpoint": endpoint_used,
                "ok": False,
                "error": err_msg or "missing_logprobs_in_response",
            })
            continue

        mean_nll = -sum(lps) / float(len(lps))
        finite = math.isfinite(mean_nll)
        ppl = math.exp(min(mean_nll, 50.0)) if finite else float("inf")
        bounded = finite and (0.0 <= mean_nll <= 10.0) and math.isfinite(ppl)
        if not bounded:
            all_ok = False
        sample_results.append({
            "name": item["name"],
            "endpoint": endpoint_used,
            "ok": bounded,
            "tokens_scored": len(lps),
            "mean_nll": round(mean_nll, 4) if finite else None,
            "perplexity": round(ppl, 4) if math.isfinite(ppl) else None,
        })
    return {"executed": True, "source": "omlx_http", "model": model_id, "passed": all_ok, "samples": sample_results}


def _run_local_mlx_nll_probe(model_dir: Path) -> dict[str, Any]:
    """Run direct local MLX forward-pass NLL probe when mlx_lm supports qwen4_exp."""
    py = f"""
import json, math
import mlx.core as mx
import mlx.nn as nn
import mlx_lm

model, tokenizer = mlx_lm.load({json.dumps(str(model_dir))})
prompts = {json.dumps([p["prompt"] for p in MLX_PROBE_PROMPTS])}
samples = []
all_ok = True
for text in prompts:
    toks = tokenizer.encode(text)
    if len(toks) < 2:
        all_ok = False
        samples.append({{"ok": False, "error": "too_few_tokens"}})
        continue
    x = mx.array([toks[:-1]])
    y = mx.array([toks[1:]])
    logits = model(x)
    loss = nn.losses.cross_entropy(logits, y, reduction="mean")
    mx.eval(loss)
    nll = float(loss.item())
    bounded = math.isfinite(nll) and 0.0 <= nll <= 12.0
    if not bounded:
        all_ok = False
    samples.append({{"ok": bounded, "tokens_scored": len(toks) - 1, "mean_nll": round(nll, 4), "perplexity": round(math.exp(min(nll, 50.0)), 4)}})
print(json.dumps({{"executed": True, "source": "local_mlx", "passed": all_ok, "samples": samples}}))
"""
    proc = subprocess.run([str(OMLX_PYTHON), "-c", py], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return {"executed": False, "source": "local_mlx", "passed": False, "error": proc.stderr.strip()[:400]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_check_mlx(omlx_url: str) -> dict[str, Any]:
    t0 = time.time()
    omlx_status = probe_omlx_http(omlx_url)
    if not OMLX_PYTHON.is_file():
        return {
            "gate": "mlx",
            "passed": False,
            "error": f"Missing MLX python binary: {OMLX_PYTHON}",
            "omlx_server": omlx_status,
            "elapsed_s": round(time.time() - t0, 2),
        }

    py = f"""
import json, os
from pathlib import Path
import mlx.core as mx
import mlx_lm, mlx_vlm

res = {{
    "metal_available": bool(mx.metal.is_available()),
    "mlx_lm_supports_qwen4_exp": hasattr(mlx_lm.models, "qwen4_exp"),
    "mlx_vlm_supports_qwen4_exp": hasattr(getattr(mlx_vlm, "models", None), "qwen4_exp"),
}}
for name, p in [("forgev1", {json.dumps(str(FORGEV1_DIR))}), ("sft_anchor_damped", {json.dumps(str(SFT_ANCHOR_DIR))})]:
    pp = Path(p)
    info = {{"exists": pp.exists(), "model_type": None, "materialized_safetensors": 0, "unmaterialized_safetensors": 0}}
    if pp.exists():
        cfg = pp / "config.json"
        if cfg.is_file():
            info["model_type"] = json.loads(cfg.read_text()).get("model_type")
        for sf in pp.glob("*.safetensors"):
            try:
                st = sf.stat()
                if st.st_size > 0 and st.st_blocks > 0:
                    info["materialized_safetensors"] += 1
                else:
                    info["unmaterialized_safetensors"] += 1
            except OSError:
                info["unmaterialized_safetensors"] += 1
    res[name] = info
print(json.dumps(res))
"""
    proc = subprocess.run([str(OMLX_PYTHON), "-c", py], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return {
            "gate": "mlx",
            "passed": False,
            "error": proc.stderr.strip(),
            "omlx_server": omlx_status,
            "elapsed_s": round(time.time() - t0, 2),
        }
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    can_run_local_mlx = info["metal_available"] and info["mlx_lm_supports_qwen4_exp"]
    can_probe_omlx = omlx_status["reachable"] and len(omlx_status["models"]) > 0
    diagnostics: list[str] = []
    if not info["mlx_lm_supports_qwen4_exp"]:
        diagnostics.append("omlx-cluster-python mlx_lm/mlx_vlm lacks qwen4_exp architecture module")
    if not omlx_status["reachable"]:
        diagnostics.append(f"oMLX server offline at {omlx_url}; start oMLX.app with sft_anchor_damped to run logprob/perplexity probe")
    if info["forgev1"]["unmaterialized_safetensors"] > 0:
        diagnostics.append("Forge-Models-Archive/forgev1 has unmaterialized CloudStorage blobs")

    logprob_probe: dict[str, Any] = {"executed": False, "passed": False, "reason": "neither live oMLX nor local qwen4_exp available"}
    if can_probe_omlx:
        models = omlx_status["models"]
        target_model = next((m for m in models if "sft_anchor_damped" in m), models[0])
        logprob_probe = _run_omlx_logprob_probe(omlx_url, target_model)
        if not logprob_probe["passed"]:
            diagnostics.append("oMLX logprob/perplexity probe failed or returned unbounded/missing logprobs")
    elif can_run_local_mlx:
        target_dir = SFT_ANCHOR_DIR if info["sft_anchor_damped"]["exists"] else FORGEV1_DIR
        logprob_probe = _run_local_mlx_nll_probe(target_dir)
        if not logprob_probe["passed"]:
            diagnostics.append("Local MLX forward-pass NLL probe failed")

    passed = bool(logprob_probe.get("executed") and logprob_probe.get("passed"))
    return {
        "gate": "mlx",
        "passed": passed,
        "mlx_probe": info,
        "omlx_server": omlx_status,
        "logprob_probe": logprob_probe,
        "diagnostics": diagnostics,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 5: --check-acp-live
# ---------------------------------------------------------------------------

def _acp_rpc_roundtrip(
    proc: subprocess.Popen[bytes],
    sel: selectors.BaseSelector,
    buf: bytearray,
    req_id: int,
    method: str,
    params: dict[str, Any],
    timeout_s: float,
    updates: list[dict[str, Any]],
) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    frame = (json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n").encode("utf-8")
    proc.stdin.write(frame)
    proc.stdin.flush()

    fd = proc.stdout.fileno()
    deadline = time.time() + timeout_s
    while True:
        while b"\n" in buf:
            nl = buf.index(b"\n")
            raw_line = bytes(buf[:nl])
            del buf[: nl + 1]
            s = raw_line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue

            if msg.get("method") == "session/request_permission" and "id" in msg:
                # Choose `revise` in Plan-mode smoke check so Plan mode stays read-only and finishes cleanly
                opts = (msg.get("params") or {}).get("options") or []
                opt_ids = [o.get("optionId") for o in opts if isinstance(o, dict)]
                chosen_opt = "revise" if "revise" in opt_ids else (opt_ids[0] if opt_ids else "implement")
                resp = (json.dumps({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {"outcome": {"outcome": "selected", "optionId": chosen_opt}},
                }) + "\n").encode("utf-8")
                proc.stdin.write(resp)
                proc.stdin.flush()
                updates.append({"sessionUpdate": "permission_responded", "id": msg["id"], "optionId": chosen_opt})
                continue
            if msg.get("method") == "session/update":
                upd = (msg.get("params") or {}).get("update")
                if isinstance(upd, dict):
                    updates.append(upd)
                continue
            if msg.get("id") == req_id:
                return msg

        rem = deadline - time.time()
        if rem <= 0:
            raise TimeoutError(f"ACP JSON-RPC timeout waiting for `{method}` (id={req_id})")
        events = sel.select(timeout=rem)
        if not events:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            raise EOFError(f"forge-acp closed stdout while waiting for `{method}` (id={req_id})")
        buf.extend(chunk)


def run_check_acp_live(omlx_url: str) -> dict[str, Any]:
    t0 = time.time()
    omlx_status = probe_omlx_http(omlx_url)
    if not FORGE_ACP_BIN.is_file():
        return {"gate": "acp_live", "passed": False, "error": f"Missing forge-acp binary at {FORGE_ACP_BIN}", "omlx_server": omlx_status}
    if not omlx_status["reachable"] or not omlx_status["models"]:
        return {
            "gate": "acp_live",
            "passed": False,
            "error": f"FAIL_CLOSED: oMLX server unreachable or has no live models at {omlx_url} ({omlx_status.get('error', 'no models')})",
            "omlx_server": omlx_status,
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Verify forge-acp over real ACP JSON-RPC stdio (`initialize` -> `session/new` -> `session/set_mode(plan)` -> `session/prompt` -> `session/set_mode(code)`)
    model_id = next((m for m in omlx_status["models"] if "sft_anchor_damped" in m), omlx_status["models"][0])
    with tempfile.TemporaryDirectory(prefix="sakae_acp_smoke_") as td:
        cmd = [str(FORGE_ACP_BIN), "--omlx-url", omlx_url]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        sel = selectors.DefaultSelector()
        assert proc.stdout is not None
        sel.register(proc.stdout.fileno(), selectors.EVENT_READ)
        buf = bytearray()
        updates: list[dict[str, Any]] = []
        session_id = None
        stop_reason = None
        current_mode = None
        rpc_error = None
        try:
            init_r = _acp_rpc_roundtrip(
                proc, sel, buf, 1, "initialize",
                {"protocolVersion": 1, "clientInfo": {"name": "sakae-v2-pre-gpu-gate", "version": "2.0"}},
                15.0, updates,
            )
            if "error" in init_r or "result" not in init_r:
                raise RuntimeError(f"initialize failed: {init_r}")

            new_r = _acp_rpc_roundtrip(proc, sel, buf, 2, "session/new", {"cwd": td}, 15.0, updates)
            if "error" in new_r or "result" not in new_r:
                raise RuntimeError(f"session/new failed: {new_r}")
            session_id = new_r["result"].get("sessionId")
            if not session_id:
                raise RuntimeError(f"session/new missing sessionId: {new_r}")

            mode_r = _acp_rpc_roundtrip(
                proc, sel, buf, 3, "session/set_mode",
                {"sessionId": session_id, "modeId": "plan"},
                15.0, updates,
            )
            if "error" in mode_r or "result" not in mode_r:
                raise RuntimeError(f"session/set_mode failed: {mode_r}")
            current_mode = (mode_r["result"].get("modes") or {}).get("currentModeId")

            prompt_r = _acp_rpc_roundtrip(
                proc, sel, buf, 4, "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "Inspect this workspace and propose a short plan using propose_plan."}],
                },
                120.0, updates,
            )
            if "error" in prompt_r or "result" not in prompt_r:
                raise RuntimeError(f"session/prompt failed: {prompt_r}")
            stop_reason = prompt_r["result"].get("stopReason")

            try:
                _acp_rpc_roundtrip(proc, sel, buf, 5, "session/close", {"sessionId": session_id}, 5.0, updates)
            except Exception:
                pass
        except Exception as exc:
            rpc_error = str(exc)
        finally:
            sel.close()
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-500:] if proc.stderr else ""

        passed = (
            rpc_error is None
            and bool(session_id)
            and current_mode == "plan"
            and bool(stop_reason)
        )
        return {
            "gate": "acp_live",
            "passed": passed,
            "model": model_id,
            "session_id": session_id,
            "mode_set": current_mode,
            "stop_reason": stop_reason,
            "session_updates_count": len(updates),
            "error": rpc_error,
            "stderr_tail": stderr_tail,
            "elapsed_s": round(time.time() - t0, 2),
        }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sakae v2 ($0.00) Local Pre-GPU Qualification Gate")
    ap.add_argument("--dataset-dir", help="Directory containing sft_train.jsonl, sft_valid.jsonl, divpo_train.jsonl, divpo_valid.jsonl")
    ap.add_argument("--sft-train", help="Path to sft_train.jsonl")
    ap.add_argument("--sft-valid", help="Path to sft_valid.jsonl")
    ap.add_argument("--divpo-train", help="Path to divpo_train.jsonl")
    ap.add_argument("--divpo-valid", help="Path to divpo_valid.jsonl")
    ap.add_argument("--autofixer-attestation", help="Path to svelte-autofixer cluster attestation JSON")
    ap.add_argument("--max-cluster-mult", type=int, default=3, help="Max allowed Jaccard>=0.70 cluster multiplicity (default: 3)")
    ap.add_argument("--max-pool-token-share", type=float, default=0.18, help="Max allowed single-pool supervised token share (default: 0.18)")
    ap.add_argument("--max-symmetry-ceiling", type=float, default=0.70, help="Max allowed 5-axis DivPO symmetry score (default: 0.70)")
    ap.add_argument("--omlx-url", default="http://127.0.0.1:8123/v1", help="Local oMLX base URL (default: http://127.0.0.1:8123/v1)")
    ap.add_argument("--sft-only", action="store_true", help="Gate SFT splits only (sft_train + sft_valid) without requiring DivPO splits")
    ap.add_argument("--check-parity", action="store_true", help="Run Stage 1 rendering.py/omlx.rs parity & wire hygiene checks")
    ap.add_argument("--check-compilers", action="store_true", help="Run Stage 2 Svelte/TS/Oxlint/Rust/policy/autofixer checks")
    ap.add_argument("--check-leakage", action="store_true", help="Run Stage 3 frozen benchmark leakage, multiplicity, token share & 5-axis symmetry checks")
    ap.add_argument("--check-mlx", action="store_true", help="Run Stage 4 Apple Silicon MLX / oMLX model probe")
    ap.add_argument("--check-acp-live", action="store_true", help="Run Stage 5 live forge-acp dry-run against local oMLX")
    ap.add_argument("--all", action="store_true", help="Run all 5 qualification gates")
    ap.add_argument("--json-out", help="Optional path to write full JSON report")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    run_parity = args.all or args.check_parity
    run_compilers = args.all or args.check_compilers
    run_leakage = args.all or args.check_leakage
    run_mlx = args.all or args.check_mlx
    run_acp = args.all or args.check_acp_live

    if not any((run_parity, run_compilers, run_leakage, run_mlx, run_acp)):
        print("ERROR: Specify at least one --check-* flag or --all (see --help).", file=sys.stderr)
        return 2

    splits = resolve_splits(args)
    if (run_parity or run_compilers or run_leakage) and not splits:
        print("ERROR: --check-parity / --check-compilers / --check-leakage require --dataset-dir or split JSONL paths.", file=sys.stderr)
        return 2

    results: dict[str, Any] = {
        "schema_version": "sakae-v2-local-pre-gpu-gate-v1",
        "cloud_gpu_spend_usd": 0.0,
        "dataset_splits": {k: str(v) for k, v in splits.items()},
        "gates": {},
    }

    if run_parity:
        results["gates"]["parity"] = run_check_parity(splits)
    if run_compilers:
        if args.autofixer_attestation:
            att_p = Path(args.autofixer_attestation).resolve()
        elif args.dataset_dir and (Path(args.dataset_dir).resolve() / "svelte_autofixer_attestation.json").is_file():
            att_p = Path(args.dataset_dir).resolve() / "svelte_autofixer_attestation.json"
        else:
            att_p = None
        results["gates"]["compilers"] = run_check_compilers(splits, att_p)
    if run_leakage:
        results["gates"]["leakage"] = run_check_leakage(
            splits,
            max_cluster_mult=args.max_cluster_mult,
            max_pool_token_share=args.max_pool_token_share,
            max_symmetry_ceiling=args.max_symmetry_ceiling,
        )
    if run_mlx:
        results["gates"]["mlx"] = run_check_mlx(args.omlx_url)
    if run_acp:
        results["gates"]["acp_live"] = run_check_acp_live(args.omlx_url)

    all_passed = all(g.get("passed", False) for g in results["gates"].values())
    results["overall_status"] = "PASS" if all_passed else "FAIL"

    payload = json.dumps(results, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
