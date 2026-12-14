#!/usr/bin/env python3
"""Fail-closed v2 Lock & Infrastructure Verifier for Sakae Large.

Complements the frozen v1 verifier (`verify_lock.py`, untouched) by validating:
  1. Frozen v1 alignment: `SAKAE_LOCK.json` npm_pinned_versions == `evals/benchmark_spec.json`
     policy.package_pins (`typescript@7.0.2`), ensuring frozen evals/grader tests stay green.
  2. Live Dec 2026 v2 lock (`config/SAKAE_LOCK_V2.json`) vs `.offline_toolchain_v2/`:
     - Exact installed package versions for all shared packages (`svelte@5.61.0`,
       `@sveltejs/kit@3.5.2`, `typescript@7.1.1-rc`, `valibot@1.6.0`, `vite@8.4.2`,
       `vite-plus@1.10.0`, `svelte-check@4.8.0`, `oxlint@1.97.0`, etc.).
     - Live `tsc --version`, `oxlint --version`, `svelte-check --version`.
     - Live `svelte/compiler` (`runes: true`, 0 warnings) + `svelte-kit sync` + `tsc --noEmit`
       route-typecheck integration test (both valid pass and invalid fail-closed check).
  3. Zero banned packages (`tailwindcss*`, `lucide*`) and zero `@apply` in tracked workstreams.
  4. Bonsai 2.5 end-to-end locks (MTP preservation, vision-freeze guard `248056`, `min_p=0.0`).
  5. Cryptographic `chat_template.jinja` parity across `trainer/rendering.py`,
     `config/SAKAE_LOCK_V2.json`, and `config/merge_verification_manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("SAKAE_ROOT", Path(__file__).resolve().parents[1])).resolve()
LOCK_V1_PATH = ROOT / "SAKAE_LOCK.json"
LOCK_V2_PATH = ROOT / "config" / "SAKAE_LOCK_V2.json"
BENCHMARK_SPEC_PATH = ROOT / "evals" / "benchmark_spec.json"
MERGE_MANIFEST_PATH = ROOT / "config" / "merge_verification_manifest.json"
TEMPLATE_PATH = ROOT / "trainer" / "chat_template.jinja"
TOOLCHAIN_V2 = ROOT / ".offline_toolchain_v2"

TRACKED_SCOPES = ("trainer", "evals", "ops", "scripts")
IGNORED_DIRS = {"node_modules", ".venv", ".work", "__pycache__", ".pytest_cache", "evidence", ".runtime"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v1_evals_alignment(lock_v1: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    v1_pins = lock_v1.get("npm_pinned_versions") or {}
    spec_pins = (spec.get("policy") or {}).get("package_pins") or {}
    if v1_pins.get("typescript") != "7.0.2":
        findings.append({
            "severity": "P0",
            "scope": "SAKAE_LOCK.json",
            "issue": f"Frozen v1 lock must pin typescript@7.0.2 (found {v1_pins.get('typescript')!r})",
        })
    if v1_pins != spec_pins:
        only_lock = sorted(set(v1_pins) - set(spec_pins))
        only_spec = sorted(set(spec_pins) - set(v1_pins))
        diffs = {k: (v1_pins[k], spec_pins[k]) for k in sorted(set(v1_pins) & set(spec_pins)) if v1_pins[k] != spec_pins[k]}
        findings.append({
            "severity": "P0",
            "scope": "SAKAE_LOCK.json",
            "issue": f"SAKAE_LOCK.json disagrees with evals/benchmark_spec.json: only_lock={only_lock}, only_spec={only_spec}, diffs={diffs}",
        })
    return findings


def verify_template_and_manifest_parity(lock_v2: dict[str, Any], manifest: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    if not TEMPLATE_PATH.is_file():
        return {}, [{"severity": "P0", "scope": "trainer/chat_template.jinja", "issue": "missing chat_template.jinja"}]

    tpl_sha = sha256_file(TEMPLATE_PATH)
    wire = lock_v2.get("rendering_and_wire_parity_lock") or {}
    expected_v2 = wire.get("template_sha256")
    expected_manifest = (manifest.get("rendering") or {}).get("template_sha256")

    sys.path.insert(0, str(ROOT / "trainer"))
    import rendering  # type: ignore[import-not-found]

    if tpl_sha != rendering.TEMPLATE_SHA:
        findings.append({
            "severity": "P0",
            "scope": "trainer/rendering.py",
            "issue": f"TEMPLATE_SHA mismatch: file={tpl_sha}, rendering.py={rendering.TEMPLATE_SHA}",
        })
    if tpl_sha != expected_v2:
        findings.append({
            "severity": "P0",
            "scope": "config/SAKAE_LOCK_V2.json",
            "issue": f"template_sha256 mismatch: file={tpl_sha}, lock_v2={expected_v2}",
        })
    if tpl_sha != expected_manifest:
        findings.append({
            "severity": "P0",
            "scope": "config/merge_verification_manifest.json",
            "issue": f"template_sha256 mismatch: file={tpl_sha}, manifest={expected_manifest}",
        })

    # Verify rendering.template() self-check passes
    rendering.template()

    return {
        "template_sha256": tpl_sha,
        "tokenizer_sha256": rendering.TOKENIZER_SHA,
        "preserve_thinking": rendering.RENDER_POLICY["preserve_thinking"],
    }, findings


def verify_bonsai_locks(lock_v1: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    trainer_src = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in (ROOT / "trainer").glob("*.py"))
    if "mtp" not in trainer_src.lower() or ("mtp_num_experts" not in trainer_src and "preserve_mtp" not in trainer_src.lower()):
        findings.append({
            "severity": "P1",
            "scope": "trainer/",
            "issue": "Bonsai 2.5 MTP preservation metadata not wired in trainer/",
        })
    if "assert_vision_frozen_and_lora_clean" not in trainer_src or "248056" not in trainer_src:
        findings.append({
            "severity": "P0",
            "scope": "trainer/",
            "issue": "Multimodal vision-freeze guard (assert_vision_frozen_and_lora_clean) or image_token_id=248056 missing",
        })
    evals_src = "\n".join(
        f.read_text(encoding="utf-8", errors="ignore")
        for f in list((ROOT / "evals").glob("*.py")) + list((ROOT / "evals").glob("*.json"))
    )
    if "min_p" not in evals_src:
        findings.append({
            "severity": "P1",
            "scope": "evals/",
            "issue": "Qwen3.8 sampling lock (min_p=0.0) missing in evals/",
        })
    ql = (lock_v1.get("bonsai_2_5_end_to_end_lock") or {}).get("qwen3_8_sampling_lock") or {}
    for prof in ("thinking", "instruct"):
        if (ql.get(prof) or {}).get("min_p") != 0.0:
            findings.append({
                "severity": "P0",
                "scope": "SAKAE_LOCK.json",
                "issue": f"Sampling profile {prof!r} must lock min_p == 0.0",
            })
    return findings


def verify_toolchain_v2(lock_v2: dict[str, Any], *, run_route_check: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    receipt: dict[str, Any] = {}
    if not (TOOLCHAIN_V2 / "package.json").is_file():
        return receipt, [{"severity": "P0", "scope": ".offline_toolchain_v2", "issue": "missing .offline_toolchain_v2/package.json"}]

    pkg_json = json.loads((TOOLCHAIN_V2 / "package.json").read_text(encoding="utf-8"))
    deps = {**pkg_json.get("dependencies", {}), **pkg_json.get("devDependencies", {})}
    pinned = lock_v2.get("npm_pinned_versions") or {}
    banned = {p for grp in (lock_v2.get("hard_banned_packages") or {}).values() for p in grp}

    for name in sorted(deps):
        if name in banned:
            findings.append({"severity": "P0", "scope": ".offline_toolchain_v2", "issue": f"BANNED package installed: {name}"})
        if name in pinned and deps[name] != pinned[name]:
            findings.append({
                "severity": "P0",
                "scope": ".offline_toolchain_v2",
                "issue": f"Version drift for {name}: toolchain={deps[name]!r}, lock_v2={pinned[name]!r}",
            })
        installed_pkg = TOOLCHAIN_V2 / "node_modules" / name / "package.json"
        if not installed_pkg.is_file():
            findings.append({
                "severity": "P0",
                "scope": ".offline_toolchain_v2",
                "issue": f"Declared package not installed in node_modules: {name}",
            })
        else:
            installed_ver = json.loads(installed_pkg.read_text(encoding="utf-8")).get("version")
            if installed_ver != deps[name]:
                findings.append({
                    "severity": "P0",
                    "scope": ".offline_toolchain_v2",
                    "issue": f"Installed node_modules version mismatch for {name}: installed={installed_ver!r}, manifest={deps[name]!r}",
                })

    # Verify live compiler CLI versions
    expected_ts = pinned["typescript"]
    tsc_ver = subprocess.check_output(
        ["node", "node_modules/typescript/bin/tsc", "--version"], cwd=TOOLCHAIN_V2, text=True, timeout=15
    ).strip()
    if tsc_ver != f"Version {expected_ts}":
        findings.append({"severity": "P0", "scope": ".offline_toolchain_v2", "issue": f"tsc returned {tsc_ver!r}, expected Version {expected_ts}"})

    oxlint_ver = subprocess.check_output(
        [str(TOOLCHAIN_V2 / "node_modules/.bin/oxlint"), "--version"], cwd=TOOLCHAIN_V2, text=True, timeout=15
    ).strip()
    if pinned["oxlint"] not in oxlint_ver:
        findings.append({"severity": "P0", "scope": ".offline_toolchain_v2", "issue": f"oxlint returned {oxlint_ver!r}, expected {pinned['oxlint']}"})

    sc_ver = subprocess.check_output(
        ["node", "node_modules/svelte-check/bin/svelte-check", "--version"], cwd=TOOLCHAIN_V2, text=True, timeout=15
    ).strip()
    if pinned["svelte-check"] not in sc_ver:
        findings.append({"severity": "P0", "scope": ".offline_toolchain_v2", "issue": f"svelte-check returned {sc_ver!r}, expected {pinned['svelte-check']}"})

    # Verify live svelte/compiler runes compile with 0 warnings
    svelte_smoke = (
        "import { compile } from 'svelte/compiler';"
        "const r = compile('<script lang=\"ts\">let { count = 0 }: { count?: number } = $props(); let doubled = $derived(count * 2);</script><output>{doubled}</output>', { runes: true, generate: 'server' });"
        "if (r.warnings.length) { console.error(r.warnings); process.exit(1); }"
        "console.log('SVELTE_COMPILE_OK');"
    )
    smoke_out = subprocess.check_output(
        ["node", "--input-type=module", "-e", svelte_smoke], cwd=TOOLCHAIN_V2, text=True, timeout=15
    ).strip()
    if smoke_out != "SVELTE_COMPILE_OK":
        findings.append({"severity": "P0", "scope": ".offline_toolchain_v2", "issue": f"svelte/compiler smoke failed: {smoke_out!r}"})

    receipt.update({
        "packages_verified": len(deps),
        "tsc": tsc_ver,
        "oxlint": oxlint_ver,
        "svelte_check": sc_ver,
        "svelte_compiler_runes_smoke": smoke_out,
    })

    if run_route_check:
        try:
            receipt["route_checks"] = _verify_route_types_v2(TOOLCHAIN_V2)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            findings.append({"severity": "P0", "scope": ".offline_toolchain_v2/route_checks", "issue": str(exc)})

    return receipt, findings


def _verify_route_types_v2(project: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sakae-v2-route-") as directory:
        fixture = Path(directory)
        modules = fixture / "node_modules"
        modules.mkdir()
        for package in (project / "node_modules").iterdir():
            if not package.name.startswith((".", "$")):
                (modules / package.name).symlink_to(package)

        def run(arguments: list[str], expected_codes: tuple[int, ...] = (0,), markers: tuple[str, ...] = ()) -> dict[str, Any]:
            result = subprocess.run(
                ["node", *arguments],
                cwd=fixture,
                timeout=90,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if result.returncode not in expected_codes or any(m not in result.stdout for m in markers):
                raise ValueError(f"{arguments}: exit {result.returncode}\n{result.stdout}")
            return {"exit": result.returncode}

        (fixture / "package.json").write_text('{"private":true,"type":"module"}', encoding="utf-8")
        (fixture / "vite.config.js").write_text(
            "import { sveltekit } from '@sveltejs/kit/vite';\n"
            "export default { plugins: [sveltekit({})] };\n",
            encoding="utf-8",
        )
        (fixture / "tsconfig.json").write_text(
            json.dumps({"extends": "$app/tsconfig", "compilerOptions": {"strict": True, "skipLibCheck": True}}),
            encoding="utf-8",
        )
        route = fixture / "src/routes/item/[id]"
        route.mkdir(parents=True)
        (fixture / "src/app.html").write_text(
            "<!doctype html><html><head>%sveltekit.head%</head><body>%sveltekit.body%</body></html>",
            encoding="utf-8",
        )
        (route / "+page.server.ts").write_text(
            "import type { PageServerLoad } from './$types';\n"
            "export const load: PageServerLoad = ({ params }) => ({ name: params.id.toUpperCase(), count: 1 });\n",
            encoding="utf-8",
        )
        page = route / "+page.svelte"
        valid = (
            '<script lang="ts">import type { PageProps } from "./$types"; '
            "let { data }: PageProps = $props();</script>\n<p>{data.count.toFixed()}</p>\n"
        )
        page.write_text(valid, encoding="utf-8")
        checks: dict[str, Any] = {"sync": run(["node_modules/@sveltejs/kit/svelte-kit.js", "sync"])}
        tsc = ["node_modules/typescript/bin/tsc", "--noEmit", "--pretty", "false"]
        control = route / "control.ts"
        assignment = (
            "import type { PageData } from './$types';\ndeclare const data: PageData;\n"
            "export const count: number = data.count;\n"
        )
        control.write_text(assignment, encoding="utf-8")
        checks["valid_route_tsc"] = run(tsc, (0,))
        control.write_text(assignment.replace("count: number", "count: string"), encoding="utf-8")
        checks["invalid_route_tsc"] = run(
            tsc, (1, 2), ("src/routes/item/[id]/control.ts", "TS2322", "Type 'number' is not assignable to type 'string'")
        )
        control.unlink()
        return checks


def verify_policy_hygiene(lock_v2: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    banned = {p for grp in (lock_v2.get("hard_banned_packages") or {}).values() for p in grp}
    for scope in TRACKED_SCOPES:
        scope_dir = ROOT / scope
        if not scope_dir.is_dir():
            findings.append({"severity": "P0", "scope": scope, "issue": f"missing tracked directory {scope_dir}"})
            continue
        for pkg_json in sorted(scope_dir.rglob("package.json")):
            if any(part in IGNORED_DIRS for part in pkg_json.relative_to(scope_dir).parts):
                continue
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
            all_deps: dict[str, Any] = {}
            for sec in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                if isinstance(data.get(sec), dict):
                    all_deps.update(data[sec])
            for name in sorted(all_deps):
                if name in banned:
                    findings.append({
                        "severity": "P0",
                        "scope": str(pkg_json.relative_to(ROOT)),
                        "issue": f"BANNED package declared: {name}",
                    })
        for ext in ("*.css", "*.svelte"):
            for sf in sorted(scope_dir.rglob(ext)):
                if any(part in IGNORED_DIRS for part in sf.relative_to(scope_dir).parts):
                    continue
                if re.search(r"@apply\b", sf.read_text(encoding="utf-8", errors="ignore")):
                    findings.append({
                        "severity": "P0",
                        "scope": str(sf.relative_to(ROOT)),
                        "issue": "Forbidden Tailwind @apply directive detected",
                    })
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Sakae v2 lock & infrastructure verifier")
    parser.add_argument("--skip-toolchain", action="store_true", help="Skip .offline_toolchain_v2 checks (e.g. CI without local node_modules)")
    parser.add_argument("--skip-route-check", action="store_true", help="Skip svelte-kit sync + tsc route-typecheck integration test")
    args = parser.parse_args()

    for p in (LOCK_V1_PATH, LOCK_V2_PATH, BENCHMARK_SPEC_PATH, MERGE_MANIFEST_PATH):
        if not p.is_file():
            print(f"FAIL_CLOSED: missing required contract file {p}", file=sys.stderr)
            return 1

    lock_v1 = json.loads(LOCK_V1_PATH.read_text(encoding="utf-8"))
    lock_v2 = json.loads(LOCK_V2_PATH.read_text(encoding="utf-8"))
    spec = json.loads(BENCHMARK_SPEC_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MERGE_MANIFEST_PATH.read_text(encoding="utf-8"))

    findings: list[dict[str, Any]] = []
    findings.extend(verify_v1_evals_alignment(lock_v1, spec))
    wire_receipt, wire_findings = verify_template_and_manifest_parity(lock_v2, manifest)
    findings.extend(wire_findings)
    findings.extend(verify_bonsai_locks(lock_v1))
    findings.extend(verify_policy_hygiene(lock_v2))

    tc_receipt: dict[str, Any] = {}
    if not args.skip_toolchain:
        tc_receipt, tc_findings = verify_toolchain_v2(lock_v2, run_route_check=not args.skip_route_check)
        findings.extend(tc_findings)

    report = {
        "lock_v1": str(LOCK_V1_PATH.relative_to(ROOT)),
        "lock_v2": str(LOCK_V2_PATH.relative_to(ROOT)),
        "status": "PASS" if not findings else "FAIL",
        "finding_count": len(findings),
        "wire_parity": wire_receipt,
        "toolchain_v2": tc_receipt,
        "findings": findings,
    }
    print(json.dumps(report, indent=2))
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
