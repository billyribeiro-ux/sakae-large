#!/usr/bin/env python3
"""Fail-closed Single Source of Truth (SSOT) verifier for Project Sakae.

Audits the workstreams under the Sakae workspace root against SAKAE_LOCK.json:
  1. Exact npm version pin compliance in every package.json (no older/stale pins).
  2. Zero banned Tailwind or Lucide dependencies in any package.json.
  3. Presence of Bonsai 2.5 end-to-end locks (MTP preservation in trainer/, Qwen3.8 min_p=0.0 in evals/).
  4. Stray root-level duplicate file detection in the workspace root.
  5. Leftover 'sakar' filename detection (project name is Sakae).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(os.environ.get("SAKAE_ROOT", Path(__file__).resolve().parent)).resolve()
LOCK_PATH = Path(os.environ.get("SAKAE_LOCK_PATH", ROOT / "SAKAE_LOCK.json")).resolve()
LEGACY_DATA_PROJECTS = {"data_audit": "data_audit/toolchain", "data_motion": "data_motion"}
IGNORED_DIRS = {"node_modules", ".venv", ".work", "__pycache__", ".pytest_cache", "evidence", ".runtime"}


def clean_ver(spec: str) -> str:
    return spec.strip().lstrip("^~>=< ")


def project_layout(root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """V2 shares one compiler. Continue checking legacy data projects where present."""
    if (root / "config/SAKAE_LOCK_V2.json").is_file():
        legacy = tuple(name for name in LEGACY_DATA_PROJECTS if (root / name).exists())
        shared = ".offline_toolchain_v2"
        scopes = ("trainer", "evals", "ops", "scripts", shared, *legacy)
    else:
        legacy = tuple(LEGACY_DATA_PROJECTS)
        shared = ".offline_toolchain"
        scopes = ("trainer", "evals", "ops", *legacy)
    return scopes, (shared, *(LEGACY_DATA_PROJECTS[name] for name in legacy))


def verify_typescript(root: Path, expected: str) -> tuple[list[dict], list[dict]]:
    receipts, findings = [], []
    for scope in project_layout(root)[1]:
        project = root / scope
        try:
            manifest = json.loads((project / "package.json").read_bytes())
            pins = [manifest[group]["typescript"] for group in ("dependencies", "devDependencies")
                    if "typescript" in manifest.get(group, {})]
            if pins != [expected]:
                raise ValueError(f"expected exact manifest pin {expected}, found {pins}")
            lock = (project / "pnpm-lock.yaml").read_text()
            # pnpm v9 lockfile package keys are two-space-indented mappings.
            # Peer ranges inside upstream package manifests describe compatibility.
            locked = set(re.findall(r"^  ['\"]?typescript@([^:'\"(\s]+)['\"]?:\s*$", lock, re.M))
            if locked != {expected}:
                raise ValueError(f"unexpected locked TypeScript packages: {sorted(locked)}")
            modules = project / "node_modules"
            observed = set()
            for store in (modules / ".pnpm", modules / ".snapshot"):
                for package in store.glob("*/node_modules/typescript/package.json"):
                    metadata = json.loads(package.read_bytes())
                    observed.add((metadata["name"], metadata["version"]))
            if observed != {("typescript", expected)}:
                raise ValueError(f"unexpected installed TypeScript inventory: {sorted(observed)}")
            command = ["node", "node_modules/typescript/bin/tsc", "--version"]
            version = subprocess.check_output(command, cwd=project, text=True, timeout=15).strip()
            if version != "Version " + expected:
                raise ValueError(f"compiler returned {version!r}")
            owners = [pkg for pkg in ("@sveltejs/kit", "svelte-check", "vite-plus")
                      if pkg in manifest.get("dependencies", {}) or pkg in manifest.get("devDependencies", {})]
            script = """
const fs = require('node:fs'), path = require('node:path'), {createRequire} = require('node:module');
const versions = Object.fromEntries(process.argv.slice(1).map(owner => {
  const origin = fs.realpathSync(path.join('node_modules', owner, 'package.json'));
  return [owner, createRequire(origin)('typescript/package.json').version];
}));
process.stdout.write(JSON.stringify(versions));
"""
            peers = json.loads(subprocess.check_output(["node", "-e", script, *owners],
                                                       cwd=project, text=True, timeout=15))
            if any(v != expected for v in peers.values()):
                raise ValueError(f"unexpected TypeScript peer resolution: {peers}")
            receipts.append({"project":scope, "compiler":version, "typescript_peers":peers})
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
            findings.append({"severity":"P0", "scope":scope, "issue":str(exc)})
    return receipts, findings


def verify_route_types(project: Path, check_components: bool) -> dict:
    """Exercise the installed framework and compiler on the same inferred route contract."""
    with tempfile.TemporaryDirectory(prefix="sakae-route-") as directory:
        fixture = Path(directory)
        modules = fixture / "node_modules"
        modules.mkdir()
        # Kit writes $app/tsconfig under the fixture's own node_modules during sync.
        for package in (project / "node_modules").iterdir():
            if not package.name.startswith((".", "$")):
                (modules / package.name).symlink_to(package)

        def run(arguments, expected_codes=(0,), markers=()):
            result = subprocess.run(["node", *arguments], cwd=fixture, timeout=90, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode not in expected_codes or any(m not in result.stdout for m in markers):
                raise ValueError(f"{arguments}: exit {result.returncode}\n{result.stdout}")
            return {"exit": result.returncode, "output": result.stdout.strip()}

        (fixture / "package.json").write_text('{"private":true,"type":"module"}')
        (fixture / "vite.config.js").write_text(
            "import { sveltekit } from '@sveltejs/kit/vite';\n"
            "export default { plugins: [sveltekit({})] };\n")
        (fixture / "tsconfig.json").write_text(json.dumps({
            "extends": "$app/tsconfig", "compilerOptions": {"strict": True, "skipLibCheck": True}}))
        route = fixture / "src/routes/item/[id]"
        route.mkdir(parents=True)
        (fixture / "src/app.html").write_text(
            "<!doctype html><html><head>%sveltekit.head%</head><body>%sveltekit.body%</body></html>")
        (route / "+page.server.ts").write_text(
            "import type { PageServerLoad } from './$types';\n// π 🐕\n"
            "export const load: PageServerLoad = ({ params }) => "
            "({ name: params.id.toUpperCase(), count: 1 });\n")
        page = route / "+page.svelte"
        valid = ('<script lang="ts">import type {PageProps} from "./$types"; '
                 'let {data}:PageProps=$props();</script>\n<p>{data.count.toFixed()}</p>\n')
        page.write_text(valid)
        checks = {"sync": run(["node_modules/@sveltejs/kit/svelte-kit.js", "sync"])}
        declarations = fixture / ".svelte-kit/types/src/routes/item/[id]/$types.d.ts"
        if "PageServerLoad" not in declarations.read_text():
            raise ValueError("missing generated PageServerLoad for the dynamic route")
        tsc = ["node_modules/typescript/bin/tsc", "--noEmit", "--pretty", "false"]
        control = route / "control.ts"
        assignment = ("import type { PageData } from './$types';\ndeclare const data: PageData;\n"
                      "export const count: number = data.count;\n")
        control.write_text(assignment)
        checks["valid_route"] = run(tsc)
        control.write_text(assignment.replace("count: number", "count: string"))
        checks["invalid_route"] = run(tsc, (1, 2), ("src/routes/item/[id]/control.ts", "TS2322",
                                               "Type 'number' is not assignable to type 'string'"))
        control.unlink()
        if check_components:
            tsconfig = fixture / "tsconfig.json"
            config = json.loads(tsconfig.read_text())
            config["contentMappers"] = [{"package": "@sveltejs/ts-content-mapper"}]
            tsconfig.write_text(json.dumps(config))
            checker = ["node_modules/svelte-check/bin/svelte-check",
                       "--tsconfig", "tsconfig.json", "--fail-on-warnings", "--output", "machine"]
            page.write_text(valid.replace("toFixed()", "madeUpMethod()"))
            checks["invalid_template"] = run(checker, (1,), ('ERROR "src/routes/item/[id]/+page.svelte" 2:',
                "Property 'madeUpMethod' does not exist on type 'number'", " FILES 1 ERRORS 0 WARNINGS"))
            page.write_text(valid)
            checks["fixed_template"] = run(checker, (0,), (" FILES 0 ERRORS 0 WARNINGS",))
        return checks


def project_compiler_inventory(root: Path, expected: str) -> dict:
    """Also check extracted packages and retired pnpm stores inside this project."""
    root = root.resolve()
    packages = []
    stores = []

    def walk_error(error):
        raise error

    for folder, _, files in os.walk(root, onerror=walk_error):
        path = Path(folder)
        if path.name == "typescript" and "package.json" in files:
            package = json.loads((path / "package.json").read_bytes())
            if package.get("name") == "typescript":
                if package.get("version") != expected:
                    raise ValueError(f"{path}: found TypeScript {package.get('version')}")
                packages.append(str(path.relative_to(root)))
        if path.name == "v11" and "index.db" in files:
            index = (path / "index.db").resolve()
            if not index.is_relative_to(root):
                continue
            with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
                for table in ("package_index", "package_index_alias"):
                    match = db.execute(f"SELECT key FROM {table} WHERE key LIKE ? LIMIT 1",
                                       ("%\ttypescript@6.%",)).fetchone()
                    if match:
                        raise ValueError(f"{index}: pnpm retains {match[0]}")
            stores.append(str(index.relative_to(root)))
    if not packages:
        raise ValueError("no extracted TypeScript packages found")
    return {"compiler": expected, "extracted_packages": len(packages), "pnpm_v11_indices": sorted(stores)}


def main() -> int:
    if not LOCK_PATH.is_file():
        print(f"FAIL_CLOSED: missing {LOCK_PATH}", file=sys.stderr)
        return 1

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    pinned: dict[str, str] = lock["npm_pinned_versions"]
    banned: set[str] = {
        pkg for group in lock["hard_banned_packages"].values() for pkg in group
    }
    pm_policy = lock.get("package_manager_policy", {})
    forbidden_lockfiles: set[str] = set(pm_policy.get("forbidden_lockfiles", []))
    forbidden_clis: tuple[str, ...] = tuple(pm_policy.get("forbidden_cli", []))

    if pinned["typescript"] != "7.1.2":
        print("FAIL_CLOSED: Sakae requires exactly typescript@7.1.2", file=sys.stderr)
        return 1
    workstreams, toolchains = project_layout(ROOT)
    is_bundle = (ROOT / "sakae_master" / "MASTER_MANIFEST.json").is_file() and not (ROOT / toolchains[0]).is_dir()
    if is_bundle and sys.argv[1:] not in (["--typescript-only"], ["--typescript-integration"]):
        receipts, findings = [], []
    else:
        receipts, findings = verify_typescript(ROOT, pinned["typescript"])
    inventory = {}
    if sys.argv[1:] == ["--typescript-integration"]:
        try:
            inventory["project_inventory"] = project_compiler_inventory(ROOT, pinned["typescript"])
        except (OSError, ValueError, sqlite3.Error) as exc:
            findings.append({"severity": "P0", "scope": "project inventory", "issue": str(exc)})
        for receipt in receipts:
            scope = receipt["project"]
            try:
                receipt["route_checks"] = verify_route_types(
                    ROOT / scope, check_components=scope != "data_motion")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                findings.append({"severity": "P0", "scope": scope, "issue": str(exc)})
    if sys.argv[1:] in (["--typescript-only"], ["--typescript-integration"]):
        print(json.dumps({"status":"FAIL" if findings else "PASS","projects":receipts,
                          **inventory, "findings":findings},indent=2))
        return int(bool(findings))

    # 1 & 2. Audit every package.json and lockfile inside workstreams (skipping node_modules/.venv/.work)
    active_workstreams = ("trainer", "evals") if is_bundle else workstreams
    for ws in active_workstreams:
        ws_dir = ROOT / ws
        if not ws_dir.is_dir():
            findings.append({"severity": "P0", "scope": ws, "issue": f"Missing workstream directory {ws_dir}"})
            continue
        for lf_name in sorted(forbidden_lockfiles):
            for lf in sorted(ws_dir.rglob(lf_name)):
                if any(part in IGNORED_DIRS for part in lf.relative_to(ws_dir).parts):
                    continue
                findings.append({
                    "severity": "P0",
                    "scope": str(lf.relative_to(ROOT)),
                    "issue": f"Forbidden non-pnpm lockfile present: {lf_name}",
                })
        for pkg_json in sorted(ws_dir.rglob("package.json")):
            if any(part in IGNORED_DIRS for part in pkg_json.relative_to(ws_dir).parts):
                continue
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
            scripts = data.get("scripts")
            if isinstance(scripts, dict):
                for s_name, s_cmd in sorted(scripts.items()):
                    tokens = str(s_cmd).split()
                    for cli in forbidden_clis:
                        if cli in tokens:
                            findings.append({
                                "severity": "P0",
                                "scope": str(pkg_json.relative_to(ROOT)),
                                "issue": f"Forbidden package manager '{cli}' in scripts.{s_name}: {s_cmd!r} (use pnpm or vp only)",
                            })
            all_deps: dict[str, str] = {}
            for sec in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                if isinstance(data.get(sec), dict):
                    all_deps.update(data[sec])
            for name, raw_ver in sorted(all_deps.items()):
                if name in banned:
                    findings.append({
                        "severity": "P0",
                        "scope": str(pkg_json.relative_to(ROOT)),
                        "issue": f"BANNED package declared: {name}@{raw_ver}",
                    })
                elif name in pinned and clean_ver(str(raw_ver)) != pinned[name]:
                    findings.append({
                        "severity": "P1",
                        "scope": str(pkg_json.relative_to(ROOT)),
                        "issue": f"Version drift for {name}: found {raw_ver!r}, locked {pinned[name]!r}",
                    })
        for style_ext in ("*.css", "*.svelte"):
            for sf in sorted(ws_dir.rglob(style_ext)):
                if any(part in IGNORED_DIRS for part in sf.relative_to(ws_dir).parts):
                    continue
                if re.search(r"@apply\b", sf.read_text(encoding="utf-8", errors="ignore")):
                    findings.append({
                        "severity": "P0",
                        "scope": str(sf.relative_to(ROOT)),
                        "issue": "Forbidden bare Tailwind CSS '@apply' directive detected (vanilla CSS only)",
                    })

    forbidden_gold = (lock.get("sveltekit_3_7_and_svelte_5_64_syntax_lock") or {}).get("forbidden_in_gold_outputs") or []
    if "@apply" not in forbidden_gold:
        findings.append({
            "severity": "P0",
            "scope": "SAKAE_LOCK.json",
            "issue": "Bare CSS '@apply' directive must be listed in sveltekit_3_7_and_svelte_5_64_syntax_lock.forbidden_in_gold_outputs",
        })

    # 3. Audit Bonsai 2.5 end-to-end locks
    trainer_files = list((ROOT / "trainer").glob("*.py")) if (ROOT / "trainer").is_dir() else []
    trainer_src = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in trainer_files)
    if "mtp" not in trainer_src.lower() or "mtp_num_experts" not in trainer_src and "preserve_mtp" not in trainer_src.lower():
        findings.append({
            "severity": "P1",
            "scope": "trainer/",
            "issue": "Bonsai 2.5 MTP preservation metadata (preserve_mtp / mtp_num_experts) not yet wired in trainer/",
        })

    vision_lock = (lock.get("bonsai_2_5_end_to_end_lock") or {}).get("vision_tower_split") or {}
    if (
        vision_lock.get("multimodal_vlm_training") is not True
        or vision_lock.get("visual_frozen") is not True
        or vision_lock.get("visual_lora_tensors") != 0
        or vision_lock.get("image_token_id") != 248056
    ):
        findings.append({
            "severity": "P0",
            "scope": "SAKAE_LOCK.json",
            "issue": (
                "Bonsai 2.5 vision_tower_split must lock multimodal_vlm_training=true, "
                "visual_frozen=true, visual_lora_tensors=0, image_token_id=248056"
            ),
        })
    if "assert_vision_frozen_and_lora_clean" not in trainer_src or "248056" not in trainer_src:
        findings.append({
            "severity": "P0",
            "scope": "trainer/",
            "issue": "Multimodal vision-freeze guard (assert_vision_frozen_and_lora_clean) or image_token_id=248056 not wired in trainer/",
        })

    evals_files = list((ROOT / "evals").glob("*.py")) + list((ROOT / "evals").glob("*.json")) if (ROOT / "evals").is_dir() else []
    evals_src = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in evals_files)
    if "min_p" not in evals_src:
        findings.append({
            "severity": "P1",
            "scope": "evals/",
            "issue": "Bonsai 2.5 Qwen3.8 sampling lock (min_p=0.0) not yet wired in evals/",
        })

    # 4. Detect stray root-level duplicate files
    allowed_root_files = {"SAKAE_LOCK.json", "verify_lock.py", "sft_gate.py", ".gitignore", ".DS_Store", ".node-version", "rust-toolchain.toml"}
    if is_bundle:
        allowed_root_files |= {"PRE_COLAB_FLIGHT_CHECKLIST.json"}
    stray_root = sorted(
        p.name for p in ROOT.iterdir() if p.is_file() and p.name not in allowed_root_files
    )
    if stray_root:
        findings.append({
            "severity": "P1",
            "scope": "root",
            "issue": f"Stray root-level files outside workstream folders ({len(stray_root)}): {stray_root}",
        })

    # 5. Detect leftover 'sakar' filenames
    sakar_named = []
    for ws in active_workstreams:
        ws_dir = ROOT / ws
        if not ws_dir.is_dir():
            continue
        for p in sorted(ws_dir.rglob("*sakar*")):
            if any(part in IGNORED_DIRS for part in p.relative_to(ws_dir).parts):
                continue
            sakar_named.append(str(p.relative_to(ROOT)))
    if sakar_named:
        findings.append({
            "severity": "P2",
            "scope": "naming",
            "issue": f"Leftover 'sakar' filenames (should be 'sakae'): {sakar_named}",
        })

    report = {
        "lock_file": str(LOCK_PATH),
        "verified_at_utc": lock["verified_at_utc"],
        "status": "PASS" if not findings else "FAIL",
        "finding_count": len(findings),
        "findings": findings,
    }
    print(json.dumps(report, indent=2))
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
