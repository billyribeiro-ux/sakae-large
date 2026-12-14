"""Source policy for submitted files and positive training targets."""
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote


NON_NATIVE = re.compile(
    r"@(?:tailwind|apply|utility|custom-variant|theme|reference)\b|--tw-[\w-]+|"
    r"tailwind\.config\.[cm]?[jt]s|"
    r"<style\b[^>]*(?:lang|type)\s*=\s*['\"]?(?:text/)?(?:scss|sass|less|stylus|postcss|pcss)\b|"
    r"(?:from\s*|@import\s*|import\s*)['\"][^'\"]+\.(?:scss|sass|less|styl)\b",
    re.I,
)
UTILITY = re.compile(r"(?:(?:sm|md|lg|xl|dark|hover|focus):[\w-]+|[\w-]+-\[[^\]]+\]|"
                     r"(?:p[trblxy]?|m[trblxy]?|gap|grid-cols)-\d+|(?:bg|text)-(?:slate|blue|zinc|red)-\d+)")
IMPORT = r"""(?:from\s*|(?:import|require)\s*\(?\s*)['"]"""


def retained_patch(match):
    return "\n".join(line for line in match[0].splitlines() if not line.startswith("-"))


def project_lock():
    return json.loads((Path(__file__).resolve().parents[1] / "SAKAE_LOCK.json").read_text())


def locked_pins(policy, lock):
    pins = lock["npm_pinned_versions"]
    if pins.get("typescript") != "7.0.2":
        raise ValueError("this evaluator requires typescript@7.0.2")
    if policy.get("package_pins") != pins or not pins or any(
        not isinstance(v, str) or not re.fullmatch(r"\d+\.\d+\.\d+", v) or v == "0.0.0"
        for v in pins.values()
    ):
        raise ValueError("package pins disagree with SAKAE_LOCK.json or contain an invalid version")
    return pins


def manifest_violations(manifest, pins):
    hits = set()
    if not isinstance(manifest, dict):
        return {"invalid_package_manifest"}
    name = manifest.get("name")
    if manifest.get("version") == "0.0.0":
        hits.add("invalid_package_manifest:0.0.0")
    if isinstance(name, str) and name in pins and manifest.get("version") != pins[name]:
        hits.add(f"dependency_pin:{name}@{pins[name]}")
    for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        values = manifest.get(section, {})
        if not isinstance(values, dict):
            return {"invalid_package_manifest"}
        for name in pins.keys() & values.keys():
            if values[name] != pins[name]:
                hits.add(f"dependency_pin:{name}@{pins[name]}")
    return hits


def submitted_violations(text, policy):
    pins = locked_pins(policy, project_lock())
    hits = set()
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("files"), dict):
        materials = [str(value) for item in obj["files"].items() for value in item]
        for path, body in obj["files"].items():
            if Path(path).name == "package.json":
                try:
                    hits.update(manifest_violations(json.loads(body), pins))
                except (ValueError, TypeError):
                    hits.add("invalid_package_manifest")
    else:
        if isinstance(obj, dict):
            hits.update(manifest_violations(obj, pins))
        materials = [re.sub(r"```(?:diff|patch)\s*\n.*?\n```", retained_patch, text, flags=re.S)]
    source = unicodedata.normalize("NFKC", unquote("\n".join(materials)))
    # pnpm accepts bare YAML keys and parent-specific override selectors.
    ts_override = r"""(?m)^\s*['"]?(?:[^\s'":]+>)?typescript['"]?\s*:\s*['"]?([^\s'"#,}\]]+)"""
    config_section = r"(?m)^\s*(?:overrides|catalogs?|(?:devD|peerD|optionalD|d)ependencies):\s*(?:#.*)?$"
    if re.search(config_section, source) and any(version != pins["typescript"] for version in re.findall(ts_override, source)):
        hits.add("dependency_pin:typescript@" + pins["typescript"])
    ts_json_override = r"""["'][^"'\s]+>typescript["']\s*:\s*["']([^"']+)["']"""
    if any(version != pins["typescript"] for version in re.findall(ts_json_override, source)):
        hits.add("dependency_pin:typescript@" + pins["typescript"])
    for package in policy["banned_packages"]:
        if re.search(r"(?<![\w-])" + re.escape(package) + r"(?![\w-])", source, re.I):
            hits.add("banned_package:" + package)
    if re.search(r"\bdata-lucide\b|\bi-lucide-|@lucide/|\blucide-[\w-]+", source, re.I):
        hits.add("banned_icon_family:lucide")
    if NON_NATIVE.search(source) or re.search(r"\.(?:scss|sass|less|styl)$", source, re.M):
        hits.add("non_native_css")
    for classes in re.findall(r"""\bclass(?:Name)?\s*=\s*['"]([^'"]+)['"]""", source):
        for token in classes.split():
            escaped = re.sub(r"([:\[\]])", r"\\\1", token)
            if UTILITY.fullmatch(token) and not re.search(r"\." + re.escape(escaped) + r"(?![\w-])", source):
                hits.add("unowned_utility:" + token)
    if re.search(IMPORT + r"""(?:vitest(?:/[^'"]*)?|@vitest/[^'"]+)['"]""", source):
        hits.add("test_import:use_vite-plus/test")
    if re.search(IMPORT + r"""(?:playwright|@playwright/test)['"]""", source):
        hits.add("browser_import:use_playwright-core")
    for name, pin in pins.items():
        package = re.escape(name)
        declaration = r"""['"]""" + package + r"""['"]\s*:\s*['"]([^'"]+)['"]"""
        install = r"(?<![\w/-])" + package + r"@([^\s'\x22`;/,)]+)"
        if (any(v != pin for v in re.findall(declaration, source)) or
                any(v.rstrip(".") != pin and not v.startswith(pin + ">") for v in re.findall(install, source))):
            hits.add("dependency_pin:" + name + "@" + pin)
    return sorted(hits)
