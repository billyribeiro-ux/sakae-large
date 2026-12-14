# Sakae Large — Stack, Wire Contract & Architecture (`STACK_AND_ARCHITECTURE.md`)

> Canonical engineering specification for `/Users/billyribeiro/sakae/`. Every version, hash, tool name, and command below was verified locally against live toolchains, `config/SAKAE_LOCK_V2.json`, `SAKAE_LOCK.json`, `config/merge_verification_manifest.json`, and `/Users/billyribeiro/forge-acp/src/` on **2026-12-14**.

---

## 1. Base Model & Training Architecture

| Contract Field | Locked Value | Source of Truth |
|---|---|---|
| Base model | `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`) | `SAKAE_LOCK.json`, `config/merge_verification_manifest.json` |
| Revision | `812d96e10a0dd82b69d749e68693698cf6c36daa` | `SAKAE_LOCK.json`, `scripts/export_unified_mlx.py` |
| REAP-440 manifest SHA-256 | `4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0` | `SAKAE_LOCK.json` |
| LoRA config | `r=128`, `lora_alpha=256`, `use_rslora=false`, `float32` master weights, `372` LoRA modules | `SAKAE_LOCK.json`, `trainer/sakae_trainer.py` |
| GDN packed isolation | `cu_seqlens + seq_idx` (`0.0` cross-doc output & grad leakage) | `SAKAE_LOCK.json`, `trainer/sakae_trainer.py` |
| MTP draft head | Frozen during QLoRA, preserved verbatim on merge (`1` layer, `512` experts, `10` active/tok) | `config/merge_verification_manifest.json` |
| Vision tower split | `multimodal_vlm_training=true`, `visual_frozen=true`, `visual_lora_tensors=0`, `image_token_id=248056` | `trainer/sakae_trainer.py`, `config/merge_verification_manifest.json` |
| Training discipline | Stage A SFT first (`--sft-only`) → full local promotion gate → optional on-policy Stage B DivPO | `SAKAE_MASTER_TRACKER.md` |

---

## 2. Dual Lock Architecture (Frozen v1 Grader vs Live Dec 2026 v2 Toolchain)

Sakae intentionally separates its **frozen v1 evaluation/grader lock** from its **live Dec 2026 v2 development toolchain lock**:

1. **Frozen v1 Lock (`SAKAE_LOCK.json`)** — Aligned 1:1 with frozen `evals/benchmark_spec.json` (`36` npm pins, `typescript@7.0.2`, `svelte@5.60.0`, `@sveltejs/kit@3.4.1`, `valibot@1.5.0`, `oxlint@1.96.0`). Enforced by `evals/stack_policy.py`, `evals/grader_manifest.cjs`, `evals/test_evals.py` (`195/195 PASS`), and frozen `verify_lock.py`.
2. **Live Dec 2026 v2 Lock (`config/SAKAE_LOCK_V2.json`)** — Verified bidirectionally against `.offline_toolchain_v2/` by `scripts/verify_lock_v2.py` (exit `0`): `37` top-level installed packages (`35` from `npm_pinned_versions` + `@sveltejs/mcp@0.1.31` and `@types/node@26.6.12` from `local_toolchains`) plus `vitest@5.1.2` bundled transitively under `vite-plus@1.10.0` (`36/36` `npm_pinned_versions` accounted for).

> **Toolchain Note (`svelte-check 4.8.0` + `typescript@7.1.1-rc`):** `svelte-check --version` reports `4.8.0`, and with TypeScript 7.1+ as primary `typescript`, `svelte-check` automatically uses content mappers and requires `@sveltejs/ts-content-mapper` (latest `0.2.0` on npm) to typecheck `.svelte` files directly. Because `@sveltejs/ts-content-mapper` is not yet installed in `.offline_toolchain_v2/`, route verification currently uses `svelte/compiler` (`runes: true`, `0` warnings) + `svelte-kit sync` + `tsc --noEmit` (`Version 7.1.1-rc`), and `scripts/verify_lock_v2.py` automatically enables live `svelte-check` route checks once `@sveltejs/ts-content-mapper` is installed.

### Verified Toolchain & Registry Snapshot (2026-12-14)

| Component | `.offline_toolchain_v2` / Local | `config/SAKAE_LOCK_V2.json` | Live npm `latest` (2026-12-14) |
|---|---|---|---|
| `node` | `v26.15.0` | `v26.15.0` | — |
| `pnpm` | `12.18.0` | `12.18.0` (local) / `12.29.0` (latest) | — |
| `vp` (`vite-plus`) | `v1.10.0` (global & `.offline_toolchain_v2`) | `1.10.0` | `1.10.0` |
| `svelte` | `5.61.0` | `5.61.0` | `5.61.0` |
| `@sveltejs/kit` | `3.5.2` | `3.5.2` | `3.5.3` |
| `@sveltejs/vite-plugin-svelte` | `7.3.3` | `7.3.3` | — |
| `svelte-check` | `4.8.0` | `4.8.0` | `4.8.0` |
| `typescript` | `7.1.1-rc` (`tsc --version` = `Version 7.1.1-rc`) | `7.1.1-rc` | `7.0.2` (stable) |
| `vite` | `8.4.2` | `8.4.2` | `8.4.3` |
| `valibot` | `1.6.0` | `1.6.0` | `1.6.0` |
| `oxlint` | `1.97.0` | `1.97.0` | `1.98.0` |
| `rustc` / `cargo` | `1.100.0` (`edition = "2024"`) | `1.100.0` (local) / `1.100.1` (latest) | — |
| Rust targets | `aarch64-apple-darwin`, `wasm32-unknown-unknown` | Both required | — |

### Non-Negotiable Stack Policies
- **Styling:** Vanilla CSS only (scoped Svelte `<style>`, CSS custom properties, `@property`, `@starting-style`, container queries, OKLCH, native CSS nesting, `prefers-reduced-motion`). **Zero** Tailwind (`tailwindcss`, `@tailwindcss/vite`, `tailwind-variants`, `tailwind-merge`, `@apply`).
- **Icons:** `phosphor-svelte@3.1.1`, `@iconify/svelte@5.2.5`, or inline SVG. **Zero** Lucide (`lucide`, `lucide-svelte`, `@lucide/svelte`).
- **Package Manager:** `pnpm` and `vp` (`vite-plus`) ONLY. Never `npm`, `npx`, `yarn`, or `bun` (and no `package-lock.json` / `yarn.lock` / `bun.lock*`).
- **Svelte 5.61 + SvelteKit 3.5 Syntax:**
  - Runes only (`$state`, `$derived`, `$props`, `$effect`, `{@attach ...}`). No `export let`, `$:`, `on:click`, `<slot>`, `createEventDispatcher`, `afterUpdate`, or `{@const}` (use `{const x = ...}` / `{let x = $state(...)}`).
  - `sveltekit({})` inside `vite.config.ts` (no `svelte.config.js`), `#lib/*` via `package.json` `imports` (no `$lib/`), `$app/state` (no `$app/stores`), `$app/env` + `src/env.ts` `defineEnvVars` (no `$app/environment` or `$env/{static,dynamic}/*`), `extends "$app/tsconfig"`, `import { describe, it, expect, vi } from 'vite-plus/test'` (no `from 'vitest'`).
- **Rust:** Edition `2024`, `jiff` (no `chrono`), `axum@0.8.9`, `tokio@1.54.2`, `sqlx@0.9.1`, `wasm-bindgen@0.2.130`.

---

## 3. Wire Parity & `forge-acp` Contract

Verified end-to-end across `trainer/rendering.py`, `trainer/chat_template.jinja`, `config/SAKAE_LOCK_V2.json`, `config/merge_verification_manifest.json`, and `/Users/billyribeiro/forge-acp/src/{omlx,acp,tools}.rs`:

- **Chat template SHA-256:** `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375`
- **Tokenizer SHA-256:** `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`
- **Rendering policy:** `enable_thinking: false`, `preserve_thinking: false`, `add_generation_prompt: false`, `labels: "jinja-generation-spans-v1"`, `reasoning_effort: "xhigh"` (or `"medium"`), active-loop `reasoning_content` required on every assistant turn after the last non-tool user turn, single leading system message, VLM user content order `["text", "image"]`.
- **10 Canonical `forge-acp` Tools:**
  `read_file`, `edit_file`, `write_file`, `find_files`, `grep_files`, `run_command`, `css_seo_engine`, `verify_browser`, `propose_plan`, `update_plan`
- **Locked Qwen3.8 Sampling Profiles (`min_p = 0.0` strictly enforced — never `0.05`):**
  - `thinking`: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
  - `instruct`: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

---

## 4. Repository Layout & Verification Commands

```text
/Users/billyribeiro/sakae/
├── SAKAE_MASTER_TRACKER.md          # Living execution plan & work log
├── STACK_AND_ARCHITECTURE.md        # This contract
├── SAKAE_LOCK.json                  # Frozen v1 evals/grader lock (ts@7.0.2)
├── verify_lock.py                   # Frozen v1 lock verifier (do not weaken)
├── sft_gate.py                      # Public data-audit CLI entry point
├── config/
│   ├── SAKAE_LOCK_V2.json           # Live Dec 2026 v2 lock (ts@7.1.1-rc)
│   └── merge_verification_manifest.json
├── trainer/                         # sakae_trainer.py, rendering.py, chat_template.jinja
├── evals/                           # Frozen promotion_gate_v2.py, benchmark_spec.json, grader, tests
├── ops/                             # Colab setup, launch, monitor, runbook, sync, ops tests
└── scripts/                         # verify_lock_v2.py, local_pre_gpu_gate.py, export_unified_mlx.py, run_g4_screen.py
```

### Standard Verification Commands

```bash
# 1. Syntax-compile all tracked Python files
python3 -m py_compile $(git ls-files '*.py')

# 2. Fail-closed v2 lock, wire parity, and live .offline_toolchain_v2 route typecheck
python3 scripts/verify_lock_v2.py

# 3. Frozen v1 evals & grader unit suite (195 tests)
uv run --with pytest pytest -q evals/test_evals.py

# 4. Ops orchestration & recovery unit suite (75 tests)
uv run --with pytest pytest -q ops/test_sakae_ops.py

# 5. Promotion gate v2 unit suite (10 tests; requires external motion_filmstrip_bench_20.jsonl path)
uv run --with pytest pytest -v evals/test_promotion_gate_v2.py
```
