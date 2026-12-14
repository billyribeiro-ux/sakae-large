#!/usr/bin/env python3
"""Fast KV-cached Blackwell G4 Screening Runner for Sakae v2 Unified Stage A + Stage B.

Loads the NF4 base model + LoRA structure ONCE onto the 96GB Blackwell GPU, swaps
blended LoRA weights in-memory ((1 - gamma) * sft_anchor + gamma * ckpt) in <1s per
candidate, and runs batched KV-cached generation under the exact locked thinking
contract (enable_thinking=True, temperature=1.0, top_p=0.95, top_k=20, max_new_tokens=4096).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_torch
from tokenizers import Tokenizer

sys.path.insert(0, "/content/trainer")
import sakae_trainer as st  # noqa: E402
import rendering as rend  # noqa: E402

from transformers.models.qwen4_exp import modeling_qwen4_exp as q4m  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    DynamicCache,
    create_compression_mask,
    create_recurrent_attention_mask,
)

NF4_DIR = Path("/content/sakae_cache/nf4_base")
CONFIG_DIR = Path("/content/sakae_cache/config_base")
RUN_CKPT_DIR = Path("/content/trainer/runs/sakae_v2_unified_b3/divpo-0000240-631ee97464")
EVAL_DIR = Path("/content/g4_eval")
OUT_ROOT = EVAL_DIR / "results"

ARENA_SYS_PROMPT = (
    "You are Sakae, a Principal Svelte 5.60.2 + SvelteKit 3.5.2 + Vanilla CSS engineer. "
    "Use Svelte 5 runes ($state, $derived, $props, $effect, {@attach}), "
    "pure scoped OKLCH CSS (NO Tailwind, NO @apply), phosphor-svelte/@iconify/svelte/inline SVG (NO Lucide), pnpm/vp only."
)

CANDIDATES: list[tuple[str, str, float]] = [
    ("u2_ep1_00_g075", "ep1_00", 0.75),
    ("u2_ep1_00_g055", "ep1_00", 0.55),
    ("u2_ep0_75_g055", "ep0_75", 0.55),
    ("u2_anchor", "anchor", 0.00),
]


def load_blended_lora_into_model(model: torch.nn.Module, anchor_w: dict[str, torch.Tensor], slot: str, gamma: float) -> None:
    """Load exact linear blend (1 - gamma) * anchor + gamma * ckpt into in-memory LoRA modules.

    Note: for LoRA_A / LoRA_B with identical anchor/ckpt structure trained from anchor,
    Wait — linear delta blend is (1-g)*B0@A0 + g*B1@A1, NOT linear in A and B separately!
    For exact linear delta blend we either use thin-QR SVD re-factorization of
    (1-g)*B0@A0 + g*B1@A1 into rank-r (or rank-2r) or store exact anchor+ckpt pairs.
    Here we attach a lightweight dual-LoRA hook on each LoRA module so
    delta(x) = (1-g)*(B0@(A0@x))*s0 + g*(B1@(A1@x))*s1 is 100% BIT-EXACT!
    """
    ckpt_w = anchor_w if (gamma == 0.0 or slot == "anchor") else st_load_torch(
        str(RUN_CKPT_DIR / slot / "adapter_model.safetensors"), device="cpu"
    )
    loaded = 0
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            a0 = anchor_w[ka].to(device="cuda", dtype=torch.bfloat16)
            b0 = anchor_w[kb].to(device="cuda", dtype=torch.bfloat16)
            mod._a0 = a0
            mod._b0 = b0
            if gamma > 0.0 and slot != "anchor":
                mod._a1 = ckpt_w[ka].to(device="cuda", dtype=torch.bfloat16)
                mod._b1 = ckpt_w[kb].to(device="cuda", dtype=torch.bfloat16)
                mod._gamma = float(gamma)
            else:
                mod._a1 = None
                mod._b1 = None
                mod._gamma = 0.0
            loaded += 1
    assert loaded == 372, f"Expected 372 LoRA modules, got {loaded}"
    if ckpt_w is not anchor_w:
        del ckpt_w
    torch.cuda.empty_cache()


def patch_lora_modules_for_exact_blend(model: torch.nn.Module) -> None:
    import types

    def _dual_fwd(self, x):
        base_out = self.base(x)
        xb = x.to(torch.bfloat16)
        g = getattr(self, "_gamma", 0.0)
        if g == 0.0 or getattr(self, "_a1", None) is None:
            d = F.linear(F.linear(xb, self._a0), self._b0) * self.scaling
        elif g == 1.0:
            d = F.linear(F.linear(xb, self._a1), self._b1) * self.scaling
        else:
            d0 = F.linear(F.linear(xb, self._a0), self._b0)
            d1 = F.linear(F.linear(xb, self._a1), self._b1)
            d = ((1.0 - g) * d0 + g * d1) * self.scaling
        return base_out + d.to(base_out.dtype)

    patched = 0
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            mod.forward = types.MethodType(_dual_fwd, mod)
            patched += 1
    assert patched == 372, f"Expected 372 patched LoRA modules, got {patched}"


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits.float() / temperature
    if top_k > 0 and top_k < logits.shape[-1]:
        vals, _ = torch.topk(logits, top_k, dim=-1)
        cutoff = vals[:, -1:].contiguous()
        logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def forward_step(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    cache: DynamicCache,
) -> torch.Tensor:
    # input_ids: [B, S] on cuda
    embeds = model.embed_tokens(input_ids)
    ple_ids = input_ids
    mask_kwargs = {
        "config": model.config,
        "inputs_embeds": embeds,
        "attention_mask": attention_mask,
        "cache": cache,
    }
    indexed_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    if model.config.ple_layer_ids and conv_mask is not None:
        eos_id = model.config.eos_token_id
        eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
        ple_ids = torch.where(conv_mask.bool(), ple_ids, eos_id)

    pos_3d = position_ids.unsqueeze(0).expand(3, -1, -1)
    rope = model.rotary_emb(embeds, pos_3d)
    h = embeds.repeat(1, 1, model.config.hc_count)

    for layer in model.layers:
        if layer.ple is not None:
            h = layer(
                h,
                position_embeddings=rope,
                attention_mask=indexed_mask,
                conv_mask=conv_mask,
                cache=cache,
                ple_input_ids=ple_ids,
            )
        elif layer.layer_type == "linear_attention":
            h = layer(
                h,
                position_embeddings=rope,
                conv_mask=conv_mask,
                cache=cache,
            )
        else:
            h = layer(
                h,
                position_embeddings=rope,
                attention_mask=indexed_mask,
                cache=cache,
            )
    hidden = model.hyper_connection_mixer(h)
    last_h = hidden[:, -1, :]
    return F.linear(last_h, model.lm_head.weight)


@torch.no_grad()
def generate_batch(
    model: Any,
    tokenizer: Tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 4096,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    eos_ids: set[int],
    pad_id: int,
) -> list[dict[str, Any]]:
    t0 = time.time()
    encoded = [tokenizer.encode(p, add_special_tokens=False).ids for p in prompts]
    bsz = len(encoded)
    max_in = max(len(ids) for ids in encoded)

    # Left-pad batch
    input_ids = torch.full((bsz, max_in), pad_id, dtype=torch.long, device="cuda")
    attn_mask = torch.zeros((bsz, max_in), dtype=torch.long, device="cuda")
    pos_ids = torch.zeros((bsz, max_in), dtype=torch.long, device="cuda")
    for i, ids in enumerate(encoded):
        L = len(ids)
        pad_n = max_in - L
        input_ids[i, pad_n:] = torch.tensor(ids, dtype=torch.long, device="cuda")
        attn_mask[i, pad_n:] = 1
        pos_ids[i, pad_n:] = torch.arange(L, dtype=torch.long, device="cuda")

    cache = DynamicCache(config=model.config)
    logits = forward_step(model, input_ids, attn_mask, pos_ids, cache)
    next_tok = sample_next_token(logits, temperature, top_p, top_k)

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    cur_pos = pos_ids[:, -1:] + 1

    for step in range(max_new_tokens):
        tok_list = next_tok.squeeze(-1).tolist()
        all_done = True
        for i, tid in enumerate(tok_list):
            if not finished[i]:
                if tid in eos_ids:
                    finished[i] = True
                else:
                    generated[i].append(tid)
                    all_done = False
        if all_done or step + 1 >= max_new_tokens:
            break
        attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), dtype=torch.long, device="cuda")], dim=1)
        logits = forward_step(model, next_tok, attn_mask, cur_pos, cache)
        next_tok = sample_next_token(logits, temperature, top_p, top_k)
        cur_pos = cur_pos + 1

    elapsed = time.time() - t0
    del cache
    results = []
    for i in range(bsz):
        text = tokenizer.decode(generated[i], skip_special_tokens=False)
        reasoning = ""
        content = text
        if "</think>" in text:
            head, tail = text.split("</think>", 1)
            reasoning = head.replace("<think>", "").strip()
            content = tail.strip()
        results.append(
            {
                "content": content,
                "reasoning": reasoning,
                "completion_tokens": len(generated[i]),
                "finish_reason": "stop" if finished[i] else "length",
                "elapsed_s": round(elapsed / bsz, 2),
            }
        )
    return results


_HF_TOK = None


def render_prompt(messages: list[dict[str, Any]]) -> str:
    global _HF_TOK
    if _HF_TOK is None:
        from transformers import AutoTokenizer
        _HF_TOK = AutoTokenizer.from_pretrained(str(CONFIG_DIR), local_files_only=True)
        _HF_TOK.chat_template = rend.template()
    return _HF_TOK.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        preserve_thinking=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--candidates", default="u2_ep1_00_g075,u2_ep1_00_g055,u2_ep0_75_g055,u2_anchor")
    args = ap.parse_args()

    t0 = time.time()
    print("[g4] Building NF4 model on Blackwell...", flush=True)
    cfg = st.TrainConfig()
    preflight = json.loads(Path("/content/sakae_v2_unified/preflight_g4.json").read_text())
    manifest = preflight["serving_invariants"]
    kernels = st.load_kernels()
    model = st.build_model(cfg, NF4_DIR, CONFIG_DIR, manifest, kernels, merge_source=CONFIG_DIR)
    model.eval()
    # Move embed_tokens and lm_head to CUDA for zero CPU-GPU sync per decode token (96GB VRAM has ~60GB headroom!)
    model.embed_tokens.to("cuda")
    model.lm_head.to("cuda")
    # Restore native KV-cached linear_attn.forward (build_model binds packed_gdn on the instance for packed training)
    for _layer in model.layers:
        if getattr(_layer, "layer_type", None) == "linear_attention" and "forward" in _layer.linear_attn.__dict__:
            del _layer.linear_attn.__dict__["forward"]
    patch_lora_modules_for_exact_blend(model)

    tokenizer = Tokenizer.from_file(str(CONFIG_DIR / "tokenizer.json"))
    eos_ids = {248044, 248046}  # <|endoftext|>, <|im_end|>
    pad_id = 248044
    anchor_w = st_load_torch(str(RUN_CKPT_DIR / "anchor" / "adapter_model.safetensors"), device="cpu")
    print(f"[g4] Model + anchor ready in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    if args.smoke:
        load_blended_lora_into_model(model, anchor_w, "ep1_00", 0.75)
        p = render_prompt([{"role": "user", "content": "Write a 3-line Rust 2024 function `fn add(a: i32, b: i32) -> i32` and nothing else."}])
        out = generate_batch(model, tokenizer, [p], max_new_tokens=256, temperature=1.0, top_p=0.95, top_k=20, eos_ids=eos_ids, pad_id=pad_id)
        print("[smoke] result:", json.dumps(out[0], indent=2), flush=True)
        return

    # Quick 1-prompt sanity check before full sweep (uses already-loaded model, ~3s)
    load_blended_lora_into_model(model, anchor_w, "ep1_00", 0.75)
    _p0 = render_prompt([{"role": "user", "content": "Reply with exactly: READY"}])
    _o0 = generate_batch(model, tokenizer, [_p0], max_new_tokens=128, temperature=1.0, top_p=0.95, top_k=20, eos_ids=eos_ids, pad_id=pad_id)
    print(f"[sanity] tokens={_o0[0]['completion_tokens']} elapsed={_o0[0]['elapsed_s']}s content={_o0[0]['content'][:80]!r}", flush=True)

    wanted = [c.strip() for c in args.candidates.split(",") if c.strip()]
    cand_map = {c[0]: c for c in CANDIDATES}
    sab_rows = [json.loads(l) for l in (EVAL_DIR / "sab70_v2.jsonl").read_text().splitlines() if l.strip()]
    arena_rows = [json.loads(l) for l in (EVAL_DIR / "arena_briefs_20.jsonl").read_text().splitlines() if l.strip()]

    for cname in wanted:
        _, slot, gamma = cand_map[cname]
        c_out = OUT_ROOT / cname
        c_out.mkdir(parents=True, exist_ok=True)
        print(f"\n[g4] === Evaluating {cname} (slot={slot}, gamma={gamma}) ===", flush=True)
        load_blended_lora_into_model(model, anchor_w, slot, gamma)

        # 1. SAB70_v2 (70 rows)
        t_sab = time.time()
        sab_preds = []
        # Sort by prompt length for minimal padding waste
        sab_indexed = sorted(enumerate(sab_rows), key=lambda x: len(json.dumps(x[1]["messages"])))
        for b0 in range(0, len(sab_indexed), args.batch_size):
            batch = sab_indexed[b0 : b0 + args.batch_size]
            prompts = [render_prompt(r["messages"]) for _, r in batch]
            outs = generate_batch(model, tokenizer, prompts, max_new_tokens=4096, temperature=1.0, top_p=0.95, top_k=20, eos_ids=eos_ids, pad_id=pad_id)
            for (_, r), o in zip(batch, outs):
                sab_preds.append(
                    {
                        "id": r["id"],
                        "split": r.get("split"),
                        "expected_verdict": r["expected_verdict"],
                        **o,
                    }
                )
            print(f"  [sab70] {cname}: {len(sab_preds)}/{len(sab_rows)} ({time.time()-t_sab:.1f}s)", flush=True)
            torch.cuda.empty_cache()
        sab_preds.sort(key=lambda x: x["id"])
        (c_out / "sab70_v2_preds.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in sab_preds) + "\n")

        # 2. arena_briefs_20 (20 rows)
        t_ar = time.time()
        ar_preds = []
        ar_indexed = sorted(enumerate(arena_rows), key=lambda x: len(x[1]["prompt"]))
        for b0 in range(0, len(ar_indexed), args.batch_size):
            batch = ar_indexed[b0 : b0 + args.batch_size]
            prompts = [
                render_prompt([{"role": "system", "content": ARENA_SYS_PROMPT}, {"role": "user", "content": r["prompt"]}])
                for _, r in batch
            ]
            outs = generate_batch(model, tokenizer, prompts, max_new_tokens=4096, temperature=1.0, top_p=0.95, top_k=20, eos_ids=eos_ids, pad_id=pad_id)
            for (_, r), o in zip(batch, outs):
                ar_preds.append(
                    {
                        "id": r["id"],
                        "category": r.get("category"),
                        "tier": r.get("tier"),
                        **o,
                    }
                )
            print(f"  [arena20] {cname}: {len(ar_preds)}/{len(arena_rows)} ({time.time()-t_ar:.1f}s)", flush=True)
            torch.cuda.empty_cache()
        ar_preds.sort(key=lambda x: x["id"])
        (c_out / "arena20_preds.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in ar_preds) + "\n")
        gc.collect()
        torch.cuda.empty_cache()

    (OUT_ROOT / "G4_SCREEN_DONE.flag").write_text("DONE\n")
    print("[g4] ALL_CANDIDATES_DONE", flush=True)


if __name__ == "__main__":
    main()
