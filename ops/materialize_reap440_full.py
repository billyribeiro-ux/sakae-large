#!/usr/bin/env python3
"""Materialize REAP-440 NF4 + dense_common + vision_tower + layer_01 PLE on G4."""
import gc, hashlib, json, os, re, shutil, time
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import bitsandbytes.functional as bnb_F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file as st_load_torch, save_file as st_save_torch
import torch

REPO_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
EXPECTED_MANIFEST_SHA256 = "4dea7d0894c607732d45995f621cad7e3216eb00599b9cec277cca443a7c30d0"
TARGET_EXPERTS = 440

WORK_DIR = Path("/content")
CACHE_DIR = WORK_DIR / "hf_stream_cache"
NF4_DIR = WORK_DIR / "reap440_nf4"
CFG_DIR = WORK_DIR / "reap440_out"
MANIFEST_PATH = CFG_DIR / "reap_440_manifest.json"
PLE_CANONICAL_KEY = "ple.ple_embedding.ngram_embedding.weight"
PLE_SHARD_RE = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.(?:shard_|weight_)?(\d+)(?:\.weight)?$")

def log(msg):
    print(f"[mat_reap440] {msg}", flush=True)

def disk_free_gib():
    return shutil.disk_usage(WORK_DIR).free / (1024**3)

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch_shard(filename):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=REPO_ID, filename=filename, revision=REVISION, local_dir=str(CACHE_DIR)))

def evict_shards(filenames):
    for fn in filenames:
        p = CACHE_DIR / fn
        if p.exists():
            p.unlink()
    for cdir in (CACHE_DIR / ".cache", Path("/root/.cache/huggingface/xet"), Path("/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next")):
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)

def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    m_sha = sha256_file(MANIFEST_PATH)
    assert m_sha == EXPECTED_MANIFEST_SHA256, f"manifest mismatch: {m_sha}"
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))
    kept_map = manifest["kept_expert_indices"]
    assert len(kept_map) == 48

    NF4_DIR.mkdir(parents=True, exist_ok=True)
    weight_map = json.loads((CFG_DIR / "model.safetensors.index.json").read_text("utf-8"))["weight_map"]
    log(f"Start | Disk free={disk_free_gib():.1f} GiB")

    # 1. vision_tower.safetensors
    vt_path = NF4_DIR / "vision_tower.safetensors"
    if not vt_path.is_file():
        vis_shards = sorted({sh for k, sh in weight_map.items() if k.startswith(("model.visual.", "visual.", "vision_tower."))})
        vt_sd = {}
        for sh in vis_shards:
            sd = st_load_torch(str(fetch_shard(sh)), device="cpu")
            for k, v in sd.items():
                if k.startswith(("model.visual.", "visual.", "vision_tower.")):
                    vt_sd[k] = v.to(torch.bfloat16)
            del sd
        st_save_torch(vt_sd, str(vt_path))
        log(f"Saved vision_tower.safetensors ({len(vt_sd)} tensors) | Disk free={disk_free_gib():.1f} GiB")
        del vt_sd
        evict_shards(set(vis_shards))
        gc.collect()

    # 2. dense_common.safetensors
    common_path = NF4_DIR / "dense_common.safetensors"
    if not common_path.is_file():
        needed = {
            weight_map["model.language_model.embed_tokens.weight"],
            weight_map["lm_head.weight"],
            weight_map["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        }
        common_save = {}
        for sh in sorted(needed):
            sd = st_load_torch(str(fetch_shard(sh)), device="cpu")
            if "model.language_model.embed_tokens.weight" in sd:
                common_save["embed_tokens.weight"] = sd["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
            if "lm_head.weight" in sd:
                common_save["lm_head.weight"] = sd["lm_head.weight"].to(torch.bfloat16)
            for k, v in sd.items():
                if k.startswith("model.language_model.hyper_connection_mixer."):
                    common_save[k.replace("model.language_model.", "")] = v.to(torch.bfloat16)
            del sd
        st_save_torch(common_save, str(common_path))
        del common_save
        evict_shards(needed)
        gc.collect()
        log(f"Saved dense_common.safetensors | Disk free={disk_free_gib():.1f} GiB")

    # 3. Map non-PLE shards per layer
    layer_shards = {i: set() for i in range(48)}
    ple_ngram_shards = []
    ple_other_shards = set()
    for k, sh in weight_map.items():
        if ".ple." in k:
            m = PLE_SHARD_RE.match(k)
            if m:
                ple_ngram_shards.append((int(m.group(1)), k, sh))
            else:
                ple_other_shards.add(sh)
            continue
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                layer_shards[int(parts[3])].add(sh)
    ple_ngram_shards.sort(key=lambda x: x[0])

    # 4. Stream layers 0..47 (with layer 1 streaming PLE shards directly into 1 CPU buffer)
    for l_idx in range(48):
        out_pt = NF4_DIR / f"layer_{l_idx:02d}.pt"
        if out_pt.is_file():
            continue
        lt0 = time.time()
        prefix = f"model.language_model.layers.{l_idx}."
        shards_l = sorted(layer_shards[l_idx] | (ple_other_shards if l_idx == 1 else set()))
        raw_sd = {}
        for sh in shards_l:
            sd = st_load_torch(str(fetch_shard(sh)), device="cpu")
            for k, v in sd.items():
                if k.startswith(prefix) and not PLE_SHARD_RE.match(k):
                    raw_sd[k[len(prefix):]] = v
            del sd

        kept_idx = kept_map[str(l_idx)]
        kept_t = torch.tensor(kept_idx, dtype=torch.long, device="cuda")
        gate_w = raw_sd.pop("mlp.gate.weight").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()
        gu_w = raw_sd.pop("mlp.experts.gate_up_proj").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()
        down_w = raw_sd.pop("mlp.experts.down_proj").to(device="cuda", dtype=torch.bfloat16)[kept_t].contiguous()

        gu_q, gu_qs = bnb_F.quantize_4bit(gu_w.view(-1, gu_w.shape[-1]), quant_type="nf4", compress_statistics=True)
        down_q, down_qs = bnb_F.quantize_4bit(down_w.view(-1, down_w.shape[-1]), quant_type="nf4", compress_statistics=True)

        dense_sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).cpu() for k, v in raw_sd.items()}
        dense_sd["mlp.gate.weight"] = gate_w.detach().cpu()
        evict_shards(set(shards_l))

        if l_idx == 1 and ple_ngram_shards:
            log(f"Streaming {len(ple_ngram_shards)} PLE ngram shards into layer_01.pt...")
            # Download & concatenate one shard at a time, evicting immediately
            chunks = []
            by_file = {}
            for idx_s, key_s, sh_s in ple_ngram_shards:
                by_file.setdefault(sh_s, []).append((idx_s, key_s))
            parts_by_idx = {}
            for sh_s in sorted(by_file.keys()):
                p_sh = fetch_shard(sh_s)
                with safe_open(str(p_sh), framework="pt", device="cpu") as f:
                    for idx_s, key_s in by_file[sh_s]:
                        parts_by_idx[idx_s] = f.get_tensor(key_s).to(torch.bfloat16)
                evict_shards({sh_s})
            ordered = [parts_by_idx[i] for i in sorted(parts_by_idx.keys())]
            combined = torch.cat(ordered, dim=0)
            del ordered, parts_by_idx
            gc.collect()
            dense_sd[PLE_CANONICAL_KEY] = combined
            log(f"Built canonical PLE tensor shape={tuple(combined.shape)} dtype={combined.dtype} | Disk free={disk_free_gib():.1f} GiB")

        payload = {
            "layer_idx": l_idx,
            "num_experts": TARGET_EXPERTS,
            "dense_state_dict": dense_sd,
            "gu_shape": tuple(gu_w.shape),
            "gu_q": gu_q.detach().cpu(),
            "gu_qs": gu_qs.as_dict(packed=True),
            "down_shape": tuple(down_w.shape),
            "down_q": down_q.detach().cpu(),
            "down_qs": down_qs.as_dict(packed=True),
        }
        torch.save(payload, str(out_pt))
        del payload, raw_sd, dense_sd, gate_w, gu_w, down_w, gu_q, down_q
        torch.cuda.empty_cache()
        gc.collect()

        free_g = disk_free_gib()
        if (l_idx + 1) % 6 == 0 or l_idx in (0, 1, 47):
            log(f"Layer {l_idx:02d}/47 DONE ({time.time()-lt0:.1f}s) | total={time.time()-t0:.0f}s | Disk free={free_g:.1f} GiB")
        if free_g < 8.0:
            raise SystemExit(f"FAIL_CLOSED: Low disk space {free_g:.1f} GiB < 8 GiB")

    receipt = {
        "status": "PASS",
        "elapsed_s": round(time.time() - t0, 1),
        "disk_free_gib": round(disk_free_gib(), 2),
        "files": sorted(p.name for p in NF4_DIR.iterdir()),
    }
    (NF4_DIR / "MATERIALIZE_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    log(f"ALL DONE in {receipt['elapsed_s']}s | Disk free={receipt['disk_free_gib']} GiB")

if __name__ == "__main__":
    main()
