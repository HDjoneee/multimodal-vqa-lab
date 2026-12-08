"""Benchmark the three aligned VQA architectures for report Table 4.

Runs on one real development image/question. Timing excludes image decoding,
preprocessing, tokenization, disk I/O, and data transfer. The actual prediction
weights are not required: inference architecture and tensor shapes are fixed.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VQA_DATA_ROOT", ROOT / "data")).expanduser().resolve()
RAW = Path(os.environ.get("VQA_RAW_ROOT", DATA / "raw")).expanduser().resolve()
IMAGES = Path(os.environ.get("VQA_IMAGE_ROOT", DATA / "images")).expanduser().resolve()
VENDOR = Path(os.environ.get("VQA_VENDOR_ROOT", ROOT / "vendor")).expanduser().resolve()
sys.path[:0] = [str(VENDOR / "python"), str(VENDOR / "CLIP-main")]
import clip

RESULTS = ROOT / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURE_SCALE = math.sqrt(512)
WARMUP = 5
REPEATS = 30


def clip_macs(model: nn.Module, head: nn.Module) -> dict[str, int]:
    """Analytic conv/linear/attention matmul counts; excludes other operations."""
    visual = model.visual
    patch = visual.conv1.kernel_size[0]
    resolution = visual.input_resolution
    image_tokens = (resolution // patch) ** 2 + 1
    image_width = visual.conv1.out_channels
    image_blocks = len(visual.transformer.resblocks)
    conv = (resolution // patch) ** 2 * image_width * 3 * patch * patch
    image_block = (12 * image_tokens * image_width * image_width
                   + 2 * image_tokens * image_tokens * image_width)
    image = conv + image_blocks * image_block + image_width * visual.proj.shape[1]

    text_tokens = model.context_length
    text_width = model.token_embedding.embedding_dim
    text_blocks = len(model.transformer.resblocks)
    text_block = (12 * text_tokens * text_width * text_width
                  + 2 * text_tokens * text_tokens * text_width)
    text = text_blocks * text_block + text_width * model.text_projection.shape[1]
    head_linear = sum(layer.in_features * layer.out_features
                      for layer in head.modules() if isinstance(layer, nn.Linear))
    return {"image": int(image), "text": int(text), "head": int(head_linear),
            "text_only": int(text + head_linear),
            "fusion": int(image + text + head_linear)}


def main() -> None:
    if DEVICE != "cuda":
        raise RuntimeError("The course cost table requires the RTX 4060 CUDA run")
    torch.manual_seed(42)
    model, preprocess = clip.load(str(RAW / "ViT-B-32.pt"), device=DEVICE, jit=False)
    model = model.float().eval()
    head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(512, 1000)).to(DEVICE).eval()
    example = json.loads((RESULTS / "three_way_predictions.json").read_text(encoding="utf-8"))[0]
    with Image.open(IMAGES / example["image"]) as picture:
        pixels = preprocess(picture.convert("RGB")).unsqueeze(0).to(DEVICE)
    tokens = clip.tokenize([example["question"]], truncate=True).to(DEVICE)

    clip_params = sum(parameter.numel() for parameter in model.parameters())
    image_params = sum(parameter.numel() for parameter in model.visual.parameters())
    text_params = clip_params - image_params
    head_params = sum(parameter.numel() for parameter in head.parameters())
    tail = model.visual.transformer.resblocks[-1]
    finetune_visual = (sum(parameter.numel() for parameter in tail.parameters())
                       + sum(parameter.numel() for parameter in model.visual.ln_post.parameters())
                       + model.visual.proj.numel())
    total_params = clip_params + head_params
    macs = clip_macs(model, head)

    def forward(mode: str) -> torch.Tensor:
        q = F.normalize(model.encode_text(tokens).float(), dim=-1) * FEATURE_SCALE
        if mode == "text":
            zeros = torch.zeros_like(q)
            fused = torch.cat((q, zeros, zeros, zeros), dim=-1)
        else:
            v = F.normalize(model.encode_image(pixels).float(), dim=-1) * FEATURE_SCALE
            fused = torch.cat((q, v, q * v, (q - v).abs()), dim=-1)
        return head(fused)

    modes = ("text", "fusion", "finetune")
    times_by_mode = {mode: [] for mode in modes}
    peaks_by_mode = {mode: [] for mode in modes}
    with torch.inference_mode():
        for _ in range(WARMUP):
            for mode in modes:
                forward(mode)
        torch.cuda.synchronize()
        rng = random.Random(42)
        for _ in range(REPEATS):
            order = list(modes)
            rng.shuffle(order)
            for mode in order:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                forward(mode)
                torch.cuda.synchronize()
                times_by_mode[mode].append((time.perf_counter() - start) * 1000)
                peaks_by_mode[mode].append(torch.cuda.max_memory_allocated())

    groups = {}
    for mode in modes:
        times = times_by_mode[mode]
        peak = max(peaks_by_mode[mode])
        trainable = head_params + (finetune_visual if mode == "finetune" else 0)
        count = macs["text_only" if mode == "text" else "fusion"]
        groups[mode] = {
            "total_resident_params": total_params,
            "active_params": text_params + head_params if mode == "text" else total_params,
            "trainable_params": trainable,
            "trainable_percent_of_total": 100 * trainable / total_params,
            "macs": count, "flops_approx_2x_macs": 2 * count,
            "latency_ms_median": statistics.median(times),
            "latency_ms_min": min(times), "latency_ms_max": max(times),
            "peak_cuda_allocated_bytes": peak,
            "peak_cuda_allocated_mib": peak / (1 << 20),
        }
        print(f"{mode:8s} {trainable:,} trainable / {total_params:,} total; "
              f"{count / 1e9:.2f} G MACs; median {groups[mode]['latency_ms_median']:.2f} ms; "
              f"peak {groups[mode]['peak_cuda_allocated_mib']:.1f} MiB", flush=True)

    report = {
        "table": "Table 4: parameter and inference cost for aligned VQA model architectures",
        "device": torch.cuda.get_device_name(0),
        "python": platform.python_version(), "torch": torch.__version__,
        "input": {"image": "224x224 RGB", "text_tokens": 77, "batch_size": 1,
                  "question_id": example["question_id"]},
        "timing": {"warmup_per_group": WARMUP, "repeats_per_group": REPEATS,
                   "order": "randomized within each repeat, seed 42",
                   "metric": "median synchronized CUDA wall time per forward",
                   "excludes": "decode, preprocess, tokenization, disk I/O, host-to-GPU transfer"},
        "mac_accounting": "Conv/linear and attention QK/AV matmuls only; excludes LayerNorm, activations, preprocessing, disk I/O. Approximate FLOPs = 2 x MACs.",
        "memory_accounting": "torch.cuda.max_memory_allocated after warmup; includes resident CLIP and head weights plus forward allocations, excludes CUDA reserved cache",
        "weights_note": "Pretrained CLIP and randomly initialized head used; parameter counts, MACs and forward tensor shapes match the trained three-way architectures.",
        "parameter_parts": {"clip_total": clip_params, "clip_visual": image_params,
                            "clip_text_and_logit_scale": text_params,
                            "head": head_params, "finetune_visual_tail": finetune_visual},
        "mac_parts": macs, "groups": groups,
    }
    output = RESULTS / "cost_table.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                      encoding="utf-8", newline="\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
