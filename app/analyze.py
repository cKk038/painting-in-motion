"""Experimental automatic painted-scroll analysis. Not a realtime renderer.

CLIPSeg and Grounding DINO run in separate subprocesses, releasing CUDA memory
between stages. Model quality on ancient paintings MUST be inspected.
"""

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from map_utils import build_maps, find_spawn, nms, scale_at, starts

MODELS = {"road": "CIDAS/clipseg-rd64-refined", "objects": "IDEA-Research/grounding-dino-tiny"}
# Positive and negative prompts compete. These scores are NOT calibrated probabilities.
PROMPTS = [
    "a road or street in a Chinese landscape painting",
    "a dirt path where people walk",
    "water, river or lake",
    "roofs and buildings",
    "trees and vegetation",
]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def load_stage_model(stage, store, device):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import (
        AutoConfig,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        CLIPSegForImageSegmentation,
    )

    lockfile = store / "model_revisions.json"
    if not lockfile.exists():
        raise RuntimeError("Run fetch_models.py first; analysis never downloads models implicitly")
    rev = json.loads(lockfile.read_text())[stage]["revision"]
    path = snapshot_download(
        MODELS[stage], revision=rev, cache_dir=str(store), local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    cls = CLIPSegForImageSegmentation if stage == "road" else AutoModelForZeroShotObjectDetection
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if stage == "objects":
        config.disable_custom_kernels = True
    if (Path(path) / "model.safetensors").is_file():
        model = cls.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True
        )
    else:
        # Older official checkpoints may only have a bin file. Never unpickle
        # arbitrary Python objects or silently fall back to weights_only=False.
        state = torch.load(Path(path) / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model = cls(config) if stage == "road" else cls.from_config(config)
        model.load_state_dict(state, strict=True)
        del state
    model.eval().to(device)
    return processor, model, rev


def worker(args):
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the existing NVIDIA Python environment")
    if args.device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if free < 2 * 2**30:
            raise RuntimeError(
                "Less than 2 GiB CUDA memory available; stop the interactive program first"
            )
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    image = Image.open(args.output / "scene.jpg").convert("RGB")
    w, h = image.size
    processor, model, revision = load_stage_model(args.stage, args.models, args.device)
    tiles = [(x, y) for y in starts(h) for x in starts(w)]
    if args.stage == "road":
        positive = np.zeros((h, w), np.float32)
        negative = np.zeros((h, w), np.float32)
        weights = np.zeros((h, w), np.float32)
    else:
        records = []
    with torch.inference_mode():
        for i, (x, y) in enumerate(tiles):
            tile = image.crop((x, y, min(x + 768, w), min(y + 768, h)))
            tw, th = tile.size
            if args.stage == "road":
                maps = []
                for prompt in PROMPTS:
                    inputs = processor(
                        text=[prompt], images=[tile], padding=True, return_tensors="pt"
                    ).to(args.device)
                    out = model(**inputs)
                    score = out.logits.sigmoid().float().cpu().numpy().squeeze()
                    maps.append(cv2.resize(score, (tw, th), interpolation=cv2.INTER_LINEAR))
                    del inputs, out
                # Average overlap with nonzero edge weights to avoid blank borders.
                wx = np.maximum(0.05, np.hanning(tw)).astype(np.float32)
                wy = np.maximum(0.05, np.hanning(th)).astype(np.float32)
                weight = wy[:, None] * wx[None, :]
                positive[y : y + th, x : x + tw] += np.maximum(maps[0], maps[1]) * weight
                negative[y : y + th, x : x + tw] += np.maximum.reduce(maps[2:]) * weight
                weights[y : y + th, x : x + tw] += weight
            else:
                # Explicit categories; no paid API and no remote image upload.
                text = "person. horse. ox. donkey. camel. cart. boat."
                inputs = processor(images=tile, text=text, return_tensors="pt").to(args.device)
                out = model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    out,
                    inputs.input_ids,
                    box_threshold=0.25,
                    text_threshold=0.25,
                    target_sizes=[(th, tw)],
                )[0]
                for box, score, label in zip(
                    result["boxes"].cpu().tolist(),
                    result["scores"].cpu().tolist(),
                    result["labels"],
                ):
                    x0, y0, x1, y1 = box
                    if x1 <= x0 or y1 <= y0:
                        continue
                    edge = x0 < 3 or y0 < 3 or x1 > tw - 3 or y1 > th - 3
                    records.append(
                        {
                            "box": [max(0, x + x0), max(0, y + y0), min(w, x + x1), min(h, y + y1)],
                            "score": float(score),
                            "label": label,
                            "kind": "person" if "person" in label else "obstacle",
                            "edge": edge,
                        }
                    )
                del inputs, out
            print(f"{args.stage}: tile {i + 1}/{len(tiles)}", flush=True)
    if args.stage == "road":
        np.savez_compressed(
            args.output / "semantic_scores.npz",
            road=positive / np.maximum(weights, 1e-6),
            negative=negative / np.maximum(weights, 1e-6),
        )
    else:
        write_json(args.output / "detections.json", nms(records))
    metrics = {
        "stage": args.stage,
        "seconds": time.monotonic() - start,
        "model_id": MODELS[args.stage],
        "revision": revision,
        "device": args.device,
        "tiles": len(tiles),
    }
    if args.device == "cuda":
        torch.cuda.synchronize()
        metrics["peak_torch_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        metrics["peak_torch_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    write_json(args.output / (args.stage + "_metrics.json"), metrics)
    del model, processor
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


def finish(outdir):
    scene = cv2.imread(str(outdir / "scene.jpg"))
    with np.load(outdir / "semantic_scores.npz", allow_pickle=False) as data:
        road, obs, free, samples, problems = build_maps(
            data["road"], data["negative"], json.loads((outdir / "detections.json").read_text())
        )
    spawn = find_spawn(free, obs, samples) if not problems else None
    if spawn is None:
        problems.append("NO_VALID_SPAWN")
    # Sparse height map: zero means unknown; no arbitrary fallback size.
    heights = np.zeros(((road.shape[0] + 15) // 16, (road.shape[1] + 15) // 16), np.float32)
    for gy in range(heights.shape[0]):
        for gx in range(heights.shape[1]):
            x, y = min(gx * 16, road.shape[1] - 1), min(gy * 16, road.shape[0] - 1)
            if free[y, x]:
                heights[gy, gx] = scale_at(x, y, samples) or 0
    np.savez_compressed(
        outdir / "maps.npz", road=road, obstacle=obs, foot_free=free, height_grid=heights
    )
    overlay = scene.copy()
    overlay[road > 0] = (0.65 * scene[road > 0] + 0.35 * np.array([70, 220, 50])).astype(np.uint8)
    overlay[obs > 0] = (0.5 * scene[obs > 0] + 0.5 * np.array([30, 30, 240])).astype(np.uint8)
    for x, y, height in samples:
        cv2.circle(overlay, (round(x), round(y)), 3, (255, 220, 0), -1)
    if spawn is not None:
        x, y, height = spawn
        cv2.rectangle(
            overlay,
            (int(x - height * 0.25), int(y - height)),
            (int(x + height * 0.25), int(y)),
            (255, 150, 0),
            2,
        )
    cv2.imwrite(str(outdir / "review.jpg"), overlay)
    result = {
        "schema": 1,
        "status": "REJECTED" if problems else "CANDIDATE_UNVALIDATED",
        "problems": sorted(set(problems)),
        "spawn": spawn,
        "scale_samples": samples,
        "road_fraction": float(road.mean()),
        "height_grid_step": 16,
        "scene_size": [road.shape[1], road.shape[0]],
        "note": "Automatic heuristic checks are not proof of semantic correctness. No live mode is enabled by this file.",
    }
    write_json(outdir / "scene_report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path)
    p.add_argument("--models", type=Path, default=Path(__file__).parent / "model_cache")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--stage", choices=["road", "objects"])
    p.add_argument("--whole", action="store_true")
    p.add_argument("--center", type=float, default=0.50)
    args = p.parse_args()
    if args.stage:
        if args.output is None:
            p.error("Worker needs --output")
        return worker(args)
    if args.image is None or not args.image.is_file():
        p.error("Provide an existing --image")
    if not 0 <= args.center <= 1:
        p.error("--center must be 0..1")
    if not (args.models / "model_revisions.json").is_file():
        p.error("Models are not ready. Run fetch_models.py first")
    outdir = args.output or (
        Path(__file__).parent / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    outdir.mkdir(parents=True, exist_ok=False)
    args.output = outdir.resolve()
    # Read image with a bounded pixel budget; the supplied scroll is ~96 MP.
    Image.MAX_IMAGE_PIXELS = 200_000_000
    with Image.open(args.image) as im:
        ow, oh = im.size
        if ow * oh > 200_000_000:
            raise ValueError("Image exceeds the 200 MP preprocessing budget")
        target_h = min(850, oh)
        target_w = max(1, round(ow * target_h / oh))
        im = im.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        width = target_w if args.whole else min(2048, target_w)
        x0 = int(round(args.center * (target_w - width)))
        crop = im.crop((x0, 0, x0 + width, target_h))
        crop.save(args.output / "scene.jpg", quality=95)
    write_json(
        args.output / "source.json",
        {
            "source": str(args.image.resolve()),
            "sha256": digest(args.image),
            "original_size": [ow, oh],
            "working_size": [target_w, target_h],
            "crop_origin": [x0, 0],
            "crop_size": [width, target_h],
            "whole": args.whole,
        },
    )
    try:
        for stage in ("road", "objects"):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                stage,
                "--models",
                str(args.models.resolve()),
                "--output",
                str(args.output),
                "--device",
                args.device,
            ]
            subprocess.run(command, check=True)
        finish(args.output)
    except Exception as exc:
        write_json(args.output / "failure.json", {"error": str(exc), "live_enabled": False})
        raise
    print("Outputs:", args.output, flush=True)


if __name__ == "__main__":
    main()
