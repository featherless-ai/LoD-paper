#!/usr/bin/env python3
"""Compare aligned LoD videos with a dense reference using VBench encoders.

Official VBench consistency scores describe each video independently. This
script also compares corresponding frames, retaining tail statistics that a
single mean can hide. It intentionally uses VBench's DINO and CLIP models and
preprocessing, while batching inference to keep long-video evaluation quick.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

import clip
import decord
import numpy as np
import torch
import torch.nn.functional as F
from vbench.utils import clip_transform, dino_transform, init_submodules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument(
        "--candidate", required=True, action="append", type=Path,
        help="Candidate video; repeat for multiple LoD variants.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--sample-fps", type=float, default=8.0,
        help="Aligned samples per second; use 0 to evaluate every reference frame.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worst-count", type=int, default=10)
    return parser.parse_args()


def video_info(path: Path) -> dict[str, float | int | str]:
    vr = decord.VideoReader(str(path), num_threads=2)
    fps = float(vr.get_avg_fps())
    return {
        "path": str(path.resolve()),
        "frames": len(vr),
        "fps": fps,
        "duration_seconds": len(vr) / fps,
        "width": int(vr[0].shape[1]),
        "height": int(vr[0].shape[0]),
    }


def sample_times(infos: list[dict], sample_fps: float) -> np.ndarray:
    duration = min(float(info["duration_seconds"]) for info in infos)
    if sample_fps > 0:
        count = max(1, int(math.floor(duration * sample_fps)))
        return np.arange(count, dtype=np.float64) / sample_fps
    ref = infos[0]
    count = int(math.floor(duration * float(ref["fps"])))
    return np.arange(count, dtype=np.float64) / float(ref["fps"])


def frame_indices(info: dict, times: np.ndarray) -> np.ndarray:
    indices = np.rint(times * float(info["fps"])).astype(np.int64)
    return np.clip(indices, 0, int(info["frames"]) - 1)


@torch.inference_mode()
def embed_video(
    path: Path,
    indices: np.ndarray,
    transform: Callable[[torch.Tensor], torch.Tensor],
    encode: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(str(path), num_threads=2)
    features: list[torch.Tensor] = []
    for begin in range(0, len(indices), batch_size):
        batch_indices = indices[begin : begin + batch_size]
        frames = torch.from_numpy(vr.get_batch(batch_indices).asnumpy())
        frames = frames.permute(0, 3, 1, 2)
        images = transform(frames).to(device, non_blocking=True)
        encoded = encode(images)
        features.append(F.normalize(encoded.float(), dim=-1).cpu())
    return torch.cat(features)


def self_consistency(features: torch.Tensor) -> dict[str, float]:
    if len(features) < 2:
        return {"vbench_style_mean": 1.0, "adjacent_mean": 1.0, "first_mean": 1.0}
    adjacent = (features[1:] * features[:-1]).sum(-1).clamp_min(0)
    first = (features[1:] * features[0]).sum(-1).clamp_min(0)
    return {
        "vbench_style_mean": float(((adjacent + first) * 0.5).mean()),
        "adjacent_mean": float(adjacent.mean()),
        "first_mean": float(first.mean()),
    }


def similarity_summary(
    similarity: torch.Tensor,
    times: np.ndarray,
    worst_count: int,
) -> dict[str, object]:
    values = similarity.numpy()
    order = np.argsort(values)[: min(worst_count, len(values))]
    tail_count = max(1, int(math.ceil(0.1 * len(values))))
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "minimum": float(values.min()),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p10": float(np.quantile(values, 0.10)),
        "worst_10_percent_mean": float(np.sort(values)[:tail_count].mean()),
        "worst_samples": [
            {
                "sample_index": int(index),
                "time_seconds": float(times[index]),
                "similarity": float(values[index]),
            }
            for index in order
        ],
    }


def main() -> None:
    args = parse_args()
    paths = [args.reference, *args.candidate]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing video(s): {', '.join(missing)}")
    if args.batch_size < 1 or args.sample_fps < 0:
        raise SystemExit("--batch-size must be positive and --sample-fps nonnegative")

    started = time.perf_counter()
    device = torch.device(args.device)
    infos = [video_info(path) for path in paths]
    times = sample_times(infos, args.sample_fps)
    indices = [frame_indices(info, times) for info in infos]

    submodules = init_submodules(
        ["subject_consistency", "background_consistency"], local=True
    )
    dino_config = dict(submodules["subject_consistency"])
    dino_config.pop("read_frame", None)
    dino = torch.hub.load(**dino_config).eval().to(device)

    clip_path, _ = submodules["background_consistency"]
    clip_model, _ = clip.load(clip_path, device=device)
    clip_model.eval()

    dino_features: list[torch.Tensor] = []
    clip_features: list[torch.Tensor] = []
    for path, path_indices in zip(paths, indices):
        dino_features.append(
            embed_video(
                path, path_indices, dino_transform(224), dino,
                device, args.batch_size,
            )
        )
        clip_features.append(
            embed_video(
                path, path_indices, clip_transform(224),
                clip_model.encode_image, device, args.batch_size,
            )
        )

    report: dict[str, object] = {
        "reference": infos[0],
        "models": {
            "dino_subject": {
                "identity": "DINO ViT-B/16 (dino_vitb16)",
                "checkpoint": "dino_vitbase16_pretrain.pth",
                "preprocessing": (
                    "VBench dino_transform(224): aspect-preserving Resize(224), "
                    "antialias=False, RGB/255, ImageNet normalization"
                ),
            },
            "clip_background": {
                "identity": "OpenAI CLIP ViT-B/32",
                "checkpoint": "ViT-B-32.pt",
                "preprocessing": (
                    "VBench clip_transform(224): bicubic Resize(224), "
                    "CenterCrop(224), antialias=False, RGB/255, CLIP normalization"
                ),
            },
        },
        "sampling": {
            "requested_fps": args.sample_fps,
            "samples": len(times),
            "end_time_seconds": float(times[-1]) if len(times) else 0.0,
        },
        "reference_self_consistency": {
            "dino_subject": self_consistency(dino_features[0]),
            "clip_background": self_consistency(clip_features[0]),
        },
        "candidates": [],
    }
    candidates = report["candidates"]
    assert isinstance(candidates, list)
    for i, info in enumerate(infos[1:], start=1):
        dino_similarity = (dino_features[0] * dino_features[i]).sum(-1)
        clip_similarity = (clip_features[0] * clip_features[i]).sum(-1)
        candidates.append({
            "video": info,
            "self_consistency": {
                "dino_subject": self_consistency(dino_features[i]),
                "clip_background": self_consistency(clip_features[i]),
            },
            "dense_reference_similarity": {
                "dino_subject": similarity_summary(
                    dino_similarity, times, args.worst_count
                ),
                "clip_background": similarity_summary(
                    clip_similarity, times, args.worst_count
                ),
            },
        })

    report["wall_seconds"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
