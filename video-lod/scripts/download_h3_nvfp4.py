"""Download and verify the MiniMax H3 checkpoints used by Video LoD."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('VIDEO_LOD_COMFY_DIR', ROOT.parent / 'ComfyUI')) / 'models'
FILES = [
    (
        "DmitryDB/MiniMax-H3-ComfyUI-Quants",
        "06aba4816457400d1dcb12ffd77e37499c8116b1",
        "FL2VA/MiniMax-H3_FL2VA-NVFP4.safetensors",
        MODELS / "diffusion_models",
        "1519c19084ba0387a5f5c3983fcf32aee5923045de1ef4e44c04ca2e2ba486e5",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "a98869194787969724c7425d95d0ed73ce9202af",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        MODELS,
        "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "a98869194787969724c7425d95d0ed73ce9202af",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        MODELS,
        "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "a98869194787969724c7425d95d0ed73ce9202af",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        MODELS,
        "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
    ),
]


def download(item):
    repo, revision, name, destination, expected = item
    print(f"Downloading {repo}/{name}", flush=True)
    path = Path(hf_hub_download(repo, name, revision=revision, local_dir=destination))
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: {path}")
    print(f"Verified {path} ({path.stat().st_size / 2**30:.2f} GiB)", flush=True)
    return dict(repo=repo, revision=revision, filename=name, path=str(path), sha256=actual)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-text-encoder',action='store_true',help='Reuse saved conditioning; download only the denoiser and VAEs')
    args=parser.parse_args()
    files=[item for item in FILES if not (args.skip_text_encoder and item[2].startswith('text_encoders/'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        manifest = list(pool.map(download, files))
    target = ROOT / "outputs"
    target.mkdir(parents=True, exist_ok=True)
    (target / "downloads.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("All H3 checkpoints downloaded and verified.", flush=True)
