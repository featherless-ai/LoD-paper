# Video LoD for MiniMax H3

This is the paper-release implementation of Video Level of Detail (LoD) attention for MiniMax H3 FL2VA. It runs the H3 denoiser through ComfyUI and replaces its audio/video self-attention with a fixed local window, similarity-routed exact pages, and coarse coverage of the remaining pages. The model weights remain NVFP4. The attention reader supports **BF16, FP8, and INT8**; FP8 is the default.

The release route uses aligned 4×4×4 video token pages (64 keys), 64-query blocks, a 3×3×3 exact video neighborhood (STA3), and one coarse K/V centroid for every unpromoted page. Audio queries exactly read their previous/current/next audio pages plus all spatial video pages in the overlapping video time page and its neighbors; video queries use the reciprocal temporal audio window. The final, potentially partial audio page is fully connected to video in both directions. Text queries attend all keys exactly. Full same-timestep spatial promotion is disabled.

Remote audio and video pages are ranked with one averaged query and one length-corrected key centroid per page, with page-level value variance as an additional priority signal. A deterministic fixed-budget allocator promotes the highest-ranked remote pages. The final reader uses either all original keys for a promoted page or that page's single length-corrected K/V centroid for a closed page.

The FP8 and INT8 readers use separate per-head, per-channel V scales for exact text, exact audio, exact video, coarse audio, and coarse video values. The reader converts its running output between those five scale domains while preserving one online softmax.

## Tested environment

- Linux, NVIDIA RTX PRO 6000 Blackwell (SM120), CUDA 13, Python 3.12, PyTorch 2.14.0+cu130, CuTe DSL 4.7.1.
- ComfyUI commit `1d48d9cf7bcecb6022a87b3cb13e0fb435bf9b8a` (the H3 implementation and model API used by this release).
- The pinned Python environment is in `requirements-rtx6000.txt`. Other GPU/CUDA versions may need updated build flags or dependencies. A 16 GB 5080 needs `--allow-offload` for the H3 denoiser.

Install ComfyUI alongside this repository, then install its Python dependencies with `uv`:

```bash
sudo apt-get install -y python3.12-dev ffmpeg
# From the parent directory of video-lod:
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
git checkout 1d48d9cf7bcecb6022a87b3cb13e0fb435bf9b8a
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu130 -r ../video-lod/requirements-rtx6000.txt
cd ../video-lod
../ComfyUI/.venv/bin/python scripts/download_h3_nvfp4.py
```

The downloader pins and verifies the NVFP4 H3 denoiser, Qwen3-VL text encoder, video VAE, and audio VAE. It writes them into `../ComfyUI/models/`. The weights are not part of this repository. Set `VIDEO_LOD_COMFY_DIR=/path/to/ComfyUI` if your directory layout differs.

## Generate a video

The CLI runs encoding, denoising, and decoding in separate processes so the text encoder and VAEs do not occupy VRAM during denoising. Run the same generation flags for `sample` and `decode`; they identify the saved latent. The default prompt is `prompts/starship_bridge.txt`.

```bash
PY=../ComfyUI/.venv/bin/python
$PY scripts/run_h3_video_lod.py encode
$PY scripts/run_h3_video_lod.py sample --width 512 --height 384 --frames 107 \
  --steps 20 --seed 12345 --precision fp8 --coefficient 16
$PY scripts/run_h3_video_lod.py decode --width 512 --height 384 --frames 107 \
  --steps 20 --seed 12345 --precision fp8 --coefficient 16
```

The MP4 and per-stage JSON reports go to `outputs/`. Use `--prompt-file` for your own prompt. To run BF16 or INT8, change `--precision` in both the sample and decode commands. The `--print-config` flag shows resolved paths and settings without loading models. For a quick kernel test, add `--stop-after 1` to sample. Set `VIDEO_LOD_STATS=1` to print the first routed layer's measured exact and coarse pair counts.

The default `--allocator threshold` estimates one score cutoff per attention
head from 4,096 optional pairs and carries any realized budget error into later
layers. It retains the established score arithmetic while using one in-place
score matrix and parallel page-list construction. Use `--allocator sort` to
assign the same remote-page allowance to every query block instead.

`--coefficient c` promotes `floor(c sqrt(N_AV) / 63)` remote pages per audio/video query block, where `N_AV` is the audio/video token count and replacing a page's coarse centroid with its 64 leaves adds 63 query-key pairs. This makes optional exact-detail work approximately `c N_AV^1.5`. Full text attention, mandatory local exact attention, and the one-centroid-per-closed-page coverage floor are unconditional. At `c=0`, remote pages still receive coarse reads. Because routing examines remote pages and the coarse reader retains one centroid per closed page, the complete method is sparse but is not asymptotically `O(N^1.5)`.

For a 5080 or other limited-memory GPU, add `--allow-offload` to `sample`. The runner otherwise requires the denoiser to remain fully on the GPU. Video width and height must be multiples of 64, and the resulting H3 temporal/spatial token grid must be divisible by four for the 4×4×4 pages.

## ComfyUI node

Link `kernels/` as a ComfyUI custom node and restart ComfyUI:

```bash
ln -s "$(pwd)/kernels" ../ComfyUI/custom_nodes/video_lod
```

Insert **MiniMax H3 Video LoD** between the MiniMax H3 diffusion model loader and the sampler. Its controls are precision and coefficient. The node applies the same attention route as the CLI; the rest of the H3 workflow uses standard ComfyUI nodes.
