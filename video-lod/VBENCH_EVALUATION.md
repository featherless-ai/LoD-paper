# Video evaluation

This repository uses a compact subset of [VBench](https://github.com/Vchitect/VBench)
for technical comparisons between dense-attention and Video LoD renders. VBench is
installed into a separate `uv` environment so its old dependency pins do not alter
the ComfyUI environment.

## Install

```bash
scripts/setup_vbench_uv.sh
```

The setup pins the tested VBench revision and uses Python 3.10 because VBench pins
`tokenizers==0.13.3`, which has no Python 3.12 wheel. By default the checkout is
`~/work/VBench`, the environment is `~/.venvs/video-lod-vbench`, and model weights
are cached under `~/.cache/vbench`. These locations can be changed with
`VIDEO_LOD_VBENCH_ROOT`, `VIDEO_LOD_VBENCH_ENV`, and `VBENCH_CACHE_DIR`.

## Official per-video scores

Put the videos being compared in one directory, then run:

```bash
cd ~/work/VBench
~/.venvs/video-lod-vbench/bin/python evaluate.py \
  --videos_path /path/to/video-directory \
  --dimension subject_consistency background_consistency \
    motion_smoothness aesthetic_quality imaging_quality \
  --mode custom_input \
  --load_ckpt_from_local True \
  --output_path /path/to/results
```

The first run downloads the required weights. `subject_consistency` uses DINO,
`background_consistency` uses CLIP, and `motion_smoothness` uses AMT. Aesthetic
and imaging quality use VBench's CLIP aesthetic predictor and MUSIQ model.

These scores describe each video independently. Subject and background consistency
can increase when a video is too static, so they must not be read as fidelity to a
dense-attention reference.

## Aligned dense-reference comparison

For videos generated from the same prompt, seed, resolution, frame count, and
sampler settings, run:

```bash
~/.venvs/video-lod-vbench/bin/python scripts/evaluate_vbench_pair.py \
  --reference outputs/dense.mp4 \
  --candidate outputs/lod_c16.mp4 \
  --candidate outputs/lod_c64.mp4 \
  --sample-fps 8 \
  --output reports/vbench/pair.json
```

This reports frame-aligned DINO and CLIP similarity to dense attention. Alongside
the mean it records the minimum, lower percentiles, the mean of the worst 10%, and
the timestamps of the worst samples. Those tail measurements are intended to expose
brief layout failures and morphing that disappear in an average. Use
`--sample-fps 0` to compare every frame.

VBench scores are diagnostic measurements, not a replacement for visual review.
FVD and JEDi require distributions of many generated samples; they are not reliable
for deciding between individual paired renders.
