"""Encode, sample, and decode MiniMax H3 video with Video LoD.

Run each stage in a separate process so the text encoder and VAEs do not
occupy VRAM while the diffusion transformer runs. Uses ComfyUI's installed H3
implementation and the repository's model-scoped attention adapter.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get('VIDEO_LOD_COMFY_DIR', ROOT.parent / 'ComfyUI')).resolve()
KERNELS = ROOT / 'kernels'

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage', choices=('encode', 'sample', 'decode'))
parser.add_argument('--prompt-file', type=Path, default=ROOT / 'prompts/starship_bridge.txt')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs')
parser.add_argument('--model-file', default='FL2VA/MiniMax-H3_FL2VA-NVFP4.safetensors')
parser.add_argument('--precision', choices=('fp8', 'bf16', 'int8'), default='fp8')
parser.add_argument('--coefficient', type=float, default=16.)
parser.add_argument('--allocator', choices=('threshold', 'sort'), default='threshold',
                    help='Remote-page allocator (default: per-head threshold routing)')
parser.add_argument('--dense', action='store_true',
                    help='Use the stock BF16 full-attention path as a reference')
parser.add_argument('--sol-tau', type=float,
                    help='Use the pinned native BF16 Sol baseline at this tau')
parser.add_argument('--sol-density-step', type=int,
                    help='Trace Sol routes on this one-based step (calibration only)')
parser.add_argument('--sol-density-taus', type=float, nargs='*', default=(),
                    help='Additional taus to replay on --sol-density-step')
parser.add_argument('--measure-pairs', action='store_true',
                    help='Accumulate exact run-wide LoD pair counts (changes timing)')
parser.add_argument('--promotion-ramp', type=float, nargs=2, metavar=('START', 'END'),
                    help='Linearly scale remote dense promotions above the mandatory coarse floor')
parser.add_argument('--promotion-frontload', type=float, nargs=2,
                    metavar=('STEPS', 'FACTOR'),
                    help='Use FACTOR for the first STEPS, then a constant factor that makes the mean 1')
parser.add_argument('--width', type=int, default=512)
parser.add_argument('--height', type=int, default=384)
parser.add_argument('--frames', type=int, default=107)
parser.add_argument('--steps', type=int, default=20)
parser.add_argument('--seed', type=int, default=12345)
parser.add_argument('--stop-after', type=int, help='Short sampling smoke test')
parser.add_argument('--allow-offload', action='store_true')
parser.add_argument('--offload-workspace-gib', type=float, default=8.)
parser.add_argument('--print-config', action='store_true')
args = parser.parse_args()
if not COMFY.is_dir():
    parser.error(f'ComfyUI directory not found: {COMFY}; set VIDEO_LOD_COMFY_DIR')
if (args.width < 64 or args.height < 64 or args.frames < 1 or args.steps < 1
        or args.width % 64 or args.height % 64):
    parser.error('Width and height must be multiples of 64; use positive frames and steps')
if not math.isfinite(args.coefficient) or not 0 <= args.coefficient <= 1024:
    parser.error('Coefficient must be finite and in [0,1024]')
if args.dense and args.precision != 'bf16':
    parser.error('--dense requires --precision bf16')
if args.sol_tau is not None and args.precision != 'bf16':
    parser.error('--sol-tau requires --precision bf16')
if args.sol_tau is not None and args.dense:
    parser.error('--sol-tau and --dense are mutually exclusive')
if args.sol_tau is not None and (not math.isfinite(args.sol_tau)
                                 or args.sol_tau < 0):
    parser.error('--sol-tau must be finite and nonnegative')
if args.sol_density_step is not None and args.sol_tau is None:
    parser.error('--sol-density-step requires --sol-tau')
if args.sol_density_step is not None and not 1 <= args.sol_density_step <= args.steps:
    parser.error('--sol-density-step must be between one and --steps')
if args.sol_density_taus and args.sol_density_step is None:
    parser.error('--sol-density-taus requires --sol-density-step')
if any(not math.isfinite(x) or x < 0 for x in args.sol_density_taus):
    parser.error('--sol-density-taus values must be finite and nonnegative')
if args.measure_pairs and (args.dense or args.sol_tau is not None):
    parser.error('--measure-pairs applies only to Video LoD')
if args.dense and (args.promotion_ramp is not None
                   or args.promotion_frontload is not None):
    parser.error('Dense attention cannot be combined with promotion schedules')
if args.sol_tau is not None and (args.promotion_ramp is not None
                                 or args.promotion_frontload is not None):
    parser.error('Sol attention cannot be combined with LoD promotion schedules')
if args.promotion_ramp is not None and any(
        not math.isfinite(x) or x < 0 for x in args.promotion_ramp):
    parser.error('Promotion-ramp endpoints must be finite and nonnegative')
if args.promotion_ramp is not None and args.promotion_frontload is not None:
    parser.error('Use only one of --promotion-ramp and --promotion-frontload')
if args.promotion_frontload is not None:
    head_steps, head_factor = args.promotion_frontload
    if (not math.isfinite(head_steps) or not head_steps.is_integer()
            or not 1 <= head_steps < args.steps):
        parser.error('Promotion-frontload STEPS must be an integer in [1, --steps)')
    if not math.isfinite(head_factor) or head_factor < 0:
        parser.error('Promotion-frontload FACTOR must be finite and nonnegative')
    tail_factor = (args.steps - int(head_steps) * head_factor) / (args.steps - int(head_steps))
    if tail_factor < 0:
        parser.error('Promotion-frontload FACTOR is too large to retain a nonnegative tail')
if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
    parser.error('--stop-after must be between one and --steps')
if not args.prompt_file.is_file():
    parser.error(f'Prompt file not found: {args.prompt_file}')

prompt = args.prompt_file.read_text(encoding='utf-8').strip()
prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
if args.promotion_frontload is not None:
    head_steps, head_factor = args.promotion_frontload
    head_steps = int(head_steps)
    tail_factor = (args.steps - head_steps * head_factor) / (args.steps - head_steps)
    promotion_schedule = [head_factor] * head_steps + [tail_factor] * (args.steps - head_steps)
elif args.promotion_ramp is None:
    promotion_schedule = [1.] * args.steps
else:
    start, end = args.promotion_ramp
    promotion_schedule = ([start] if args.steps == 1 else
        [start + (end - start) * step / (args.steps - 1)
         for step in range(args.steps)])
settings = dict(precision=args.precision, dense=args.dense,
    sol_tau=args.sol_tau, sol_density_step=args.sol_density_step,
    sol_density_taus=args.sol_density_taus,
    coefficient=None if args.dense or args.sol_tau is not None else args.coefficient,
    allocator=None if args.dense or args.sol_tau is not None else args.allocator,
    measure_pairs=args.measure_pairs,
    promotion_ramp=args.promotion_ramp, promotion_frontload=args.promotion_frontload,
    width=args.width, height=args.height, frames=args.frames, steps=args.steps,
    seed=args.seed, model_file=args.model_file,
    sampler='res_multistep', schedule='simple', guidance_scale=1.0,
    output_fps=24, first_block_cache=False,
    allow_offload=args.allow_offload, offload_workspace_gib=args.offload_workspace_gib,
    stop_after=args.stop_after, prompt_sha256=prompt_hash)
tag = f'{args.width}x{args.height}_{args.frames}f_{hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]}'
outdir = args.output_dir.resolve()
condition_path = outdir / f'conditioning_{prompt_hash[:12]}.pt'
latents_path = outdir / f'latents_{tag}.pt'
video_path = outdir / f'h3_video_lod_{tag}.mp4'
report_path = outdir / f'{args.stage}_{tag}.json'
if args.print_config:
    print(json.dumps(dict(settings=settings, tag=tag, output_dir=str(outdir),
        conditioning=str(condition_path), latents=str(latents_path), video=str(video_path)), indent=2))
    raise SystemExit(0)
outdir.mkdir(parents=True, exist_ok=True)
if args.stage != 'encode' and not condition_path.is_file():
    parser.error(f'No saved conditioning for this prompt: {condition_path}; run encode first')

sys.path.insert(0, str(KERNELS))
sys.path.insert(0, str(COMFY))
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0], '--use-pytorch-cross-attention', '--reserve-vram', '0.8']
if not args.allow_offload:
    sys.argv.append('--disable-pinned-memory')
if args.stage == 'sample':
    sys.argv.append('--disable-dynamic-vram')

logging.basicConfig(level=logging.INFO, format='%(message)s')
import torch
import nodes
import comfy.model_management as mm
import comfy.sample
import comfy.sd
from comfy_extras.nodes_minimax_h3 import _empty_av_latent

started = time.monotonic()
report = dict(stage=args.stage, settings=settings, prompt=prompt,
              conditioning_path=str(condition_path), events=[])


def record(event, **data):
    row = dict(event=event, elapsed_s=round(time.monotonic() - started, 3), **data)
    report['events'].append(row)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(row), flush=True)


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def encode():
    clip, = nodes.CLIPLoader().load_clip('qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', type='minimax')
    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    torch.save(cpu_copy(conditioning), condition_path)
    record('conditioning_saved', path=str(condition_path),
           sha256=hashlib.sha256(condition_path.read_bytes()).hexdigest(),
           shape=list(conditioning[0][0].shape))


def sample():
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
    from lodx_dit.sta_audio import make_av_geometry, with_text_queries
    from lodx_dit.budget import coefficient_budget

    latent, actual_frames = _empty_av_latent(args.width, args.height, args.frames)
    video, audio = latent['samples'].unbind()
    grid = (video.shape[2], (video.shape[3] + 1) // 2, (video.shape[4] + 1) // 2)
    conditioning = torch.load(condition_path, map_location='cpu', weights_only=True)
    text = conditioning[0][0].shape[1]
    if args.dense or args.sol_tau is not None:
        tokens = text + 2 * audio.shape[-1] + math.prod(grid)
        budget = dict(tokens=tokens, target_pairs=tokens * tokens, percent=100.)
        coefficient_schedule = [None] * args.steps
        record('geometry', grid=grid, actual_frames=actual_frames,
               requested_frames=args.frames,
               video_latent_shape=list(video.shape),
               audio_latent_shape=list(audio.shape),
               video_tokens=math.prod(grid), audio_tokens=2 * audio.shape[-1],
               text_tokens=text, budget=budget, dense_attention=args.dense,
               sol_attention=args.sol_tau is not None,
               first_block_cache=False)
    else:
        video_edges = [0.]
        for token in range(grid[0]):
            video_edges.append(video_edges[-1]
                               + FRAME_RESCALE * FRAME_PER_TOKEN[token % 5])
        check_geo = with_text_queries(make_av_geometry(
            grid, text, audio.shape[-1], video_edges=video_edges,
            audio_origin=0., device='cpu'))
        budget = coefficient_budget(check_geo, args.coefficient)
        coefficient_schedule = [args.coefficient * factor
                                for factor in promotion_schedule]
        schedule_budgets = [coefficient_budget(check_geo, coefficient)
                            for coefficient in coefficient_schedule]
        record('geometry', grid=grid, actual_frames=actual_frames,
               requested_frames=args.frames,
               video_latent_shape=list(video.shape),
               audio_latent_shape=list(audio.shape),
               video_tokens=math.prod(grid), audio_tokens=2 * audio.shape[-1],
               text_tokens=text, budget=budget,
               promotion_schedule=promotion_schedule,
               coefficient_schedule=coefficient_schedule,
               scheduled_mean_target_pairs=sum(x['target_pairs'] for x in schedule_budgets)
                                           / len(schedule_budgets),
               scheduled_mean_percent=sum(x['percent'] for x in schedule_budgets)
                                      / len(schedule_budgets))
        del check_geo

    path = COMFY / 'models/diffusion_models' / args.model_file
    model = comfy.sd.load_diffusion_model(str(path), disable_dynamic=True)
    if args.dense:
        read = None
    elif args.sol_tau is not None:
        from h3_sol_attention import H3SolAttention

        read = H3SolAttention(model, args.sol_tau,
            density_step=args.sol_density_step,
            density_taus=args.sol_density_taus)
        model.set_model_optimized_attention(read)
    else:
        from lodx_dit.comfy_patch import patch_h3_lod

        model, read = patch_h3_lod(model, precision=args.precision,
                                  coefficient=coefficient_schedule[0],
                                  allocator=args.allocator,
                                  measure_pairs=args.measure_pairs)
    if args.allow_offload:
        workspace = int(args.offload_workspace_gib * 2**30)
        original = model.model.memory_required
        model.model.memory_required = lambda *a, **kw: max(workspace, original(*a, **kw))
        mm.load_models_gpu([model], memory_required=workspace,
                           minimum_memory_required=workspace)
    else:
        mm.load_models_gpu([model], force_full_load=True)
        if model.is_dynamic() or model.model.model_lowvram or model.loaded_size() != model.model_size():
            raise RuntimeError('Diffusion transformer is not fully GPU resident')
    record('transformer_loaded', weight_gib=model.loaded_size() / 2**30,
           total_weight_gib=model.model_size() / 2**30)

    noise = comfy.sample.prepare_noise(latent['samples'], args.seed)
    previous = time.monotonic()

    def callback(step, x0, _x, total_steps):
        nonlocal previous
        torch.cuda.synchronize()
        now = time.monotonic()
        if args.sol_tau is not None:
            read.finish_step(step)
        finite = all(bool(torch.isfinite(t).all()) for t in
                     (x0.unbind() if x0.is_nested else [x0]))
        record('step', step=step + 1, total_steps=total_steps,
               seconds=now - previous, finite=finite,
               coefficient=coefficient_schedule[step])
        previous = now
        if not finite:
            raise RuntimeError('Nonfinite denoiser output')
        if not args.dense and args.sol_tau is None \
                and step + 1 < len(coefficient_schedule):
            read.coefficient = coefficient_schedule[step + 1]

    output = comfy.sample.sample(model, noise, args.steps, 1.0,
        'res_multistep', 'simple', conditioning, conditioning, latent['samples'],
        last_step=args.stop_after, callback=callback, disable_pbar=True, seed=args.seed)
    sampled_steps = args.stop_after or args.steps
    if args.dense:
        calls = dict(precision='bf16', implementation='stock dense attention',
                     calls=dict(dense=50 * sampled_steps), budget=budget,
                     first_block_cache=False)
    elif args.sol_tau is not None:
        calls = read.statistics()
        if calls['calls'].get('sol_bf16', 0) != 50 * sampled_steps:
            raise RuntimeError(
                f'Expected {50 * sampled_steps} Sol reads; got {calls["calls"]}')
        read.close()
    else:
        calls = read.statistics()
        if calls['calls'].get(args.precision, 0) != 50 * sampled_steps:
            raise RuntimeError(
                f'Expected {50 * sampled_steps} Video LoD reads; got {calls["calls"]}')
    if not args.dense and args.sol_tau is None:
        calls['coefficient'] = args.coefficient
        calls['promotion_schedule'] = promotion_schedule[:sampled_steps]
        calls['coefficient_schedule'] = coefficient_schedule[:sampled_steps]
    record('attention', **calls)
    generated_video, generated_audio = output.unbind()
    torch.save(dict(video=generated_video.cpu(), audio=generated_audio.cpu(),
                    frame_count=actual_frames), latents_path)
    record('latents_saved', path=str(latents_path))


def decode():
    from comfy_api.latest._input_impl.video_types import VideoFromComponents
    from comfy_api.latest._util import VideoComponents, VideoContainer, VideoCodec
    from comfy_extras.nodes_audio import vae_decode_audio

    latents = torch.load(latents_path, map_location='cpu', weights_only=True)
    video_vae, = nodes.VAELoader().load_vae('minimax_h3_video_vae_fp16.safetensors')
    images, = nodes.VAEDecodeTiled().decode(video_vae, {'samples': latents['video']},
        tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
    record('video_decoded', shape=list(images.shape), finite=bool(torch.isfinite(images).all()))
    mm.unload_all_models()
    del video_vae
    mm.soft_empty_cache()
    audio_vae, = nodes.VAELoader().load_vae('minimax_h3_audio_vae_fp32.safetensors')
    audio = vae_decode_audio(audio_vae, {'samples': latents['audio']})
    record('audio_decoded', shape=list(audio['waveform'].shape),
           finite=bool(torch.isfinite(audio['waveform']).all()))
    video = VideoFromComponents(VideoComponents(images=images, audio=audio,
                                frame_rate=Fraction(24)), bit_depth=8)
    video.save_to(str(video_path), format=VideoContainer.MP4, codec=VideoCodec.H264)
    record('video_saved', path=str(video_path))


try:
    with torch.inference_mode():
        {'encode': encode, 'sample': sample, 'decode': decode}[args.stage]()
    report['status'] = 'passed'
except Exception:
    report['status'] = 'failed'
    report['traceback'] = traceback.format_exc()
    record('failed', error=report['traceback'])
    raise
finally:
    report['elapsed_s'] = time.monotonic() - started
    report_path.write_text(json.dumps(report, indent=2) + '\n')
