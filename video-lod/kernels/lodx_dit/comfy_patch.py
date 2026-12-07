"""MiniMax H3 adapter for the paper-release Video LoD readers."""

from collections import Counter

import torch

from comfy.ldm.minimax.model import MiniMaxH3Model, FRAME_PER_TOKEN, FRAME_RESCALE
from comfy.ldm.modules.attention import optimized_attention
from comfy_api.latest import ComfyExtension, io

from .sta_audio import make_av_geometry, with_text_queries


class H3LoDRead:
    """Full text, mandatory local AV attention, and routed remote reads."""

    def __init__(self, precision='fp8', coefficient=16., allocator='threshold',
                 layers=50, measure_pairs=False):
        if precision not in ('bf16', 'fp8', 'int8'):
            raise ValueError('precision must be bf16, fp8, or int8')
        if not 0 <= coefficient <= 1024:
            raise ValueError('Coefficient must be in [0, 1024]')
        self.precision = precision
        self.coefficient = float(coefficient)
        if allocator not in ('sort', 'threshold'):
            raise ValueError('allocator must be sort or threshold')
        self.allocator = allocator
        self.layers = int(layers)
        self.measure_pairs = bool(measure_pairs)
        self.geometries = {}
        self.allocator_states = {}
        self.pair_counters = {}
        self.calls = Counter()
        self.layouts = {}

    def _geometry(self, layout, device):
        _, t, h, w, audio_t = layout.signature
        grid = (t, h // 2, w // 2)
        audio_start, audio_end, audio_kind = layout.segments[-2]
        video_start, video_end, video_kind = layout.segments[-1]
        if (audio_kind != 'audio' or video_kind != 'video' or audio_end != video_start
                or audio_end - audio_start != 2 * audio_t
                or video_end - video_start != t * (h // 2) * (w // 2)):
            raise ValueError('Expected H3 text, channel-major target audio, then target video')
        video_edges = (layout.position_ids[video_start:video_end, 0]
                       .reshape(t, -1)[:, 0].tolist())
        video_edges.append(video_edges[-1]
                           + FRAME_RESCALE * FRAME_PER_TOKEN[(t - 1) % 5])
        audio_origin = float(layout.position_ids[audio_start, 0])
        key = (grid, audio_start, audio_t, tuple(video_edges), audio_origin,
               str(device))
        if key not in self.geometries:
            geometry = make_av_geometry(grid, audio_start, audio_t,
                video_edges=video_edges, audio_origin=audio_origin, device=device)
            geometry = with_text_queries(geometry)
            self.geometries[key] = geometry
            self.layouts[key] = geometry.statistics()
        return self.geometries[key]

    def __call__(self, q, k, v, heads, mask=None, skip_reshape=False,
                 skip_output_reshape=False, transformer_options=None, **kwargs):
        options = transformer_options or {}
        layout = options.get('minimax_h3_layout')
        kwargs['_inside_attn_wrapper'] = True
        if layout is None or q.shape[-2] != layout.seq_len or mask is not None:
            self.calls['dense_other'] += 1
            return optimized_attention(q, k, v, heads, mask=mask,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kwargs)
        if not skip_reshape or q.ndim != 4 or q.shape[-1] != 128:
            raise ValueError('H3 Video LoD requires [B,H,S,128] Q/K/V')
        geometry = self._geometry(layout, q.device)
        layer = options.get('block_index')
        if not isinstance(layer, int) or not 0 <= layer < self.layers:
            raise ValueError('Video LoD requires a valid transformer block index')
        state = None
        if self.allocator.startswith('threshold'):
            from .page_route import ThresholdAllocator
            key = id(geometry)
            if key not in self.allocator_states:
                self.allocator_states[key] = ThresholdAllocator(self.layers)
            state = self.allocator_states[key]
        pair_counter = None
        if self.measure_pairs:
            from .page_route import PairCounter
            key = id(geometry)
            if key not in self.pair_counters:
                self.pair_counters[key] = PairCounter()
            pair_counter = self.pair_counters[key]
        common = dict(coefficient=self.coefficient, allocator=self.allocator,
                      allocator_state=state, pair_counter=pair_counter,
                      layer=layer)
        if self.precision == 'bf16':
            from .sta_bf16 import prepare
            reader, _ = prepare(q, k, v, geometry, **common)
        else:
            from .quantized import fp8, int8
            prepare = fp8.prepare if self.precision == 'fp8' else int8.prepare
            reader, _ = prepare(q, k, v, geometry, **common)
        storage = torch.empty((q.shape[0], q.shape[2], heads, 128),
                              device=q.device, dtype=q.dtype)
        reader(output=storage)
        self.calls[self.precision] += 1
        result = storage.permute(0, 2, 1, 3)
        return result if skip_output_reshape else result.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

    def statistics(self):
        return dict(precision=self.precision, coefficient=self.coefficient,
            routing=('q1-k1-length-corrected-sort'
                if self.allocator == 'sort' else
                'q1-k1-length-corrected-head-' + self.allocator),
            coarse_layout='page-k1v1',
            full_text=True, video_sta=3, audio_local_pages=3,
            cross_modal_local='overlap plus one temporal page per side',
            final_audio_page_full_video=True,
            full_single_frame_spatial=False,
            calls=dict(self.calls),
            layouts=list(self.layouts.values()),
            threshold_allocator=[state.statistics()
                for state in self.allocator_states.values()],
            run_pair_equivalents=[counter.statistics()
                for counter in self.pair_counters.values()])


def patch_h3_lod(model, *, precision='fp8', coefficient=16.,
                 allocator='threshold', measure_pairs=False):
    if not isinstance(model.get_model_object('diffusion_model'), MiniMaxH3Model):
        raise ValueError('Video LoD requires a MiniMax H3 diffusion model')
    layers = len(model.get_model_object('diffusion_model').blocks)
    read = H3LoDRead(precision, coefficient, allocator, layers, measure_pairs)
    patched = model.clone()
    patched.set_model_optimized_attention(read)
    return patched, read


class MiniMaxH3VideoLoD(io.ComfyNode):
    @classmethod
    def define_schema(_cls):
        return io.Schema(node_id='MiniMaxH3VideoLoD',
            display_name='MiniMax H3 Video LoD', category='model/patch/minimax',
            inputs=[io.Model.Input('model'),
                io.Combo.Input('precision', options=['fp8', 'bf16', 'int8'], default='fp8'),
                io.Float.Input('coefficient', default=16., min=0., max=1024., step=1.)],
            outputs=[io.Model.Output()])

    @classmethod
    def execute(_cls, model, precision='fp8', coefficient=16.):
        patched, _ = patch_h3_lod(model, precision=precision,
                                  coefficient=coefficient)
        return io.NodeOutput(patched)


class VideoLoDExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3VideoLoD]


async def comfy_entrypoint():
    return VideoLoDExtension()
