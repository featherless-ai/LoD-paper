"""MiniMax H3 adapter for the pinned native BF16 Sol baseline."""

from collections import Counter
import math


class H3SolAttention:
    """One native BF16 Sol call per H3 transformer layer."""

    def __init__(self, model, tau, *, density_step=None, density_taus=()):
        from comfy_extras.nodes_sparse_attention import SparseAttnPatch
        from h3_sol_bf16 import native_modules

        if not math.isfinite(tau) or tau < 0:
            raise ValueError("Sol tau must be finite and nonnegative")
        self.density_taus = tuple(density_taus)
        if any(not math.isfinite(x) or x < 0 for x in self.density_taus):
            raise ValueError("Diagnostic tau values must be finite and nonnegative")
        native_modules()
        self.patch = SparseAttnPatch(
            tau, 0.0, False, float("inf"), 0.0, 0, set(),
            "exact_kv_and_rows", 0, False,
        )
        self.step = 0
        self.layers = len(model.get_model_object("diffusion_model").blocks)
        self.seen = Counter()
        self.calls = Counter()
        self.density_step = density_step
        self.densities = []
        self.density_trials = []
        self.pending = None
        self.handles = []
        for layer, block in enumerate(
            model.get_model_object("diffusion_model").blocks
        ):
            def after_projection(_module, _inputs, _output, layer=layer):
                self._finish_diagnostic(layer)

            self.handles.append(
                block.attn.out_proj.register_forward_hook(after_projection)
            )

    def _finish_diagnostic(self, layer):
        if self.pending is None:
            return
        from h3_sol_bf16 import route_density, sol_bf16

        pending_layer, inputs, settings, text_tokens = self.pending
        if pending_layer != layer:
            raise RuntimeError("Sol route diagnostic crossed layer boundaries")
        _, trace = sol_bf16(*inputs, trace=True, **settings)
        measured = route_density(trace, text_tokens=text_tokens)
        self.densities.append({"step": self.step + 1, "layer": layer, **measured})
        for tau in self.density_taus:
            trial_settings = dict(settings, tau=tau)
            _, trial = sol_bf16(*inputs, trace=True, **trial_settings)
            measured = route_density(trial, text_tokens=text_tokens)
            self.density_trials.append(
                {"step": self.step + 1, "layer": layer,
                 "tau": tau, **measured}
            )
        self.pending = None

    def __call__(self, q, k, v, heads, mask=None, skip_reshape=False,
                 skip_output_reshape=False, transformer_options=None, **kwargs):
        from h3_sol_bf16 import sol_bf16

        options = transformer_options or {}
        layout = options.get("minimax_h3_layout")
        if layout is None:
            from comfy.ldm.modules.attention import optimized_attention

            self.calls["dense_other"] += 1
            kwargs["_inside_attn_wrapper"] = True
            return optimized_attention(
                q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                transformer_options=transformer_options, **kwargs,
            )
        layer = options.get("block_index")
        if (not skip_reshape or q.ndim != 4 or q.shape[-2] != layout.seq_len
                or q.shape[1] != heads or q.shape[-1] != 128 or mask is not None
                or not isinstance(layer, int) or not 0 <= layer < self.layers
                or self.seen[layer]):
            raise ValueError("Sol expected one unmasked H3 attention call per layer")

        # Paper baseline: text K/V and text query rows remain exact. Audio is
        # sparse, matching the pair-equivalent comparison configuration.
        text_tokens = next(
            start for start, _, kind in layout.segments
            if kind in ("audio", "video")
        )
        sinks = (0, (text_tokens + 63) // 64)
        query_sinks = sinks
        inputs = tuple(x.transpose(1, 2) for x in (q, k, v))
        settings = {
            "tau": self.patch.tau,
            "sink_blocks": sinks,
            "sink_q": query_sinks,
        }
        output = sol_bf16(*inputs, **settings)
        if self.step + 1 == self.density_step:
            if self.pending is not None:
                raise RuntimeError("Unconsumed Sol route diagnostic")
            self.pending = (layer, inputs, settings, text_tokens)
        self.seen[layer] += 1
        self.calls["sol_bf16"] += 1
        return (output.transpose(1, 2) if skip_output_reshape else
                output.reshape(q.shape[0], layout.seq_len, -1))

    def finish_step(self, step):
        if (step != self.step or self.seen != Counter(range(self.layers))
                or self.pending is not None):
            raise RuntimeError("Incomplete Sol H3 evaluation")
        self.seen.clear()
        self.step += 1

    def statistics(self):
        from h3_sol_bf16 import REPOSITORY, REVISION

        return {
            "backend": "native Sol CuTe SM120",
            "repository": REPOSITORY,
            "revision": REVISION,
            "tau": self.patch.tau,
            "precision": "BF16 QK/PV/coarse with FP32 accumulation",
            "token_aug": 0,
            "tail": True,
            "sink_conditioning": "text exact K/V and exact query rows",
            "full_text_queries": True,
            "sparse_audio": True,
            "dense_start_steps": 0,
            "qkv_producer": "existing H3 projections and RoPE",
            "calls": dict(self.calls),
            "density": self.densities,
            "density_trials": self.density_trials,
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
