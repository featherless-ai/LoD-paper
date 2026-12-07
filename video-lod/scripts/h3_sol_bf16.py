"""Pinned native Sol BF16/CuTe SM120 backend and route diagnostics.

The Sol source is loaded from the exact NVlabs/Sana revision recorded below;
no Sol source is copied into this repository.
"""

import os
from pathlib import Path
import subprocess
import sys

import torch


SOURCE = Path(os.environ.get(
    "VIDEO_LOD_SOL_SOURCE", Path.home() / "work" / "sol-engine-reference"
)).resolve()
REVISION = "8e0db4fa562d727ea28b8d63015c196db7d97cae"
REPOSITORY = "https://github.com/NVlabs/Sana.git"
_compiled = {}
_native = None


def native_modules():
    global _native
    if _native is not None:
        return _native
    path = SOURCE / "techniques" / "sparse_backends"
    if not (path / "sol_attn" / "interface.py").is_file():
        raise RuntimeError(
            f"Native BF16 Sol source missing at {path}; "
            "run scripts/setup_sol_bf16.sh"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise RuntimeError(
            f"Sol checkout is {revision}, expected pinned revision {REVISION}"
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from sol_attn.interface import _stream, _to_cute_tensors
    from sol_attn.preprocess import prepare
    from sol_attn.sm120 import make_kernel

    _native = prepare, make_kernel, _to_cute_tensors, _stream
    return _native


def sol_bf16(q, k, v, *, tau, sink_blocks=(0, 0), sink_q=(0, 0), trace=False):
    """Run the pinned native Sol implementation on BTH128 BF16 Q/K/V."""
    if torch.cuda.get_device_capability(q.device) != (12, 0):
        raise ValueError("The archived native Sol baseline targets SM120")
    prepare, make_kernel, convert, stream = native_modules()
    q, k, v = [x.contiguous() for x in (q, k, v)]
    batch, tokens, heads, dim = q.shape
    if dim != 128 or any(
        x.dtype != torch.bfloat16 or x.shape != q.shape for x in (q, k, v)
    ):
        raise ValueError("Expected matching BTH128 BF16 Q/K/V")
    kc, vc, threshold = prepare(
        q, k, v, scale=128 ** -0.5, tau=tau, thresh_type="diag"
    )
    if sink_q[1] > sink_q[0]:
        threshold[:, sink_q[0]:sink_q[1]].fill_(-float("inf"))
    output = torch.empty_like(q)
    pages = (tokens + 63) // 64
    trace_shape = (batch, pages, heads, (pages + 63) // 64, 2)
    lse = torch.empty(
        trace_shape if trace else (batch, tokens, heads),
        device=q.device,
        dtype=torch.int32 if trace else torch.float32,
    )
    tensors = [q, k, v, output, kc, vc, threshold, lse]
    arguments = convert(tensors)
    cuda_stream = stream(q.device)
    key = (q.device.index, batch, tokens, heads, trace)
    function = _compiled.get(key)
    if function is None:
        import cutlass.cute as cute

        function = cute.compile(
            make_kernel(debug_route_trace=trace),
            *arguments,
            128 ** -0.5,
            *sink_blocks,
            stream=cuda_stream,
            options="--enable-tvm-ffi",
        )
        _compiled[key] = function
    function(
        *arguments, 128 ** -0.5, *sink_blocks, stream=cuda_stream
    )
    return (output, (lse, tokens)) if trace else output


def route_density(snapshot, *, text_tokens=None):
    """Count valid exact and coarse pair equivalents from a traced route."""
    words, tokens = snapshot
    batch, pages, heads, _, _ = words.shape
    bits = ((words.to(torch.int64)[..., None]
             >> torch.arange(32, device=words.device)) & 1)
    exact = bits.flatten(-3)[..., :pages].permute(0, 2, 1, 3)
    sizes = torch.full(
        (pages,), 64, device=words.device, dtype=torch.int64
    )
    sizes[-1] = tokens - (pages - 1) * 64
    full = (exact * sizes[None, None, :, None]
            * sizes[None, None, None, :]).sum()
    coarse = ((1 - exact) * sizes[None, None, :, None]).sum()
    full_pairs, coarse_pairs = torch.stack((full, coarse)).cpu().tolist()
    denominator = batch * heads * tokens * tokens
    result = {
        "tokens": tokens,
        "heads": heads,
        "pages": pages,
        "full_percent": 100 * full_pairs / denominator,
        "coarse_percent": 100 * coarse_pairs / denominator,
        "total_percent": 100 * (full_pairs + coarse_pairs) / denominator,
        "full_pairs_per_head": full_pairs / (batch * heads),
        "coarse_pairs_per_head": coarse_pairs / (batch * heads),
    }
    if text_tokens is not None:
        if not 0 < text_tokens <= tokens:
            raise ValueError("Invalid text token count")
        text_sizes = (text_tokens - torch.arange(
            pages, device=words.device
        ) * 64).clamp(0, 64)
        text_full = (exact * text_sizes[None, None, :, None]
                     * sizes[None, None, None, :]).sum().item()
        text_coarse = ((1 - exact)
                       * text_sizes[None, None, :, None]).sum().item()
        result.update(
            text_full_percent=(100 * text_full
                               / (batch * heads * text_tokens * tokens)),
            text_coarse_pairs_per_head=text_coarse / (batch * heads),
        )
    return result
