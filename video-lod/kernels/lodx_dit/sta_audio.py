"""Aligned H3 audio/video Q64 and KV64 page geometry for Video LoD."""

from dataclasses import dataclass, replace
import itertools
import math

import torch


@dataclass
class QueryBucket:
    m: int
    query_index: torch.Tensor


def make_video_key_index(grid, prefix, *, device):
    """Page-ordered indices for 4×4×4 video cubes with clipped edge pages."""
    grid = tuple(grid)
    if len(grid) != 3 or any(g < 1 for g in grid) or prefix < 0:
        raise ValueError('Expected a nonempty three-dimensional video grid')
    t, y, x = grid
    keys = []
    for origin in itertools.product(*(range(0, g, 4) for g in grid)):
        for offset in itertools.product(range(4), repeat=3):
            z, yy, xx = (a + b for a, b in zip(origin, offset))
            keys.append(prefix + (z * y + yy) * x + xx
                        if z < t and yy < y and xx < x else -1)
    return torch.tensor(keys, dtype=torch.int32, device=device)


@dataclass
class AVTiles:
    grid: tuple
    prefix: int
    n: int
    key_index: torch.Tensor
    buckets: list
    page_counts: torch.Tensor
    query_counts: torch.Tensor
    audio_frames: int
    audio_pages: int
    audio_page_bounds: tuple = ()
    video_page_bounds: tuple = ()
    text_queries: bool = False
    text_full: bool = False

    def statistics(self):
        counts = self.page_counts.cpu().long()
        queries = self.query_counts.cpu().long()
        return dict(grid=self.grid, boundary='clip',
                    text_query_rows=self.prefix if self.text_queries else 0,
                    text_keys_exact=True, text_queries_full=self.text_full,
                    audio_rows=2*self.audio_frames, video_rows=math.prod(self.grid),
                    audio_pages=self.audio_pages, video_pages=len(counts)-self.audio_pages,
                    page_size=64, audio_steps_per_page=32,
                    audio_page_counts=counts[:self.audio_pages].tolist(),
                    audio_local_pages=3, video_tile=(4, 4, 4),
                    video_local_window=(3, 3, 3), video_local_pages_max=27,
                    cross_modal_local='overlap plus one temporal page per side',
                    final_audio_page_full_video=True,
                    full_single_frame_spatial=False,
                    query_blocks=len(queries), query_row_utilization=
                    (self.n+(self.prefix if self.text_queries else 0))/(len(queries)*64))


@dataclass
class AVGeometry:
    sta: AVTiles

    @property
    def prefix(self):
        return self.sta.prefix

    @property
    def n(self):
        return self.sta.n

    def statistics(self):
        return self.sta.statistics()


def with_text_queries(geometry):
    """Append text Q64 blocks; the reader makes all their keys exact."""
    sta = geometry.sta
    if sta.text_queries:
        return geometry
    if len(sta.buckets) != 1 or sta.buckets[0].m != 64:
        raise ValueError('Expected Q64 audio/video geometry')
    text_blocks = (sta.prefix + 63) // 64
    device = sta.key_index.device
    text_index = torch.arange(text_blocks * 64, device=device, dtype=torch.int32)
    text_index.masked_fill_(text_index >= sta.prefix, -1)
    bucket = replace(sta.buckets[0], query_index=torch.cat(
        (sta.buckets[0].query_index, text_index)))
    populations = (text_index.reshape(text_blocks, 64) >= 0).sum(-1).to(torch.int32)
    sta = replace(sta, buckets=[bucket],
                  query_counts=torch.cat((sta.query_counts, populations)),
                  text_queries=True, text_full=True)
    return replace(geometry, sta=sta)


def make_av_geometry(grid, audio_start, audio_frames, *, video_edges,
                     audio_origin=0., device='cuda'):
    """Pack channel-major H3 audio into time-ordered stereo pages, then video cubes."""
    if audio_start < 0 or audio_frames < 1:
        raise ValueError('Expected nonnegative text prefix and nonempty audio')
    grid = tuple(grid)
    video_edges = [float(value) for value in video_edges]
    if (len(video_edges) != grid[0] + 1
            or any(b <= a for a, b in zip(video_edges, video_edges[1:]))):
        raise ValueError('Expected increasing video edges for every temporal token')
    video_index = make_video_key_index(grid, audio_start + 2*audio_frames,
                                       device='cpu')
    audio_pages = math.ceil(audio_frames / 32)
    audio_index = []
    audio_bounds = []
    for page in range(audio_pages):
        lo, hi = page*32, min(audio_frames, (page+1)*32)
        rows = [audio_start + channel*audio_frames + t
                for t in range(lo, hi) for channel in range(2)]
        audio_index.extend(rows + [-1]*(64-len(rows)))
        audio_bounds.append((float(audio_origin + lo), float(audio_origin + hi)))
    video_bounds = tuple(
        (video_edges[page * 4], video_edges[min((page + 1) * 4, grid[0])])
        for page in range(math.ceil(grid[0] / 4)))
    indices = torch.cat((torch.tensor(audio_index, dtype=torch.int32), video_index))
    populations = (indices.reshape(-1, 64) >= 0).sum(-1).to(torch.int32)
    indices = indices.to(device)
    bucket = QueryBucket(64, indices)
    sta = AVTiles(grid=grid, prefix=audio_start,
                  n=2*audio_frames+math.prod(grid), key_index=indices,
                  buckets=[bucket], page_counts=populations.to(device),
                  query_counts=populations.to(device), audio_frames=audio_frames,
                  audio_pages=audio_pages, audio_page_bounds=tuple(audio_bounds),
                  video_page_bounds=video_bounds)
    return AVGeometry(sta)
