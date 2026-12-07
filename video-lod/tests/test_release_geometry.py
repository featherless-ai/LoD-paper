"""Structural invariants for the fixed Video LoD release route."""

import math
import unittest

import torch

from lodx_dit.budget import (av_cross_page_bounds, coefficient_budget,
                             compact_local_page_lists, local_page_lists)
from lodx_dit.page_route import _page_layout, _threshold_samples
from lodx_dit.sta_audio import make_av_geometry, with_text_queries


def _edges(tokens, duration):
    return [duration * token / tokens for token in range(tokens + 1)]


class ReleaseGeometryTest(unittest.TestCase):
    def test_partial_video_pages_cover_each_token_once(self):
        text, audio = 61, 207
        grid = (37, 24, 42)
        geometry = with_text_queries(make_av_geometry(
            grid, text, audio, video_edges=_edges(grid[0], audio),
            device='cpu'))
        sta = geometry.sta
        valid = sta.key_index[sta.key_index >= 0]
        expected = list(range(text, text + sta.n))
        self.assertEqual(sorted(valid.tolist()), expected)
        self.assertEqual(len(sta.page_counts) - sta.audio_pages,
                         math.prod(math.ceil(size / 4) for size in grid))
        self.assertTrue(any(count < 64 for count in
                            sta.page_counts[sta.audio_pages:].tolist()))
        self.assertEqual(sum(sta.page_counts[sta.audio_pages:].tolist()),
                         math.prod(grid))

    def test_all_tokens_covered_once_and_mandatory_routes_are_compact(self):
        text, audio = 61, 180
        geometry = with_text_queries(make_av_geometry(
            (32, 12, 16), text, audio, video_edges=_edges(32, audio),
            device='cpu'))
        sta = geometry.sta
        all_keys = sta.key_index[sta.key_index >= 0].tolist()
        self.assertEqual(sorted(all_keys), list(range(text, text + sta.n)))
        all_queries = sta.buckets[0].query_index
        self.assertEqual(sorted(all_queries[all_queries >= 0].tolist()),
                         list(range(text + sta.n)))
        self.assertEqual(sta.page_counts.tolist(),
                         sta.query_counts[:len(sta.page_counts)].tolist())
        self.assertEqual(sta.key_index[:4].tolist(),
                         [text, text + audio, text + 1, text + audio + 1])

        pages, a = len(sta.page_counts), sta.audio_pages
        local = local_page_lists(geometry)
        compact = compact_local_page_lists(geometry)
        cross = av_cross_page_bounds(geometry)
        self.assertEqual(compact[0], (0, 1))
        self.assertEqual(tuple(page for page in compact[a] if page >= a),
                         (a, a+1, a+4, a+5, a+12, a+13, a+16, a+17))
        self.assertEqual(local[a], tuple(sorted(
            set(compact[a]).union(range(*cross[a])))))
        self.assertEqual(local[a - 1], tuple(range(a - 2, pages)))
        self.assertTrue(all(a - 1 in local[q] for q in range(a, pages)))
        self.assertTrue(all(not row for row in local[pages:]))

        layout = _page_layout(geometry)
        self.assertEqual(layout['local_ids'].shape[-1], 28)
        self.assertEqual(layout['cross_bounds'].shape, (len(sta.query_counts), 2))
        self.assertEqual(layout['text_ids'].tolist(), list(range(pages)))
        self.assertEqual(layout['mandatory_counts'].tolist(),
                         [len(row) for row in local[:pages]])
        samples, optional_total = _threshold_samples(geometry, layout, 256)
        self.assertEqual(samples.dtype, torch.int32)
        self.assertEqual(samples.numel(), min(256, optional_total))
        self.assertTrue(all(
            int(item) % pages not in local[int(item) // pages]
            for item in samples))

    def test_temporal_av_sta3_and_no_full_same_time_spatial_promotion(self):
        geometry = with_text_queries(make_av_geometry(
            (16, 8, 8), 61, 128, video_edges=_edges(16, 128),
            device='cpu'))
        sta = geometry.sta
        local = local_page_lists(geometry)
        a = sta.audio_pages
        ny, nx = 2, 2
        spatial = ny * nx

        # Audio page 1 spans [32,64), overlaps video temporal page 1, and
        # expands by one video page on each side: temporal pages 0..2.
        self.assertEqual(set(range(a, a + 3 * spatial)),
                         set(local[1]).intersection(range(a, len(sta.page_counts))))
        self.assertTrue({0, 1, 2}.issubset(local[1]))

        # Video temporal page 1 spans [32,64), overlaps audio page 1 and
        # expands to pages 0..2; the final audio page is always mandatory.
        video_query = a + spatial
        self.assertTrue({0, 1, 2, a - 1}.issubset(local[video_query]))

        # A same-time spatial page outside clipped STA3 remains remote.  This
        # guards against restoring full same-timestep positional attention.
        wide = with_text_queries(make_av_geometry(
            (16, 12, 20), 61, 128, video_edges=_edges(16, 128),
            device='cpu'))
        wa = wide.sta.audio_pages
        wy, wx = 3, 5
        query = wa + (1 * wy + 1) * wx + 1
        far_same_time = wa + (1 * wy + 1) * wx + 4
        self.assertNotIn(far_same_time, local_page_lists(wide)[query])

    def test_local_budget_matches_route_lists(self):
        geometry = with_text_queries(make_av_geometry(
            (20, 12, 16), 61, 180, video_edges=_edges(20, 180),
            device='cpu'))
        sta = geometry.sta
        counts = sta.page_counts.tolist()
        expected = local_page_lists(geometry)[:len(counts)]
        budget = coefficient_budget(geometry, 0)
        self.assertEqual(budget['fixed_local_pairs'],
                         sum(counts[q] * sum(counts[k] for k in row)
                             for q, row in enumerate(expected)))
        self.assertEqual(budget['remote_coarse_floor_pairs'],
                         sum(counts[q] * (len(counts)-len(row))
                             for q, row in enumerate(expected)))

    def test_coefficient_adds_only_remote_allowance(self):
        geometry = with_text_queries(make_av_geometry(
            (32, 12, 16), 61, 180, video_edges=_edges(32, 180),
            device='cpu'))
        floor = coefficient_budget(geometry, 0)
        low = coefficient_budget(geometry, 8)
        high = coefficient_budget(geometry, 16)
        self.assertEqual(floor['target_pairs'],
                         floor['fixed_base_pairs'] + floor['remote_coarse_floor_pairs'])
        self.assertEqual(floor['promoted_pages_per_query'], 0)
        self.assertEqual(floor['promotion_target_pairs'], 0)
        self.assertLess(low['promoted_pages_per_query'],
                        high['promoted_pages_per_query'])
        self.assertEqual(low['av_promotion_entries_per_query'],
                         63 * low['promoted_pages_per_query'])
        self.assertEqual(low['fixed_base_pairs'], high['fixed_base_pairs'])
        self.assertEqual(low['remote_coarse_floor_pairs'],
                         high['remote_coarse_floor_pairs'])
        self.assertLess(high['target_pairs'], high['dense_pairs'])

if __name__ == '__main__':
    unittest.main()
