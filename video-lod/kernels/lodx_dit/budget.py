"""Fixed local attention and the remote-detail allowance for Video LoD."""

import math


def av_cross_page_bounds(geometry):
    """Return compact half-open cross-modal page ranges for every AV query."""
    cached = getattr(geometry, '_release_av_cross_bounds', None)
    if cached is not None:
        return cached
    sta = geometry.sta
    pages, audio = sta.page_counts.numel(), sta.audio_pages
    nt, ny, nx = (math.ceil(size / 4) for size in sta.grid)
    spatial = ny * nx
    if audio + nt * spatial != pages:
        raise ValueError('Expected aligned cubic video pages')
    if len(sta.audio_page_bounds) != audio or len(sta.video_page_bounds) != nt:
        raise ValueError('Temporal AV STA3 requires audio and video page bounds')

    def overlap(left, right):
        return left[0] < right[1] - 1e-7 and right[0] < left[1] - 1e-7

    bounds = []
    for audio_page, audio_bounds in enumerate(sta.audio_page_bounds):
        if audio_page == audio - 1:
            bounds.append((audio, pages))
            continue
        temporal = [page for page, video_bounds in enumerate(sta.video_page_bounds)
                    if overlap(audio_bounds, video_bounds)]
        if not temporal:
            raise ValueError(f'Audio page {audio_page} overlaps no video time page')
        lo = max(0, min(temporal) - 1)
        hi = min(nt, max(temporal) + 2)
        bounds.append((audio + lo * spatial, audio + hi * spatial))
    for t, video_bounds in enumerate(sta.video_page_bounds):
        aligned = [page for page, audio_bounds in enumerate(sta.audio_page_bounds)
                   if overlap(video_bounds, audio_bounds)]
        if not aligned:
            raise ValueError(f'Video time page {t} overlaps no audio page')
        lo = max(0, min(aligned) - 1)
        # The final audio page is installed separately for every video query,
        # so exclude it here to keep the emitted exact-page ranges disjoint.
        hi = min(audio - 1, max(aligned) + 2)
        bounds.extend([(lo, hi)] * spatial)
    bounds.extend([(0, 0)] * (sta.query_counts.numel() - pages))
    geometry._release_av_cross_bounds = tuple(bounds)
    return geometry._release_av_cross_bounds


def compact_local_page_lists(geometry):
    """Same-modality local pages plus the shared final audio page.

    Cross-modal temporal ranges are represented separately, keeping the GPU
    geometry width bounded by STA3 instead of the video frame area.
    """
    cached = getattr(geometry, '_release_compact_local_page_lists', None)
    if cached is not None:
        return cached
    sta = geometry.sta
    pages, audio = sta.page_counts.numel(), sta.audio_pages
    nt, ny, nx = (math.ceil(size / 4) for size in sta.grid)
    lists = [list(range(max(0, page - 1), min(audio, page + 2)))
             for page in range(audio)]
    for t in range(nt):
        for y in range(ny):
            for x in range(nx):
                exact = {audio - 1}
                exact.update(audio + (tt * ny + yy) * nx + xx
                    for tt in range(max(0, t - 1), min(nt, t + 2))
                    for yy in range(max(0, y - 1), min(ny, y + 2))
                    for xx in range(max(0, x - 1), min(nx, x + 2)))
                lists.append(sorted(exact))
    lists.extend([] for _ in range(sta.query_counts.numel() - pages))
    geometry._release_compact_local_page_lists = tuple(tuple(row) for row in lists)
    return geometry._release_compact_local_page_lists


def local_page_lists(geometry):
    """All mandatory exact AV pages, including bidirectional temporal STA3."""
    cached = getattr(geometry, '_release_local_page_lists', None)
    if cached is not None:
        return cached
    sta = geometry.sta
    pages = sta.page_counts.numel()
    if sta.text_queries and not sta.text_full:
        raise ValueError('Video LoD requires full text queries')
    compact = compact_local_page_lists(geometry)
    cross = av_cross_page_bounds(geometry)
    lists = []
    for query in range(pages):
        lo, hi = cross[query]
        lists.append(tuple(sorted(set(compact[query]).union(range(lo, hi)))))
    lists.extend(() for _ in range(sta.query_counts.numel() - pages))
    geometry._release_local_page_lists = tuple(lists)
    return geometry._release_local_page_lists


def coefficient_budget(geometry, coefficient):
    """Give every AV query ``c * sqrt(N_AV)`` optional promotion entries.

    Full text, mandatory local attention, and one centroid for every unpromoted
    remote page form an unconditional baseline.  Replacing a centroid with its
    64 leaves costs 63 of the optional entries, so ``c=0`` simply leaves every
    nonlocal page coarse.
    """
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('Coefficient must be finite and nonnegative')
    cached = getattr(geometry, '_release_budget', {})
    if coefficient in cached:
        return cached[coefficient]
    sta = geometry.sta
    if not sta.text_queries or not sta.text_full:
        raise ValueError('Video LoD budget requires full text and cubic pages')
    audio_video = geometry.n
    tokens = audio_video + geometry.prefix
    populations = sta.page_counts.cpu().long().tolist()
    locals_ = local_page_lists(geometry)[:len(populations)]
    fixed_text = geometry.prefix * (tokens + audio_video)
    local_pairs = sum(populations[q] * sum(populations[k] for k in row)
                      for q, row in enumerate(locals_))
    fixed_base = fixed_text + local_pairs
    remote_floor = sum((len(populations) - len(row)) * populations[q]
                       for q, row in enumerate(locals_))
    promotions_per_query = math.floor(coefficient * math.sqrt(audio_video) / 63)
    promotion_entries = 63 * promotions_per_query
    promotion_pairs = min(audio_video * promotion_entries,
                          tokens**2 - fixed_base - remote_floor)
    target_pairs = fixed_base + remote_floor + promotion_pairs
    result = dict(coefficient=coefficient,
        promoted_pages_per_query=promotions_per_query,
        av_promotion_entries_per_query=promotion_entries,
        fixed_text_pairs=fixed_text,
        fixed_local_pairs=local_pairs, fixed_base_pairs=fixed_base,
        remote_coarse_floor_pairs=remote_floor,
        promotion_target_pairs=promotion_pairs,
        target_pairs=target_pairs, tokens=tokens,
        audio_video_tokens=audio_video, dense_pairs=tokens**2,
        percent=100 * target_pairs / tokens**2)
    cached[coefficient] = result
    geometry._release_budget = cached
    return result
