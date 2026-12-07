# INT4 LoD cache VRAM

This experiment measures the persistent attention-cache memory used by a
conventional full-attention BF16 K/V cache and by production three-tier INT4
LoD. The reported reduction always uses the **full-attention cache** as its
denominator and includes LoD's centroids, exact local field, page summaries,
quantization scales, and indexing metadata.

## Measurement method

This is a capacity-allocation test, so it uses no text corpus and does not
populate the cache with model activations. Persistent tensor sizes depend only
on model geometry, cache organization, request count, and configured context
capacity. ProLong is used separately for the speed and quality experiments.

The measurements were made on an AMD Instinct MI325X on 2026-09-25 using the
release checkout with the standardized 256-token decode update interval and a
32-entry inline page directory. For each model and context length, the
experiment:

1. computed the conventional full-attention BF16 K/V payload as
   `tokens * layers * 2(K,V) * kv_heads * head_dim * 2 bytes`;
2. constructed a three-tier INT4 `VLLMLayerLODPool` with
   `VLLMLODSettings.production()`, one request row, BF16 model dtype, and the
   production model geometry;
3. synchronized the GPU and recorded the change in
   `torch.cuda.memory_allocated()` caused by one layer's persistent pool;
4. independently enumerated unique tensor storages reachable from the pool,
   deduplicating aliased views by storage pointer; and
5. multiplied the per-layer quantities by the number of full-attention layers.

GiB means 2^30 bytes. Because every tested context is an exact multiple of the
vLLM cache block size, the formula is also the exact full-cache tensor payload;
there is no partially filled final block. The INT4 allocator-delta tables are
the primary result. Unique-storage totals cross-check allocator rounding and do
not double-count aliased views.

The LoD measurement includes persistent state centroids, the exact local K/V
tail, the protected sink, leaf residual storage, page summaries, INT4 scales,
page ownership tables, and overflow-hash metadata. Both sides exclude model
weights, temporary attention workspaces, and model state unrelated to the
full-attention cache. The vLLM native cache associated with converted LoD
layers is metadata-only and does not hold a second native K/V tensor.

At 128K, both modes used leaf capacity 131,328, page capacity 14,096, and state
capacity 5,888. Both models and both three-tier modes used local capacity 768.

## Interpreting the percentage

INT4 does not reduce the whole cache by the theoretical 75% because only the
page-local leaf residual payload is packed to four bits. Centroids, the exact
local field, the sink, page summaries or scales, and indexing metadata retain
wider representations. These fixed and lower-order costs are a larger fraction
at short contexts.
