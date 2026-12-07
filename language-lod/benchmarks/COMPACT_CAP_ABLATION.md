# Compact cap ablation

This ablation measures the quality effect of bounding exact refinement of a
routed centroid. The production cap leaves the top-eight centroid ranking
unchanged, but a selected centroid containing more than 1,024 archived KV
tokens remains represented by its coarse summary instead of opening its exact
leaves. “Unbounded” opens every selected centroid regardless of its leaf count.
Both conditions use two-tier BF16 LoD Attention.

