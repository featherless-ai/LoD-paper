<center>

![LoD Logo](assets/lod-logo.png)

</center>

# Level of Detail Attention: Allocating Resolution Instead of Sparsity

Paper link: https://arxiv.org/abs/2612.06330

Level of Detail Attention offers a way to accelerate attention by looking at important regions in exact detail, while preserving approximated attention on the coarse remainder. It can be applied to pretrained models with no training or changes to their weights, and we provide example code and inference kernels for Language LoD for Qwen and K2 Horizon via vLLM, and Video LoD for MiniMax H3 via ComfyUI. 

LoD Attention is exact for selected high-mass regions and approximate for the
low-mass remainder. It represents remote context with count-corrected semantic
centroids, refines the eight best regions with exact leaves, and combines those
results with an exact local window and protected sink through log-sum-exp.

## Results

We developed fast kernels for AMD hardware and tested LoD on vLLM for both Qwen3.8-27B and K2 Horizon 32B. At 128K tokens context length, LoD accelerated Qwen3.8 attention computation by over 6x for both prefill and decode.

<center>

**Figure 1: Qwen3.8-27B Attention timings**

</center>

![Qwen3.8-27B Attention Timings](assets/qwen_top8_attention_core.svg)

We also tested quality by evaluating perplexity on various ProLong documents, and ran LongBench v2 and RULER.

<center>

**Table 1: Perplexity on 64k ProLong documents**
Model | Full Attn ppl &darr; | Two-tier LoD &darr; | Three-tier LoD BF16 &darr; | Three-tier LoD INT4 &darr; |
|---|---:|---:|---:|---:|
| Qwen3.8-27B-FP8 | 1.557 | 1.561 | 1.561 | 1.561 |
| K2-Horizon-32B-FP8 | 1.642 | 1.643 | 1.643 | 1.644 |

</center>

<br/>

<center>

**Table 2: LongBench v2**
Model | Full attention &uarr; | Two-tier LoD &uarr; | Three-tier LoD BF16 &uarr; | Three-tier LoD INT4 &uarr; |
|---|---:|---:|---:|---:|
| Qwen3.8-27B-FP8 | 52.09% | 52.09% | 52.68% | 52.68% |
| K2-Horizon-32B-FP8 | 41.75% | 43.94% | 43.74% | 41.55% |

</center>

<br/>

<center>

**Table 3: RULER 64k**
Model | Full attention &uarr; | Two-tier LoD &uarr; | Three-tier LoD BF16 &uarr; | Three-tier LoD INT4 &uarr; |
|---|---:|---:|---:|---:|
| Qwen3.8-27B-FP8 | 96.17% | 94.39% | 93.57% | 93.42% |
| K2-Horizon-32B-FP8 | 93.06% | 92.04% | 89.60% | 89.03% |

</center>

## Additional Benefits

We also tested using our centroids to enable highly compressed KV Cache storage. Because the centroids keep similar keys together, it turns out that we get good results even at INT4! And in our three-tier resolution mode, only the selected pages need to be decompressed for any given token.

## Video LoD

Our results on text got us excited to see if LoD could be used for other modalities! So we developed a video version of the idea, and implemented it against MinMax H3. Because video has a lot of spatiotemporal locality, we leveraged that by keeping queries and KV's in 4x4x4 blocks to keep GPU efficiency high. Long story short, it works great, and rivals other concurrent work like Nvidia's recent SoL Attention. This is a comparison between videos generated from the same prompt with roughly 3x end-to-end speedup:

## What's included in this repository

- Pure pytorch code version to demonstrate how LoD Attention works
- Huggingface model wrapper with selectable attention backend
- High-speed vLLM implementation of Language LoD for Qwen3.8-27B and K2 Horizon 32B
- Optimized Language LoD kernels for AMD MI325X
- High-speed ComfyUI based implementation of Video LoD for MiniMax-H3
- Optimized Video LoD kernels for Nvidia RTX6000 PRO
- Scripts and reproduction instructions for the results shown in the paper

Please see our paper for full details and experiments: https://arxiv.org/abs/2612.06330

## Citation

If you use this code or find our work valuable, please consider citing Level of Detail Attention:

```bibtex
@misc{goldstein2026levelofdetailattention,
      title={Level of Detail Attention: Allocating Resolution Instead of Sparsity}, 
      author={Daniel Goldstein and Masahiro Shimose and Eugene Cheah},
      year={2026},
      eprint={2612.06330},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.06330}, 
}
```
