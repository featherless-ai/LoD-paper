# RULER

This benchmark evaluates all 13 RULER subtasks at a 65,536-token context
length. Each task contains 500 examples. The full-attention and two-tier
baselines use `lm-eval==0.4.13`, greedy generation through vLLM's
OpenAI-compatible chat-completions endpoint, eight concurrent requests,
and the canonical `42,42,42,42` lm-eval seeds.
Chat templating is enabled, model thinking is disabled, and each task's
generation prefix is represented as an assistant-prefill message using
`continue_final_message=True`.

## Reproduce

These instructions reproduce the full-attention and two-tier baselines with
the corrected chat template and assistant prefill. Exact `cluster-run`/`uv`
commands and frozen source/runtime identities for the three-tier top-2 runs
are recorded in the [Qwen manifest](../results/qwen-ruler-top2-64k/runs.json)
and [K2 manifest](../results/k2-ruler-top2-64k/runs.json).

Install the serving and benchmark dependencies from the repository root and
apply/build the AITER patch described in the root README:

```bash
uv sync --extra vllm --extra benchmarks
```

Start the Qwen two-tier LoD server in one terminal:

```bash
export PYTHONPATH="$PWD:$PWD/integrations/vllm_lod${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=lod_attention
export VLLM_LOD_MODE=two-tier
export VLLM_LOD_POOL_SIZE=8
export VLLM_LOD_MAX_CONTEXT=66560
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run vllm serve Qwen/Qwen3.8-27B-FP8 \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --model-impl vllm \
  --renderer-num-workers 8 \
  --language-model-only \
  --dtype bfloat16 \
  --kv-cache-dtype bfloat16 \
  --max-model-len 66560 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 16392 \
  --long-prefill-token-threshold 16384 \
  --scheduler-cls vllm_lod_plugin.scheduler.LODChunkAlignedScheduler \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.9 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --attention-config '{"backend":"CUSTOM"}'
```

Run all 13 tasks against that server from a second terminal:

```bash
tasks=(
  niah_single_1 niah_single_2 niah_single_3
  niah_multikey_1 niah_multikey_2 niah_multikey_3
  niah_multiquery niah_multivalue
  ruler_cwe ruler_fwe ruler_qa_hotpot ruler_qa_squad ruler_vt
)

for task in "${tasks[@]}"; do
  uv run --with tenacity python benchmarks/ruler_lm_eval.py \
    --model local-chat-completions \
    --model_args "model=Qwen/Qwen3.8-27B-FP8,base_url=http://127.0.0.1:8000/v1/chat/completions,tokenizer=Qwen/Qwen3.8-27B-FP8,tokenizer_backend=none,tokenized_requests=false,max_length=65536,num_concurrent=8,max_retries=3,timeout=600" \
    --tasks "$task" \
    --batch_size 1 \
    --limit 500 \
    --seed 42,42,42,42 \
    --metadata '{"max_seq_lengths":[65536]}' \
    --apply_chat_template \
    --gen_kwargs add_generation_prompt=false,continue_final_message=true \
    --output_path "results/ruler-64k-qwen-two-tier/$task" \
    --log_samples
done
```

The wrapper keeps RULER HotpotQA loading reproducible by obtaining the
validation data from the maintained Hugging Face parquet instead of the
obsolete CMU URL. It also supplies K2's required empty reasoning field on the
assistant-prefill message without changing the prefix content.

For the Qwen full-attention control, restart the server in a fresh shell with
`VLLM_PLUGINS`, `VLLM_LOD_MODE`, `VLLM_LOD_POOL_SIZE`, and
`VLLM_LOD_MAX_CONTEXT` unset. Omit the LoD scheduler option and use:

```bash
  --gpu-memory-utilization 0.9 \
  --attention-config '{"backend":"ROCM_AITER_UNIFIED_ATTN"}'
```

For K2, replace the checkpoint everywhere with
`IFM/K2-Horizon-32B-FP8`, omit `--language-model-only`, and use
`--gpu-memory-utilization 0.9` for both LoD and full attention. Keep the same
pool size, request concurrency, scheduler, token budget, task list, and seeds.

## Reproduction requirements

Use the locked repository dependencies, notably vLLM 0.27.1 and
`lm-eval==0.4.13`, the exact model revisions resolved by the checkpoint names,
the patched AITER build from the root README, and an AMD MI325X. Prefix caching
must remain disabled. Preserve eight concurrent requests, `--batch_size 1`,
the 65,536-token task metadata, the 500-example limit, all four seed values,
chat templating, and the assistant-prefill generation arguments.

Run each attention mode in a fresh server process. The task loop may be split
across GPUs for wall-clock throughput, provided every server uses the same
arguments and each task writes to a distinct output directory. Scores are
aggregated as an unweighted arithmetic mean over task-level `65536,none`
metrics. FP8 GEMMs and parallel GPU reductions are not guaranteed to be
bitwise deterministic, so preserve the per-sample logs when comparing reruns.
