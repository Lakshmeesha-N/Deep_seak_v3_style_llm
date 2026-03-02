# DeepSeek-Style Legal LLM Notebook

This repository contains the notebook `deep_seak.ipynb`, which implements a modular decoder-only LLM pipeline with MoE layers, latent KV caching, incremental data loading, training utilities, and generation helpers.

## Notebook Scope
The notebook is organized into five practical blocks:
1. Model architecture modules
2. Cache and memory utilities
3. Incremental data pipeline
4. Training pipeline
5. Inference/generation helpers

## 1. Model Architecture
Core configuration class:
- `llm1TextConfig`

Main configured model (final config in notebook):
- `vocab_size = 50265`
- `hidden_size = 1024`
- `num_hidden_blocks = 12`
- `num_attention_heads = 16`
- `num_key_value_heads = 8`
- `max_position_embeddings = 4048`
- `max_seq_len = 1024`
- `latent_dim = 512`
- `num_local_experts = 4`
- `attention_dropout = 0.1`

Key modules:
- `MultiBlockTransformer` (top-level model)
- `ModularTransformerLayer` (stacked transformer block)
- `LatentAttention` (attention with latent projection + optional cache)
- `MoEFeedForward` / `llmExperts` (mixture-of-experts FFN)
- `EmbeddingLayer` and `OutputHead` (with weight tying)
- `LossCalculator` (next-token cross-entropy with shifted labels)
- `MaskGenerator` (causal mask + position IDs)
- `TextGenerator` (temperature/top-k/top-p/repetition penalty sampling)

## 2. Latent KV Cache
Caching utilities:
- `MultiLayerLatentKVCache`

What it does:
- Stores compressed latent representations per layer
- Tracks per-batch sequence positions
- Supports update/reset/read operations
- Enables cache-aware forward passes during generation

## 3. Incremental Data Pipeline
Dataset and dataloader utilities:
- `IncrementalBatchDataset`
- `CombinedIncrementalDataset`
- `create_incremental_dataloader(...)`
- `create_combined_incremental_dataloader(...)`
- `get_incremental_cache_report(...)`

How preprocessing works in this notebook:
1. Input files are tokenized and chunked with `max_length` and `stride`.
2. Batches are built with a token budget (`target_batch_tokens`).
3. Batch files are cached as `.pt` files.
4. A `master_index.json` tracks:
   - batch metadata
   - source files
   - file hashes
   - update timestamps
5. Cached batches can be recombined for training without rebuilding all data.

Example notebook usage:
- Combined cache loader from `/content/drive/MyDrive/cache`
- Batch names like `batches_1`, `batches_2`, `batches3`

## 4. Training Pipeline
Trainer class:
- `Trainer`

Trainer capabilities:
- Gradient accumulation
- Gradient clipping (`max_grad_norm`)
- Checkpoint save/load
- Optional evaluation loop
- Scheduler support
- Periodic logging to file + console

Notebook demo flow:
1. Build dataloaders from incremental cache/files.
2. Create optimizer (`AdamW`) and scheduler (`LambdaLR`).
3. Initialize `Trainer`.
4. Run `trainer.train()` with checkpointing and periodic eval.

## 5. Inference and Generation
Generation helper:
- `TextGenerator.generate(...)`

Supported decoding controls:
- `temperature`
- `top_k`
- `top_p`
- `repetition_penalty`
- cache-enabled next-token generation

## Files in this Repository
- `deep_seak.ipynb`: Main notebook (architecture + data + training + inference)
- `README.md`: Workflow documentation for the notebook

## Notes
- The notebook is Colab-oriented (`/content/...`, Drive paths).
- Update paths and cache directories for local or server runs.
- Notebook metadata has been checked to ensure no top-level `metadata.widgets` entry is present (for GitHub rendering compatibility).
