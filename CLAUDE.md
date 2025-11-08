# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a GPT-1B (1.19 billion parameter) language model training project using modern transformer architecture improvements. The model is trained from scratch on 20 billion tokens from the FineWeb-Edu dataset using 6x NVIDIA H200 GPUs with Fully Sharded Data Parallel (FSDP).

**Key Architecture Features:**
- Flash Attention 2 for 2-4x faster attention computation
- Rotary Position Embeddings (RoPE) instead of learned positional embeddings
- Grouped Query Attention (GQA) with 16:4 ratio for efficient KV cache
- SwiGLU activation function instead of GELU
- RMSNorm instead of LayerNorm
- No bias in linear layers (modern practice)
- Tied input/output embeddings

**Model Specifications:**
- Parameters: ~1.19B (scaled from 500M)
- Layers: 24 transformer blocks
- Hidden dimension: 2048
- Attention heads: 16 query / 4 key-value (GQA 4:1 ratio)
- Vocabulary: 65,536 tokens (extended GPT-2 tokenizer)
- Context window: 2048 tokens
- Training data: 20B tokens from FineWeb-Edu (educational score ≥ 3.0)

## Essential Commands

### Training Commands

**Run overfitting test (verify model can learn):**
```bash
python test_overfit.py
```
Expected: Loss < 0.5 within 500 steps (30-60 minutes)

**Start full training (multi-GPU with FSDP):**
```bash
./launch_training.sh
```
This auto-detects GPUs and starts distributed training (~4-5 days on 6x H200)

**Single GPU training (for testing):**
```bash
./launch_training.sh single
```

**Debug mode (verbose output):**
```bash
./launch_training.sh debug
```

**Direct torchrun command:**
```bash
torchrun --nproc_per_node=6 train.py --config config.yaml
```

### Monitoring Commands

**Watch training logs:**
```bash
tail -f logs/training.log
```

**Monitor GPU utilization:**
```bash
nvidia-smi -l 1
```
Should show ~95%+ utilization during training.

**Monitor specific metrics:**
```bash
watch -n 1 nvidia-smi --query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw --format=csv
```

### Inference Commands

**Generate from trained model:**
```bash
python inference.py --prompt "Once upon a time" --max_tokens 100
```

**Interactive generation:**
```bash
python inference.py --interactive
```

**From specific checkpoint:**
```bash
python inference.py --model_dir ./trained_model --interactive
```

### Testing Commands

**Test model architecture:**
```bash
python model.py
```
Runs forward pass tests and reports parameter count.

**Verify tokenizer:**
```bash
python prepare_tokenizer.py
```

## Architecture Deep Dive

### Model Components (model.py)

**Key Classes:**
- `GPT`: Main model class orchestrating all components
- `TransformerBlock`: Single transformer layer with pre-normalization
- `GroupedQueryAttention`: GQA implementation with Flash Attention 2
- `RotaryEmbedding`: RoPE position encoding (precomputes cos/sin)
- `RMSNorm`: Efficient normalization layer
- `SwiGLU`: Gated activation function (3-projection FFN)

**Critical Implementation Details:**
1. **RoPE Application**: Applied to Q and K in attention layer, NOT to embeddings. The `apply_rotary_emb()` function expects shape `(batch, seq_len, n_heads, head_dim)`.

2. **GQA Mechanism**: K and V projections have `n_kv_heads` (4) while Q has `n_heads` (16). KV heads are expanded via `repeat_interleave()` to match query heads (4:1 ratio).

3. **Flash Attention Integration**: When enabled, tensors remain in `(batch, seq_len, n_heads, head_dim)` layout. Flash Attention handles causal masking internally.

4. **Stable Embedding**: Embeddings are scaled by `sqrt(d_model)` for training stability (line 442 in model.py).

5. **Tied Embeddings**: Output projection reuses input embedding weights via `F.linear(x, self.token_embeddings.weight)` when `tie_word_embeddings=True`.

### Training Pipeline (train.py)

**FSDP Configuration:**
- Sharding strategy: `FULL_SHARD` (ZeRO-3 equivalent)
- Auto-wrap policy: Wraps at `TransformerBlock` level using `functools.partial`
- Mixed precision: BF16 for params/gradients, FP32 for buffers
- Backward prefetch: `BACKWARD_PRE` for overlapping computation
- `use_orig_params=True` (required for torch.compile compatibility)

**Data Pipeline:**
- Streaming from HuggingFace datasets (FineWeb-Edu)
- Token packing: Multiple documents packed into fixed-length sequences
- EOS tokens inserted between documents
- Sequences of length `seq_length + 1` are created (input is `[:-1]`, labels are `[1:]`)

**Gradient Accumulation:**
The effective batch size calculation:
```
tokens_per_batch = micro_batch_size * seq_length * grad_accum_steps * num_gpus
```
For config: `8 * 2048 * 21 * 6 = 2,097,152` (2M tokens)

**Learning Rate Schedule:**
- Warmup: 3% of total steps (linear)
- Decay: Cosine decay to 10% of peak LR
- Peak LR: 4e-4

**Key Training Metrics:**
- `compute_mfu()`: Model FLOPs Utilization (~6 * params * 3 * tokens_per_sec)
- Expected MFU: 40-60% on H200 GPUs
- Target throughput: >60,000 tokens/sec on 6x H200

### Configuration System (config.yaml)

**Critical Parameters:**

1. **Model Scaling**: To change model size, adjust:
   - `n_layers`: Number of transformer blocks
   - `d_model`: Hidden dimension (must be divisible by n_heads)
   - `n_heads` / `n_kv_heads`: Query/KV head counts (n_heads % n_kv_heads == 0)
   - `intermediate_size`: FFN dimension (~8/3 * d_model for SwiGLU)

2. **Training Scale**:
   - `total_tokens`: Training budget (currently 20B)
   - `total_steps = total_tokens / global_batch_size`

3. **Memory Management**:
   - `micro_batch_size`: Per-GPU batch size (reduce if OOM)
   - `gradient_accumulation_steps`: Adjust to maintain global batch size
   - `gradient_checkpointing`: Trades compute for memory

4. **FSDP Configuration**:
   - `min_num_params`: Config parameter (not used by transformer_auto_wrap_policy)
   - Wrap policy created using `functools.partial` (see train.py:152-155)

## Common Development Patterns

### Modifying the Model Architecture

When changing transformer architecture in `model.py`:
1. Update `GPTConfig` dataclass with new parameters
2. Modify the relevant component class (e.g., `TransformerBlock`)
3. Update `config.yaml` with new parameters
4. Run `python model.py` to verify forward pass works
5. Run `python test_overfit.py` to ensure model can still learn

### Adding New Attention Mechanisms

The attention is implemented in `GroupedQueryAttention.forward()`:
- RoPE is applied at lines 229-231
- Flash Attention is called at lines 240-248
- Fallback standard attention at lines 250-272

To modify attention:
1. Add parameters to `GPTConfig`
2. Modify `GroupedQueryAttention.__init__()` and `forward()`
3. Ensure compatibility with Flash Attention tensor layouts

### Adjusting Training Scale

To scale training (e.g., from 20B to 100B tokens):
1. Update `training.total_tokens` in config.yaml
2. Recalculate: `total_steps = total_tokens / global_batch_size`
3. Check warmup steps: `warmup_steps = total_steps * warmup_ratio`
4. Estimated time: `(total_steps * time_per_step) / (3600 * 24)` days

### Resuming from Checkpoint

1. Edit `config.yaml`:
   ```yaml
   misc:
     resume_from_checkpoint: "checkpoints/checkpoint_step_5000.pt"
   ```
2. Launch training normally (will auto-resume)
3. Step counter and optimizer state are restored

### Debugging Training Issues

**NaN/Inf losses:**
- Check gradient norm in logs (should be < 1.0 after clipping)
- Reduce learning rate in config.yaml
- Verify data has no corrupted samples
- Check if loss computation overflows (should use BF16)

**Low throughput (<40k tokens/sec):**
- Verify Flash Attention is active (check logs for "Flash Attention" message)
- Check all GPUs are utilized: `nvidia-smi`
- Increase `num_workers` in data config if CPU-bound
- Profile with `misc.profile: true` in config

**OOM errors:**
- Reduce `micro_batch_size` (e.g., 8 → 4)
- Increase `gradient_accumulation_steps` proportionally
- Verify `gradient_checkpointing: true`
- Check if model size matches GPU memory

## Important Implementation Notes

1. **Flash Attention Requirement**: This codebase REQUIRES Flash Attention 2. It will fail if `use_flash_attention: false` because the non-Flash code path is a minimal fallback. Install with: `pip install flash-attn --no-build-isolation`

2. **FSDP State Dict Handling**: When saving the final model (train.py:432-439), must use `StateDictType.FULL_STATE_DICT` with `rank0_only=True` to gather sharded weights to rank 0.

3. **Tokenizer Extension**: The tokenizer starts from GPT-2 (50,257 tokens) and extends to 65,536. Additional tokens are random embeddings. See prepare_tokenizer.py.

4. **BF16 Precision**: The codebase uses BF16 (not FP16) because:
   - Better numerical stability for training
   - No loss scaling needed
   - H200 GPUs have optimized BF16 tensor cores
   - Flash Attention 2 works better with BF16

5. **Gradient Checkpointing**: When enabled, must call `model.gradient_checkpointing_enable()` BEFORE FSDP wrapping (line 288 in train.py). The model's forward pass uses `torch.utils.checkpoint.checkpoint` to trade compute for memory.

6. **W&B Integration**: Environment variables loaded from `.env` file:
   - `WANDB_API_KEY`: Required for logging
   - `HF_TOKEN`: Required for FineWeb-Edu dataset access

## File Structure Context

- `model.py`: Core architecture (578 lines, all model components)
- `train.py`: Training loop with FSDP (473 lines, data + optimization)
- `config.yaml`: All hyperparameters (268 lines, extensively commented)
- `inference.py`: Text generation (150 lines, simple inference API)
- `test_overfit.py`: Sanity check (151 lines, trains on 100 samples)
- `prepare_tokenizer.py`: Extends GPT-2 tokenizer to 65k vocab
- `launch_training.sh`: Convenience script for torchrun

## Expected Training Timeline

1. **Overfitting test**: 30-60 minutes (verify model works)
2. **Main training**: ~4-5 days for 20B tokens on 6x H200
   - ~9,536 total steps (2M tokens per step)
   - Checkpoints saved every 1000 steps
   - Final loss target: <2.5 (perplexity <15)
3. **Evaluation**: 30-60 minutes (run benchmarks with lm_eval)

**Progress Milestones (approximate):**
- 6 hours: Loss 11 → 8 (1.5B tokens)
- 12 hours: Loss 8 → 6 (3B tokens)
- 1 day: Loss 6 → 5 (6B tokens)
- 2 days: Loss 5 → 4 (12B tokens)
- 4 days: Loss 4 → 3 (18B tokens)
- 5 days: Loss 3 → 2.3 (20B tokens, complete)

## Evaluation and Benchmarking

After training completes, evaluate with lm_eval:
```bash
lm_eval --model hf \
    --model_args pretrained=./trained_model \
    --tasks hellaswag,arc_easy,arc_challenge,mmlu \
    --batch_size 4
```

**Expected scores for 1B model on 20B tokens:**
- HellaSwag: 40-45%
- ARC-Easy: 55-60%
- ARC-Challenge: 30-35%
- MMLU: 30-35%
