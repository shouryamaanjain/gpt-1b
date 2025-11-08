# GPT-1B Training Project

A state-of-the-art 1 billion parameter GPT model trained from scratch using modern architecture improvements.

## Architecture Features

- **Flash Attention 2**: 2-4x faster attention computation
- **Rotary Position Embeddings (RoPE)**: Better position encoding
- **Grouped Query Attention (GQA)**: 5:1 ratio for efficient KV cache
- **SwiGLU Activation**: Better performance than GELU
- **RMSNorm**: Faster normalization than LayerNorm
- **No Bias in Linear Layers**: Modern practice for efficiency

## Model Specifications

- **Parameters**: ~1.19B (1 billion)
- **Layers**: 24 transformer blocks
- **Hidden Dimension**: 2048
- **Attention Heads**: 16 (query) / 4 (key-value)
- **Vocabulary Size**: 65,536 tokens
- **Sequence Length**: 2048 tokens
- **Context Window**: 2048 tokens

## Training Configuration

- **Dataset**: FineWeb-Edu (20 billion tokens)
- **Batch Size**: 2M tokens (effective)
- **Learning Rate**: 4e-4 (peak)
- **Optimizer**: AdamW (β1=0.9, β2=0.95)
- **Precision**: BF16
- **Hardware**: 6x NVIDIA H200 (144GB each)
- **Parallelization**: FSDP (Fully Sharded Data Parallel)

## Project Structure

```
/workspace/gpt/
├── config.yaml              # Main configuration file
├── .env                     # Environment variables (HF token, W&B key)
├── model.py                 # Model architecture
├── train.py                 # Main training script
├── test_overfit.py          # Overfitting test
├── inference.py             # Inference script
├── prepare_tokenizer.py     # Tokenizer setup
├── tokenizer/               # Tokenizer files (65536 vocab)
├── checkpoints/             # Training checkpoints
├── trained_model/           # Final model weights
└── logs/                    # Training logs

## Quick Start

### 1. Environment Setup

Already completed:
- ✅ Python 3.11 environment
- ✅ PyTorch 2.4.0 with CUDA 12.4
- ✅ Flash Attention 2.8.3
- ✅ All dependencies installed
- ✅ 6x H200 GPUs detected

### 2. Run Overfitting Test (30-60 min)

Test that the model can learn:

```bash
python test_overfit.py
```

This should achieve loss < 0.5 within 500 steps, confirming the model works correctly.

### 3. Run Full Training (10-12 hours)

#### Single GPU (for testing):
```bash
python train.py --config config.yaml
```

#### Multi-GPU with FSDP (recommended):
```bash
torchrun --nproc_per_node=6 train.py --config config.yaml
```

### 4. Monitor Training

Training metrics are logged to:
- Console output (every 10 steps)
- Weights & Biases dashboard
- Checkpoints saved every 1000 steps

Expected metrics:
- **Throughput**: >60,000 tokens/sec on 6x H200
- **MFU**: 40-60% (Model FLOPs Utilization)
- **Final Loss**: <2.5
- **Final Perplexity**: <20

### 5. Run Inference

After training completes:

```bash
# Single prompt
python inference.py --prompt "Once upon a time" --max_tokens 100

# Interactive mode
python inference.py --interactive

# From checkpoint
python inference.py --model_dir ./trained_model --interactive
```

## Configuration

Edit `config.yaml` to adjust hyperparameters:

### Key Parameters to Tune:

**Learning Rate** (3e-4 to 6e-4):
```yaml
training:
  learning_rate: 4.0e-4
```

**Batch Size** (affects memory and throughput):
```yaml
training:
  micro_batch_size: 8        # Per GPU (tune: 4, 8, 16, 32)
  gradient_accumulation_steps: 21
```

**Training Scale**:
```yaml
training:
  total_tokens: 20_000_000_000  # 20B tokens
```

**Data Filtering**:
```yaml
data:
  min_edu_score: 3.0  # Educational quality threshold (2.5-5)
```

## Monitoring & Debugging

### Check GPU Utilization

```bash
nvidia-smi -l 1
```

Should show ~95%+ GPU utilization during training.

### View Logs

```bash
tail -f logs/training.log
```

### Weights & Biases

Training metrics automatically logged to W&B dashboard:
- Loss curves
- Learning rate schedule
- Throughput (tokens/sec)
- GPU memory usage
- MFU (Model FLOPs Utilization)

## Checkpointing

Checkpoints saved automatically:
- **Every 1000 steps**: `checkpoints/checkpoint_step_N.pt`
- **Final model**: `trained_model/`

Resume from checkpoint:
```yaml
misc:
  resume_from_checkpoint: "checkpoints/checkpoint_step_5000.pt"
```

## Evaluation

### During Training
- Validation loss computed every 500 steps
- Perplexity tracked continuously

### Post-Training Benchmarks
Run evaluation on standard benchmarks:
```bash
lm_eval --model hf \
    --model_args pretrained=./trained_model \
    --tasks hellaswag,arc_easy,arc_challenge,mmlu \
    --batch_size 4
```

Expected scores (1B model on 20B tokens):
- HellaSwag: ~40-45%
- ARC-Easy: ~55-60%
- ARC-Challenge: ~30-35%
- MMLU: ~30-35%

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size:
```yaml
training:
  micro_batch_size: 4  # Reduce from 8
```

Or increase gradient accumulation:
```yaml
training:
  gradient_accumulation_steps: 42  # Increase from 21
```

### Low Throughput

Check:
1. All 6 GPUs are being used: `nvidia-smi`
2. Flash Attention is enabled: Check logs for "Flash Attention" message
3. Data loading not bottlenecking: Increase `num_workers`

### NaN/Inf Losses

- Check learning rate (may be too high)
- Verify gradient clipping is enabled
- Check data quality (no corrupted samples)

## Performance Optimization

Already implemented:
- ✅ Flash Attention 2 (2-4x speedup)
- ✅ FSDP for efficient multi-GPU training
- ✅ Gradient checkpointing (memory efficient)
- ✅ BF16 mixed precision
- ✅ Token packing (efficient sequence packing)
- ✅ Optimized data loading (prefetching, pin_memory)
- ✅ Modern architecture (RoPE, GQA, SwiGLU, RMSNorm)

Potential additions:
- torch.compile() (enabled in config, may need PyTorch 2.0+)
- Tensor parallelism (if model doesn't fit in memory)

## Training Timeline

1. **Overfitting Test**: 30-60 minutes
   - Verify model can learn on small dataset
   - Check for bugs and setup issues

2. **Main Training**: 4-5 days
   - Train on 20B tokens
   - Automatic checkpointing
   - W&B monitoring

3. **Evaluation**: 30-60 minutes
   - Run benchmarks
   - Test inference
   - Analyze results

**Total**: ~4-5 days for complete training pipeline

## Next Steps

1. ✅ Run overfitting test: `python test_overfit.py`
2. ⏸️ Start main training: `torchrun --nproc_per_node=6 train.py`
3. ⏸️ Monitor W&B dashboard
4. ⏸️ Evaluate final model
5. ⏸️ Document results and lessons learned

## Citation

If you use this code, please cite:

```bibtex
@software{gpt1b_2025,
  title={GPT-1B: Modern GPT Training with Flash Attention 2},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/gpt-1b}
}
```

## License

MIT License - feel free to use for research and commercial applications.

## Acknowledgments

- Flash Attention 2: Tri Dao et al.
- FineWeb-Edu dataset: HuggingFace
- Architecture inspirations: LLaMA, Mistral, GPT-NeoX
# gpt-1b
# gpt-1b
