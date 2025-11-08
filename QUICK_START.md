# 🚀 QUICK START - GPT-1B Training

## ✅ ALL ISSUES FIXED - READY TO TRAIN

### What Changed
1. ✅ **Fixed bug**: `min_num_params: '1e6'` → `1000000` (config parsing error)
2. ✅ **Scaled model**: 500M → **1.19B parameters** (2.4x larger)
3. ✅ **Scaled training**: 2.5B → **20B tokens** (8x more data)
4. ✅ **Updated dataset**: Using full FineWeb-Edu
5. ✅ **Verified working**: Overfitting test passed ✓

## 📊 Current Configuration

**Model**: 1.19 Billion Parameters
- 24 layers, 2048 hidden dim, 16/4 attention heads (GQA)
- Flash Attention 2, RoPE, SwiGLU, RMSNorm
- All modern architecture improvements

**Training**: 20 Billion Tokens
- FineWeb-Edu dataset (score ≥ 3.0)
- ~9,536 training steps
- 2M token batches
- ~4-5 days on 6x H200 GPUs

## 🎯 START TRAINING

### Single Command
```bash
cd /workspace/gpt
./launch_training.sh
```

That's it! Training will:
- Auto-detect 6 GPUs
- Load FineWeb-Edu dataset
- Train for 20B tokens (~9,536 steps)
- Save checkpoints every 1000 steps
- Log to W&B automatically
- Complete in ~4-5 days

## 📈 Monitor Progress

### Real-Time
```bash
# Watch logs
tail -f logs/training.log

# Watch GPUs
watch -n 1 nvidia-smi

# W&B Dashboard
# https://wandb.ai/emplode/gpt-1b-training
```

### Expected Progress
```
Hour 0-6:   Loss 11 → 8, ~1.5B tokens
Hour 6-12:  Loss 8 → 6, ~3B tokens
Hour 12-24: Loss 6 → 5, ~6B tokens
Day 2:      Loss 5 → 4, ~12B tokens
Day 3:      Loss 4 → 3.5, ~15B tokens
Day 4:      Loss 3.5 → 3, ~18B tokens
Day 5:      Loss 3 → 2.3, ~20B tokens ✓
```

## 🎯 Key Metrics

**Target Performance:**
- Final Loss: <2.5 (aiming for 2.3)
- Perplexity: <15
- Throughput: >60,000 tokens/sec
- MFU: 40-60%

**Checkpoints Saved:**
- Every 1000 steps (10 total)
- Final model at step 9536
- Location: `/workspace/gpt/trained_model/`

## 🔍 Troubleshooting

### If training stops
```bash
# Check what went wrong
tail -100 logs/training.log

# Resume from checkpoint (edit config.yaml)
misc:
  resume_from_checkpoint: "checkpoints/checkpoint_step_5000.pt"
```

### If OOM (Out of Memory)
Edit `config.yaml`:
```yaml
training:
  micro_batch_size: 4  # Reduce from 8
  gradient_accumulation_steps: 42  # Double from 21
```

### If slow (<40k tokens/sec)
Check:
1. All 6 GPUs active: `nvidia-smi`
2. Flash Attention enabled (in logs)
3. Data loading not bottleneck

## 📊 Expected Results

### Benchmark Performance (1B model on 20B tokens)
```
HellaSwag:      40-45%
ARC-Easy:       55-60%
ARC-Challenge:  30-35%
MMLU:           30-35%
TruthfulQA:     35-40%
```

Better than 500M baseline by ~10-15%!

## 🎉 Ready to Go!

Everything tested and verified:
- ✅ Configuration fixed
- ✅ 1.19B model working
- ✅ Overfitting test passed
- ✅ 6x H200 GPUs detected
- ✅ Data pipeline ready
- ✅ W&B logging active

**Start training now:**
```bash
./launch_training.sh
```

See you in 4-5 days! 🚀
