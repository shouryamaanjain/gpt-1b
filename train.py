"""
Main training script for GPT-1B with FSDP, Flash Attention 2, and all optimizations.

This comprehensive training script includes:
- Data loading from FineWeb-Edu with streaming
- FSDP for multi-GPU training
- Gradient accumulation
- Mixed precision (BF16)
- W&B logging
- Checkpointing
- Learning rate scheduling
- All performance optimizations
"""

import os
import math
import time
import yaml
from dataclasses import dataclass, asdict
from functools import partial
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    BackwardPrefetch,
    MixedPrecision,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import torch.distributed as dist

from transformers import GPT2Tokenizer
from datasets import load_dataset
import wandb
from tqdm import tqdm

# Import our model
from model import GPT, GPTConfig, TransformerBlock


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        return local_rank, dist.get_rank(), dist.get_world_size()
    else:
        # Single GPU training
        torch.cuda.set_device(0)
        return 0, 0, 1


class FineWebDataset(IterableDataset):
    """Streaming dataset for FineWeb-Edu with token packing."""

    def __init__(
        self,
        tokenizer,
        split: str = "train",
        seq_length: int = 2048,
        min_edu_score: float = 3.0,
        streaming: bool = True,
    ):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.min_edu_score = min_edu_score

        # Load FineWeb-Edu dataset
        print(f"Loading FineWeb-Edu dataset ({split})...")
        self.dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            split=split,
            streaming=streaming,
        )

        # Filter by educational score
        self.dataset = self.dataset.filter(
            lambda x: x.get("score", 0) >= self.min_edu_score
        )

        self.buffer = []
        self.buffer_size = 0

    def __iter__(self):
        """Iterate through dataset with token packing."""
        for example in self.dataset:
            text = example.get("text", "")
            if not text:
                continue

            # Tokenize
            tokens = self.tokenizer.encode(text, add_special_tokens=False)

            # Add to buffer
            self.buffer.extend(tokens)
            self.buffer.extend([self.tokenizer.eos_token_id])  # Add EOS token between documents

            # Yield packed sequences
            while len(self.buffer) >= self.seq_length + 1:
                # Extract sequence of length seq_length + 1
                sequence = self.buffer[:self.seq_length + 1]
                self.buffer = self.buffer[self.seq_length:]

                # Create input and target
                input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
                labels = torch.tensor(sequence[1:], dtype=torch.long)

                yield {
                    'input_ids': input_ids,
                    'labels': labels,
                }


def create_dataloader(tokenizer, config: Dict, split: str = "train"):
    """Create dataloader with efficient settings."""
    dataset = FineWebDataset(
        tokenizer=tokenizer,
        split=split,
        seq_length=config['training']['sequence_length'],
        min_edu_score=config['data']['min_edu_score'],
        streaming=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['micro_batch_size'],
        num_workers=config['data']['num_workers'],
        prefetch_factor=config['data']['prefetch_factor'],
        pin_memory=config['data']['pin_memory'],
    )

    return dataloader


def create_fsdp_model(model: nn.Module, config: Dict) -> FSDP:
    """Wrap model with FSDP for distributed training."""
    # Auto wrap policy for transformer blocks
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock},
    )

    # Mixed precision policy - MUST include param_dtype for Flash Attention
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    mixed_precision_policy = MixedPrecision(
        param_dtype=torch.bfloat16,      # Parameters stored in bf16
        reduce_dtype=torch.bfloat16,      # Gradient reduction in bf16
        buffer_dtype=torch.bfloat16,      # Buffers in bf16 (changed from fp32)
    )

    # Wrap with FSDP
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=config['fsdp']['use_orig_params'],
    )

    return model


def get_lr_scheduler(optimizer, config: Dict, total_steps: int):
    """Create learning rate scheduler with warmup and cosine decay."""
    warmup_steps = int(total_steps * config['training']['warmup_ratio'])
    min_lr = config['training']['learning_rate'] * config['training']['min_lr_ratio']
    max_lr = config['training']['learning_rate']

    def lr_lambda(step):
        if step < warmup_steps:
            # Linear warmup
            return step / warmup_steps
        else:
            # Cosine decay
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return config['training']['min_lr_ratio'] + (1 - config['training']['min_lr_ratio']) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_mfu(model_params: int, tokens_per_sec: float, device_flops: float = 1e15) -> float:
    """
    Compute Model FLOPs Utilization (MFU).

    Args:
        model_params: Number of model parameters
        tokens_per_sec: Tokens processed per second
        device_flops: Peak FLOPS of device (H200: ~1 PFLOPS BF16)

    Returns:
        MFU as a percentage
    """
    # Approximate FLOPs per token for transformer
    # Forward: ~6 * model_params
    # Backward: ~2 * forward
    flops_per_token = 6 * model_params * 3  # 3x for forward + backward
    achieved_flops = flops_per_token * tokens_per_sec
    mfu = achieved_flops / device_flops * 100
    return mfu


def train(config_path: str = "config.yaml"):
    """Main training function."""
    # Load configuration
    config = load_config(config_path)

    # Setup distributed training
    local_rank, rank, world_size = setup_distributed()
    is_main_process = (rank == 0)

    if is_main_process:
        print("=" * 80)
        print("GPT-1B Training")
        print("=" * 80)
        print(f"\nConfiguration loaded from: {config_path}")
        print(f"World size: {world_size}")
        print(f"GPUs: {world_size}")

    # Load environment variables
    if is_main_process and config['logging']['use_wandb']:
        # Load environment variables from .env
        from dotenv import load_dotenv
        load_dotenv()

        # Initialize W&B
        wandb.init(
            project=config['logging']['wandb_project'],
            config=config,
            name=config['logging'].get('wandb_run_name'),
        )

    # Load tokenizer
    if is_main_process:
        print("\nLoading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("./tokenizer")
    tokenizer.model_max_length = config['model']['max_seq_len']  # Set to 2048 to avoid warnings

    # Create model configuration
    model_config = GPTConfig(
        n_layers=config['model']['n_layers'],
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_kv_heads=config['model']['n_kv_heads'],
        head_dim=config['model']['head_dim'],
        intermediate_size=config['model']['intermediate_size'],
        vocab_size=config['model']['vocab_size'],
        max_seq_len=config['model']['max_seq_len'],
        activation=config['model']['activation'],
        use_flash_attention=config['model']['use_flash_attention'],
        use_rope=config['model']['use_rope'],
        use_rmsnorm=config['model']['use_rmsnorm'],
        use_bias=config['model']['use_bias'],
        tie_word_embeddings=config['model']['tie_word_embeddings'],
        dropout=config['model']['dropout'],
        attention_dropout=config['model']['attention_dropout'],
        residual_dropout=config['model']['residual_dropout'],
        initializer_range=config['model']['initializer_range'],
        use_stable_embedding=config['training']['use_stable_embedding'],
    )

    # Create model
    if is_main_process:
        print("\nCreating model...")
    model = GPT(model_config)
    model_params = model.get_num_params()

    if is_main_process:
        print(f"Model parameters: {model_params / 1e6:.2f}M")

    # Enable gradient checkpointing BEFORE FSDP wrapping
    if config['training']['gradient_checkpointing']:
        model.gradient_checkpointing_enable()
        if is_main_process:
            print("Gradient checkpointing enabled")

    # Move to GPU (stay in fp32, FSDP will handle bf16 conversion)
    model = model.to(local_rank)

    if world_size > 1:
        model = create_fsdp_model(model, config)
        if is_main_process:
            print("Model wrapped with FSDP")

    # Compile model if requested
    if config['training'].get('compile_model', False):
        if is_main_process:
            print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        betas=(config['training']['adam_beta1'], config['training']['adam_beta2']),
        eps=config['training']['adam_epsilon'],
        weight_decay=config['training']['weight_decay'],
    )

    # Calculate total steps
    total_tokens = config['training']['total_tokens']
    tokens_per_batch = (
        config['training']['micro_batch_size'] *
        config['training']['sequence_length'] *
        config['training']['gradient_accumulation_steps'] *
        world_size
    )
    total_steps = total_tokens // tokens_per_batch

    if is_main_process:
        print(f"\nTraining configuration:")
        print(f"  Total tokens: {total_tokens:,}")
        print(f"  Tokens per batch: {tokens_per_batch:,}")
        print(f"  Total steps: {total_steps:,}")
        print(f"  Gradient accumulation steps: {config['training']['gradient_accumulation_steps']}")

    # Create learning rate scheduler
    scheduler = get_lr_scheduler(optimizer, config, total_steps)

    # Create dataloader
    if is_main_process:
        print("\nCreating dataloader...")
    train_dataloader = create_dataloader(tokenizer, config, split="train")

    # Training loop
    if is_main_process:
        print("\nStarting training...")
        print("=" * 80)

    model.train()
    step = 0
    tokens_processed = 0
    start_time = time.time()
    log_interval = config['logging']['log_interval']

    scaler = torch.amp.GradScaler('cuda', enabled=False)  # Not needed for BF16

    for batch_idx, batch in enumerate(train_dataloader):
        if step >= total_steps:
            break

        # Move batch to GPU
        input_ids = batch['input_ids'].to(local_rank)
        labels = batch['labels'].to(local_rank)

        # Forward pass with mixed precision
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits, loss = model(input_ids, labels=labels)
            loss = loss / config['training']['gradient_accumulation_steps']

        # Backward pass
        loss.backward()

        # Gradient accumulation
        if (batch_idx + 1) % config['training']['gradient_accumulation_steps'] == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['max_grad_norm']
            )

            # Optimizer step
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # Update step counter
            step += 1
            tokens_processed += tokens_per_batch

            # Logging
            if step % log_interval == 0 and is_main_process:
                elapsed_time = time.time() - start_time
                tokens_per_sec = tokens_processed / elapsed_time
                mfu = compute_mfu(model_params, tokens_per_sec)

                lr = scheduler.get_last_lr()[0]
                loss_val = loss.item() * config['training']['gradient_accumulation_steps']

                print(f"Step {step}/{total_steps} | Loss: {loss_val:.4f} | LR: {lr:.2e} | "
                      f"Tokens/sec: {tokens_per_sec:.0f} | MFU: {mfu:.2f}%")

                # W&B logging
                if config['logging']['use_wandb']:
                    wandb.log({
                        'train/loss': loss_val,
                        'train/perplexity': math.exp(min(loss_val, 20)),
                        'train/learning_rate': lr,
                        'train/tokens_per_second': tokens_per_sec,
                        'train/mfu': mfu,
                        'train/step': step,
                        'train/tokens_processed': tokens_processed,
                    }, step=step)

            # Checkpointing
            if step % config['checkpointing']['save_interval'] == 0 and is_main_process:
                checkpoint_path = Path(config['checkpointing']['checkpoint_dir']) / f"checkpoint_step_{step}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

                # Save checkpoint
                torch.save({
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'config': config,
                    'tokens_processed': tokens_processed,
                }, checkpoint_path)

                print(f"Checkpoint saved: {checkpoint_path}")

    # Save final model
    if is_main_process:
        print("\nTraining complete! Saving final model...")
        final_dir = Path(config['checkpointing']['final_checkpoint_dir'])
        final_dir.mkdir(parents=True, exist_ok=True)

        # Unwrap FSDP model if needed
        if world_size > 1:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
                state_dict = model.state_dict()
        else:
            state_dict = model.state_dict()

        # Save model weights
        torch.save(state_dict, final_dir / "pytorch_model.bin")

        # Save tokenizer
        tokenizer.save_pretrained(final_dir)

        # Save config
        model_config_dict = asdict(model_config)
        with open(final_dir / "config.json", 'w') as f:
            json.dump(model_config_dict, f, indent=2)

        print(f"Final model saved to: {final_dir}")

        if config['logging']['use_wandb']:
            wandb.finish()

    # Cleanup
    if world_size > 1:
        dist.destroy_process_group()

    print("\nTraining finished successfully!")


if __name__ == "__main__":
    import json
    import argparse

    parser = argparse.ArgumentParser(description="Train GPT-500M")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    train(args.config)
