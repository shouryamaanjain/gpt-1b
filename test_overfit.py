"""
Overfitting test to verify the model can learn.
Trains on a small dataset until near-zero loss.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import GPT2Tokenizer
from model import GPT, GPTConfig
from tqdm import tqdm
import yaml


def load_config(config_path: str = "config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_tiny_dataset(tokenizer, num_samples=100, seq_length=128):
    """Create a tiny dataset for overfitting test."""
    print(f"Creating tiny dataset with {num_samples} samples...")

    # Sample texts (repeating to make it easy to overfit)
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Hello world, this is a test of the GPT model.",
        "Machine learning is fascinating and powerful.",
        "Training language models requires lots of data.",
        "This is sample text number five in our dataset.",
    ] * (num_samples // 5 + 1)

    texts = texts[:num_samples]

    # Tokenize
    all_input_ids = []
    all_labels = []

    for text in texts:
        tokens = tokenizer.encode(text, max_length=seq_length + 1, truncation=True, padding='max_length')
        input_ids = tokens[:-1]
        labels = tokens[1:]

        all_input_ids.append(input_ids)
        all_labels.append(labels)

    input_ids_tensor = torch.tensor(all_input_ids, dtype=torch.long)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    return TensorDataset(input_ids_tensor, labels_tensor)


def test_overfitting():
    """Run overfitting test."""
    print("="  * 80)
    print("OVERFITTING TEST")
    print("=" * 80)

    # Load config
    config = load_config()

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("./tokenizer")

    # Create small model config for faster testing
    model_config = GPTConfig(
        n_layers=config['model']['n_layers'],
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_kv_heads=config['model']['n_kv_heads'],
        head_dim=config['model']['head_dim'],
        intermediate_size=config['model']['intermediate_size'],
        vocab_size=config['model']['vocab_size'],
        max_seq_len=128,  # Smaller for test
    )

    # Create model
    print("\nCreating model...")
    model = GPT(model_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Convert to BF16 for Flash Attention
    if device.type == "cuda":
        model = model.to(torch.bfloat16)
        print(f"Model on {device} with BF16 precision")
    else:
        print(f"Model on {device}")

    # Create tiny dataset
    dataset = create_tiny_dataset(tokenizer, num_samples=100, seq_length=128)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Training loop
    print("\nStarting overfitting test...")
    print("Target: Loss < 0.5 (ideally < 0.1)")
    print("-" * 80)

    model.train()
    max_steps = 500
    target_loss = 0.5

    for step in range(max_steps):
        total_loss = 0
        num_batches = 0

        for batch in dataloader:
            input_ids, labels = [x.to(device) for x in batch]

            # Forward pass
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits, loss = model(input_ids, labels=labels)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches

        if (step + 1) % 10 == 0:
            print(f"Step {step + 1}/{max_steps} | Loss: {avg_loss:.6f}")

        # Check if we've achieved target loss
        if avg_loss < target_loss:
            print(f"\n✓ Successfully overfit! Reached loss {avg_loss:.6f} < {target_loss}")
            print("Model can learn and optimize correctly.")
            return True

    print(f"\n✗ Did not reach target loss. Final loss: {avg_loss:.6f}")
    print("This might indicate a problem with the model or training setup.")
    return False


if __name__ == "__main__":
    success = test_overfitting()
    if success:
        print("\nOverfitting test PASSED ✓")
        exit(0)
    else:
        print("\nOverfitting test FAILED ✗")
        exit(1)
