"""
Prepare tokenizer for GPT training.
Use GPT-2 tokenizer as base and extend vocabulary if needed.
"""

import os
from transformers import GPT2Tokenizer
import torch


def prepare_tokenizer(output_dir: str = "/workspace/gpt/tokenizer", target_vocab_size: int = 65536):
    """
    Prepare tokenizer for training.

    Args:
        output_dir: Directory to save tokenizer
        target_vocab_size: Target vocabulary size
    """
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    current_vocab_size = len(tokenizer)
    print(f"Current vocabulary size: {current_vocab_size}")
    print(f"Target vocabulary size: {target_vocab_size}")

    # Extend vocabulary to target size if needed
    if current_vocab_size < target_vocab_size:
        num_new_tokens = target_vocab_size - current_vocab_size
        print(f"Adding {num_new_tokens} new tokens to vocabulary...")

        # Create new tokens
        new_tokens = [f"<extra_token_{i}>" for i in range(num_new_tokens)]

        # Add new tokens
        tokenizer.add_tokens(new_tokens)

        print(f"New vocabulary size: {len(tokenizer)}")

    # Set padding token to EOS token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to: {tokenizer.pad_token}")

    # Save tokenizer
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Tokenizer saved to: {output_dir}")

    # Test tokenizer
    print("\nTesting tokenizer...")
    test_text = "Hello, world! This is a test of the GPT tokenizer."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded: {encoded[:10]}... (length: {len(encoded)})")
    print(f"Decoded: {decoded}")

    print("\nTokenizer preparation complete!")
    return tokenizer


if __name__ == "__main__":
    tokenizer = prepare_tokenizer()
