"""
Inference script for the trained GPT model.
Load the model and generate text.
"""

import torch
from transformers import GPT2Tokenizer
from model import GPT, GPTConfig
import json
from pathlib import Path


def load_model(model_dir: str = "/workspace/gpt/trained_model", device: str = "cuda"):
    """Load trained model and tokenizer."""
    model_dir = Path(model_dir)

    print(f"Loading model from {model_dir}...")

    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(model_dir)

    # Load model config
    with open(model_dir / "config.json", 'r') as f:
        config_dict = json.load(f)

    # Create model
    model_config = GPTConfig(**config_dict)
    model = GPT(model_config)

    # Load weights
    checkpoint_path = model_dir / "pytorch_model.bin"
    if checkpoint_path.exists():
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: No checkpoint found at {checkpoint_path}")
        print("Using randomly initialized model")

    model = model.to(device)
    model.eval()

    print(f"Model loaded successfully!")
    print(f"Parameters: {model.get_num_params() / 1e6:.2f}M")

    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    device: str = "cuda"
):
    """Generate text from a prompt."""
    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

    print(f"\nPrompt: {prompt}")
    print("-" * 80)

    # Generate
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

    # Decode
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    new_text = generated_text[len(prompt):]

    print(f"Generated: {new_text}")
    print("-" * 80)

    return generated_text


def interactive_mode(model, tokenizer, device="cuda"):
    """Interactive text generation."""
    print("\n" + "=" * 80)
    print("INTERACTIVE MODE")
    print("=" * 80)
    print("Enter prompts to generate text. Type 'quit' to exit.")
    print()

    while True:
        prompt = input("Prompt: ")

        if prompt.lower() in ['quit', 'exit', 'q']:
            break

        if not prompt.strip():
            continue

        try:
            generate_text(model, tokenizer, prompt, device=device)
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GPT Inference")
    parser.add_argument("--model_dir", type=str, default="/workspace/gpt/trained_model",
                        help="Path to trained model directory")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt for generation")
    parser.add_argument("--max_tokens", type=int, default=100,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--interactive", action="store_true",
                        help="Run in interactive mode")
    args = parser.parse_args()

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.model_dir, device=device)

    # Run inference
    if args.interactive:
        interactive_mode(model, tokenizer, device=device)
    elif args.prompt:
        generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device
        )
    else:
        # Default prompts for testing
        test_prompts = [
            "Once upon a time",
            "The future of artificial intelligence is",
            "In a world where technology",
        ]

        for prompt in test_prompts:
            generate_text(model, tokenizer, prompt, max_new_tokens=50, device=device)
            print()
