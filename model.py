"""
GPT Model with Modern Architecture Improvements
- Flash Attention 2
- RoPE (Rotary Position Embeddings)
- SwiGLU/GeGLU activation
- RMSNorm
- Grouped Query Attention (GQA)
- No bias in linear layers
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_attn import flash_attn_func
from torch import Tensor


@dataclass
class GPTConfig:
    """Configuration for GPT model."""
    # Architecture
    n_layers: int = 24
    d_model: int = 1280
    n_heads: int = 10
    n_kv_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 3413
    vocab_size: int = 65536
    max_seq_len: int = 2048

    # Architecture choices
    activation: str = "swiglu"
    use_flash_attention: bool = True
    use_rope: bool = True
    use_rmsnorm: bool = True
    use_bias: bool = False
    tie_word_embeddings: bool = True

    # Regularization
    dropout: float = 0.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0

    # Initialization
    initializer_range: float = 0.02
    use_stable_embedding: bool = True

    def __post_init__(self):
        """Validate configuration."""
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.head_dim == self.d_model // self.n_heads, "head_dim must equal d_model / n_heads"


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    More efficient than LayerNorm as it doesn't subtract mean or add bias.
    Used in LLaMA, Mistral, and other modern LLMs.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, dim)
        # Compute RMS normalization
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE).

    Applies rotary embeddings to queries and keys for position-aware attention.
    Used in GPT-NeoX, LLaMA, PaLM, and many modern LLMs.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute frequency tensor
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos and sin for maximum sequence length
        self._set_cos_sin_cache(max_seq_len)

    def _set_cos_sin_cache(self, seq_len: int):
        """Precompute cos and sin values for RoPE."""
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: Tensor, seq_len: int) -> Tuple[Tensor, Tensor]:
        """Get cos and sin values for the given sequence length."""
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)

        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def rotate_half(x: Tensor) -> Tensor:
    """Rotate half the hidden dims of the input."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embeddings to input tensor.

    Args:
        x: Input tensor of shape (batch, seq_len, n_heads, head_dim)
        cos: Cosine values of shape (seq_len, head_dim)
        sin: Sine values of shape (seq_len, head_dim)

    Returns:
        Tensor with rotary embeddings applied
    """
    # Reshape cos and sin to match x dimensions: (seq_len, head_dim) -> (1, seq_len, 1, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    # Apply the standard RoPE formula: x_rotated = x * cos + rotate_half(x) * sin
    return (x * cos) + (rotate_half(x) * sin)


class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit (SwiGLU) activation.

    More effective than standard GELU/ReLU for language models.
    Used in PaLM, LLaMA, and modern transformers.

    SwiGLU(x) = Swish(W1 @ x) * (W2 @ x)
    where Swish(x) = x * sigmoid(x)
    """

    def __init__(self, dim: int, hidden_dim: int, bias: bool = False):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)  # Gate
        self.w2 = nn.Linear(dim, hidden_dim, bias=bias)  # Up projection
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)  # Down projection

    def forward(self, x: Tensor) -> Tensor:
        # Swish activation: x * sigmoid(x), equivalent to x * σ(x) or SiLU
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention (GQA) with Flash Attention 2.

    GQA is a hybrid between Multi-Head Attention (MHA) and Multi-Query Attention (MQA).
    It groups multiple query heads to share the same key and value heads, reducing
    KV cache size while maintaining quality close to MHA.

    Used in Llama 2, Mistral, and many efficient LLMs.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.use_flash_attention = config.use_flash_attention
        self.attention_dropout = config.attention_dropout

        # Number of query heads per KV head
        self.n_rep = self.n_heads // self.n_kv_heads

        # Q, K, V projections
        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=config.use_bias)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=config.use_bias)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=config.use_bias)

        # Output projection
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=config.use_bias)

        # Dropout
        self.attn_dropout = nn.Dropout(self.attention_dropout)
        self.resid_dropout = nn.Dropout(config.residual_dropout)

    def forward(
        self,
        x: Tensor,
        cos: Optional[Tensor] = None,
        sin: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            cos: Cosine values for RoPE (seq_len, head_dim)
            sin: Sine values for RoPE (seq_len, head_dim)
            mask: Attention mask (not needed for causal attention with Flash Attention)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)  # (batch, seq_len, n_heads * head_dim)
        k = self.k_proj(x)  # (batch, seq_len, n_kv_heads * head_dim)
        v = self.v_proj(x)  # (batch, seq_len, n_kv_heads * head_dim)

        # Reshape for multi-head attention
        q = q.view(batch, seq_len, self.n_heads, self.head_dim)
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # Apply RoPE if provided
        if cos is not None and sin is not None:
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        # Expand K and V to match number of query heads (for GQA)
        if self.n_kv_heads != self.n_heads:
            # Repeat KV heads: (batch, seq_len, n_kv_heads, head_dim) -> (batch, seq_len, n_heads, head_dim)
            k = k.repeat_interleave(self.n_rep, dim=2)
            v = v.repeat_interleave(self.n_rep, dim=2)

        # Use Flash Attention if available and enabled
        if self.use_flash_attention:
            # Flash Attention expects (batch, seq_len, n_heads, head_dim)
            # and automatically handles causal masking
            attn_output = flash_attn_func(
                q, k, v,
                dropout_p=self.attention_dropout if self.training else 0.0,
                causal=True,
                softmax_scale=1.0 / math.sqrt(self.head_dim)
            )
        else:
            # Standard attention (fallback)
            # Transpose to (batch, n_heads, seq_len, head_dim)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # Compute attention scores
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # Apply causal mask
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
                diagonal=1
            )
            attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))

            # Softmax and dropout
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)

            # Weighted sum of values
            attn_output = torch.matmul(attn_weights, v)  # (batch, n_heads, seq_len, head_dim)
            attn_output = attn_output.transpose(1, 2)  # (batch, seq_len, n_heads, head_dim)

        # Reshape and project output
        attn_output = attn_output.reshape(batch, seq_len, self.n_heads * self.head_dim)
        output = self.o_proj(attn_output)
        output = self.resid_dropout(output)

        return output


class TransformerBlock(nn.Module):
    """Transformer block with modern improvements.

    Architecture:
    - RMSNorm instead of LayerNorm
    - Grouped Query Attention with Flash Attention 2
    - SwiGLU activation in FFN
    - Pre-normalization (norm before attention/FFN)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Pre-normalization
        if config.use_rmsnorm:
            self.ln1 = RMSNorm(config.d_model)
            self.ln2 = RMSNorm(config.d_model)
        else:
            self.ln1 = nn.LayerNorm(config.d_model)
            self.ln2 = nn.LayerNorm(config.d_model)

        # Attention
        self.attn = GroupedQueryAttention(config)

        # Feed-forward network
        if config.activation in ["swiglu", "geglu"]:
            self.ffn = SwiGLU(config.d_model, config.intermediate_size, bias=config.use_bias)
        else:
            # Standard FFN with GELU (fallback)
            self.ffn = nn.Sequential(
                nn.Linear(config.d_model, config.intermediate_size, bias=config.use_bias),
                nn.GELU(),
                nn.Linear(config.intermediate_size, config.d_model, bias=config.use_bias),
                nn.Dropout(config.residual_dropout)
            )

    def forward(
        self,
        x: Tensor,
        cos: Optional[Tensor] = None,
        sin: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            cos: Cosine values for RoPE
            sin: Sine values for RoPE

        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        # Attention block with residual connection
        x = x + self.attn(self.ln1(x), cos=cos, sin=sin)

        # FFN block with residual connection
        x = x + self.ffn(self.ln2(x))

        return x


class GPT(nn.Module):
    """GPT Model with modern architecture improvements.

    Architecture features:
    - Rotary Position Embeddings (RoPE)
    - Grouped Query Attention (GQA)
    - Flash Attention 2 for efficient attention computation
    - RMSNorm for faster normalization
    - SwiGLU activation for better performance
    - No bias in linear layers
    - Tied input/output embeddings
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False  # Gradient checkpointing flag

        # Token embeddings
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)

        # Rotary position embeddings
        if config.use_rope:
            self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len)
        else:
            self.rope = None
            # Fallback to learned positional embeddings
            self.position_embeddings = nn.Embedding(config.max_seq_len, config.d_model)

        # Embedding dropout
        self.emb_dropout = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final layer norm
        if config.use_rmsnorm:
            self.ln_f = RMSNorm(config.d_model)
        else:
            self.ln_f = nn.LayerNorm(config.d_model)

        # Output projection (language modeling head)
        if config.tie_word_embeddings:
            self.lm_head = None  # Will use token_embeddings.weight
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

        # Apply special scaled init to residual projections
        for name, param in self.named_parameters():
            if name.endswith('o_proj.weight') or name.endswith('w3.weight'):
                # Scale by depth for residual connections
                torch.nn.init.normal_(param, mean=0.0, std=config.initializer_range / math.sqrt(2 * config.n_layers))

        print(f"Model initialized with {self.get_num_params() / 1e6:.2f}M parameters")

    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Get the number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_embeddings.weight.numel()
            if hasattr(self, 'position_embeddings'):
                n_params -= self.position_embeddings.weight.numel()
        return n_params

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory efficiency."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            input_ids: Input token IDs (batch, seq_len)
            labels: Target token IDs for language modeling loss (batch, seq_len)

        Returns:
            logits: Output logits (batch, seq_len, vocab_size)
            loss: Language modeling loss if labels are provided
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        # Token embeddings
        x = self.token_embeddings(input_ids)  # (batch, seq_len, d_model)

        # Stable embedding scaling (optional)
        if self.config.use_stable_embedding:
            x = x * math.sqrt(self.config.d_model)

        # Position embeddings
        if self.rope is not None:
            # RoPE: Get cos and sin values
            cos, sin = self.rope(x, seq_len)
        else:
            # Learned positional embeddings (fallback)
            positions = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
            x = x + self.position_embeddings(positions)
            cos, sin = None, None

        # Embedding dropout
        x = self.emb_dropout(x)

        # Transformer blocks
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                # Use gradient checkpointing for memory efficiency
                x = torch.utils.checkpoint.checkpoint(
                    block, x, cos, sin, use_reentrant=False
                )
            else:
                x = block(x, cos=cos, sin=sin)

        # Final layer norm
        x = self.ln_f(x)

        # Language modeling head
        if self.lm_head is not None:
            logits = self.lm_head(x)
        else:
            # Tied embeddings: use token embedding weight as output projection
            logits = F.linear(x, self.token_embeddings.weight)

        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Flatten for cross entropy: (batch * seq_len, vocab_size) and (batch * seq_len)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100  # Ignore padding tokens
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Tensor:
        """Generate text autoregressively.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus (top-p) sampling

        Returns:
            Generated token IDs (batch, seq_len + max_new_tokens)
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop context if needed
            input_ids_cond = input_ids if input_ids.size(1) <= self.config.max_seq_len else input_ids[:, -self.config.max_seq_len:]

            # Forward pass
            logits, _ = self(input_ids_cond)

            # Get logits for last token
            logits = logits[:, -1, :] / temperature

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids


def create_model(config: GPTConfig) -> GPT:
    """Factory function to create a GPT model."""
    return GPT(config)


if __name__ == "__main__":
    # Test model creation
    config = GPTConfig()
    model = create_model(config)

    # Move to GPU and convert to BF16 if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        model = model.to(device).to(torch.bfloat16)
        print(f"Model on device: {device} with dtype: bfloat16")
    else:
        model = model.to(device)
        print(f"Model on device: {device}")

    # Test forward pass
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    print("\nTesting forward pass...")
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits, _ = model(input_ids)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {logits.shape}")

    # Test with labels (compute loss)
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits, loss = model(input_ids, labels=labels)
    print(f"Loss: {loss.item():.4f}")

    print("\nModel test successful!")
