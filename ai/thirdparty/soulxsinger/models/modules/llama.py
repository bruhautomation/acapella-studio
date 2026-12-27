# Acapella Studio: dependency-free re-implementation of SoulX-Singer's DiffLlama.
# The original subclassed transformers' LlamaModel (pinned to transformers 4.41.2). This version is pure
# PyTorch with identical parameter names and math (non-causal Llama attention with RoPE, SwiGLU MLP,
# adaptive RMSNorm), so the released checkpoint loads unchanged and any transformers version can coexist.
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :] * 1.0
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class LlamaAdaptiveRMSNorm(nn.Module):
    def __init__(self, hidden_size=1024, eps=1e-6, dim_cond=1024):
        super().__init__()
        self.to_weight = nn.Linear(dim_cond, hidden_size)
        nn.init.zeros_(self.to_weight.weight)
        nn.init.ones_(self.to_weight.bias)
        self.variance_epsilon = eps

    def forward(self, hidden_states, cond_embedding):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        weight = self.to_weight(cond_embedding)
        if len(weight.shape) == 2:
            weight = weight.unsqueeze(1)
        return (weight * hidden_states).to(input_dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids):
        inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        pos = position_ids[:, None, :].float()
        freqs = (inv @ pos).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class LlamaAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(self.head_dim)

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(v, position_ids)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        mask = attention_mask[:, :, :, : k.shape[-2]] if attention_mask is not None else None
        if mask is not None:
            mask = mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out)


class LlamaMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaNARDecoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.self_attn = LlamaAttention(hidden_size, num_heads)
        self.mlp = LlamaMLP(hidden_size, hidden_size * 4)
        self.input_layernorm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)
        self.post_attention_layernorm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)

    def forward(self, hidden_states, cond_embedding, attention_mask=None, position_ids=None, **_):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states, cond_embedding=cond_embedding)
        hidden_states = residual + self.self_attn(hidden_states, attention_mask, position_ids)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states, cond_embedding=cond_embedding)
        hidden_states = residual + self.mlp(hidden_states)
        return (hidden_states,)


class DiffLlama(nn.Module):
    def __init__(self, mel_dim=100, hidden_size=1024, num_heads=16, num_layers=16, dropout=0.1,
                 ffn_dropout=0.1, attention_dropout=0.0, config=None):
        super().__init__()
        self.layers = nn.ModuleList([LlamaNARDecoderLayer(hidden_size, num_heads) for _ in range(num_layers)])
        self.norm = LlamaAdaptiveRMSNorm(hidden_size, dim_cond=hidden_size)
        self.diff_step_embedding = SinusoidalPosEmb(hidden_size)
        self.diff_step_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(),
                                           nn.Linear(hidden_size * 4, hidden_size))
        self.cond_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(),
                                      nn.Linear(hidden_size * 4, hidden_size))
        self.mel_mlp = nn.Sequential(nn.Linear(mel_dim, hidden_size * 4), nn.SiLU(),
                                     nn.Linear(hidden_size * 4, hidden_size))
        self.mel_out_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(),
                                         nn.Linear(hidden_size * 4, mel_dim))
        self.embed_tokens = None
        self.gradient_checkpointing = False

    @staticmethod
    def _expand_mask(mask, dtype, tgt_len):
        bsz, src_len = mask.size()
        expanded = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
        inverted = 1.0 - expanded
        return inverted.masked_fill(inverted.to(torch.bool), torch.finfo(dtype).min)

    def forward(self, x, diffusion_step, cond, x_mask, position_ids: Optional[torch.LongTensor] = None,
                return_dict: Optional[bool] = False, **_):
        batch_size, seq_length, _ = x.shape
        cond_embedding = self.cond_mlp(cond)
        x = self.mel_mlp(x)
        diffusion_step = self.diff_step_embedding(diffusion_step).to(x.device)
        diffusion_step = self.diff_step_mlp(diffusion_step)
        x = x + cond_embedding

        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=x.device).unsqueeze(0)
        else:
            position_ids = position_ids.view(-1, seq_length).long()
        if x_mask is None:
            x_mask = torch.ones((batch_size, seq_length), dtype=torch.bool, device=x.device)
        attention_mask = self._expand_mask(x_mask, x.dtype, seq_length).to(x.device)

        hidden_states = x
        all_layer_hidden_states = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, cond_embedding=diffusion_step, attention_mask=attention_mask,
                                  position_ids=position_ids)[0]
            if return_dict:
                all_layer_hidden_states.append(hidden_states.clone())
        hidden_states = self.norm(hidden_states, cond_embedding=diffusion_step)
        hidden_states = self.mel_out_mlp(hidden_states)
        if return_dict:
            return {"output": hidden_states, "hidden_states": all_layer_hidden_states}
        return hidden_states
