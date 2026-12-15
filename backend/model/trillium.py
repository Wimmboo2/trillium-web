"""Trillium-75M Chessformer Architecture (`backend/model/trillium.py`).

- Input Stem: `(B, 64, 112) -> (B, 64, 768)` linear projection + learned per-square positional
  embeddings + per-square multiplicative & additive gating + mixed-precision-safe RMSNorm.
- Backbone: 15 encoder layers, `d_model=768`, 24 attention heads (`head_dim=32`), compact
  `ffn_dim=1152` (SwiGLU + RMSNorm), and Smolgen dynamic `(B, 24, 64, 64)` attention logit
  biases fused directly via `F.scaled_dot_product_attention(q, k, v, attn_mask=smol_bias.to(q.dtype))`.
- Policy Head: From-to attention query-key dot product `(B, 64, 64)` + dedicated promotion offsets
  gathered via `move_map.py` into `(B, 1858)`.
- Value Head: Pointwise projection pooled across 64 squares -> 3-class WDL logits `(B, 3)`.
- Moves-Left Head (MLH): Pooled projection -> non-negative scalar `plies_left / 100.0` `(B, 1)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.model.move_map import (
    POLICY_GATHER_INDICES,
    PROMO_FROM_FILES,
    PROMO_TO_FILES,
)


@dataclass
class TrilliumConfig:
    in_channels: int = 112
    d_model: int = 768
    n_layers: int = 15
    n_heads: int = 24
    head_dim: int = 32
    ffn_dim: int = 1152
    smol_channels: int = 8
    smol_hidden: int = 64
    smol_gen_sz: int = 16
    policy_dim: int = 256
    val_channels: int = 32
    val_hidden: int = 128
    mlh_channels: int = 8
    mlh_hidden: int = 128
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    """Mixed-precision-safe float32-accumulated RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(x.dtype) * self.weight.to(x.dtype)


class SmolgenBias(nn.Module):
    """Lc0 Smolgen dynamic per-position `(B, n_heads, 64, 64)` attention logit bias generator."""

    def __init__(self, cfg: TrilliumConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.gen_sz = cfg.smol_gen_sz
        self.compress = nn.Linear(cfg.d_model, cfg.smol_channels, bias=False)
        self.hidden_proj = nn.Linear(64 * cfg.smol_channels, cfg.smol_hidden, bias=True)
        self.hidden_norm = RMSNorm(cfg.smol_hidden, eps=cfg.norm_eps)
        self.head_proj = nn.Linear(cfg.smol_hidden, cfg.n_heads * cfg.smol_gen_sz, bias=True)
        self.head_norm = RMSNorm(cfg.n_heads * cfg.smol_gen_sz, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, shared_weight_gen: nn.Linear) -> torch.Tensor:
        bsz = x.shape[0]
        comp = self.compress(x).reshape(bsz, -1)  # (B, 64 * smol_channels)
        h = self.hidden_norm(F.silu(self.hidden_proj(comp)))
        gen = self.head_norm(F.silu(self.head_proj(h))).reshape(bsz, self.n_heads, self.gen_sz)
        bias = shared_weight_gen(gen)  # (B, n_heads, 4096)
        return bias.reshape(bsz, self.n_heads, 64, 64)


class SwiGLUFFN(nn.Module):
    """Compact SwiGLU Feed-Forward Network (`d_model=768 -> ffn_dim=1152 -> 768`)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class TrilliumEncoderLayer(nn.Module):
    """Single Chessformer Encoder Block: RMSNorm + Fused SDPA 24-Head MHA with Smolgen + RMSNorm + SwiGLU."""

    def __init__(self, cfg: TrilliumConfig) -> None:
        super().__init__()
        assert cfg.d_model == cfg.n_heads * cfg.head_dim
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.smolgen = SmolgenBias(cfg)

        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.ffn_dim)

    def forward(self, x: torch.Tensor, shared_weight_gen: nn.Linear) -> torch.Tensor:
        bsz = x.shape[0]
        h = self.attn_norm(x)

        qkv = self.qkv_proj(h).reshape(bsz, 64, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2).contiguous()  # (B, 24, 64, 32)
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        smol_bias = self.smolgen(h, shared_weight_gen)  # (B, 24, 64, 64)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=smol_bias.to(q.dtype)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, 64, -1)

        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class FromToAttentionPolicyHead(nn.Module):
    """Lc0-style From-To Attention Policy Head + Promotion Offsets -> `(B, 1858)`."""

    def __init__(self, cfg: TrilliumConfig) -> None:
        super().__init__()
        self.policy_dim = cfg.policy_dim
        self.scale = cfg.policy_dim ** -0.5

        self.pol_embed = nn.Linear(cfg.d_model, cfg.policy_dim, bias=True)
        self.pol_wq = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_wk = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_promo = nn.Linear(cfg.policy_dim, 4, bias=False)

        self.register_buffer("gather_idx", POLICY_GATHER_INDICES.clone(), persistent=False)
        self.register_buffer("promo_from_sq", (48 + PROMO_FROM_FILES).clone(), persistent=False)
        self.register_buffer("promo_to_sq", (56 + PROMO_TO_FILES).clone(), persistent=False)
        self.register_buffer("promo_to_files", PROMO_TO_FILES.clone(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        tokens = F.silu(self.pol_embed(x))
        q = self.pol_wq(tokens)  # (B, 64, policy_dim)
        k = self.pol_wk(tokens)  # (B, 64, policy_dim)

        from_to_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, 64, 64)

        promo_keys = k[:, 56:64, :]
        promo_raw = self.pol_promo(promo_keys)  # (B, 8, 4) -> [q, r, b, n]
        qrb_offsets = promo_raw[:, :, :3] + promo_raw[:, :, 3:4]

        base_22 = from_to_logits[:, self.promo_from_sq, self.promo_to_sq]
        offs_22 = qrb_offsets[:, self.promo_to_files, :]
        promo_66 = (base_22.unsqueeze(-1) + offs_22).reshape(bsz, 66)

        combined = torch.cat([from_to_logits.reshape(bsz, 4096), promo_66], dim=-1)
        return torch.index_select(combined, dim=-1, index=self.gather_idx)


def mask_illegal_policy_logits(
    policy_logits: torch.Tensor,
    target_policy_or_mask: torch.Tensor,
) -> torch.Tensor:
    """Masks illegal moves (`target_policy < 0` or `mask == False`) to `-inf` in float32."""
    if target_policy_or_mask.dtype == torch.bool:
        legal_mask = target_policy_or_mask
    else:
        legal_mask = target_policy_or_mask >= 0.0
    neg_inf = torch.full_like(policy_logits, float("-inf"), dtype=torch.float32)
    return torch.where(legal_mask, policy_logits.float(), neg_inf)


class TrilliumChessformer(nn.Module):
    """75M-class Chessformer (`trillium-75m`) with Policy, 3-class WDL Value, and Moves-Left Heads."""

    def __init__(self, cfg: Optional[TrilliumConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TrilliumConfig()
        c = self.cfg

        self.input_proj = nn.Linear(c.in_channels, c.d_model, bias=True)
        self.pos_emb = nn.Parameter(torch.zeros(1, 64, c.d_model))
        self.mult_gate = nn.Parameter(torch.ones(1, 64, c.d_model))
        self.add_gate = nn.Parameter(torch.zeros(1, 64, c.d_model))
        self.stem_norm = RMSNorm(c.d_model, eps=c.norm_eps)

        self.shared_smol_weight_gen = nn.Linear(c.smol_gen_sz, 64 * 64, bias=False)
        self.layers = nn.ModuleList([TrilliumEncoderLayer(c) for _ in range(c.n_layers)])
        self.final_norm = RMSNorm(c.d_model, eps=c.norm_eps)

        self.policy_head = FromToAttentionPolicyHead(c)

        self.val_proj = nn.Linear(c.d_model, c.val_channels, bias=True)
        self.val_fc1 = nn.Linear(64 * c.val_channels, c.val_hidden, bias=True)
        self.val_fc2 = nn.Linear(c.val_hidden, 3, bias=True)

        self.mlh_proj = nn.Linear(c.d_model, c.mlh_channels, bias=True)
        self.mlh_fc1 = nn.Linear(64 * c.mlh_channels, c.mlh_hidden, bias=True)
        self.mlh_fc2 = nn.Linear(c.mlh_hidden, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith(("out_proj", "down_proj")):
                    nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                else:
                    nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        planes: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = planes.shape[0]
        x = F.silu(self.input_proj(planes))
        x = x + self.pos_emb.to(x.dtype)
        x = self.stem_norm(x * self.mult_gate.to(x.dtype) + self.add_gate.to(x.dtype))

        for layer in self.layers:
            x = layer(x, self.shared_smol_weight_gen)
        x = self.final_norm(x)

        policy_logits = self.policy_head(x)
        if legal_mask is not None:
            policy_logits = mask_illegal_policy_logits(policy_logits, legal_mask)

        v = F.silu(self.val_proj(x)).reshape(bsz, -1)
        wdl_logits = self.val_fc2(F.silu(self.val_fc1(v)))

        m = F.silu(self.mlh_proj(x)).reshape(bsz, -1)
        mlh_pred = F.softplus(self.mlh_fc2(F.silu(self.mlh_fc1(m))))

        return policy_logits, wdl_logits, mlh_pred

    def parameter_breakdown(self) -> Dict[str, int]:
        stem = sum(
            p.numel()
            for p in [
                *self.input_proj.parameters(),
                self.pos_emb,
                self.mult_gate,
                self.add_gate,
                *self.stem_norm.parameters(),
            ]
        )
        backbone = (
            sum(p.numel() for p in self.layers.parameters())
            + sum(p.numel() for p in self.shared_smol_weight_gen.parameters())
            + sum(p.numel() for p in self.final_norm.parameters())
        )
        policy = sum(p.numel() for p in self.policy_head.parameters())
        value = sum(p.numel() for m in (self.val_proj, self.val_fc1, self.val_fc2) for p in m.parameters())
        mlh = sum(p.numel() for m in (self.mlh_proj, self.mlh_fc1, self.mlh_fc2) for p in m.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "stem": stem,
            "backbone_15x_smolgen": backbone,
            "policy_head": policy,
            "value_wdl_head": value,
            "mlh_head": mlh,
            "total": total,
        }
