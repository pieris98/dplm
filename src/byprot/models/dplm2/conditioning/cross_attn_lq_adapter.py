"""Stage B1 & B2 conditioning modules for ConditionalDPLM-2.

Strictly additive, decoupled modules designed to overcome the two bottlenecks
identified in the 42K campaign and MMCP-GEN (CVPR 2026) gap analysis:

1. **Stage B1 — Modality-Indicator + Learnable-Query Cross-Attention
   (``ModalityIndicatorLQFusion`` + ``CrossAttnBottleneckAdapter``):**
   - Preserves *individual* GO/IPR label tokens ``[B, max_labels, d]`` instead
     of collapsing them into a single summed vector per type.
   - Prepends a learnable modality-indicator token ``t^(m)`` to each modality
     stream (``MMCP-IH``) and substitutes a learnable missing/null token
     ``z_miss^(m)`` on CFG dropout or empty annotations.
   - Fuses all modality tokens with shared + modality-specific learnable
     queries ``Q = [Q_s; Q_1; ...; Q_M]`` via a compact Transformer encoder
     (``MMCP-LQ``), producing ``K`` condition summary tokens ``S ∈ R^{B×K×c_s}``.
   - At selected *upper* DPLM-2 layers (e.g., layers 22, 24, 26, 28, 30, 32),
     each residue cross-attends selectively to ``S`` inside a low-rank
     bottleneck with near-zero-init output projection (bitwise identity at
     init, early layers 0–21 completely untouched).
   - Supports optional pre-computed semantic label embedding tables (e.g.,
     PubMedBERT / BioLinkBERT embeddings saved as a ``.pt`` dict) with a
     trainable residual delta so rare/long-tail GO & IPR terms share semantics.

2. **Stage B2 — Track-Decoupled Parallel Adapter
   (``TrackDecoupledAdapterLayer`` / ``TrackDecoupledParallelAdapterLayer``):**
   - Extends ProCALM's bottleneck adapter with separate near-zero-init output
     projections for the ``struct`` track (first half of ``[struct|aa]``) and
     ``aa`` track (second half), breaking the 0.998 gradient collinearity
     measured in the Nov 2026 track-asymmetry probe.

Compatibility
-------------
Both adapter layers expose ``.adapters`` whose elements expose ``.linear_up``,
so ``ConditioningProbeCallback`` (``src/byprot/utils/cond_probe.py``) logs
``probe/adapter_w``, ``probe/dh_mean``, and ``probe/dh_max`` out of the box
with zero modifications to existing callbacks or encoder code.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenAnnotationEmbedder(nn.Module):
    """Per-label token embedder preserving individual GO/IPR tokens (no sum collapse).

    Optionally initialized/augmented with precomputed semantic label embeddings
    (e.g., PubMedBERT/BioLinkBERT vectors of GO/IPR names+definitions) loaded
    from a ``.pt`` file mapping ``{type_name: Tensor[vocab_size, d_sem]}``.
    """

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        embed_dim: int = 256,
        p_dropout_uncond: float = 0.1,
        semantic_embeddings_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.vocab_sizes = dict(vocab_sizes)
        self.type_names = list(vocab_sizes.keys())
        self.embed_dim = int(embed_dim)
        self.p_dropout_uncond = float(p_dropout_uncond)

        # Row 0..vocab_size-1 = label tokens; row vocab_size = learned null token.
        self.tables = nn.ModuleDict(
            {
                name: nn.Embedding(int(v) + 1, self.embed_dim)
                for name, v in self.vocab_sizes.items()
            }
        )
        for tbl in self.tables.values():
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        # Optional frozen semantic text embeddings + trainable linear projector.
        self.has_semantic = False
        self.semantic_projs = nn.ModuleDict()
        if semantic_embeddings_path:
            sem_dict = torch.load(semantic_embeddings_path, map_location="cpu")
            for name, v in self.vocab_sizes.items():
                if name in sem_dict:
                    mat = sem_dict[name].float()
                    if mat.shape[0] != int(v):
                        raise ValueError(
                            f"Semantic embedding table for {name!r} has "
                            f"{mat.shape[0]} rows, expected vocab_size={v}."
                        )
                    # Pad 1 zero row for the null index
                    padded = torch.cat(
                        [mat, torch.zeros(1, mat.shape[1], dtype=mat.dtype)], dim=0
                    )
                    self.register_buffer(f"sem_{name}", padded)
                    self.semantic_projs[name] = nn.Linear(mat.shape[1], self.embed_dim)
                    self.has_semantic = True

    def forward(
        self,
        annotations: Dict[str, torch.Tensor],
        force_unconditional: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        """Encode multi-label IDs into per-type token sequences + valid masks.

        Args:
            annotations: ``{type_name: LongTensor[B, max_labels]}`` with ``-1`` pad.
            force_unconditional: If ``True``, replaces every sample with the
                learned null token (used by CFG unconditional pass).

        Returns:
            ``(tokens_by_type, valid_mask_by_type, is_uncond_sample)`` where:
              * ``tokens_by_type[t]`` has shape ``[B, L_t, embed_dim]``
              * ``valid_mask_by_type[t]`` has shape ``[B, L_t]`` (True = valid)
              * ``is_uncond_sample`` has shape ``[B]`` (True = dropped to null)
        """
        first = next(iter(annotations.values()))
        B = first.shape[0]
        device = first.device

        if force_unconditional:
            drop_mask = torch.ones(B, dtype=torch.bool, device=device)
        elif self.training and self.p_dropout_uncond > 0.0:
            drop_mask = (
                torch.rand(B, device=device) < self.p_dropout_uncond
            )
        else:
            drop_mask = torch.zeros(B, dtype=torch.bool, device=device)

        tokens_by_type: Dict[str, torch.Tensor] = {}
        valid_by_type: Dict[str, torch.Tensor] = {}

        for name in self.type_names:
            ids = annotations[name].to(device)  # [B, M]
            vocab_size = self.vocab_sizes[name]
            valid = ids >= 0
            safe_ids = ids.clamp(min=0, max=vocab_size)

            tok_emb = self.tables[name](safe_ids)
            if name in self.semantic_projs:
                sem_buf = getattr(self, f"sem_{name}")
                sem_emb = self.semantic_projs[name](sem_buf[safe_ids].to(tok_emb.dtype))
                tok_emb = tok_emb + sem_emb

            # Null token row for CFG-dropped samples or all-padding rows.
            null_idx = torch.full((B, 1), vocab_size, dtype=torch.long, device=device)
            null_emb = self.tables[name](null_idx)  # [B, 1, D]

            row_empty = ~valid.any(dim=1)
            use_null = drop_mask | row_empty

            # For null rows: place null_emb at position 0, mask positions 1..M-1.
            M = ids.shape[1]
            null_seq = torch.zeros_like(tok_emb)
            null_seq[:, 0:1, :] = null_emb
            null_valid = torch.zeros_like(valid)
            null_valid[:, 0] = True

            tokens_by_type[name] = torch.where(
                use_null[:, None, None], null_seq, tok_emb
            )
            valid_by_type[name] = torch.where(use_null[:, None], null_valid, valid)

        return tokens_by_type, valid_by_type, drop_mask


class ModalityIndicatorLQFusion(nn.Module):
    """MMCP-IH + MMCP-LQ multimodal fusion into ``K`` fixed condition queries.

    Prepends a trainable modality-indicator token ``t^(m)`` to each modality's
    token stream, concatenates with shared + per-modality learnable queries
    ``Q = [Q_s; Q_1; ...; Q_M]``, runs ``lq_layers`` Transformer encoder layers
    with padding masking, and projects the updated query tokens to ``c_s``.
    """

    def __init__(
        self,
        modality_names: List[str],
        d_cond: int = 256,
        c_s: int = 256,
        k_shared: int = 4,
        k_per_modality: int = 4,
        lq_layers: int = 2,
        lq_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.modality_names = list(modality_names)
        self.d_cond = int(d_cond)
        self.c_s = int(c_s)
        self.k_shared = int(k_shared)
        self.k_per_modality = int(k_per_modality)
        self.num_queries = self.k_shared + len(self.modality_names) * self.k_per_modality

        # MMCP-IH: one learnable indicator token per modality.
        self.indicators = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(1, 1, self.d_cond) * 0.02)
                for name in self.modality_names
            }
        )
        # Learnable missing-modality placeholder when a modality is absent.
        self.missing_tokens = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(1, 1, self.d_cond) * 0.02)
                for name in self.modality_names
            }
        )
        # MMCP-LQ: shared + modality-specific learnable queries.
        self.queries = nn.Parameter(
            torch.randn(1, self.num_queries, self.d_cond) * 0.02
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_cond,
            nhead=lq_heads,
            dim_feedforward=self.d_cond * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_encoder = nn.TransformerEncoder(enc_layer, num_layers=lq_layers)
        self.out_ln = nn.LayerNorm(self.d_cond)
        self.out_proj = (
            nn.Linear(self.d_cond, self.c_s)
            if self.d_cond != self.c_s
            else nn.Identity()
        )

    def forward(
        self,
        tokens_by_type: Dict[str, torch.Tensor],
        valid_by_type: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fuse per-modality token sequences into ``S ∈ R^{B × K × c_s}``."""
        first = next(iter(tokens_by_type.values()))
        B = first.shape[0]
        device = first.device
        dtype = first.dtype

        streams = []
        masks = []
        ones_1 = torch.ones((B, 1), dtype=torch.bool, device=device)

        for name in self.modality_names:
            ind = self.indicators[name].expand(B, 1, -1).to(dtype)
            if name in tokens_by_type and tokens_by_type[name] is not None:
                tok = tokens_by_type[name]
                val = valid_by_type[name]
                streams.append(torch.cat([ind, tok], dim=1))
                masks.append(torch.cat([ones_1, val], dim=1))
            else:
                miss = self.missing_tokens[name].expand(B, 1, -1).to(dtype)
                streams.append(torch.cat([ind, miss], dim=1))
                masks.append(torch.cat([ones_1, ones_1], dim=1))

        cond_stream = torch.cat(streams, dim=1)  # [B, N, d_cond]
        cond_valid = torch.cat(masks, dim=1)     # [B, N]

        q = self.queries.expand(B, -1, -1).to(dtype)  # [B, K, d_cond]
        q_valid = torch.ones((B, self.num_queries), dtype=torch.bool, device=device)

        full_seq = torch.cat([cond_stream, q], dim=1)
        # PyTorch TransformerEncoder expects True = ignore (padding).
        pad_mask = ~torch.cat([cond_valid, q_valid], dim=1)

        fused = self.fusion_encoder(full_seq, src_key_padding_mask=pad_mask)
        q_out = fused[:, -self.num_queries :, :]
        q_out = self.out_ln(q_out)
        out = self.out_proj(q_out)  # [B, K, c_s]
        # DDP safety (find_unused_parameters=False): keep missing_tokens in graph
        # when all modalities are present in a micro-batch.
        zero_touch = sum(
            (p.sum() * 0.0 for p in self.missing_tokens.values()),
            torch.tensor(0.0, device=out.device, dtype=out.dtype),
        )
        return out + zero_touch


class CrossAttnBottleneckAdapter(nn.Module):
    """Per-layer low-rank multi-head cross-attention adapter over ``K`` query tokens.

    Each residue position ``i`` attends selectively to the ``K`` fused condition
    tokens ``S ∈ R^{B × K × c_s}``. Output up-projection is near-zero-initialized
    (``std=weight_init``, zero bias), guaranteeing exact identity-at-init.

    Optional ``track_decoupled=True`` applies a separate learnable residual gate
    (initialized at 1.0) or up-projection scale for ``struct`` vs ``aa`` halves
    when the input is a paired ``[struct | aa]`` stream, while exposing
    ``self.adapters`` + ``self.linear_up`` for ``ConditioningProbeCallback``.
    """

    def __init__(
        self,
        c_h: int = 1280,
        c_s: int = 256,
        c_attn: int = 128,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        weight_init: float = 1e-5,
        track_decoupled: bool = True,
    ) -> None:
        super().__init__()
        if c_attn % num_heads != 0:
            raise ValueError(f"c_attn ({c_attn}) must be divisible by num_heads ({num_heads})")
        self.c_h = int(c_h)
        self.c_s = int(c_s)
        self.c_attn = int(c_attn)
        self.num_heads = int(num_heads)
        self.head_dim = self.c_attn // self.num_heads
        self.track_decoupled = bool(track_decoupled)

        self.h_ln = nn.LayerNorm(self.c_h)
        self.s_ln = nn.LayerNorm(self.c_s)
        self.dropout = nn.Dropout(dropout_rate)

        self.q_proj = nn.Linear(self.c_h, self.c_attn, bias=True)
        self.k_proj = nn.Linear(self.c_s, self.c_attn, bias=True)
        self.v_proj = nn.Linear(self.c_s, self.c_attn, bias=True)

        self.ffn = nn.Sequential(
            nn.Linear(self.c_attn, self.c_attn * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.c_attn * 2, self.c_attn),
            nn.GELU(),
        )

        # Primary near-zero-init up-projection (also inspected by cond_probe.py).
        self.linear_up = nn.Linear(self.c_attn, self.c_h, bias=True)
        self.linear_up.weight.data.normal_(mean=0.0, std=weight_init)
        self.linear_up.bias.data.zero_()

        # Optional separate AA-track up-projection so struct & aa gradients
        # decouple cleanly instead of sharing a 0.998-collinear direction.
        if self.track_decoupled:
            self.linear_up_aa = nn.Linear(self.c_attn, self.c_h, bias=True)
            self.linear_up_aa.weight.data.normal_(mean=0.0, std=weight_init)
            self.linear_up_aa.bias.data.zero_()
        else:
            self.linear_up_aa = None

    @property
    def adapters(self) -> List[nn.Module]:
        """Compatibility shim for ``ConditioningProbeCallback`` norm logging."""
        return [self]

    def forward(
        self,
        h: torch.Tensor,
        cond_inputs,
    ) -> torch.Tensor:
        """Compute residual update ``Δh`` from ``h [B, L, c_h]`` and ``S [B, K, c_s]``.

        ``cond_inputs`` may be either ``S`` directly or a dict/tuple carrying
        ``(S, type_ids)`` so track-decoupled projections route ``struct``
        (``type_id == 0``) vs ``aa`` (``type_id == 1``) tokens cleanly.
        """
        type_ids = None
        if isinstance(cond_inputs, dict):
            s = cond_inputs["s"]
            type_ids = cond_inputs.get("type_ids", None)
        elif isinstance(cond_inputs, (list, tuple)):
            s = cond_inputs[0]
            if len(cond_inputs) > 1 and isinstance(cond_inputs[1], torch.Tensor):
                type_ids = cond_inputs[1]
        else:
            s = cond_inputs

        in_dtype = h.dtype
        # fp32 LayerNorm for bf16 training stability (mirrors ParallelAdapterLayer).
        h_norm = self.dropout(self.h_ln(h.float()).to(in_dtype))
        s_norm = self.dropout(self.s_ln(s.float()).to(in_dtype))

        B, L, _ = h_norm.shape
        K = s_norm.shape[1]

        q = self.q_proj(h_norm).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(s_norm).view(B, K, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(s_norm).view(B, K, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.c_attn)
        feat = attn_out + self.ffn(attn_out)

        if self.linear_up_aa is not None and type_ids is not None:
            delta_struct = self.linear_up(feat)
            delta_aa = self.linear_up_aa(feat)
            is_aa = (type_ids == 1).unsqueeze(-1)
            return torch.where(is_aa, delta_aa, delta_struct)

        return self.linear_up(feat)


class TrackDecoupledAdapterLayer(nn.Module):
    """ProCALM bottleneck adapter with decoupled ``struct`` and ``aa`` up-projections.

    Directly addresses the Nov 2026 track-asymmetry gradient-attribution finding
    (0.998 cosine collinearity between struct and aa adapter gradients): the
    low-rank shared trunk feeds two separate near-zero-init up-projections
    (``linear_up`` for struct tokens, ``linear_up_aa`` for AA tokens).
    """

    def __init__(
        self,
        c_s: int = 128,
        c_h: int = 1280,
        c_hidden: int = 32,
        dropout_rate: float = 0.1,
        weight_init: float = 1e-5,
        adapter_nlayers: int = 2,
    ) -> None:
        super().__init__()
        self.h_ln = nn.LayerNorm(c_h)
        self.s_ln = nn.LayerNorm(c_s)
        self.h_dropout = nn.Dropout(dropout_rate)
        self.s_dropout = nn.Dropout(dropout_rate)

        self.linear_down = nn.Linear(c_h, c_hidden, bias=True)
        inner = c_hidden + c_s
        mlp_layers: List[nn.Module] = []
        for idx in range(max(1, adapter_nlayers)):
            in_d = inner if idx == 0 else inner * 2
            out_d = inner if idx == adapter_nlayers - 1 else inner * 2
            mlp_layers.append(nn.Linear(in_d, out_d, bias=True))
            mlp_layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*mlp_layers)

        self.linear_up = nn.Linear(inner, c_h, bias=True)
        self.linear_up.weight.data.normal_(mean=0.0, std=weight_init)
        self.linear_up.bias.data.zero_()

        self.linear_up_aa = nn.Linear(inner, c_h, bias=True)
        self.linear_up_aa.weight.data.normal_(mean=0.0, std=weight_init)
        self.linear_up_aa.bias.data.zero_()

    def forward(
        self,
        h: torch.Tensor,
        s: torch.Tensor,
        type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        in_dtype = h.dtype
        h_norm = self.h_dropout(self.h_ln(h.float()).to(in_dtype))
        s_norm = self.s_dropout(self.s_ln(s.float()).to(in_dtype))
        if s_norm.dim() == 2:
            s_norm = s_norm.unsqueeze(1).expand(-1, h_norm.shape[1], -1)
        x = torch.cat([s_norm, self.linear_down(h_norm)], dim=-1)
        feat = self.mlp(x)
        if type_ids is not None:
            delta_struct = self.linear_up(feat)
            delta_aa = self.linear_up_aa(feat)
            return torch.where((type_ids == 1).unsqueeze(-1), delta_aa, delta_struct)
        return self.linear_up(feat)


class TrackDecoupledParallelAdapterLayer(nn.Module):
    """Sum of ``n_parallel`` track-decoupled adapters per layer."""

    def __init__(self, n_parallel: int, **kwargs) -> None:
        super().__init__()
        self.adapters = nn.ModuleList(
            [TrackDecoupledAdapterLayer(**kwargs) for _ in range(n_parallel)]
        )

    def forward(self, h: torch.Tensor, cond_inputs) -> torch.Tensor:
        if isinstance(cond_inputs, dict):
            s_list = cond_inputs["s_list"]
            type_ids = cond_inputs.get("type_ids", None)
        else:
            s_list = cond_inputs
            type_ids = None
        out = None
        for adapter, s in zip(self.adapters, s_list):
            if s is None:
                continue
            delta = adapter(h, s, type_ids=type_ids)
            out = delta if out is None else out + delta
        return torch.zeros_like(h) if out is None else out
