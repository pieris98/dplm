"""Extended Conditional DPLM-2 model (Stage B1 & B2 ablations).

Registered as a separate model ``conditional_dplm2_ext`` so the existing
``conditional_dplm2`` model, configs, and 42K checkpoints stay 100% untouched.

Supported ``conditioning.adapter.variant`` options:
  * ``"cross_attn_lq"`` (Stage B1 — **recommended**) — MMCP-IH + MMCP-LQ
    multimodal query fusion + upper-layer low-rank cross-attention adapters
    (default layers ``[22, 24, 26, 28, 30, 32]`` of 33) with optional
    track-decoupled struct/aa up-projections and optional precomputed
    biomedical text embeddings for GO/IPR labels.
  * ``"track_decoupled_procalm"`` (Stage B2) — ProCALM-style parallel adapters
    with separate ``struct`` and ``aa`` up-projections per layer to break the
    0.998 gradient collinearity measured in the Nov 2026 track-asymmetry probe.

Interface parity
----------------
Exposes the exact same public API as ``ConditionalDPLM2`` (``forward``,
``compute_loss``, ``generate``, ``_forward_net``, ``_encode_conditions``,
``layer_adapters``, ``adapters_module``, ``annotation_embedder``,
``_active_layer_adapter_inputs``), so:
  * ``ConditioningProbeCallback`` (Meluxina Tier-1 monitoring) works unchanged.
  * ``predmem_sampler.py`` & ``two_stage_decoder.py`` work unchanged.
  * ``train.py`` works unchanged via Hydra ``experiment=dplm2/ablations/...``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from byprot.models import register_model
from byprot.models.dplm2.conditioning.annotation_embedder import AnnotationEmbedder
from byprot.models.dplm2.conditioning.cross_attn_lq_adapter import (
    CrossAttnBottleneckAdapter,
    ModalityIndicatorLQFusion,
    TokenAnnotationEmbedder,
    TrackDecoupledParallelAdapterLayer,
)
from byprot.models.dplm2.conditioning.parallel_adapter import ProjectionMLP
from byprot.models.dplm2.dplm2 import DPLM2Config, MultimodalDiffusionProteinLanguageModel


@dataclass
class ExtAnnotationsConfig:
    vocab_sizes: Dict[str, int] = field(default_factory=dict)
    embed_dim: int = 256
    p_dropout_uncond: float = 0.1
    semantic_embeddings_path: Optional[str] = None


@dataclass
class ExtAdapterConfig:
    # "cross_attn_lq" (Stage B1) or "track_decoupled_procalm" (Stage B2)
    variant: str = "cross_attn_lq"
    # Default for cross_attn_lq: last third of 33-layer stack (preserves early layers).
    layer_indices: Optional[List[int]] = None
    c_s: int = 256
    c_hidden: int = 32
    c_attn: int = 128
    num_heads: int = 4
    k_shared: int = 4
    k_per_modality: int = 4
    lq_layers: int = 2
    lq_heads: int = 4
    dropout_rate: float = 0.1
    weight_init: float = 1e-5
    adapter_nlayers: int = 2
    proj_hidden_dim: int = 256
    track_decoupled: bool = True


@dataclass
class ExtExternalConfig:
    enable: bool = False
    input_dim: int = 0


@dataclass
class ExtConditioningConfig:
    annotations: ExtAnnotationsConfig = field(default_factory=ExtAnnotationsConfig)
    adapter: ExtAdapterConfig = field(default_factory=ExtAdapterConfig)
    external: ExtExternalConfig = field(default_factory=ExtExternalConfig)
    freeze_base: bool = True


@dataclass
class ConditionalDPLM2ExtConfig(DPLM2Config):
    conditioning: ExtConditioningConfig = field(default_factory=ExtConditioningConfig)


@register_model("conditional_dplm2_ext")
class ConditionalDPLM2Ext(MultimodalDiffusionProteinLanguageModel):
    """DPLM-2 with Stage B1 (CrossAttn-LQ) or Stage B2 (Track-Decoupled) adapters."""

    _default_cfg = ConditionalDPLM2ExtConfig()

    def __init__(self, cfg, net=None):
        super().__init__(cfg, net=net)

        cond_cfg = (
            self.cfg.get("conditioning", ExtConditioningConfig())
            if hasattr(self.cfg, "get")
            else getattr(self.cfg, "conditioning", ExtConditioningConfig())
        )
        if isinstance(cond_cfg, dict):
            cond_cfg = ExtConditioningConfig(
                annotations=ExtAnnotationsConfig(**cond_cfg.get("annotations", {})),
                adapter=ExtAdapterConfig(**cond_cfg.get("adapter", {})),
                external=ExtExternalConfig(**cond_cfg.get("external", {})),
                freeze_base=cond_cfg.get("freeze_base", True),
            )
        self.cond_cfg = cond_cfg
        self.variant = cond_cfg.adapter.variant
        self.annotation_types = list(cond_cfg.annotations.vocab_sizes.keys())

        # Guard against the Oct 2026 frozen-random-base bug.
        net_cfg = self.cfg.get("net", {}) if hasattr(self.cfg, "get") else getattr(self.cfg, "net", None)
        pretrain_flag = (
            net_cfg.get("pretrain", True)
            if isinstance(net_cfg, dict)
            else getattr(net_cfg, "pretrain", True)
        )
        if cond_cfg.freeze_base and not pretrain_flag and net is None:
            raise ValueError(
                "Refusing to construct frozen ConditionalDPLM2Ext with net.pretrain=False! "
                "Set model.net.pretrain=true so pretrained DPLM-2 weights are loaded."
            )

        num_layers = self.net.config.num_hidden_layers
        if cond_cfg.adapter.layer_indices is not None:
            self.layer_indices = list(cond_cfg.adapter.layer_indices)
        elif self.variant == "cross_attn_lq":
            # Last third of stack (layers 22, 24, 26, 28, 30, 32 on 33-layer DPLM-2 650M)
            start = max(0, (2 * num_layers) // 3)
            self.layer_indices = list(range(start, num_layers, 2))
            if (num_layers - 1) not in self.layer_indices:
                self.layer_indices.append(num_layers - 1)
        else:
            self.layer_indices = list(range(num_layers))

        if self.variant == "cross_attn_lq":
            self._build_cross_attn_lq(cond_cfg, num_layers)
        elif self.variant == "track_decoupled_procalm":
            self._build_track_decoupled_procalm(cond_cfg, num_layers)
        else:
            raise ValueError(
                f"Unknown conditioning.adapter.variant={self.variant!r}; "
                "expected 'cross_attn_lq' or 'track_decoupled_procalm'."
            )

        if cond_cfg.freeze_base:
            for p in self.net.parameters():
                p.requires_grad_(False)

    def _build_cross_attn_lq(self, cond_cfg: ExtConditioningConfig, num_layers: int):
        self.annotation_embedder = TokenAnnotationEmbedder(
            vocab_sizes=cond_cfg.annotations.vocab_sizes,
            embed_dim=cond_cfg.annotations.embed_dim,
            p_dropout_uncond=cond_cfg.annotations.p_dropout_uncond,
            semantic_embeddings_path=cond_cfg.annotations.semantic_embeddings_path,
        )
        self.annotation_projectors = None

        modality_names = list(self.annotation_types)
        if cond_cfg.external.enable:
            if cond_cfg.external.input_dim <= 0:
                raise ValueError("external.input_dim must be > 0 when external.enable=True")
            self.external_projector = ProjectionMLP(
                input_dim=cond_cfg.external.input_dim,
                hidden_dim=cond_cfg.adapter.proj_hidden_dim,
                output_dim=cond_cfg.annotations.embed_dim,
            )
            modality_names.append("external")
        else:
            self.external_projector = None

        self.lq_fusion = ModalityIndicatorLQFusion(
            modality_names=modality_names,
            d_cond=cond_cfg.annotations.embed_dim,
            c_s=cond_cfg.adapter.c_s,
            k_shared=cond_cfg.adapter.k_shared,
            k_per_modality=cond_cfg.adapter.k_per_modality,
            lq_layers=cond_cfg.adapter.lq_layers,
            lq_heads=cond_cfg.adapter.lq_heads,
            dropout=cond_cfg.adapter.dropout_rate,
        )

        self.layer_adapters: List[Optional[nn.Module]] = [None] * num_layers
        for idx in self.layer_indices:
            self.layer_adapters[idx] = CrossAttnBottleneckAdapter(
                c_h=self.net.config.hidden_size,
                c_s=cond_cfg.adapter.c_s,
                c_attn=cond_cfg.adapter.c_attn,
                num_heads=cond_cfg.adapter.num_heads,
                dropout_rate=cond_cfg.adapter.dropout_rate,
                weight_init=cond_cfg.adapter.weight_init,
                track_decoupled=cond_cfg.adapter.track_decoupled,
            )
        self.adapters_module = nn.ModuleList(
            [a if a is not None else nn.Identity() for a in self.layer_adapters]
        )

    def _build_track_decoupled_procalm(
        self, cond_cfg: ExtConditioningConfig, num_layers: int
    ):
        self.annotation_embedder = AnnotationEmbedder(
            vocab_sizes=cond_cfg.annotations.vocab_sizes,
            embed_dim=cond_cfg.annotations.embed_dim,
            p_dropout_uncond=cond_cfg.annotations.p_dropout_uncond,
        )
        self.annotation_projectors = nn.ModuleDict(
            {
                name: ProjectionMLP(
                    input_dim=cond_cfg.annotations.embed_dim,
                    hidden_dim=cond_cfg.adapter.proj_hidden_dim,
                    output_dim=cond_cfg.adapter.c_s,
                )
                for name in self.annotation_types
            }
        )
        if cond_cfg.external.enable:
            self.external_projector = ProjectionMLP(
                input_dim=cond_cfg.external.input_dim,
                hidden_dim=cond_cfg.adapter.proj_hidden_dim,
                output_dim=cond_cfg.adapter.c_s,
            )
        else:
            self.external_projector = None
        self.lq_fusion = None

        n_parallel = len(self.annotation_types) + int(cond_cfg.external.enable)
        self.layer_adapters: List[Optional[nn.Module]] = [None] * num_layers
        for idx in self.layer_indices:
            self.layer_adapters[idx] = TrackDecoupledParallelAdapterLayer(
                n_parallel=n_parallel,
                c_s=cond_cfg.adapter.c_s,
                c_h=self.net.config.hidden_size,
                c_hidden=cond_cfg.adapter.c_hidden,
                dropout_rate=cond_cfg.adapter.dropout_rate,
                weight_init=cond_cfg.adapter.weight_init,
                adapter_nlayers=cond_cfg.adapter.adapter_nlayers,
            )
        self.adapters_module = nn.ModuleList(
            [a if a is not None else nn.Identity() for a in self.layer_adapters]
        )

    # ------------------------------------------------------------------
    # Condition encoding & forward (parity with ConditionalDPLM2)
    # ------------------------------------------------------------------

    _active_layer_adapter_inputs: Optional[List] = None
    _active_layer_adapter_inputs_uncond: Optional[List] = None
    _cfg_scale: float = 1.0
    _last_is_uncond: Optional[torch.Tensor] = None

    def _encode_conditions(
        self,
        conditions: Optional[Dict[str, torch.Tensor]],
        force_unconditional: bool = False,
    ) -> Optional[List]:
        if conditions is None and self.external_projector is None:
            return None
        conditions = conditions or {}
        num_layers = self.net.config.num_hidden_layers

        if self.variant == "cross_attn_lq":
            tokens_by_type: Dict[str, torch.Tensor] = {}
            valid_by_type: Dict[str, torch.Tensor] = {}
            if "annotations" in conditions and conditions["annotations"] is not None:
                tokens_by_type, valid_by_type, drop_mask = self.annotation_embedder(
                    conditions["annotations"], force_unconditional=force_unconditional
                )
                self._last_is_uncond = drop_mask
            if self.external_projector is not None and "external" in conditions:
                ext = self.external_projector(conditions["external"])
                if ext.dim() == 2:
                    ext = ext.unsqueeze(1)
                tokens_by_type["external"] = ext
                valid_by_type["external"] = torch.ones(
                    ext.shape[:2], dtype=torch.bool, device=ext.device
                )
            if not tokens_by_type:
                return None

            s_queries = self.lq_fusion(tokens_by_type, valid_by_type)  # [B, K, c_s]
            layer_inputs: List[Optional[Dict]] = [None] * num_layers
            for idx in self.layer_indices:
                layer_inputs[idx] = {"s": s_queries}
            return layer_inputs

        # Stage B2: track_decoupled_procalm
        per_type_vectors = []
        if "annotations" in conditions and conditions["annotations"] is not None:
            ann_emb = self.annotation_embedder(
                conditions["annotations"], force_unconditional=force_unconditional
            )
            per_type_vectors = [
                self.annotation_projectors[name](ann_emb[name])
                for name in self.annotation_types
            ]
        if self.external_projector is not None and "external" in conditions:
            per_type_vectors.append(self.external_projector(conditions["external"]))
        if not per_type_vectors:
            return None

        layer_inputs = [None] * num_layers
        for idx in self.layer_indices:
            layer_inputs[idx] = {"s_list": list(per_type_vectors)}
        return layer_inputs

    def _attach_type_ids(
        self, layer_adapter_inputs: Optional[List], type_ids: torch.Tensor
    ) -> Optional[List]:
        if layer_adapter_inputs is None:
            return None
        out = []
        for item in layer_adapter_inputs:
            if item is None:
                out.append(None)
            elif isinstance(item, dict):
                out.append({**item, "type_ids": type_ids})
            else:
                out.append(item)
        return out

    def _forward_net(
        self,
        input_ids,
        layer_adapter_inputs: Optional[List],
        single_modality=None,
    ):
        input_mask = input_ids.ne(self.pad_id)
        type_ids = self.get_modality_type(input_ids)
        L = input_ids.shape[1]
        num_heads = self.net.config.num_attention_heads
        attention_bias = self.net.esm.get_extended_attention_mask(
            input_mask, input_ids.shape
        ).repeat(1, num_heads, L, 1)
        if single_modality is not None:
            struct_bias, aa_bias = attention_bias.chunk(2, dim=-2)
            struct_bias[single_modality, :, :, L // 2 :] = float("-inf")
            aa_bias[single_modality, :, :, : L // 2] = float("-inf")
            attention_bias = torch.concat([struct_bias, aa_bias], dim=-2)
        input_embeds = self.net.esm.embeddings(input_ids, attention_mask=input_mask)
        routed_inputs = self._attach_type_ids(layer_adapter_inputs, type_ids)
        return self.net(
            input_ids=input_ids,
            inputs_embeds=input_embeds,
            attention_mask=attention_bias,
            type_ids=type_ids,
            layer_adapters=self.layer_adapters,
            layer_adapter_inputs=routed_inputs,
        )

    def forward(
        self,
        input_ids,
        conditions: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs,
    ):
        if "layer_adapter_inputs" in kwargs:
            layer_adapter_inputs = kwargs.pop("layer_adapter_inputs")
            kwargs.pop("layer_adapters", None)
            uncond_inputs = None
        else:
            if conditions is not None:
                layer_adapter_inputs = self._encode_conditions(conditions)
                uncond_inputs = (
                    self._encode_conditions(conditions, force_unconditional=True)
                    if self._cfg_scale != 1.0
                    else None
                )
            else:
                layer_adapter_inputs = self._active_layer_adapter_inputs
                uncond_inputs = self._active_layer_adapter_inputs_uncond

        single_modality = kwargs.pop("single_modality", None)
        outputs = self._forward_net(input_ids, layer_adapter_inputs, single_modality)

        if (
            self._cfg_scale != 1.0
            and uncond_inputs is not None
            and layer_adapter_inputs is not None
        ):
            logits_cond = outputs["logits"]
            logits_uncond = self._forward_net(
                input_ids, uncond_inputs, single_modality
            )["logits"]
            outputs["logits"] = logits_uncond + self._cfg_scale * (
                logits_cond - logits_uncond
            )
        return outputs

    def compute_loss(
        self,
        batch,
        weighting: str = "linear",
        conditions: Optional[Dict[str, torch.Tensor]] = None,
    ):
        prev = self._active_layer_adapter_inputs
        self._active_layer_adapter_inputs = self._encode_conditions(conditions)
        try:
            return super().compute_loss(batch, weighting=weighting)
        finally:
            self._active_layer_adapter_inputs = prev

    def generate(
        self,
        input_tokens,
        conditions: Optional[Dict[str, torch.Tensor]] = None,
        max_iter=None,
        temperature=1.0,
        partial_masks=None,
        unmasking_strategy="stochastic1.0",
        sampling_strategy="annealing@2.0:0.1",
        keep_history=False,
        cfg_scale: float = 1.0,
    ):
        prev_cond = self._active_layer_adapter_inputs
        prev_uncond = self._active_layer_adapter_inputs_uncond
        prev_cfg = self._cfg_scale

        self._active_layer_adapter_inputs = self._encode_conditions(conditions)
        self._cfg_scale = float(cfg_scale)
        self._active_layer_adapter_inputs_uncond = (
            self._encode_conditions(conditions, force_unconditional=True)
            if (self._cfg_scale != 1.0 and conditions is not None)
            else None
        )
        try:
            return super().generate(
                input_tokens=input_tokens,
                max_iter=max_iter,
                temperature=temperature,
                partial_masks=partial_masks,
                unmasking_strategy=unmasking_strategy,
                sampling_strategy=sampling_strategy,
                keep_history=keep_history,
            )
        finally:
            self._active_layer_adapter_inputs = prev_cond
            self._active_layer_adapter_inputs_uncond = prev_uncond
            self._cfg_scale = prev_cfg


def load_any_conditional_model(ckpt_path: str, device: str):
    """Load either ``ConditionalDPLM2`` or ``ConditionalDPLM2Ext`` from a Lightning ckpt.

    Inspects ``hyper_parameters.model._target_`` so existing checkpoints
    (``conditional_dplm2``) and new Meluxina Stage B1/B2 checkpoints
    (``conditional_dplm2_ext``) both load transparently without touching
    ``generate_conditional_dplm2.py``.
    """
    import os
    from omegaconf import OmegaConf

    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model_hp = ckpt.get("hyper_parameters", {}).get("model", None)
        target = model_hp.get("_target_", "conditional_dplm2") if model_hp is not None else "conditional_dplm2"
        if target == "conditional_dplm2_ext":
            cfg_override = {
                "conditioning": OmegaConf.to_container(
                    model_hp["conditioning"], resolve=True
                )
            }
            model = ConditionalDPLM2Ext.from_pretrained(
                "airkingbd/dplm2_650m", cfg_override=cfg_override
            )
            stripped = {
                k[len("model.") :]: v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("model.")
            }
            missing, unexpected = model.load_state_dict(stripped, strict=False)
            trainable_missing = [
                k
                for k in missing
                if k.startswith(
                    (
                        "annotation_embedder",
                        "annotation_projectors",
                        "lq_fusion",
                        "adapters_module",
                        "external_projector",
                    )
                )
            ]
            if trainable_missing:
                raise RuntimeError(
                    f"ConditionalDPLM2Ext ckpt missing trainable keys: "
                    f"{trainable_missing[:5]} ({len(trainable_missing)} total)"
                )
            print(
                f"Loaded ConditionalDPLM2Ext (variant={model.variant}) "
                f"from {ckpt_path} (ignored {len(unexpected)} extra keys)"
            )
            return model.eval().to(device)

    from generate_conditional_dplm2 import load_conditional_model

    return load_conditional_model(ckpt_path, device)
