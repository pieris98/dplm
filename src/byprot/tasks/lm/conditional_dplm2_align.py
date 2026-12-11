"""Stage C2 — KL-Anchored + Auxiliary Function-Alignment Lightning Task.

Registered separately as ``lm/conditional_dplm2_align`` so the existing
``lm/conditional_dplm2`` task stays 100% untouched.

Adds two opt-in regularization / alignment objectives on top of DPLM-2's
standard dual-track diffusion cross-entropy:

1. **DRAKES-style KL Anchor (``kl_anchor_weight > 0``):**
   Computes ``KL(p_cond ‖ p_base)`` over masked positions against the frozen
   base DPLM-2 logits (obtained by calling ``_forward_net(..., None)`` under
   ``torch.no_grad()`` — zero extra model parameters!). Directly curbs
   residual-norm runaway and realism/MMD drift during long training.

2. **Auxiliary Multi-Label Function Prediction Loss (``aux_func_weight > 0``):**
   Attaches lightweight linear classification heads (``d_model -> vocab_size``
   for each annotation type, e.g. GO=375, IPR=1154) over mean-pooled encoder
   hidden states, trained with BCE-with-logits against the sample's true
   multi-hot annotation targets. Directly resolves the "function-blind
   ``val/loss``" issue and logs ``aux_func_loss`` alongside diffusion CE.

When both weights are ``0.0``, behaves identically to
``ConditionalDPLM2TrainingTask``.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from byprot.tasks import register_task
from byprot.tasks.lm.conditional_dplm2 import ConditionalDPLM2TrainingTask
from byprot.tasks.lm.dplm2 import cal_index_acc


@register_task("lm/conditional_dplm2_align")
class ConditionalDPLM2AlignTrainingTask(ConditionalDPLM2TrainingTask):
    """ConditionalDPLM2 task with opt-in KL anchor and auxiliary function loss."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_anchor_weight = float(
            self.hparams.learning.get("kl_anchor_weight", 0.0)
        )
        self.aux_func_weight = float(
            self.hparams.learning.get("aux_func_weight", 0.0)
        )
        self.aux_heads = nn.ModuleDict()
        if self.aux_func_weight > 0.0:
            self._maybe_build_aux_heads()

    def build_model(self):
        if isinstance(self.hparams.model, nn.Module):
            self.model = self.hparams.model
        else:
            super().build_model()

    def _maybe_build_aux_heads(self):
        if len(self.aux_heads) > 0 or not hasattr(self, "model"):
            return
        d_model = self.model.net.config.hidden_size
        vocab_sizes = getattr(self.model.annotation_embedder, "vocab_sizes", {})
        for name, v in vocab_sizes.items():
            self.aux_heads[name] = nn.Linear(d_model, int(v))

    def setup(self, stage=None) -> None:
        super().setup(stage)
        if self.aux_func_weight > 0.0:
            self._maybe_build_aux_heads()

    def _compute_kl_anchor(
        self,
        cond_logits_dict: Dict[str, torch.Tensor],
        base_logits_full: torch.Tensor,
        loss_masks: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute per-track ``KL(p_cond ‖ p_base)`` over active loss masks."""
        base_struct, base_aa = base_logits_full.chunk(2, dim=1)
        kl_terms = []

        # AA track (vocab 0..32)
        aa_mask = loss_masks["aatype"].bool()
        if aa_mask.any():
            c_aa = cond_logits_dict["aatype"][aa_mask][..., :33].float()
            b_aa = base_aa[aa_mask][..., :33].float()
            p_c = F.log_softmax(c_aa, dim=-1)
            p_b = F.log_softmax(b_aa, dim=-1)
            kl_aa = F.kl_div(p_b, p_c, log_target=True, reduction="batchmean")
            kl_terms.append(kl_aa)

        # Struct track (vocab 33..V)
        st_mask = loss_masks["struct"].bool()
        if st_mask.any():
            c_st = cond_logits_dict["struct"][st_mask][..., 33:].float()
            b_st = base_struct[st_mask][..., 33:].float()
            p_c = F.log_softmax(c_st, dim=-1)
            p_b = F.log_softmax(b_st, dim=-1)
            kl_st = F.kl_div(p_b, p_c, log_target=True, reduction="batchmean")
            kl_terms.append(kl_st)

        if not kl_terms:
            return torch.tensor(0.0, device=base_logits_full.device)
        return sum(kl_terms) / len(kl_terms)

    def _compute_aux_func_loss(
        self,
        last_hidden: torch.Tensor,
        input_mask: torch.Tensor,
        annotations: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Multi-label BCE loss predicting protein GO/IPR labels from pooled hidden states."""
        self._maybe_build_aux_heads()
        device = last_hidden.device
        # Mean-pool over non-pad tokens
        mask_f = input_mask.float().unsqueeze(-1)
        pooled = (last_hidden.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        # Exclude CFG-dropped samples if tracked by the model
        is_uncond = getattr(self.model, "_last_is_uncond", None)
        if is_uncond is not None and is_uncond.shape[0] == pooled.shape[0]:
            keep = ~is_uncond.to(device)
        else:
            keep = torch.ones(pooled.shape[0], dtype=torch.bool, device=device)

        # Zero-touch anchor ensures every aux_head param stays in the autograd
        # graph even if all samples in a micro-batch were CFG-dropped (required
        # by DDP with find_unused_parameters=False on Meluxina).
        zero_touch = sum(
            (p.sum() * 0.0 for p in self.aux_heads.parameters()),
            torch.tensor(0.0, device=device),
        )

        if not keep.any():
            return zero_touch

        pooled_k = pooled[keep]
        losses = []
        for name, head in self.aux_heads.items():
            if name not in annotations:
                continue
            head = head.to(device)
            ids = annotations[name].to(device)[keep]  # [B_k, M]
            vocab_size = head.out_features
            targets = torch.zeros(
                (ids.shape[0], vocab_size), dtype=torch.float32, device=device
            )
            valid = (ids >= 0) & (ids < vocab_size)
            row_has_any = valid.any(dim=1)
            if not row_has_any.any():
                continue
            b_idx, _ = torch.where(valid)
            lbl_idx = ids[valid]
            targets[b_idx, lbl_idx] = 1.0
            logits = head(pooled_k[row_has_any])
            losses.append(F.binary_cross_entropy_with_logits(logits, targets[row_has_any]))

        if not losses:
            return zero_touch
        return (sum(losses) / len(losses)) + zero_touch

    def step(self, batch):
        raw_ann = batch.pop("annotations", None)
        device = next(self.model.parameters()).device
        conditions = None
        if raw_ann is not None:
            conditions = {
                "annotations": {k: v.to(device) for k, v in raw_ann.items()}
            }

        need_capture = (self.kl_anchor_weight > 0.0) or (self.aux_func_weight > 0.0)
        captured = {}

        if need_capture:
            orig_forward_net = self.model._forward_net

            def _capturing_forward_net(input_ids, layer_adapter_inputs, single_modality=None):
                out = orig_forward_net(input_ids, layer_adapter_inputs, single_modality)
                captured["input_ids"] = input_ids
                captured["single_modality"] = single_modality
                captured["last_hidden_state"] = out["last_hidden_state"]
                return out

            self.model._forward_net = _capturing_forward_net

        try:
            weighting = self.hparams.learning.weight
            logits, targets, loss_masks, weights = self.model.compute_loss(
                batch, weighting=weighting, conditions=conditions
            )
        finally:
            if need_capture:
                self.model._forward_net = orig_forward_net

        loss, logging_output = self.criterion(
            logits,
            targets,
            loss_masks,
            weights,
            watch_t1_t2_loss=self.hparams.learning.watch_t1_t2_loss,
            cal_constant_loss=self.hparams.learning.cal_constant_loss,
        )

        # Opt-in KL anchor against frozen base DPLM-2 (no grad through base)
        if self.kl_anchor_weight > 0.0 and "input_ids" in captured:
            with torch.no_grad():
                base_out = self.model._forward_net(
                    captured["input_ids"],
                    layer_adapter_inputs=None,
                    single_modality=captured["single_modality"],
                )
            kl_loss = self._compute_kl_anchor(logits, base_out["logits"], loss_masks)
            loss = loss + self.kl_anchor_weight * kl_loss
            logging_output["kl_anchor_loss"] = kl_loss.detach()

        # Opt-in auxiliary multi-label GO/IPR alignment loss
        if (
            self.aux_func_weight > 0.0
            and raw_ann is not None
            and "last_hidden_state" in captured
        ):
            input_mask = captured["input_ids"].ne(self.model.pad_id)
            aux_loss = self._compute_aux_func_loss(
                captured["last_hidden_state"], input_mask, raw_ann
            )
            loss = loss + self.aux_func_weight * aux_loss
            logging_output["aux_func_loss"] = aux_loss.detach()

        # Standard accuracy metrics (identical to parent)
        logging_output["aatype/index_accuracy"] = cal_index_acc(
            logits["aatype"], targets["aatype"], loss_masks["aatype"]
        )
        if len(loss_masks["struct"].shape) == (len(targets["struct"].shape) - 1):
            (
                logging_output["struct/index_accuracy"],
                logging_output["struct/bit_accuracy"],
            ) = cal_index_acc(
                logits["struct"],
                targets["struct"],
                loss_masks["struct"],
                bit_level=True,
            )
        else:
            logging_output["struct/index_accuracy"] = cal_index_acc(
                logits["struct"], targets["struct"], loss_masks["struct"]
            )

        if torch.isnan(loss):
            print("Loss NAN on step ", self.global_step)
            loss = loss * 0
            for k in ("nll_loss", "fullseq_loss", "fullseq_nll_loss", "ppl"):
                if k in logging_output:
                    logging_output[k] = logging_output[k] * 0

        return loss, logging_output
