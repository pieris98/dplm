"""Training-free Predictive Memory (PredMem) & CTMC Guidance sampler for DPLM-2.

Decoupled, strictly additive inference module implementing two SOTA Tier-1
extensions on top of any pretrained ``DPLM2`` or ``ConditionalDPLM2`` model
with **zero edits** to existing model/training/eval code:

1. **Predictive Memory (PredMem)** — Eliminates the memoryless ``[MASK]``
   reset pathology in iterative masked decoding. At step ``t >= 1``, every
   still-masked position receives an affine interpolation between the base
   ``[MASK]`` embedding and the previous step's probability-weighted Top-k
   expectation embedding:
       ``e_blend = (1 - alpha_t) * e_mask + alpha_t * e_soft``
   Crucially, blending is performed *after* ``EsmEmbeddings`` (matching
   DPLM-2's exact ``token_dropout`` scaling) so that ``token_dropout=True``
   does not zero out the soft expectation embeddings at ``aa_mask_id``
   positions, while ``alpha=0`` remains bit-identical to ``ConditionalDPLM2``.

2. **Principled Discrete CTMC Guidance (Nisonoff et al., ICLR 2025)** —
   Optional ``guidance_mode="ctmc_logprob"`` combines modality-masked
   normalized log-probabilities rather than raw logits:
       ``log p_guided = log_softmax((1 - w) * log p_uncond + w * log p_cond)``
   making guidance invariant to arbitrary per-pass logit offsets/scales.
   ``guidance_mode="logit"`` reproduces DPLM-2's existing CFG exactly.

Guarantees
----------
* Never mutates existing ``ConditionalDPLM2`` weights or persistent stashes.
* When ``predmem_alpha == 0.0`` and ``guidance_mode == "logit"``, reproduces
  ``ConditionalDPLM2.generate(...)`` logits and tokens identically under the
  same RNG seed.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from byprot.models.utils import (
    sample_from_categorical,
    stochastic_sample_from_categorical,
    top_k_top_p_filtering,
)


def _apply_modality_and_special_masks(
    logits: torch.Tensor,
    output_tokens: torch.Tensor,
    output_masks: torch.Tensor,
    model,
) -> torch.Tensor:
    """Apply DPLM-2's modality vocabulary mask and special-token mask.

    Mirrors ``MultimodalDiffusionProteinLanguageModel.forward_decoder``
    (``dplm2.py:501-511``): AA positions (< 33) mask out struct tokens (>= 33);
    struct positions (>= 33) mask out AA tokens (< 33); all special tokens
    are set to ``-inf``.
    """
    logits = logits.clone()
    type_ids = model.get_modality_type(output_tokens)
    aa_position = type_ids.eq(model.aa_type) & output_masks
    struct_position = type_ids.eq(model.struct_type) & output_masks
    indices_aa = torch.where(aa_position)
    indices_struct = torch.where(struct_position)

    logits[indices_aa[0], indices_aa[1], 33:] = -math.inf
    logits[indices_struct[0], indices_struct[1], :33] = -math.inf
    logits[..., model.special_token_list] = -math.inf
    return logits


def combine_cfg_logits(
    logits_cond: torch.Tensor,
    logits_uncond: torch.Tensor,
    cfg_scale: float,
    output_tokens: torch.Tensor,
    output_masks: torch.Tensor,
    model,
    guidance_mode: str = "logit",
) -> torch.Tensor:
    """Combine conditional and unconditional predictions into guided log-probs.

    Args:
        logits_cond: Raw logits ``[B, L, V]`` from the conditioned pass.
        logits_uncond: Raw logits ``[B, L, V]`` from the null-conditioned pass.
        cfg_scale: Guidance weight ``w`` (``w=1`` conditional, ``w=0`` uncond).
        output_tokens: Current token ids ``[B, L]``.
        output_masks: Boolean mask ``[B, L]`` of non-special editable positions.
        model: ``DPLM2`` or ``ConditionalDPLM2`` instance.
        guidance_mode:
            * ``"logit"``: legacy DPLM-2 CFG ``uncond + w * (cond - uncond)``
              followed by ``log_softmax`` and modality/special masking.
            * ``"ctmc_logprob"``: Nisonoff-style probability-ratio tilting
              ``p_guided(x) ∝ p_uncond(x)^(1-w) * p_cond(x)^w`` computed over
              modality-valid tokens (invariant to additive logit shifts).

    Returns:
        Modality-masked log-probabilities ``[B, L, V]`` (same contract as
        ``forward_decoder`` before ``top_k_top_p_filtering``).
    """
    if guidance_mode == "logit":
        combined = logits_uncond + cfg_scale * (logits_cond - logits_uncond)
        log_probs = combined.log_softmax(dim=-1)
        return _apply_modality_and_special_masks(
            log_probs, output_tokens, output_masks, model
        )

    if guidance_mode == "ctmc_logprob":
        # Mask invalid modality/special tokens *before* normalizing so both
        # distributions live strictly on the valid support for each track.
        masked_cond = _apply_modality_and_special_masks(
            logits_cond.float(), output_tokens, output_masks, model
        )
        masked_uncond = _apply_modality_and_special_masks(
            logits_uncond.float(), output_tokens, output_masks, model
        )
        # Guard positions with all -inf (special/fixed tokens not edited anyway)
        valid_any = torch.isfinite(masked_cond).any(dim=-1, keepdim=True)
        safe_cond = torch.where(valid_any, masked_cond, torch.zeros_like(masked_cond))
        safe_uncond = torch.where(
            valid_any, masked_uncond, torch.zeros_like(masked_uncond)
        )

        log_p_cond = safe_cond.log_softmax(dim=-1)
        log_p_uncond = safe_uncond.log_softmax(dim=-1)

        # In log-space, -inf * 0 = nan in IEEE 754; mask invalid entries cleanly.
        invalid = ~torch.isfinite(masked_cond)
        tilted = (1.0 - cfg_scale) * log_p_uncond + cfg_scale * log_p_cond
        tilted = tilted.masked_fill(invalid, -math.inf)
        safe_tilted = torch.where(valid_any, tilted, torch.zeros_like(tilted))
        log_p_guided = safe_tilted.log_softmax(dim=-1)
        log_p_guided = log_p_guided.masked_fill(invalid, -math.inf)
        return log_p_guided.to(logits_cond.dtype)

    raise ValueError(
        f"Unknown guidance_mode={guidance_mode!r}; expected 'logit' or 'ctmc_logprob'."
    )


def compute_dplm2_base_embeddings(
    model,
    input_ids: torch.Tensor,
    single_modality: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact encoder-entry embeddings, attention bias, type_ids, and scale.

    Replicates the exact two-step embedding call performed by
    ``ConditionalDPLM2._forward_net`` -> ``EsmForDPLM2.forward`` ->
    ``ModifiedEsmModel.forward``, returning:
      * ``embedding_output`` ``[B, L, H]`` ready for ``model.net.esm.encoder``
      * ``attention_bias`` ``[B, n_heads, L, L]``
      * ``type_ids`` ``[B, L]``
      * ``token_dropout_scale`` ``[B, 1, 1]`` — multiplicative scale factor
        applied by ``EsmEmbeddings`` to unmasked word embeddings across the
        two calls (``1.0`` when ``token_dropout=False``).
    """
    input_mask = input_ids.ne(model.pad_id)
    type_ids = model.get_modality_type(input_ids)
    L = input_ids.shape[1]
    num_heads = model.net.config.num_attention_heads
    attention_bias = model.net.esm.get_extended_attention_mask(
        input_mask, input_ids.shape
    ).repeat(1, num_heads, L, 1)

    if single_modality is not None:
        struct_bias, aa_bias = attention_bias.chunk(2, dim=-2)
        struct_bias[single_modality, :, :, L // 2 :] = float("-inf")
        aa_bias[single_modality, :, :, : L // 2] = float("-inf")
        attention_bias = torch.concat([struct_bias, aa_bias], dim=-2)

    emb_mod = model.net.esm.embeddings
    # Match DPLM2.forward / ConditionalDPLM2._forward_net verbatim.
    emb1 = emb_mod(input_ids, attention_mask=input_mask)
    pad_mask = input_ids.ne(model.net.config.pad_token_id)
    embedding_output = emb_mod(
        input_ids=input_ids,
        attention_mask=pad_mask,
        inputs_embeds=emb1,
    )

    if getattr(emb_mod, "token_dropout", False):
        mask_ratio_train = 0.15 * 0.8
        mask_id = emb_mod.mask_token_id
        # First pass uses input_mask; second pass uses pad_mask (same token id).
        src_len_1 = input_mask.sum(-1).float().clamp(min=1.0)
        m_ratio_1 = (input_ids == mask_id).sum(-1).float() / src_len_1
        s1 = (1.0 - mask_ratio_train) / (1.0 - m_ratio_1).clamp(min=1e-6)

        src_len_2 = pad_mask.sum(-1).float().clamp(min=1.0)
        m_ratio_2 = (input_ids == mask_id).sum(-1).float() / src_len_2
        s2 = (1.0 - mask_ratio_train) / (1.0 - m_ratio_2).clamp(min=1e-6)
        token_dropout_scale = (s1 * s2)[:, None, None].to(embedding_output.dtype)
    else:
        token_dropout_scale = torch.ones(
            (input_ids.shape[0], 1, 1),
            device=embedding_output.device,
            dtype=embedding_output.dtype,
        )

    return embedding_output, attention_bias, type_ids, token_dropout_scale


def compute_soft_expectation_embeddings(
    model,
    prev_log_probs: torch.Tensor,
    token_dropout_scale: torch.Tensor,
    predmem_topk: int = 16,
    predmem_temp: float = 1.0,
) -> torch.Tensor:
    """Compute PredMem Top-k probability-weighted expectation embeddings.

    Args:
        model: ``DPLM2`` or ``ConditionalDPLM2`` instance.
        prev_log_probs: Modality-masked log-probabilities ``[B, L, V]`` from
            the previous denoising step.
        token_dropout_scale: ``[B, 1, 1]`` scale aligning soft embeddings with
            unmasked token embeddings in ``embedding_output``.
        predmem_topk: Number of highest-probability tokens retained per site.
        predmem_temp: Softmax temperature applied to ``prev_log_probs`` before
            forming the Top-k expectation.

    Returns:
        Soft expectation embeddings ``[B, L, H]`` matching the dtype of
        ``model.net.esm.embeddings.word_embeddings.weight``.
    """
    vocab_size = prev_log_probs.shape[-1]
    k = max(1, min(int(predmem_topk), vocab_size))

    scaled = prev_log_probs.float() / max(float(predmem_temp), 1e-6)
    topk_vals, topk_ids = torch.topk(scaled, k=k, dim=-1)

    # Guard positions whose logits are all -inf (e.g., special/pad tokens).
    has_finite = torch.isfinite(topk_vals).any(dim=-1, keepdim=True)
    safe_vals = torch.where(has_finite, topk_vals, torch.zeros_like(topk_vals))
    weights = F.softmax(safe_vals, dim=-1)
    weights = torch.where(has_finite, weights, torch.zeros_like(weights))

    word_emb = model.net.esm.embeddings.word_embeddings
    topk_embeds = word_emb(topk_ids)  # [B, L, k, H]
    soft_embeds = torch.einsum("blk,blkh->blh", weights.to(topk_embeds.dtype), topk_embeds)

    # Match EsmEmbeddings layer_norm (if any) and token_dropout scale.
    emb_mod = model.net.esm.embeddings
    if getattr(emb_mod, "layer_norm", None) is not None:
        soft_embeds = emb_mod.layer_norm(soft_embeds)
    soft_embeds = (soft_embeds * token_dropout_scale.to(soft_embeds.dtype)).to(
        topk_embeds.dtype
    )
    return soft_embeds


def forward_with_embeddings(
    model,
    embedding_output: torch.Tensor,
    attention_bias: torch.Tensor,
    type_ids: torch.Tensor,
    layer_adapter_inputs: Optional[List] = None,
) -> Dict[str, torch.Tensor]:
    """Run ``model.net.esm.encoder`` + ``lm_head`` directly on precomputed embeds."""
    layer_adapters = getattr(model, "layer_adapters", None)
    if layer_adapter_inputs is not None and hasattr(model, "_attach_type_ids"):
        layer_adapter_inputs = model._attach_type_ids(layer_adapter_inputs, type_ids)
    encoder_outputs = model.net.esm.encoder(
        embedding_output,
        attention_mask=attention_bias,
        type_ids=type_ids,
        layer_adapters=layer_adapters,
        layer_adapter_inputs=layer_adapter_inputs,
        return_dict=True,
    )
    sequence_output = encoder_outputs[0]
    logits = model.net.lm_head(sequence_output)
    return {"logits": logits, "last_hidden_state": sequence_output}


def _resolve_predmem_alpha(
    base_alpha: float,
    step: int,
    max_step: int,
    schedule: str = "constant",
) -> float:
    """Compute effective PredMem interpolation weight ``alpha_t`` at step ``t``."""
    if base_alpha <= 0.0 or step == 0:
        return 0.0
    if schedule == "constant":
        return float(base_alpha)
    if schedule == "cosine_decay":
        # Strong memory early (high ambiguity), decaying smoothly to 0 at end.
        progress = min(max(step / max(max_step, 1), 0.0), 1.0)
        return float(base_alpha * 0.5 * (1.0 + math.cos(math.pi * progress)))
    if schedule == "linear_decay":
        progress = min(max(step / max(max_step, 1), 0.0), 1.0)
        return float(base_alpha * (1.0 - progress))
    raise ValueError(
        f"Unknown predmem_schedule={schedule!r}; expected 'constant', "
        "'cosine_decay', or 'linear_decay'."
    )


def _encode_model_conditions(
    model,
    conditions: Optional[Dict[str, torch.Tensor]],
    cfg_scale: float,
) -> Tuple[Optional[List], Optional[List]]:
    """Encode conditional and null adapter inputs if the model supports them."""
    if conditions is None or not hasattr(model, "_encode_conditions"):
        return None, None
    cond_inputs = model._encode_conditions(conditions, force_unconditional=False)
    uncond_inputs = (
        model._encode_conditions(conditions, force_unconditional=True)
        if cfg_scale != 1.0
        else None
    )
    return cond_inputs, uncond_inputs


@torch.no_grad()
def predmem_generate(
    model,
    input_tokens: torch.Tensor,
    conditions: Optional[Dict[str, torch.Tensor]] = None,
    max_iter: Optional[int] = None,
    temperature: float = 1.0,
    partial_masks: Optional[torch.Tensor] = None,
    unmasking_strategy: str = "stochastic1.0",
    sampling_strategy: str = "annealing@2.0:0.1",
    cfg_scale: float = 1.0,
    guidance_mode: str = "logit",
    predmem_alpha: float = 0.0,
    predmem_topk: int = 16,
    predmem_temp: float = 1.0,
    predmem_schedule: str = "constant",
    keep_history: bool = False,
    show_progress: bool = True,
) -> Dict[str, torch.Tensor]:
    """Iterative masked decoding with optional PredMem and CTMC-CFG guidance.

    Works on both ``ConditionalDPLM2`` and vanilla ``DPLM2`` without mutating
    any model state or breaking existing generation paths.

    Args:
        model: ``ConditionalDPLM2`` or ``DPLM2`` instance.
        input_tokens: Initial token tensor ``[B, L]`` (aa-only, struct-only,
            or concatenated ``[struct | aa]``).
        conditions: Optional condition dict (same format as
            ``ConditionalDPLM2.generate``).
        max_iter: Number of denoising iterations.
        temperature: Base sampling temperature.
        partial_masks: Optional boolean mask ``[B, L]`` where ``True`` marks
            fixed/uneditable positions (e.g., locked struct tokens in Stage 2).
        unmasking_strategy: Passed to ``model._reparam_decoding``.
        sampling_strategy: ``"argmax"``, ``"gumbel_argmax"``,
            ``"annealing@max:min"``, or categorical.
        cfg_scale: Classifier-free guidance scale ``w``.
        guidance_mode: ``"logit"`` (standard) or ``"ctmc_logprob"`` (Nisonoff).
        predmem_alpha: Soft expectation blend weight in ``[0, 1]``. ``0.0``
            disables PredMem completely (bitwise identical to legacy decoding).
        predmem_topk: Top-k tokens used in PredMem soft expectation.
        predmem_temp: Softmax temperature for PredMem expectation weights.
        predmem_schedule: ``"constant"``, ``"cosine_decay"``, or ``"linear_decay"``.
        keep_history: Whether to record token trajectories per step.
        show_progress: Whether to wrap the denoising loop in ``tqdm``.

    Returns:
        Dict containing ``"output_tokens"`` (and ``"history"`` if requested).
    """
    if not (0.0 <= predmem_alpha <= 1.0):
        raise ValueError(f"predmem_alpha must be in [0, 1], got {predmem_alpha}")
    if max_iter is None:
        max_iter = input_tokens.shape[1]

    model.eval()
    cond_inputs, uncond_inputs = _encode_model_conditions(
        model, conditions=conditions, cfg_scale=float(cfg_scale)
    )

    encoder_out = model.forward_encoder(input_tokens)
    initial_output_tokens, initial_output_scores = model.initialize_output_tokens(
        input_tokens, encoder_out=encoder_out, partial_masks=partial_masks
    )
    type_ids_init = model.get_modality_type(initial_output_tokens)
    output_masks_state = model.get_non_special_symbol_mask(
        initial_output_tokens, partial_masks=partial_masks
    )

    output_tokens = initial_output_tokens
    output_scores = initial_output_scores
    history = [initial_output_tokens.clone()] if keep_history else None
    prev_log_probs: Optional[torch.Tensor] = None

    step_iter = range(max_iter)
    if show_progress:
        step_iter = tqdm(step_iter, desc="Decoding (ext)")

    for step in step_iter:
        cur_output_tokens = output_tokens.clone()
        cur_output_scores = output_scores.clone()
        non_special_sym_mask = model.get_non_special_symbol_mask(
            cur_output_tokens, partial_masks=partial_masks
        )

        # 1. Build encoder-entry embeddings (+ optional PredMem blend on masks).
        (
            embedding_output,
            attention_bias,
            type_ids,
            token_dropout_scale,
        ) = compute_dplm2_base_embeddings(model, cur_output_tokens)

        alpha_t = _resolve_predmem_alpha(
            predmem_alpha, step=step, max_step=max_iter, schedule=predmem_schedule
        )
        if alpha_t > 0.0 and prev_log_probs is not None:
            is_still_masked = (
                (cur_output_tokens.eq(model.aa_mask_id) | cur_output_tokens.eq(model.struct_mask_id))
                & non_special_sym_mask
            )
            if is_still_masked.any():
                soft_embeds = compute_soft_expectation_embeddings(
                    model=model,
                    prev_log_probs=prev_log_probs,
                    token_dropout_scale=token_dropout_scale,
                    predmem_topk=predmem_topk,
                    predmem_temp=predmem_temp,
                )
                blended = (1.0 - alpha_t) * embedding_output + alpha_t * soft_embeds.to(
                    embedding_output.dtype
                )
                embedding_output = torch.where(
                    is_still_masked.unsqueeze(-1), blended, embedding_output
                )

        # 2. Forward pass(es) through frozen encoder + adapters.
        net_out = forward_with_embeddings(
            model=model,
            embedding_output=embedding_output,
            attention_bias=attention_bias,
            type_ids=type_ids,
            layer_adapter_inputs=cond_inputs,
        )
        logits_cond = net_out["logits"]

        use_cfg = (
            float(cfg_scale) != 1.0
            and uncond_inputs is not None
            and cond_inputs is not None
        )
        if use_cfg:
            logits_uncond = forward_with_embeddings(
                model=model,
                embedding_output=embedding_output,
                attention_bias=attention_bias,
                type_ids=type_ids,
                layer_adapter_inputs=uncond_inputs,
            )["logits"]
            log_probs = combine_cfg_logits(
                logits_cond=logits_cond,
                logits_uncond=logits_uncond,
                cfg_scale=float(cfg_scale),
                output_tokens=cur_output_tokens,
                output_masks=non_special_sym_mask,
                model=model,
                guidance_mode=guidance_mode,
            )
        else:
            if guidance_mode == "ctmc_logprob":
                masked = _apply_modality_and_special_masks(
                    logits_cond.float(), cur_output_tokens, non_special_sym_mask, model
                )
                valid_any = torch.isfinite(masked).any(dim=-1, keepdim=True)
                safe = torch.where(valid_any, masked, torch.zeros_like(masked))
                log_probs = safe.log_softmax(dim=-1).masked_fill(
                    ~torch.isfinite(masked), -math.inf
                ).to(logits_cond.dtype)
            else:
                log_probs = _apply_modality_and_special_masks(
                    logits_cond.log_softmax(dim=-1),
                    cur_output_tokens,
                    non_special_sym_mask,
                    model,
                )

        if log_probs.dtype != cur_output_scores.dtype:
            log_probs = log_probs.type_as(cur_output_scores)

        # Save modality-masked log-probs *before* top-p truncation for next step's PredMem.
        prev_log_probs = log_probs.detach()

        # 3. Sample candidate tokens (mirrors DPLM2.forward_decoder verbatim).
        filtered_logits = top_k_top_p_filtering(log_probs.clone(), top_p=0.95)
        if sampling_strategy == "argmax":
            _scores, _tokens = filtered_logits.max(-1)
        elif sampling_strategy == "gumbel_argmax":
            _tokens, _scores = stochastic_sample_from_categorical(
                filtered_logits, temperature=0.0, noise_scale=temperature
            )
            _tokens.masked_scatter_(
                ~non_special_sym_mask, cur_output_tokens[~non_special_sym_mask]
            )
        elif sampling_strategy.startswith("annealing"):
            max_temp, min_temp = map(
                float, sampling_strategy.split("@")[1].split(":")
            )
            rate = 1.0 - step / max_iter
            step_temp = min_temp + (max_temp - min_temp) * rate
            _tokens, _scores = sample_from_categorical(
                filtered_logits, temperature=step_temp
            )
        else:
            _tokens, _scores = sample_from_categorical(
                filtered_logits, temperature=temperature
            )

        pred_tokens = cur_output_tokens.clone()
        pred_scores = cur_output_scores.clone()
        pred_tokens.masked_scatter_(non_special_sym_mask, _tokens[non_special_sym_mask])
        pred_scores.masked_scatter_(non_special_sym_mask, _scores[non_special_sym_mask])

        if history is not None:
            history.append(pred_tokens.clone())

        # 4. Reparameterized remasking step (reuses model._reparam_decoding verbatim).
        output_masks_state, output_tokens, output_scores = model._reparam_decoding(
            output_tokens=output_tokens.clone(),
            output_scores=output_scores.clone(),
            cur_tokens=pred_tokens.clone(),
            cur_scores=pred_scores.clone(),
            decoding_strategy=f"reparam-uncond-{unmasking_strategy}-linear",
            xt_neq_x0=output_masks_state,
            type_ids=type_ids_init.clone(),
            non_special_sym_mask=non_special_sym_mask,
            t=step + 1,
            max_step=max_iter,
        )

    outputs: Dict[str, torch.Tensor] = {"output_tokens": output_tokens}
    if keep_history:
        outputs["history"] = history
    return outputs
