"""Pinal-style Two-Stage Structure-Mediated Decoding (struct -> aa) for DPLM-2.

Directly exploits the Nov 2026 track-asymmetry discovery: global GO/IPR
adapters steer DPLM-2's **structure track 2.4x more strongly** than its
amino-acid track (3.4x more argmax flips). Following Pinal's two-stage
paradigm (Function -> Structure -> Structure+Function -> Sequence), this
decoupled decoder splits generation into two native DPLM-2 stages with **zero
retraining** and **zero edits** to existing model code:

  * **Stage 1 (Function -> Structure):** Generate discrete LFQ structure
    tokens conditioned on GO/IPR labels (either single-track
    ``stage1_mode="backbone"`` or simultaneous ``stage1_mode="cogen"`` taking
    the struct half), with an independent ``stage1_cfg_scale``.
  * **Stage 2 (Structure [+ Function] -> Sequence):** Lock the Stage-1
    structure tokens via ``partial_masks = (type_ids == model.struct_type)``
    and denoise amino-acid tokens via DPLM-2's native inverse-folding mode.
    Supports both:
      - ``stage2_use_conditions=True`` (functional inverse folding:
        ``struct + GO/IPR -> aa``)
      - ``stage2_use_conditions=False`` (pure pretrained inverse folding:
        ``struct -> aa`` with adapters bypassed, cleanly testing whether the
        adapters' structural signal transfers into functional sequences with
        zero AA-track composition drift!).

Composes seamlessly with ``predmem_sampler`` (PredMem + CTMC-CFG) whenever
``predmem_alpha > 0`` or ``guidance_mode != "logit"``; otherwise delegates
directly to ``model.generate(...)``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from byprot.models.dplm2.conditioning.predmem_sampler import predmem_generate


def _resolve_lengths(
    seq_len: int,
    batch_size: int,
    seq_lens: Optional[Sequence[int]] = None,
) -> List[int]:
    if seq_lens is not None:
        lengths = [int(x) for x in seq_lens]
        if len(lengths) != batch_size:
            raise ValueError(
                f"len(seq_lens)={len(lengths)} does not match batch_size={batch_size}"
            )
        return lengths
    return [int(seq_len)] * batch_size


def build_struct_init(
    seq_len: int,
    tokenizer,
    batch_size: int,
    device: torch.device | str,
    seq_lens: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Build all-mask structure-track prompt ``[B, max_L+2]`` (padded if variable)."""
    lengths = _resolve_lengths(seq_len, batch_size, seq_lens)
    struct_strs = [
        tokenizer.struct_cls_token
        + tokenizer.all_tokens[50] * L
        + tokenizer.struct_eos_token
        for L in lengths
    ]
    tokens = tokenizer.batch_encode_plus(
        struct_strs,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )["input_ids"]
    return tokens.to(device)


def build_aa_init(
    seq_len: int,
    tokenizer,
    batch_size: int,
    device: torch.device | str,
    seq_lens: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Build all-mask amino-acid-track prompt ``[B, max_L+2]`` (padded if variable)."""
    lengths = _resolve_lengths(seq_len, batch_size, seq_lens)
    aa_strs = [
        tokenizer.aa_cls_token
        + tokenizer.aa_mask_token * L
        + tokenizer.aa_eos_token
        for L in lengths
    ]
    tokens = tokenizer.batch_encode_plus(
        aa_strs,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )["input_ids"]
    return tokens.to(device)


def build_cogen_init(
    seq_len: int,
    tokenizer,
    batch_size: int,
    device: torch.device | str,
    seq_lens: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Build paired ``[struct | aa]`` all-mask prompt ``[B, 2*(max_L+2)]``."""
    struct_tokens = build_struct_init(seq_len, tokenizer, batch_size, device, seq_lens=seq_lens)
    aa_tokens = build_aa_init(seq_len, tokenizer, batch_size, device, seq_lens=seq_lens)
    return torch.concat([struct_tokens, aa_tokens], dim=1)


def _run_single_stage(
    model,
    input_tokens: torch.Tensor,
    conditions: Optional[Dict[str, torch.Tensor]],
    max_iter: int,
    temperature: float,
    partial_masks: Optional[torch.Tensor],
    unmasking_strategy: str,
    sampling_strategy: str,
    cfg_scale: float,
    guidance_mode: str,
    predmem_alpha: float,
    predmem_topk: int,
    predmem_temp: float,
    predmem_schedule: str,
    keep_history: bool,
    show_progress: bool,
) -> Dict[str, torch.Tensor]:
    """Dispatch to ``predmem_generate`` when extensions are active, else ``model.generate``."""
    use_ext = (predmem_alpha > 0.0) or (guidance_mode != "logit")
    if use_ext:
        return predmem_generate(
            model=model,
            input_tokens=input_tokens,
            conditions=conditions,
            max_iter=max_iter,
            temperature=temperature,
            partial_masks=partial_masks,
            unmasking_strategy=unmasking_strategy,
            sampling_strategy=sampling_strategy,
            cfg_scale=cfg_scale,
            guidance_mode=guidance_mode,
            predmem_alpha=predmem_alpha,
            predmem_topk=predmem_topk,
            predmem_temp=predmem_temp,
            predmem_schedule=predmem_schedule,
            keep_history=keep_history,
            show_progress=show_progress,
        )

    # Pure legacy path: call model.generate directly (works for both
    # ConditionalDPLM2 and vanilla DPLM2).
    if hasattr(model, "_encode_conditions"):
        return model.generate(
            input_tokens=input_tokens,
            conditions=conditions,
            max_iter=max_iter,
            temperature=temperature,
            partial_masks=partial_masks,
            unmasking_strategy=unmasking_strategy,
            sampling_strategy=sampling_strategy,
            keep_history=keep_history,
            cfg_scale=cfg_scale,
        )
    return model.generate(
        input_tokens=input_tokens,
        max_iter=max_iter,
        temperature=temperature,
        partial_masks=partial_masks,
        unmasking_strategy=unmasking_strategy,
        sampling_strategy=sampling_strategy,
        keep_history=keep_history,
    )


@torch.no_grad()
def two_stage_generate(
    model,
    seq_len: int,
    batch_size: int,
    conditions: Optional[Dict[str, torch.Tensor]] = None,
    seq_lens: Optional[Sequence[int]] = None,
    stage1_mode: str = "backbone",
    stage1_max_iter: Optional[int] = None,
    stage2_max_iter: Optional[int] = None,
    stage1_cfg_scale: float = 2.0,
    stage2_cfg_scale: float = 1.0,
    stage2_use_conditions: bool = True,
    stage1_temperature: float = 1.0,
    stage2_temperature: float = 1.0,
    unmasking_strategy: str = "stochastic1.0",
    stage1_sampling_strategy: str = "annealing@2.0:0.1",
    stage2_sampling_strategy: str = "annealing@2.0:0.1",
    guidance_mode: str = "logit",
    stage1_predmem_alpha: float = 0.0,
    stage2_predmem_alpha: float = 0.0,
    predmem_topk: int = 16,
    predmem_temp: float = 1.0,
    predmem_schedule: str = "constant",
    keep_history: bool = False,
    show_progress: bool = True,
) -> Dict[str, torch.Tensor]:
    """Run Pinal-style two-stage function -> struct -> aa generation.

    Args:
        model: ``ConditionalDPLM2`` or ``DPLM2`` instance.
        seq_len: Target protein length ``L`` (excluding special tokens).
        batch_size: Number of sequences in the batch.
        conditions: Condition dict for Stage 1 (and Stage 2 when
            ``stage2_use_conditions=True``).
        stage1_mode:
            * ``"backbone"`` — Stage 1 denoises the struct track only
              (``[B, L+2]``, native DPLM-2 ``backbone_generation`` mode).
            * ``"cogen"`` — Stage 1 denoises paired ``[struct | aa]``
              jointly and passes the generated struct half into Stage 2.
        stage1_max_iter: Denoising steps for Stage 1 (default: ``seq_len``).
        stage2_max_iter: Denoising steps for Stage 2 (default: ``seq_len``).
        stage1_cfg_scale: CFG guidance scale for Stage 1 structure generation.
        stage2_cfg_scale: CFG guidance scale for Stage 2 inverse folding.
        stage2_use_conditions: If ``True``, Stage 2 runs functional inverse
            folding (``struct + conditions -> aa``). If ``False``, Stage 2
            passes ``conditions=None`` (bypassing adapters -> pure pretrained
            DPLM-2 inverse folding on the function-conditioned backbone).
        stage1_temperature / stage2_temperature: Base temperatures per stage.
        unmasking_strategy: Reparam decoding top-k unmasking mode.
        stage1_sampling_strategy / stage2_sampling_strategy: Sampling schedule.
        guidance_mode: ``"logit"`` or ``"ctmc_logprob"``.
        stage1_predmem_alpha / stage2_predmem_alpha: Optional PredMem blend
            weights per stage (``0.0`` disables PredMem).
        predmem_topk / predmem_temp / predmem_schedule: PredMem hyperparameters.
        keep_history: Record per-stage token histories if ``True``.
        show_progress: Display ``tqdm`` progress bars.

    Returns:
        Dict with:
          * ``"output_tokens"``: final paired ``[struct | aa]`` ``[B, 2*(L+2)]``
          * ``"struct_tokens"``: Stage-1 structure tokens ``[B, L+2]``
          * ``"aa_tokens"``: Stage-2 amino-acid tokens ``[B, L+2]``
          * Optional ``"stage1_history"`` and ``"stage2_history"``
    """
    if stage1_mode not in ("backbone", "cogen"):
        raise ValueError(
            f"Unknown stage1_mode={stage1_mode!r}; expected 'backbone' or 'cogen'."
        )

    device = model.device
    tokenizer = model.tokenizer
    eff_len = max(seq_lens) if seq_lens is not None else seq_len
    s1_iter = stage1_max_iter or eff_len
    s2_iter = stage2_max_iter or eff_len

    # ---- Stage 1: Function -> Structure tokens ----
    if stage1_mode == "backbone":
        s1_init = build_struct_init(
            seq_len, tokenizer, batch_size, device, seq_lens=seq_lens
        )
    else:
        s1_init = build_cogen_init(
            seq_len, tokenizer, batch_size, device, seq_lens=seq_lens
        )

    s1_out = _run_single_stage(
        model=model,
        input_tokens=s1_init,
        conditions=conditions,
        max_iter=s1_iter,
        temperature=stage1_temperature,
        partial_masks=None,
        unmasking_strategy=unmasking_strategy,
        sampling_strategy=stage1_sampling_strategy,
        cfg_scale=stage1_cfg_scale,
        guidance_mode=guidance_mode,
        predmem_alpha=stage1_predmem_alpha,
        predmem_topk=predmem_topk,
        predmem_temp=predmem_temp,
        predmem_schedule=predmem_schedule,
        keep_history=keep_history,
        show_progress=show_progress,
    )

    if stage1_mode == "backbone":
        struct_tokens = s1_out["output_tokens"]
    else:
        struct_tokens, _ = s1_out["output_tokens"].chunk(2, dim=1)

    # ---- Stage 2: Structure [+ Function] -> AA sequence (Inverse Folding) ----
    aa_init = build_aa_init(seq_len, tokenizer, batch_size, device, seq_lens=seq_lens)
    s2_input = torch.concat([struct_tokens, aa_init], dim=1)
    type_ids = model.get_modality_type(s2_input)
    # Lock the entire structure track; only AA non-special positions are denoised.
    partial_masks = type_ids.eq(model.struct_type)

    s2_conditions = conditions if stage2_use_conditions else None
    s2_cfg = stage2_cfg_scale if stage2_use_conditions else 1.0

    s2_out = _run_single_stage(
        model=model,
        input_tokens=s2_input,
        conditions=s2_conditions,
        max_iter=s2_iter,
        temperature=stage2_temperature,
        partial_masks=partial_masks,
        unmasking_strategy=unmasking_strategy,
        sampling_strategy=stage2_sampling_strategy,
        cfg_scale=s2_cfg,
        guidance_mode=guidance_mode,
        predmem_alpha=stage2_predmem_alpha,
        predmem_topk=predmem_topk,
        predmem_temp=predmem_temp,
        predmem_schedule=predmem_schedule,
        keep_history=keep_history,
        show_progress=show_progress,
    )

    final_struct, final_aa = s2_out["output_tokens"].chunk(2, dim=1)
    result: Dict[str, torch.Tensor] = {
        "output_tokens": s2_out["output_tokens"],
        "struct_tokens": final_struct,
        "aa_tokens": final_aa,
        "stage1_struct_tokens": struct_tokens,
    }
    if keep_history:
        result["stage1_history"] = s1_out.get("history")
        result["stage2_history"] = s2_out.get("history")
    return result
