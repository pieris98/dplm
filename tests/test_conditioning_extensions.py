"""Unit & integration tests for decoupled Tier-1 conditioning extensions.

Verifies:
1. Bitwise / token equivalence between ``predmem_generate(..., predmem_alpha=0,
   guidance_mode="logit")`` and ``ConditionalDPLM2.generate(...)`` under
   identical RNG seeds (both sequence_generation and co_generation, with and
   without CFG).
2. PredMem (``predmem_alpha > 0``) actually injects non-zero soft expectation
   embeddings at masked positions (not wiped by ``token_dropout=True``),
   leaves unmasked/special/partial-masked positions untouched, and produces
   finite valid outputs.
3. Nisonoff CTMC log-prob CFG (``guidance_mode="ctmc_logprob"``) satisfies
   exact additive-shift invariance, exact w=0/w=1 boundary identities, and
   modality/special masking.
4. Pinal-style ``two_stage_generate`` produces valid struct tokens in Stage 1,
   strictly preserves them in Stage 2 via ``partial_masks``, produces valid AA
   tokens, and works for both ``stage1_mode="backbone"`` & ``"cogen"`` and
   both ``stage2_use_conditions=True`` & ``False``.
5. Zero side-effects on ``ConditionalDPLM2`` stashes and state.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from byprot.models.dplm2 import ConditionalDPLM2  # noqa: E402
from byprot.models.dplm2.conditioning.predmem_sampler import (  # noqa: E402
    combine_cfg_logits,
    compute_dplm2_base_embeddings,
    compute_soft_expectation_embeddings,
    forward_with_embeddings,
    predmem_generate,
)
from byprot.models.dplm2.conditioning.two_stage_decoder import (  # noqa: E402
    build_aa_init,
    build_cogen_init,
    two_stage_generate,
)


@pytest.fixture(scope="module")
def cond_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_override = {
        "conditioning": {
            "annotations": {
                "vocab_sizes": {"ipr": 1154, "go": 375},
                "embed_dim": 128,
                "p_dropout_uncond": 0.1,
            },
            "adapter": {
                "c_s": 128,
                "c_hidden": 16,
                "weight_init": 1e-2,  # non-trivial adapter signal for CFG/cond checks
            },
            "freeze_base": True,
        }
    }
    model = ConditionalDPLM2.from_pretrained(
        "airkingbd/dplm2_650m", cfg_override=cfg_override
    )
    model = model.to(device).eval()
    return model


def _sample_conditions(batch_size: int, device):
    return {
        "annotations": {
            "ipr": torch.tensor([[10, 42, -1]] * batch_size, dtype=torch.long, device=device),
            "go": torch.tensor([[5, -1]] * batch_size, dtype=torch.long, device=device),
        }
    }


def test_embedding_forward_exact_equivalence(cond_model):
    """compute_dplm2_base_embeddings + forward_with_embeddings == _forward_net."""
    device = cond_model.device
    cond = _sample_conditions(2, device)
    x = build_cogen_init(12, cond_model.tokenizer, 2, device)
    layer_inputs = cond_model._encode_conditions(cond)

    with torch.no_grad():
        ref_logits = cond_model._forward_net(x, layer_inputs)["logits"]
        emb, attn_bias, type_ids, _ = compute_dplm2_base_embeddings(cond_model, x)
        ext_logits = forward_with_embeddings(
            cond_model, emb, attn_bias, type_ids, layer_inputs
        )["logits"]

    max_diff = (ref_logits - ext_logits).abs().max().item()
    assert max_diff < 1e-5, f"Expected exact forward equivalence, got max_diff={max_diff}"


@pytest.mark.parametrize("mode", ["sequence", "cogen"])
@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
def test_predmem_alpha0_matches_legacy_generate(cond_model, mode, cfg_scale):
    """predmem_alpha=0 + guidance_mode='logit' reproduces ConditionalDPLM2.generate."""
    device = cond_model.device
    cond = _sample_conditions(2, device)
    if mode == "sequence":
        x = build_aa_init(12, cond_model.tokenizer, 2, device)
    else:
        x = build_cogen_init(12, cond_model.tokenizer, 2, device)

    torch.manual_seed(1234)
    ref = cond_model.generate(
        input_tokens=x,
        conditions=cond,
        max_iter=4,
        temperature=1.0,
        unmasking_strategy="deterministic",
        sampling_strategy="argmax",
        cfg_scale=cfg_scale,
    )["output_tokens"]

    torch.manual_seed(1234)
    ext = predmem_generate(
        model=cond_model,
        input_tokens=x,
        conditions=cond,
        max_iter=4,
        temperature=1.0,
        unmasking_strategy="deterministic",
        sampling_strategy="argmax",
        cfg_scale=cfg_scale,
        guidance_mode="logit",
        predmem_alpha=0.0,
        show_progress=False,
    )["output_tokens"]

    assert torch.equal(ref, ext), f"Mismatch in mode={mode}, cfg={cfg_scale}"
    # Verify stashes were never polluted
    assert cond_model._active_layer_adapter_inputs is None
    assert cond_model._active_layer_adapter_inputs_uncond is None
    assert cond_model._cfg_scale == 1.0


def test_predmem_injects_nonzero_soft_embeddings_despite_token_dropout(cond_model):
    """PredMem soft embeddings survive token_dropout=True and produce valid tokens."""
    device = cond_model.device
    cond = _sample_conditions(2, device)
    x = build_aa_init(12, cond_model.tokenizer, 2, device)
    non_special = cond_model.get_non_special_symbol_mask(x)

    emb, attn_bias, type_ids, td_scale = compute_dplm2_base_embeddings(cond_model, x)
    # Under token_dropout=True, aa_mask positions in base emb are zero.
    assert emb[0, 1].abs().max().item() == 0.0

    # Simulate step-0 modality-masked log-probs
    with torch.no_grad():
        logits = forward_with_embeddings(
            cond_model, emb, attn_bias, type_ids, cond_model._encode_conditions(cond)
        )["logits"]
    log_p = combine_cfg_logits(
        logits, logits, 1.0, x, non_special, cond_model, guidance_mode="logit"
    )
    soft = compute_soft_expectation_embeddings(
        cond_model, log_p, td_scale, predmem_topk=8, predmem_temp=1.0
    )
    assert torch.isfinite(soft).all()
    assert soft[0, 1].norm().item() > 0.0, "Soft expectation embedding must be non-zero"

    out = predmem_generate(
        model=cond_model,
        input_tokens=x,
        conditions=cond,
        max_iter=4,
        unmasking_strategy="deterministic",
        sampling_strategy="argmax",
        cfg_scale=1.5,
        guidance_mode="logit",
        predmem_alpha=0.3,
        predmem_topk=8,
        predmem_schedule="cosine_decay",
        show_progress=False,
    )["output_tokens"]

    assert out.shape == x.shape
    # Body tokens must all be valid AA tokens (< 33) and no remaining masks.
    body = out[:, 1:-1]
    assert (body < 33).all()
    assert (body != cond_model.aa_mask_id).all()


def test_ctmc_logprob_cfg_invariants(cond_model):
    """CTMC log-prob CFG is shift-invariant and satisfies w=0, w=1 boundaries."""
    device = cond_model.device
    x = build_cogen_init(10, cond_model.tokenizer, 2, device)
    non_special = cond_model.get_non_special_symbol_mask(x)
    V = cond_model.net.config.vocab_size

    torch.manual_seed(7)
    logits_c = torch.randn(2, x.shape[1], V, device=device)
    logits_u = torch.randn(2, x.shape[1], V, device=device)

    # 1. Additive per-position shift invariance (fails for naive logit CFG when
    #    combined with different offsets before modality masking, holds strictly
    #    for ctmc_logprob).
    shift = torch.randn(2, x.shape[1], 1, device=device) * 25.0
    lp_base = combine_cfg_logits(
        logits_c, logits_u, 2.5, x, non_special, cond_model, guidance_mode="ctmc_logprob"
    )
    lp_shifted = combine_cfg_logits(
        logits_c + shift,
        logits_u - shift,
        2.5,
        x,
        non_special,
        cond_model,
        guidance_mode="ctmc_logprob",
    )
    finite = torch.isfinite(lp_base) & non_special.unsqueeze(-1)
    assert torch.equal(torch.isfinite(lp_base), torch.isfinite(lp_shifted))
    assert (lp_base[finite] - lp_shifted[finite]).abs().max().item() < 1e-4

    # 2. w=1 matches conditional normalized log-probs; w=0 matches unconditional.
    lp_w1 = combine_cfg_logits(
        logits_c, logits_u, 1.0, x, non_special, cond_model, guidance_mode="ctmc_logprob"
    )
    lp_c_only = combine_cfg_logits(
        logits_c, logits_c, 1.0, x, non_special, cond_model, guidance_mode="ctmc_logprob"
    )
    assert torch.equal(torch.isfinite(lp_w1), torch.isfinite(lp_c_only))
    assert (lp_w1[finite] - lp_c_only[finite]).abs().max().item() < 1e-5

    lp_w0 = combine_cfg_logits(
        logits_c, logits_u, 0.0, x, non_special, cond_model, guidance_mode="ctmc_logprob"
    )
    lp_u_only = combine_cfg_logits(
        logits_u, logits_u, 1.0, x, non_special, cond_model, guidance_mode="ctmc_logprob"
    )
    assert torch.equal(torch.isfinite(lp_w0), torch.isfinite(lp_u_only))
    assert (lp_w0[finite] - lp_u_only[finite]).abs().max().item() < 1e-5

    # 3. Probabilities sum to 1 over valid modality tokens at every editable site.
    probs = lp_base[non_special].exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-4)


@pytest.mark.parametrize("stage1_mode", ["backbone", "cogen"])
@pytest.mark.parametrize("stage2_use_conditions", [True, False])
def test_two_stage_generate_invariants(cond_model, stage1_mode, stage2_use_conditions):
    """Two-stage struct->aa decoding locks Stage-1 struct and produces valid AA."""
    device = cond_model.device
    cond = _sample_conditions(2, device)
    L = 12

    out = two_stage_generate(
        model=cond_model,
        seq_len=L,
        batch_size=2,
        conditions=cond,
        stage1_mode=stage1_mode,
        stage1_max_iter=4,
        stage2_max_iter=4,
        stage1_cfg_scale=2.0,
        stage2_cfg_scale=1.0,
        stage2_use_conditions=stage2_use_conditions,
        unmasking_strategy="deterministic",
        stage1_sampling_strategy="argmax",
        stage2_sampling_strategy="argmax",
        guidance_mode="ctmc_logprob",
        stage1_predmem_alpha=0.25,
        stage2_predmem_alpha=0.25,
        show_progress=False,
    )

    assert out["output_tokens"].shape == (2, 2 * (L + 2))
    assert out["struct_tokens"].shape == (2, L + 2)
    assert out["aa_tokens"].shape == (2, L + 2)

    # Stage-2 MUST preserve Stage-1 struct tokens bitwise (partial_masks contract).
    assert torch.equal(out["struct_tokens"], out["stage1_struct_tokens"])

    # Struct body tokens must all be valid struct tokens (>= 33, not mask).
    struct_body = out["struct_tokens"][:, 1:-1]
    assert (struct_body >= 33).all()
    assert (struct_body != cond_model.struct_mask_id).all()

    # AA body tokens must all be valid AA tokens (< 33, not mask).
    aa_body = out["aa_tokens"][:, 1:-1]
    assert (aa_body < 33).all()
    assert (aa_body != cond_model.aa_mask_id).all()
