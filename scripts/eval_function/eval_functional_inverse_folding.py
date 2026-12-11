"""Standalone Functional Inverse Folding evaluator (Table 2 benchmark).

Evaluates ``ConditionalDPLM2`` vs. frozen vanilla ``DPLM2`` on held-out
proteins with ground-truth LFQ structure tokens + GO/IPR labels from
``AnnotatedProteinDataset(split="valid")``:

  * Locks ground-truth ``struct`` tokens via ``partial_masks = (type_ids == struct_type)``
  * Masks the entire ``aa`` track and denoises amino-acid identities under:
      - ``vanilla``   — adapters bypassed (``conditions=None`` -> pure pretrained DPLM-2 IF)
      - ``ours_cond`` — conditioned on each protein's GO + IPR labels (configurable CFG & guidance)
      - ``ours_null`` — learned null token control
  * Computes exact **AAR (%)** (per-protein mean and residue-weighted micro AAR)
    against the native ``aa_seq``, saves ``aatype.fasta`` + ``manifest.json``
    so InterProScan / DeepGO-SE / ESMFold (scTM, pLDDT) can score the outputs.

Strictly decoupled & additive — zero edits to existing training/eval files.

Example
-------
    python scripts/eval_function/eval_functional_inverse_folding.py \\
        --ckpt eval_ckpts/step_41999.0-loss_0.67.ckpt \\
        --parquet data-bin/cfpgen_dplm2_joined/joined_train_safe.parquet \\
        --n-proteins 200 --cfg-scale 2.0 --guidance-mode ctmc_logprob \\
        --out eval_runs/eval_42k_invfold
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from byprot.datamodules.dataset.annotated_protein import (  # noqa: E402
    AnnotatedProteinDataset,
)
from byprot.eval.function import sanitize_sequence  # noqa: E402
from byprot.models.dplm2.conditioning.predmem_sampler import (  # noqa: E402
    predmem_generate,
)
from byprot.models.dplm2.dplm2_conditional_ext import (  # noqa: E402
    load_any_conditional_model,
)


def compute_aar(pred: str, ref: str) -> float:
    """Per-residue Amino Acid Recovery in [0, 100]."""
    n = min(len(pred), len(ref))
    if n == 0:
        return 0.0
    matches = sum(1 for a, b in zip(pred[:n], ref[:n]) if a == b)
    return 100.0 * matches / len(ref)


def _pad_label_lists(lists: List[List[int]], device: str) -> torch.Tensor:
    m = max(1, max((len(x) for x in lists), default=1))
    out = torch.full((len(lists), m), -1, dtype=torch.long)
    for i, x in enumerate(lists):
        if x:
            out[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return out.to(device)


def build_invfold_batch(rows: List[Dict], tokenizer, model, device: str):
    """Build length-padded ``[struct | masked_aa]`` batch + ``partial_masks``."""
    struct_strs, aa_mask_strs, ref_aas = [], [], []
    for r in rows:
        struct_toks = r["struct_seq"].split(",")
        aa_ref = r["aa_seq"]
        L = min(len(struct_toks), len(aa_ref), r["max_len"])
        struct_toks = struct_toks[:L]
        aa_ref = aa_ref[:L]

        struct_strs.append(
            tokenizer.struct_cls_token + "".join(struct_toks) + tokenizer.struct_eos_token
        )
        aa_mask_strs.append(
            tokenizer.aa_cls_token + tokenizer.aa_mask_token * L + tokenizer.aa_eos_token
        )
        ref_aas.append(aa_ref)

    enc_s = tokenizer.batch_encode_plus(
        struct_strs, add_special_tokens=False, padding=True, return_tensors="pt"
    )["input_ids"]
    enc_a = tokenizer.batch_encode_plus(
        aa_mask_strs, add_special_tokens=False, padding=True, return_tensors="pt"
    )["input_ids"]
    input_tokens = torch.concat([enc_s, enc_a], dim=1).to(device)
    type_ids = model.get_modality_type(input_tokens)
    partial_masks = type_ids.eq(model.struct_type)
    return input_tokens, partial_masks, ref_aas


@torch.no_grad()
def run_invfold_arm(
    model,
    arm: str,
    rows: List[Dict],
    args: argparse.Namespace,
    device: str,
):
    tokenizer = model.tokenizer
    preds_all: List[str] = []
    refs_all: List[str] = []
    aars: List[float] = []

    # Sort by length to minimize padding overhead in each batch.
    order = sorted(range(len(rows)), key=lambda i: min(len(rows[i]["aa_seq"]), args.max_len))
    ordered_rows = [rows[i] for i in order]
    chunks = [
        ordered_rows[i : i + args.batch_size]
        for i in range(0, len(ordered_rows), args.batch_size)
    ]

    autocast_ctx = (
        torch.cuda.amp.autocast(dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.cpu.amp.autocast(enabled=False)
    )

    ordered_preds: List[str] = []
    ordered_refs: List[str] = []

    for chunk in tqdm(chunks, desc=f"invfold:{arm}"):
        input_tokens, partial_masks, ref_aas = build_invfold_batch(
            chunk, tokenizer, model, device
        )
        B = len(chunk)
        if arm == "vanilla":
            conditions = None
            cfg = 1.0
        elif arm == "ours_null":
            ann = {
                name: torch.full((B, 1), int(v), dtype=torch.long, device=device)
                for name, v in model.annotation_embedder.vocab_sizes.items()
            }
            conditions = {"annotations": ann}
            cfg = 1.0
        else:
            conditions = {
                "annotations": {
                    "ipr": _pad_label_lists([r["ipr_mapped"] for r in chunk], device),
                    "go": _pad_label_lists([r["go_f_mapped"] for r in chunk], device),
                }
            }
            cfg = args.cfg_scale

        max_iter = args.max_iter or min(
            max(len(s) for s in ref_aas), args.max_len
        )
        with torch.inference_mode(), autocast_ctx:
            out = predmem_generate(
                model=model,
                input_tokens=input_tokens,
                conditions=conditions,
                max_iter=max_iter,
                temperature=args.temperature,
                partial_masks=partial_masks,
                unmasking_strategy=args.unmasking,
                sampling_strategy=args.sampling,
                cfg_scale=cfg,
                guidance_mode=args.guidance_mode,
                predmem_alpha=args.predmem_alpha,
                predmem_topk=args.predmem_topk,
                show_progress=False,
            )
        _, aa_tokens = out["output_tokens"].chunk(2, dim=1)
        decoded = [
            sanitize_sequence("".join(s.split()))
            for s in tokenizer.batch_decode(aa_tokens, skip_special_tokens=True)
        ]
        ordered_preds.extend(decoded)
        ordered_refs.extend(ref_aas)

    # Restore original row ordering
    inv_order = [0] * len(order)
    for pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = pos
    for orig_idx in range(len(rows)):
        p = ordered_preds[inv_order[orig_idx]]
        r = ordered_refs[inv_order[orig_idx]]
        preds_all.append(p)
        refs_all.append(r)
        aars.append(compute_aar(p, r))

    total_matches = sum(
        sum(1 for a, b in zip(p[: len(r)], r) if a == b)
        for p, r in zip(preds_all, refs_all)
    )
    total_len = sum(len(r) for r in refs_all)
    summary = {
        "arm": arm,
        "n_proteins": len(rows),
        "aar_macro_mean": float(np.mean(aars)),
        "aar_macro_std": float(np.std(aars)),
        "aar_median": float(np.median(aars)),
        "aar_micro": float(100.0 * total_matches / max(total_len, 1)),
    }
    return preds_all, refs_all, aars, summary


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--parquet", default="data-bin/cfpgen_dplm2_joined/joined_train_safe.parquet"
    )
    ap.add_argument("--n-proteins", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--unmasking", default="stochastic1.0")
    ap.add_argument("--sampling", default="annealing@2.0:0.1")
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--guidance-mode", choices=["logit", "ctmc_logprob"], default="ctmc_logprob")
    ap.add_argument("--predmem-alpha", type=float, default=0.0)
    ap.add_argument("--predmem-topk", type=int, default=16)
    ap.add_argument("--arms", default="vanilla,ours_cond,ours_null")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_runs/eval_42k_invfold")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = AnnotatedProteinDataset(
        parquet_path=args.parquet,
        max_len=args.max_len,
        split_seed=0,
        val_ratio=0.05,
        split="valid",
    )
    rng = random.Random(args.seed)
    val_indices = list(ds._idx_map)
    rng.shuffle(val_indices)
    chosen = val_indices[: args.n_proteins]

    rows = []
    for idx in chosen:
        r = ds.data[idx]
        rows.append(
            {
                "uniprot_id": r.get("uniprot_id") or r.get("pdb_name") or f"val_{idx}",
                "struct_seq": r["struct_seq"],
                "aa_seq": r["aa_seq"],
                "ipr_mapped": list(r.get("ipr_mapped") or []),
                "go_f_mapped": list(r.get("go_f_mapped") or []),
                "max_len": args.max_len,
            }
        )

    model = load_any_conditional_model(args.ckpt, device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save real reference FASTA
    real_dir = out_dir / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    with open(real_dir / "aatype.fasta", "w") as f:
        for r in rows:
            f.write(f">real_{r['uniprot_id']}\n{r['aa_seq'][: args.max_len]}\n")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summaries = []
    for arm in arms:
        arm_out = (
            f"{arm}_w{args.cfg_scale:g}_{args.guidance_mode}"
            if arm == "ours_cond" and args.cfg_scale != 1.0
            else arm
        )
        preds, _, aars, summary = run_invfold_arm(model, arm, rows, args, device)
        summary["arm_out"] = arm_out
        summaries.append(summary)
        print(
            f"[invfold] {arm_out}: AAR_macro={summary['aar_macro_mean']:.2f}% "
            f"(±{summary['aar_macro_std']:.2f}, median={summary['aar_median']:.2f}%), "
            f"AAR_micro={summary['aar_micro']:.2f}%"
        )
        arm_dir = out_dir / arm_out
        arm_dir.mkdir(parents=True, exist_ok=True)
        with open(arm_dir / "aatype.fasta", "w") as f:
            for r, p in zip(rows, preds):
                f.write(f">{arm_out}_{r['uniprot_id']}\n{p}\n")
        with open(arm_dir / "per_protein_aar.json", "w") as f:
            json.dump(
                [
                    {"uniprot_id": r["uniprot_id"], "len": min(len(r["aa_seq"]), args.max_len), "aar": a}
                    for r, a in zip(rows, aars)
                ],
                f,
                indent=2,
            )

    summary_path = out_dir / "invfold_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"args": vars(args), "summaries": summaries}, f, indent=2)
    print(f"[invfold] wrote {summary_path}")


if __name__ == "__main__":
    main()
