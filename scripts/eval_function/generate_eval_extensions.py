"""Standalone evaluation driver for Tier-1 SOTA conditioning extensions.

Strictly complementary to ``scripts/eval_function/generate_eval_set.py``:
loads any existing ``ConditionalDPLM2`` checkpoint (zero retraining, zero
changes to existing training/eval pipelines), uses the exact same held-out
prompt set and UniProt deduplication as ``generate_eval_set.py``, and merges
new arms cleanly into ``<out>/manifest.json`` so ``score_function_eval.py``,
InterProScan, and DeepGO-SE score them without modification.

Supported modes (``--mode``)
----------------------------
* ``two_stage``  — Pinal-style Function -> Structure -> Sequence decoding
                   (exploits the 2.4x stronger struct-track conditioning signal).
                   Supports ``--stage1-mode backbone|cogen``, independent
                   ``--stage1-cfg`` / ``--stage2-cfg``, and ``--stage2-no-cond``
                   (pure pretrained inverse folding on function-conditioned
                   structures).
* ``cogen``      — Simultaneous ``[struct | aa]`` co-generation (with optional
                   PredMem and/or CTMC-CFG guidance).
* ``sequence``   — Single-track AA generation with PredMem and/or CTMC-CFG
                   guidance (for controlled 1-to-1 comparison against
                   ``ours_cond`` from ``generate_eval_set.py``).

Examples
--------
1) Pinal-style two-stage decoding on the 42K checkpoint (Stage-1 backbone w=2,
   Stage-2 functional inverse folding w=1):
    python scripts/eval_function/generate_eval_extensions.py \\
        --ckpt <path/to/step_41999.ckpt> \\
        --mode two_stage --stage1-mode backbone --stage1-cfg 2.0 --stage2-cfg 1.0 \\
        --out eval_runs/fn_eval_42k

2) Two-stage ablation with pure frozen-prior Stage-2 inverse folding (no AA
   adapter drift):
    python scripts/eval_function/generate_eval_extensions.py \\
        --ckpt <path/to/step_41999.ckpt> \\
        --mode two_stage --stage1-mode backbone --stage1-cfg 2.0 --stage2-no-cond \\
        --out eval_runs/fn_eval_42k

3) PredMem + Nisonoff CTMC-CFG co-generation:
    python scripts/eval_function/generate_eval_extensions.py \\
        --ckpt <path/to/step_41999.ckpt> \\
        --mode cogen --cfg-scale 2.0 --guidance-mode ctmc_logprob \\
        --predmem-alpha 0.3 --predmem-topk 16 --out eval_runs/fn_eval_42k
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval_function"))

from byprot.eval.function import sanitize_sequence  # noqa: E402
from byprot.models.dplm2.conditioning.predmem_sampler import (  # noqa: E402
    predmem_generate,
)
from byprot.models.dplm2.conditioning.two_stage_decoder import (  # noqa: E402
    build_aa_init,
    build_cogen_init,
    two_stage_generate,
)
from byprot.models.dplm2.dplm2_conditional_ext import (  # noqa: E402
    load_any_conditional_model,
)
from generate_eval_set import (  # noqa: E402
    build_conditions,
    decode_seqs,
    load_mappings,
    load_pickles,
    select_labels,
)


def decode_struct_tokens(tokens: torch.Tensor, tokenizer) -> List[str]:
    """Decode structure tokens ``[B, L+2]`` into comma-separated strings."""
    return [
        ",".join(s.split())
        for s in tokenizer.batch_decode(tokens, skip_special_tokens=True)
    ]


def build_default_arm_name(args: argparse.Namespace) -> str:
    """Construct a descriptive, non-colliding arm name from CLI arguments."""
    if args.arm_name:
        return args.arm_name

    parts = ["ours"]
    if args.condition_mode == "null":
        parts.append("null")
    elif args.condition_mode == "none":
        parts.append("bypass")

    if args.mode == "two_stage":
        s1_tag = "bb" if args.stage1_mode == "backbone" else "cg"
        parts.append(f"twostage_{s1_tag}")
        parts.append(f"s1w{args.stage1_cfg:g}")
        if args.stage2_no_cond:
            parts.append("s2nocond")
        else:
            parts.append(f"s2w{args.stage2_cfg:g}")
    else:
        parts.append(args.mode)
        if args.cfg_scale != 1.0:
            parts.append(f"w{args.cfg_scale:g}")

    if args.guidance_mode != "logit":
        parts.append(args.guidance_mode)

    if args.predmem_alpha > 0.0:
        parts.append(f"pm{args.predmem_alpha:g}_k{args.predmem_topk}")
        if args.predmem_schedule != "constant":
            parts.append(args.predmem_schedule)

    if getattr(args, "match_real_len", False):
        parts.append("lenmatch")

    return "_".join(parts)


def _prepare_batch_conditions(entries, condition_mode: str, model, device):
    """Build condition dict according to ``condition_mode``.

    * ``real``: protein's real GO + IPR labels.
    * ``null``: explicit all-padding labels mapped to the learned null token
      (true unconditional CFG baseline, distinct from adapter bypass).
    * ``none``: ``None`` (bypasses adapters completely -> frozen vanilla base).
    """
    if condition_mode == "none":
        return None
    if condition_mode == "real":
        return build_conditions(entries, device)
    if condition_mode == "null":
        # Empty/all-pad rows with force_unconditional not needed if we pass
        # the learned null index explicitly via vocab_size; cleanest is to
        # verify against model.annotation_embedder.vocab_sizes.
        B = len(entries)
        ann = {}
        for name, vocab_size in model.annotation_embedder.vocab_sizes.items():
            # Index == vocab_size is the learned null/unconditional token.
            ann[name] = torch.full((B, 1), int(vocab_size), dtype=torch.long, device=device)
        return {"annotations": ann}
    raise ValueError(f"Unknown condition_mode={condition_mode!r}")


@torch.no_grad()
def generate_extension_batch(
    model,
    entries,
    args: argparse.Namespace,
    device: str,
) -> Tuple[List[str], Optional[List[str]]]:
    """Run one batch of extension generation; returns ``(aa_seqs, struct_strs)``."""
    tokenizer = model.tokenizer
    conditions = _prepare_batch_conditions(entries, args.condition_mode, model, device)
    autocast_ctx = (
        torch.cuda.amp.autocast(dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.cpu.amp.autocast(enabled=False)
    )

    seq_lens = (
        [min(len(e["sequence"]), args.max_real_len) for e in entries]
        if getattr(args, "match_real_len", False)
        else None
    )
    eff_len = max(seq_lens) if seq_lens is not None else args.seq_len

    with torch.inference_mode(), autocast_ctx:
        if args.mode == "two_stage":
            s1_iter = args.stage1_max_iter or args.max_iter or eff_len
            s2_iter = args.stage2_max_iter or args.max_iter or eff_len
            out = two_stage_generate(
                model=model,
                seq_len=args.seq_len,
                batch_size=len(entries),
                conditions=conditions,
                seq_lens=seq_lens,
                stage1_mode=args.stage1_mode,
                stage1_max_iter=s1_iter,
                stage2_max_iter=s2_iter,
                stage1_cfg_scale=args.stage1_cfg,
                stage2_cfg_scale=args.stage2_cfg,
                stage2_use_conditions=not args.stage2_no_cond,
                stage1_temperature=args.temperature,
                stage2_temperature=args.temperature,
                unmasking_strategy=args.unmasking,
                stage1_sampling_strategy=args.sampling,
                stage2_sampling_strategy=args.sampling,
                guidance_mode=args.guidance_mode,
                stage1_predmem_alpha=args.predmem_alpha,
                stage2_predmem_alpha=args.stage2_predmem_alpha
                if args.stage2_predmem_alpha is not None
                else args.predmem_alpha,
                predmem_topk=args.predmem_topk,
                predmem_temp=args.predmem_temp,
                predmem_schedule=args.predmem_schedule,
                show_progress=False,
            )
            aa_seqs = decode_seqs(out["aa_tokens"], tokenizer)
            struct_strs = decode_struct_tokens(out["struct_tokens"], tokenizer)
            return aa_seqs, struct_strs

        max_iter = args.max_iter or eff_len
        if args.mode == "cogen":
            init_tokens = build_cogen_init(
                args.seq_len, tokenizer, len(entries), device, seq_lens=seq_lens
            )
        elif args.mode == "sequence":
            init_tokens = build_aa_init(
                args.seq_len, tokenizer, len(entries), device, seq_lens=seq_lens
            )
        else:
            raise ValueError(f"Unknown mode={args.mode!r}")

        out = predmem_generate(
            model=model,
            input_tokens=init_tokens,
            conditions=conditions,
            max_iter=max_iter,
            temperature=args.temperature,
            unmasking_strategy=args.unmasking,
            sampling_strategy=args.sampling,
            cfg_scale=args.cfg_scale,
            guidance_mode=args.guidance_mode,
            predmem_alpha=args.predmem_alpha,
            predmem_topk=args.predmem_topk,
            predmem_temp=args.predmem_temp,
            predmem_schedule=args.predmem_schedule,
            show_progress=False,
        )

        if args.mode == "cogen":
            struct_tokens, aa_tokens = out["output_tokens"].chunk(2, dim=1)
            return decode_seqs(aa_tokens, tokenizer), decode_struct_tokens(
                struct_tokens, tokenizer
            )
        return decode_seqs(out["output_tokens"], tokenizer), None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, help="Trained ConditionalDPLM2 checkpoint")
    ap.add_argument("--test-pkl", default="eval/cfpgen_eval/test.pkl")
    ap.add_argument("--go-mapping", default="eval/cfpgen_eval/go_mapping.pkl")
    ap.add_argument("--ipr-mapping", default="eval/cfpgen_eval/ipr_mapping.pkl")
    ap.add_argument("--n-labels", type=int, default=32)
    ap.add_argument("--seqs-per-label", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--len", type=int, default=256, dest="seq_len")
    ap.add_argument(
        "--match-real-len",
        action="store_true",
        help="Match each generated protein's length to its real prompt protein (CFP-Gen/MMCP-GEN protocol)",
    )
    ap.add_argument("--max-real-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_runs/fn_eval_ext")
    ap.add_argument("--arm-name", default=None, help="Explicit output arm directory/manifest name")

    # Extension mode & conditioning
    ap.add_argument(
        "--mode",
        choices=["two_stage", "cogen", "sequence"],
        default="two_stage",
    )
    ap.add_argument(
        "--condition-mode",
        choices=["real", "null", "none"],
        default="real",
        help="'real'=prompt labels, 'null'=learned null token, 'none'=bypass adapters",
    )

    # Shared denoising args
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--unmasking", default="stochastic1.0")
    ap.add_argument("--sampling", default="annealing@2.0:0.1")
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument(
        "--guidance-mode",
        choices=["logit", "ctmc_logprob"],
        default="logit",
        help="'logit'=legacy CFG, 'ctmc_logprob'=Nisonoff normalized log-prob CFG",
    )

    # Two-stage specific args
    ap.add_argument("--stage1-mode", choices=["backbone", "cogen"], default="backbone")
    ap.add_argument("--stage1-max-iter", type=int, default=None)
    ap.add_argument("--stage2-max-iter", type=int, default=None)
    ap.add_argument("--stage1-cfg", type=float, default=2.0)
    ap.add_argument("--stage2-cfg", type=float, default=1.0)
    ap.add_argument(
        "--stage2-no-cond",
        action="store_true",
        help="Bypass adapters in Stage 2 (pure pretrained inverse folding on Stage-1 struct)",
    )

    # PredMem specific args
    ap.add_argument("--predmem-alpha", type=float, default=0.0)
    ap.add_argument("--stage2-predmem-alpha", type=float, default=None)
    ap.add_argument("--predmem-topk", type=int, default=16)
    ap.add_argument("--predmem-temp", type=float, default=1.0)
    ap.add_argument(
        "--predmem-schedule",
        choices=["constant", "cosine_decay", "linear_decay"],
        default="constant",
    )

    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arm_out = build_default_arm_name(args)
    print(f"[ext-eval] arm={arm_out} mode={args.mode} device={device}")

    test = load_pickles(os.path.dirname(args.test_pkl))
    go_map, ipr_map, go_inv, ipr_inv = load_mappings(args.go_mapping, args.ipr_mapping)
    selected, by_label = select_labels(
        test, args.seqs_per_label, args.n_labels, args.seed, go_inv, ipr_inv
    )

    # Flatten & deduplicate by UniProt ID (matches generate_eval_set.py).
    flat = []
    seen_up = set()
    for ltype, lab in selected:
        for e in by_label[(ltype, lab)]:
            uid = e["uniprot_id"]
            if uid in seen_up:
                continue
            seen_up.add(uid)
            flat.append((ltype, lab, e))
    if args.match_real_len:
        # Sort by real length to minimize padding inside each batch.
        flat.sort(key=lambda item: min(len(item[2]["sequence"]), args.max_real_len))
    chunks = [flat[i : i + args.batch_size] for i in range(0, len(flat), args.batch_size)]
    print(f"[ext-eval] {len(flat)} unique prompt proteins -> {len(chunks)} batch(es)")

    model = load_any_conditional_model(args.ckpt, device)

    recs = []
    aa_all: List[str] = []
    struct_all: List[str] = []
    for chunk in tqdm(chunks, desc=f"gen:{arm_out}"):
        entries = [e for _, _, e in chunk]
        aa_seqs, struct_strs = generate_extension_batch(model, entries, args, device)
        aa_all.extend(aa_seqs)
        if struct_strs is not None:
            struct_all.extend(struct_strs)
        for (ltype, lab, e), s in zip(chunk, aa_seqs):
            recs.append(
                {
                    "seq_id": f"{arm_out}_{ltype}{lab}_{e['uniprot_id']}",
                    "uniprot_id": e["uniprot_id"],
                    "prompt_ipr": e.get("ipr_mapped", []) or [],
                    "prompt_go": e.get("go_f_mapped", []) or [],
                    "primary_label": [ltype, lab],
                }
            )

    out_dir = Path(args.out)
    arm_dir = out_dir / arm_out
    arm_dir.mkdir(parents=True, exist_ok=True)

    with open(arm_dir / "aatype.fasta", "w") as f:
        for r, s in zip(recs, aa_all):
            f.write(f">{r['seq_id']}\n{sanitize_sequence(s)}\n")

    if struct_all:
        with open(arm_dir / "struct_token.fasta", "w") as f:
            for r, st in zip(recs, struct_all):
                f.write(f">{r['seq_id']}\n{st}\n")

    # Merge into manifest.json without overwriting existing arms.
    mpath = out_dir / "manifest.json"
    if mpath.exists():
        with open(mpath) as f:
            manifest = json.load(f)
        manifest.setdefault("arms", {})
        manifest.setdefault("extension_runs", {})
    else:
        manifest = {"args": vars(args), "arms": {}, "extension_runs": {}}

    manifest["arms"][arm_out] = recs
    manifest["extension_runs"][arm_out] = vars(args)
    manifest["label_map"] = {
        "go": go_map,
        "ipr": ipr_map,
        "selected": [[t, l] for t, l in selected],
    }
    with open(mpath, "w") as f:
        json.dump(manifest, f)

    print(f"[ext-eval] wrote {arm_dir}/aatype.fasta ({len(aa_all)} seqs) and merged into {mpath}")


if __name__ == "__main__":
    main()
