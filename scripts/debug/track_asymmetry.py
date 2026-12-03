"""N2: grounded track-asymmetry study (PI feedback 2026-11-10, item 3).

Question: why does adapter conditioning help the STRUCT-token track
(probe/loss_delta_struct ~ -0.07) but not the AATYPE track (~ 0)?

Design: build real two-track batches (struct codes + aa sequence from the
training parquet), noise a fixed fraction of positions in both tracks, and
compare model states on the IDENTICAL noised input (only the model state —
and for the swap probe, only the condition — varies):

  vanilla        frozen pretrained DPLM-2 (no adapters)
  adapter_real   42K-step checkpoint + each protein's REAL GO/IPR labels
  adapter_null   42K-step checkpoint + the learned null label
  adapter_swap   42K-step checkpoint + the NEXT protein's labels (swap)

Measurements per batch, per track (struct half / aa half of the unified
sequence):

  M0  diffusion CE per state on the noised positions — does adapter+real
      beat vanilla on either track?
  M1  real-vs-null CE delta per track — the condition effect (identical
      noise; struct expected < 0, aatype ~ 0 per the live probe readings)
  M2  label-swap sensitivity: |dlogits| and argmax flips on struct positions
      vs aa positions when the labels are swapped — the granularity
      hypothesis (labels carry structure-class info) predicts struct > aa

Output: printed table + JSON at --out.
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="eval_ckpts/step_41999.0-loss_0.67.ckpt")
    ap.add_argument("--parquet", default="data-bin/cfpgen_dplm2_joined/joined_train_safe.parquet")
    ap.add_argument("--n-batches", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--noise-frac", type=float, default=0.4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="reports/track_asymmetry_42k.json")
    args = ap.parse_args()

    from generate_conditional_dplm2 import load_conditional_model
    from byprot.datamodules.dataset.annotated_protein import (
        AnnotatedProteinCollater,
        AnnotatedProteinDataset,
    )
    from byprot.models.dplm2 import MultimodalDiffusionProteinLanguageModel as DPLM2

    model = load_conditional_model(args.ckpt, args.device)
    model.eval()
    vanilla = DPLM2.from_pretrained("airkingbd/dplm2_650m").to(args.device).eval()

    ds = AnnotatedProteinDataset(parquet_path=args.parquet, max_len=128,
                                 split_seed=0, val_ratio=0.05, split="train")
    coll = AnnotatedProteinCollater(ds.tokenizer)
    tok = model.tokenizer
    dev = args.device
    vocab_sizes = model.cond_cfg.annotations.vocab_sizes

    # via _token_to_id — the authoritative mapping the training noise uses;
    # convert_tokens_to_ids returns a +1 sentinel for <mask_struct> (HF-adapter
    # quirk) which is out of vocab range and device-asserts the embeddings
    struct_mask_id = tok._token_to_id[tok.struct_mask_token]
    aa_mask_id = tok._token_to_id[tok.aa_mask_token]

    results = []
    g = torch.Generator().manual_seed(20261110)

    for b in range(args.n_batches):
        idxs = range(b * args.batch_size, (b + 1) * args.batch_size)
        raw = [ds[i] for i in idxs]
        batch = coll(raw)
        ann_real = {"annotations": {k: v.to(dev) for k, v in batch["annotations"].items()}}
        # null condition: every label slot = the learned null id (same tensor
        # shape as the real annotations; identical noised input for both)
        ann_null = {"annotations": {t: torch.full_like(v, int(vocab_sizes[t]))
                                    for t, v in ann_real["annotations"].items()}}
        ann_swap = {"annotations": {t: v.roll(1, dims=0).to(dev)
                                    for t, v in ann_real["annotations"].items()}}
        struct_ids = batch["struct_tokens"]["targets"].to(dev)   # [B, Ls]
        aa_ids = batch["aatype_tokens"]["targets"].to(dev)       # [B, La]
        x_clean = torch.cat([struct_ids, aa_ids], dim=1)         # [B, Ls+La]
        Ls, La = struct_ids.shape[1], aa_ids.shape[1]

        # fixed noised variant, identical across every state/probe below:
        # mask p of the positions in each half (never the four BOS/EOS)
        noise = (torch.rand(x_clean.shape, generator=g) < args.noise_frac).to(dev)
        for boundary in (0, Ls, x_clean.shape[1] - 1):
            noise[:, boundary] = False
        x_noised = x_clean.clone()
        x_noised[:, :Ls][noise[:, :Ls].to(x_noised.device)] = struct_mask_id
        x_noised[:, Ls:][noise[:, Ls:].to(x_noised.device)] = aa_mask_id
        print(f"[diag] b={b} max_id={int(x_noised.max())} vocab={len(tok)} "
              f"mask_ids=({struct_mask_id},{aa_mask_id}) x_noised.dev={x_noised.device}")

        states = {}
        with torch.inference_mode():
            states["vanilla"] = vanilla.forward(input_ids=x_noised)["logits"].float()
            states["real"] = model.forward(input_ids=x_noised,
                                           layer_adapter_inputs=model._encode_conditions(ann_real))["logits"].float()
            states["null"] = model.forward(input_ids=x_noised,
                                           layer_adapter_inputs=model._encode_conditions(ann_null))["logits"].float()
            states["swap"] = model.forward(input_ids=x_noised,
                                           layer_adapter_inputs=model._encode_conditions(ann_swap))["logits"].float()

        row = {"batch": b, "Ls": int(Ls), "La": int(La)}

        # M0: per-track diffusion CE per state (noised positions only)
        for name, lg in states.items():
            row[f"ce_struct_{name}"] = F.cross_entropy(
                lg[:, :Ls, :][noise[:, :Ls]].float(),
                x_clean[:, :Ls][noise[:, :Ls]]).item()
            row[f"ce_aa_{name}"] = F.cross_entropy(
                lg[:, Ls:, :][noise[:, Ls:]].float(),
                x_clean[:, Ls:][noise[:, Ls:]]).item()

        # M1: condition deltas on identical noise
        row["delta_struct_real_null"] = row["ce_struct_real"] - row["ce_struct_null"]
        row["delta_aa_real_null"] = row["ce_aa_real"] - row["ce_aa_null"]

        # M2: label-swap sensitivity per track
        with torch.inference_mode():
            lg_corr = model.forward(input_ids=x_noised,
                                    layer_adapter_inputs=model._encode_conditions(ann_real))["logits"]
            lg_swap = model.forward(input_ids=x_noised,
                                    layer_adapter_inputs=model._encode_conditions(ann_swap))["logits"]
        d = (lg_corr.float() - lg_swap.float()).abs()
        row["swap_dlogit_struct_mean"] = d[:, :Ls].mean().item()
        row["swap_dlogit_struct_max"] = d[:, :Ls].max().item()
        row["swap_dlogit_aa_mean"] = d[:, Ls:].mean().item()
        row["swap_dlogit_aa_max"] = d[:, Ls:].max().item()
        row["swap_flips_struct"] = int((lg_corr[:, :Ls].argmax(-1) !=
                                        lg_swap[:, :Ls].argmax(-1)).sum())
        row["swap_flips_aa"] = int((lg_corr[:, Ls:].argmax(-1) !=
                                    lg_swap[:, Ls:].argmax(-1)).sum())

        results.append(row)
        print(f"[batch {b}] struct CE: van={row['ce_struct_vanilla']:.4f} "
              f"real={row['ce_struct_real']:.4f} null={row['ce_struct_null']:.4f} | "
              f"aa CE: van={row['ce_aa_vanilla']:.4f} real={row['ce_aa_real']:.4f} "
              f"null={row['ce_aa_null']:.4f} | swap|d| s={row['swap_dlogit_struct_mean']:.4f} "
              f"a={row['swap_dlogit_aa_mean']:.4f} | flips s/a: "
              f"{row['swap_flips_struct']}/{row['swap_flips_aa']}")

    def agg(key):
        vals = [r[key] for r in results if key in r]
        return round(statistics.mean(vals), 5) if vals else None

    aggregate = {k: agg(k) for k in (
        "ce_struct_vanilla", "ce_struct_real", "ce_struct_null",
        "ce_aa_vanilla", "ce_aa_real", "ce_aa_null",
        "delta_struct_real_null", "delta_aa_real_null",
        "swap_dlogit_struct_mean", "swap_dlogit_aa_mean",
        "swap_flips_struct", "swap_flips_aa")}
    print("\n=== AGGREGATE (mean over batches) ===")
    for k, v in aggregate.items():
        print(f"  {k:34s} {v}")

    json.dump({"aggregate": aggregate, "per_batch": results},
              open(args.out, "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
