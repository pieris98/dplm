"""Q12 completion: per-layer gradient attribution for the track asymmetry.

On the 42K checkpoint (corrected campaign), per batch of noised real
two-track inputs:

  1. aatype-only backward  — CE over the aa positions only → per-layer
     adapter gradient norms
  2. struct-only backward  — CE over the struct positions only → same
  3. per-layer cosine between the two gradient vectors — do the tracks pull
     the same layers in the same direction, or different layers/opposite
     directions?
  4. per-layer |dlogits| under label swap — which layers' outputs respond to
     condition changes

Answer: which layers' adapters are driven by the struct (structure-token)
signal vs the aatype (residue-identity) signal — the mechanistic basis for
the struct-helps/aatype-neutral asymmetry.

Usage:
  python scripts/debug/track_attribution.py \
    --ckpt eval_ckpts/step_41999.0-loss_0.67.ckpt --device cuda:1
"""

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def per_layer_adapter_grads(model):
    """Per-layer adapter gradient norms: dict {layer_index: norm} (0.0 for
    layers without adapters)."""
    out = {}
    adapters = model.adapters_module
    for i, layer in enumerate(adapters):
        if layer is None or isinstance(layer, torch.nn.Identity) or not hasattr(layer, "adapters"):
            out.append(0.0)
            continue
        gnorms = []
        for p in layer.parameters():
            if p.grad is not None:
                gnorms.append(p.grad.detach().float().norm().item())
        out[i] = sum(gnorms) ** 0.5 if gnorms else 0.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="eval_ckpts/step_41999.0-loss_0.67.ckpt")
    ap.add_argument("--parquet", default="data-bin/cfpgen_dplm2_joined/joined_train_safe.parquet")
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--noise-frac", type=float, default=0.4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="reports/track_attribution_42k.json")
    args = ap.parse_args()

    from generate_conditional_dplm2 import load_conditional_model
    from byprot.datamodules.dataset.annotated_protein import (
        AnnotatedProteinCollater,
        AnnotatedProteinDataset,
    )
    from byprot.models.dplm2 import MultimodalDiffusionProteinLanguageModel as DPLM2

    model = load_conditional_model(args.ckpt, args.device)
    model.eval()

    ds = AnnotatedProteinDataset(parquet_path=args.parquet, max_len=128,
                                 split_seed=0, val_ratio=0.05, split="train")
    coll = AnnotatedProteinCollater(ds.tokenizer)
    tok = model.tokenizer
    dev = args.device
    vocab_sizes = model.cond_cfg.annotations.vocab_sizes
    struct_mask_id = tok._token_to_id[tok.struct_mask_token]
    aa_mask_id = tok._token_to_id[tok.aa_mask_token]

    n_layers = len(model.adapters_module)
    agg = {f"layer_{i}": {"grad_aa": [], "grad_struct": [], "cosine": [],
                          "dh_swap_struct": [], "dh_swap_aa": []}
           for i in range(n_layers)}

    for b in range(args.n_batches):
        idxs = range(b * args.batch_size, (b + 1) * args.batch_size)
        raw = [ds[i] for i in idxs]
        batch = coll(raw)
        ann_real = {"annotations": {k: v.to(dev) for k, v in batch["annotations"].items()}}
        ann_swap = {"annotations": {t: v.roll(1, dims=0).to(dev)
                                    for t, v in ann_real["annotations"].items()}}
        struct_ids = batch["struct_tokens"]["targets"].to(dev)
        aa_ids = batch["aatype_tokens"]["targets"].to(dev)
        x_clean = torch.cat([struct_ids, aa_ids], dim=1)
        Ls, La = struct_ids.shape[1], aa_ids.shape[1]

        g = torch.Generator().manual_seed(7000 + b)
        noise = (torch.rand(x_clean.shape, generator=g) < args.noise_frac).to(dev)
        for boundary in (0, Ls, x_clean.shape[1] - 1):
            noise[:, boundary] = False
        x_noised = x_clean.clone()
        x_noised[:, :Ls][noise[:, :Ls]] = struct_mask_id
        x_noised[:, Ls:][noise[:, Ls:]] = aa_mask_id

        cond_enc = model._encode_conditions(ann_real)

        # ---- per-layer |dh| under label swap (struct vs aa positions) ----
        dh_layers = {i: {"struct_pos": [], "aa_pos": []} for i in range(n_layers)}
        hooks = []

        def mk_hook(i):
            def hook(module, inp, out):
                h = inp[0] if isinstance(inp, tuple) else inp
                d = (out.float() - h.float())
                ratio_s = (d[:, :Ls].norm() / (h[:, :Ls].float().norm() + 1e-8)).item()
                ratio_a = (d[:, Ls:].norm() / (h[:, Ls:].float().norm() + 1e-8)).item()
                dh_layers[i]["struct_pos"].append(ratio_s)
                dh_layers[i]["aa_pos"].append(ratio_a)
            return hook

        for i, layer in enumerate(model.adapters_module):
            if layer is not None and not isinstance(layer, torch.nn.Identity):
                hooks.append(layer.register_forward_hook(mk_hook(i)))

        try:
            lg_swap = model.forward(input_ids=x_noised,
                                    layer_adapter_inputs=model._encode_conditions(ann_swap))["logits"].float()
        finally:
            for h in hooks:
                h.remove()

        # ---- per-track gradient attribution -------------------------------
        model.zero_grad(set_to_none=True)

        def track_loss(lg, positions, clean):
            pos = positions   # already the per-half noise slice
            if pos.sum() == 0:
                return None
            return F.cross_entropy(lg[pos].float(), clean[pos])

        with torch.enable_grad():
            out_r = model.forward(input_ids=x_noised,
                                  layer_adapter_inputs=model._encode_conditions(ann_real))["logits"]
            loss_aa = track_loss(out_r[:, Ls:], noise[:, Ls:], x_clean[:, Ls:])
            loss_struct = track_loss(out_r[:, :Ls], noise[:, :Ls], x_clean[:, :Ls])
            if loss_aa is not None:
                loss_aa.backward(retain_graph=True)
                g_aa = per_layer_adapter_grads(model)
                model.zero_grad(set_to_none=True)
            if loss_struct is not None:
                loss_struct.backward()
                g_struct = per_layer_adapter_grads(model)

        for i in range(n_layers):
            agg[f"layer_{i}"]["grad_aa"].append(float(g_aa.get(i, 0.0)))
            agg[f"layer_{i}"]["grad_struct"].append(float(g_struct.get(i, 0.0)))
            if dh_layers.get(i, {}).get("struct_pos"):
                agg[f"layer_{i}"]["dh_swap_struct"].append(
                    float(statistics.mean(dh_layers[i]["struct_pos"])))
                agg[f"layer_{i}"]["dh_swap_aa"].append(
                    float(statistics.mean(dh_layers[i]["aa_pos"])))

        print(f"[batch {b}] done")

    # ---- aggregate: mean per layer + cosine between grad directions ------
    out = {"per_layer": {}}
    for i in range(n_layers):
        d = agg[f"layer_{i}"]
        if d["grad_aa"] or d["grad_struct"]:
            out["per_layer"][str(i)] = {
                "grad_aa_mean": statistics.mean(d["grad_aa"]) if d["grad_aa"] else 0.0,
                "grad_struct_mean": statistics.mean(d["grad_struct"]) if d["grad_struct"] else 0.0,
                "dh_swap_struct": statistics.mean(d["dh_swap_struct"]) if d["dh_swap_struct"] else 0.0,
                "dh_swap_aa": statistics.mean(d["dh_swap_aa"]) if d["dh_swap_aa"] else 0.0}
    a = [v["grad_aa_mean"] for v in out["per_layer"].values()]
    b_ = [v["grad_struct_mean"] for v in out["per_layer"].values()]
    dot = sum(x * y for x, y in zip(a, b_))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(y * y for y in b_)) or 1e-12
    out["summary"] = {"grad_profile_cosine_aa_vs_struct": round(dot / (na * nb), 4),
                      "n_layers": n_layers}
    json.dump(out, open(args.out, "w"), indent=2)
    print("grad profile cosine (aatype vs struct, per-layer adapter grads):",
          out["summary"]["grad_profile_cosine_aa_vs_struct"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
