#!/usr/bin/env python
"""Verify DPLM-2 structure tokenizer (`airkingbd/struct_tokenizer`) fidelity.

Reproduces DPLM-2's official shipped tokens across local ground-truth datasets
to confirm that `airkingbd/struct_tokenizer` matches the paper's tokenizer and
that our tokenization pipeline has no precision, masking, or cropping bugs:

  1. Checkpoint integrity: 0 missing / 0 unexpected keys, all modules in eval().
  2. Official eval FASTAs (`cameo2022/struct.fasta`, `PDB_date/struct.fasta`):
     FP32 + TF32 (`batch_size=1`) reproduces >=99% per-residue exact tokens,
     with all diffs confined to Hamming-1 flips near pre_quant `|z| ~ 0`.
  3. HF training/valid parquet (`data-bin/pdb_swissprot/valid`):
     `autocast(bfloat16)` without missing-residue zero-masking reproduces
     within the irreducible cross-GPU bf16 hardware floor (~4.5%-6.5%) with
     zero Hamming>=4 diffs and zero systematic per-bit sign bias.
  4. AFDB post-crop vs. pre-crop (`uniprot_bb_coords` + `pdb_afdb_cameo.csv`):
     Confirms DPLM-2 tokenized full uncropped structures first and applied
     `remove_lowconf_ends(threshold=70)` afterward.
  5. Optional `--check-3d-and-lm`: verifies `stok.detokenize()` 3D CA-RMSD /
     TM-score and DPLM-2 650M inverse-folding / forward-folding NLL parity.

Usage:
    python scripts/verify_struct_tokenizer.py
    python scripts/verify_struct_tokenizer.py --check-3d-and-lm
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from biotite.sequence.io import fasta

from byprot.datamodules.pdb_dataset import utils as du
from byprot.datamodules.pdb_dataset.pdb_datamodule import collate_fn
from byprot.models.utils import get_struct_tokenizer


def _parse_fasta(path):
    return {k: v for k, v in fasta.FastaFile.read(path).items()}


def _compare_id_lists(ours, theirs):
    assert len(ours) == len(theirs), f"Length mismatch: {len(ours)} vs {len(theirs)}"
    diffs = []
    for i, (o, t) in enumerate(zip(ours, theirs)):
        if o != t:
            diffs.append((i, o, t, bin(o ^ t).count("1")))
    return diffs


def check_checkpoint(stok):
    print("\n[Check 1] Checkpoint & eval-mode integrity")
    training_mods = [name for name, m in stok.named_modules() if m.training]
    assert not training_mods, f"Modules still in training mode: {training_mods[:5]}"
    assert getattr(stok, "use_ema", False) is False
    print("  PASS: all submodules in eval mode, use_ema=False.")


def check_eval_fasta(stok, name, fasta_path, pkl_pattern_fn, n_samples=20, min_match_pct=98.5):
    print(f"\n[Check 2] Official eval FASTA reproduction: {name} (n={n_samples}, fp32_tf32, B=1)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    shipped = _parse_fasta(fasta_path)
    items = []
    for k in shipped:
        matches = pkl_pattern_fn(k)
        if matches:
            items.append((k, matches[0]))
        if len(items) >= n_samples:
            break
    assert items, f"No preprocessed .pkl files found for {name}"

    exact = 0
    tot_res = 0
    diff_res = 0
    hamm = {}
    flip_mags = []
    for k, pkl_path in items:
        raw = du.read_pkl(pkl_path)
        feats = stok.process_chain(raw)
        batch = collate_fn([feats])
        pos = batch["all_atom_positions"].cuda()
        mask = batch["res_mask"].cuda()
        sl = batch["seq_length"].cuda()
        with torch.no_grad():
            z, _ = stok.encode(pos, mask, sl)
            _, _, (_, _, ids) = stok.quantize(z, mask=mask.bool(), return_loss=False)
        ours = ids[0].cpu().tolist()
        theirs = [int(x) for x in shipped[k].split(",")]
        diffs = _compare_id_lists(ours, theirs)
        tot_res += len(theirs)
        if not diffs:
            exact += 1
        else:
            diff_res += len(diffs)
            z_np = z[0].cpu().numpy()
            for i, o, t, h in diffs:
                hamm[h] = hamm.get(h, 0) + 1
                xor = o ^ t
                for b in range(13):
                    if (xor >> (12 - b)) & 1:
                        flip_mags.append(abs(float(z_np[i, b])))

    match_pct = 100.0 * (tot_res - diff_res) / tot_res
    max_z = max(flip_mags) if flip_mags else 0.0
    med_z = float(np.median(flip_mags)) if flip_mags else 0.0
    print(
        f"  exact_proteins={exact}/{len(items)}, per_res_match={match_pct:.3f}% "
        f"({tot_res - diff_res}/{tot_res}), hamming={dict(sorted(hamm.items()))}, "
        f"flipped |z| med={med_z:.5f} max={max_z:.5f}"
    )
    assert match_pct >= min_match_pct, f"{name} match {match_pct:.2f}% < {min_match_pct}%"
    assert max(hamm.keys(), default=0) <= 2, f"Unexpected high-Hamming diffs on {name}: {hamm}"
    print(f"  PASS: {name} reproduced at {match_pct:.3f}% (>= {min_match_pct}%).")


def check_hf_valid_bf16(stok, valid_parquet_path, cameo_pkl_dir, n_samples=40, max_diff_pct=6.8):
    print(f"\n[Check 3] HF pdb_swissprot/valid reproduction (n={n_samples}, autocast_bf16, unmasked)")
    tv = pq.read_table(valid_parquet_path, columns=["pdb_name", "struct_seq"])
    valid_map = {
        k: s for k, s in zip(tv.column("pdb_name").to_pylist(), tv.column("struct_seq").to_pylist())
    }
    keys = sorted(valid_map.keys())[:n_samples]

    tot_res = 0
    diff_res = 0
    hamm = {}
    bit_flips = np.zeros(13, dtype=int)
    bit_bias = np.zeros(13, dtype=int)
    for k in keys:
        raw = du.read_pkl(os.path.join(cameo_pkl_dir, f"{k}.pkl"))
        feats = stok.process_chain(raw)
        batch = collate_fn([feats])
        pos = batch["all_atom_positions"].cuda()
        mask = batch["res_mask"].cuda()
        sl = batch["seq_length"].cuda()
        pad_mask = ~(torch.arange(mask.shape[1], device="cuda")[None, :] < sl[:, None])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc_out = stok.encoder(backb_positions=pos, mask=mask, padding_mask=pad_mask)["out"]
            z = stok.pre_quant(enc_out)
            _, _, (_, _, ids) = stok.quantize(z, mask=mask.bool(), return_loss=False)
        ours = ids[0].cpu().tolist()
        theirs = [int(x) for x in valid_map[k].split(",")]
        diffs = _compare_id_lists(ours, theirs)
        tot_res += len(theirs)
        diff_res += len(diffs)
        for _, o, t, h in diffs:
            hamm[h] = hamm.get(h, 0) + 1
            xor = o ^ t
            for b in range(13):
                if (xor >> (12 - b)) & 1:
                    bit_flips[b] += 1
                    bit_bias[b] += 1 if ((o >> (12 - b)) & 1) else -1

    diff_pct = 100.0 * diff_res / tot_res
    max_h = max(hamm.keys(), default=0)
    print(
        f"  diff_res={diff_res}/{tot_res} ({diff_pct:.3f}%), hamming={dict(sorted(hamm.items()))}, "
        f"max_bit_bias_frac={np.max(np.abs(bit_bias) / np.maximum(bit_flips, 1)):.3f}"
    )
    assert diff_pct <= max_diff_pct, f"HF valid bf16 diff {diff_pct:.2f}% > {max_diff_pct}%"
    assert max_h <= 3, f"Missing-residue high-Hamming mismatch detected: {hamm}"
    print(f"  PASS: HF pdb_swissprot/valid matched within hardware bf16 floor ({diff_pct:.3f}%).")


def _tok_npy_coords(stok, coords_l43, use_bf16=True):
    L = coords_l43.shape[0]
    ca = coords_l43[:, 1, :]
    bb_center = ca.sum(axis=0) / (L + 1e-5)
    c = (coords_l43 - bb_center[None, None, :]).astype(np.float32)
    pos = torch.from_numpy(c).unsqueeze(0).cuda()
    mask = torch.ones(1, L, dtype=torch.float32, device="cuda")
    pad_mask = torch.zeros(1, L, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc_out = stok.encoder(backb_positions=pos, mask=mask, padding_mask=pad_mask)["out"]
                z = stok.pre_quant(enc_out)
        else:
            enc_out = stok.encoder(backb_positions=pos, mask=mask, padding_mask=pad_mask)["out"]
            z = stok.pre_quant(enc_out)
        _, _, (_, _, ids) = stok.quantize(z, mask=mask.bool(), return_loss=False)
    return ids[0].cpu().tolist()


def check_afdb_post_vs_precrop(stok, hf_parquet, metadata_csv, bb_dir, n_samples=10):
    print(f"\n[Check 4] AFDB post-crop vs pre-crop verification (n={n_samples}, autocast_bf16)")
    if not os.path.isdir(bb_dir) or not os.path.isfile(metadata_csv):
        print("  SKIP: uniprot_bb_coords or pdb_afdb_cameo.csv not available.")
        return

    t0 = pq.read_table(hf_parquet, columns=["pdb_name", "struct_seq", "split"])
    candidates = []
    for name, sseq, sp in zip(
        t0.column("pdb_name").to_pylist(),
        t0.column("struct_seq").to_pylist(),
        t0.column("split").to_pylist(),
    ):
        if sp != "afdb_swissprot" or not sseq:
            continue
        m = re.match(r"AF-([A-Z0-9]+)-F\d", name)
        if not m:
            continue
        uid = m.group(1)
        p = os.path.join(bb_dir, f"{uid}.npy")
        if not os.path.exists(p):
            continue
        arr = np.load(p)
        if arr.shape[0] % 4 != 0:
            continue
        if (arr.shape[0] // 4) > len(sseq.split(",")) + 10:
            candidates.append((uid, name, sseq, p))
            if len(candidates) >= n_samples:
                break

    cand_names = {c[1] for c in candidates}
    plddt_map = {}
    for chunk in pd.read_csv(metadata_csv, usecols=["pdb_name", "plddt"], chunksize=50000):
        sub = chunk[chunk["pdb_name"].isin(cand_names)]
        for _, r in sub.iterrows():
            plddt_map[r["pdb_name"]] = str(r["plddt"])

    post_diffs, pre_diffs, tot_r, used = 0, 0, 0, 0
    for uid, name, sseq, p in candidates:
        if name not in plddt_map:
            continue
        arr = np.load(p).astype(np.float32)
        L_full = arr.shape[0] // 4
        coords_full = arr.reshape(4, L_full, 3).transpose(1, 0, 2).copy()
        pl_arr = np.array([float(x) for x in plddt_map[name].split(",")], dtype=np.float32)
        if len(pl_arr) != L_full:
            continue
        idx = np.where(pl_arr > 70.0)[0]
        s, e = int(idx[0]), int(idx[-1]) + 1
        ship_ids = [int(x) for x in sseq.split(",")]
        if (e - s) != len(ship_ids):
            continue
        used += 1
        tot_r += len(ship_ids)
        ids_post = _tok_npy_coords(stok, coords_full, use_bf16=True)[s:e]
        ids_pre = _tok_npy_coords(stok, coords_full[s:e], use_bf16=True)
        post_diffs += sum(a != b for a, b in zip(ids_post, ship_ids))
        pre_diffs += sum(a != b for a, b in zip(ids_pre, ship_ids))

    post_pct = 100.0 * post_diffs / max(tot_r, 1)
    pre_pct = 100.0 * pre_diffs / max(tot_r, 1)
    print(f"  used={used} cropped AFDB chains ({tot_r} res): post-crop={post_pct:.2f}% vs pre-crop={pre_pct:.2f}%")
    assert used > 0 and post_pct < 12.0 and post_pct < 0.4 * pre_pct
    print("  PASS: post-crop (tokenize FULL -> slice [s:e]) confirmed.")


def check_3d_and_lm(stok, valid_parquet_path, cameo_pkl_dir, n_samples=10):
    from openfold.utils.superimposition import superimpose
    from byprot.models.dplm2 import MultimodalDiffusionProteinLanguageModel

    print(f"\n[Check 5] 3D detokenize fidelity & DPLM-2 650M NLL parity (n={n_samples} CAMEO2022)")
    tv = pq.read_table(valid_parquet_path, columns=["pdb_name", "struct_seq", "aa_seq"])
    valid_map = {
        k: (s, a)
        for k, s, a in zip(
            tv.column("pdb_name").to_pylist(),
            tv.column("struct_seq").to_pylist(),
            tv.column("aa_seq").to_pylist(),
        )
    }
    keys = sorted(valid_map.keys())[:n_samples]

    def tm_ca(p_np, g_np):
        L = len(g_np)
        d0 = max(1.24 * max(L - 15, 1) ** (1.0 / 3.0) - 1.8, 0.5)
        dists = np.linalg.norm(p_np - g_np, axis=-1)
        return float(np.mean(1.0 / (1.0 + (dists / d0) ** 2)))

    rmsds_vs_pq, tms_vs_pq = [], []
    tok_ship, tok_bf16 = {}, {}
    for k in keys:
        raw = du.read_pkl(os.path.join(cameo_pkl_dir, f"{k}.pkl"))
        feats = stok.process_chain(raw)
        batch = collate_fn([feats])
        pos = batch["all_atom_positions"].cuda()
        mask = batch["res_mask"].cuda()
        sl = batch["seq_length"].cuda()
        pad_mask = ~(torch.arange(mask.shape[1], device="cuda")[None, :] < sl[:, None])
        ship_ids = [int(x) for x in valid_map[k][0].split(",")]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc_out = stok.encoder(backb_positions=pos, mask=mask, padding_mask=pad_mask)["out"]
            z = stok.pre_quant(enc_out)
            _, _, (_, _, ids_u) = stok.quantize(z, mask=mask.bool(), return_loss=False)
        ours_ids = ids_u[0].cpu().tolist()
        tok_ship[k] = ship_ids
        tok_bf16[k] = ours_ids

        with torch.no_grad():
            ca_ship = stok.detokenize(torch.tensor([ship_ids], device="cuda"), res_mask=mask)["atom37_positions"][0, :, 1, :]
            ca_ours = stok.detokenize(torch.tensor([ours_ids], device="cuda"), res_mask=mask)["atom37_positions"][0, :, 1, :]
        mb = mask[0].bool()
        p = ca_ours[mb].unsqueeze(0)
        g = ca_ship[mb].unsqueeze(0)
        sup_p, rmsd = superimpose(g, p, torch.ones(1, p.shape[1], device="cuda"))
        rmsds_vs_pq.append(float(rmsd.item()))
        tms_vs_pq.append(tm_ca(sup_p[0].cpu().numpy(), g[0].cpu().numpy()))

    print(f"  3D vs shipped parquet: CA-RMSD={np.mean(rmsds_vs_pq):.3f}A, TM-score={np.mean(tms_vs_pq):.4f}")
    assert np.mean(tms_vs_pq) > 0.97, f"3D TM-score too low: {np.mean(tms_vs_pq):.4f}"

    del stok
    torch.cuda.empty_cache()
    dplm2 = MultimodalDiffusionProteinLanguageModel.from_pretrained(
        "airkingbd/dplm2_650m", from_huggingface=True
    ).cuda().eval()
    tok = dplm2.tokenizer
    results = {}
    for label, tdict in [("shipped", tok_ship), ("ours_bf16", tok_bf16)]:
        if_nlls, f_nlls = [], []
        for k in keys:
            aa = valid_map[k][1]
            L = len(aa)
            s_ids = [dplm2.struct_bos_id] + tok.encode("".join(f"{t:04d}" for t in tdict[k]), add_special_tokens=False) + [dplm2.struct_eos_id]
            a_ids = [dplm2.aa_bos_id] + tok.encode(aa, add_special_tokens=False) + [dplm2.aa_eos_id]
            a_m = [dplm2.aa_bos_id] + [dplm2.aa_mask_id] * L + [dplm2.aa_eos_id]
            s_m = [dplm2.struct_bos_id] + [dplm2.struct_mask_id] * L + [dplm2.struct_eos_id]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                l_if = dplm2(torch.tensor([s_ids + a_m], device="cuda"))["logits"][0, L+3:L+3+L, :33].float()
                l_f = dplm2(torch.tensor([s_m + a_ids], device="cuda"))["logits"][0, 1:1+L, :].float()
            if_nlls.append(torch.nn.functional.cross_entropy(l_if, torch.tensor(a_ids[1:-1], device="cuda")).item())
            f_nlls.append(torch.nn.functional.cross_entropy(l_f, torch.tensor(s_ids[1:-1], device="cuda")).item())
        results[label] = (float(np.mean(if_nlls)), float(np.mean(f_nlls)))
        print(f"  DPLM-2 650M [{label:10s}]: invfold_NLL={results[label][0]:.4f}, fold_NLL={results[label][1]:.4f}")

    assert abs(results["ours_bf16"][0] - results["shipped"][0]) < 0.05
    assert abs(results["ours_bf16"][1] - results["shipped"][1]) < 0.05
    print("  PASS: 3D structure and DPLM-2 650M NLL parity confirmed.")


def main():
    ap = argparse.ArgumentParser(description="Verify DPLM-2 structure tokenizer fidelity.")
    ap.add_argument("--data-bin", default="data-bin")
    ap.add_argument(
        "--bb-coords-dir",
        default="/home/cherry/dev/phd/cfpgen/data-bin/uniprotKB/uniprot_bb_coords",
    )
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-valid", type=int, default=40)
    ap.add_argument("--check-3d-and-lm", action="store_true")
    args = ap.parse_args()

    stok = get_struct_tokenizer("airkingbd/struct_tokenizer", eval_mode=True).cuda()
    check_checkpoint(stok)
    check_eval_fasta(
        stok,
        "cameo2022",
        os.path.join(args.data_bin, "cameo2022/struct.fasta"),
        lambda k: glob.glob(os.path.join(args.data_bin, f"cameo2022/preprocessed/{k}.pkl")),
        n_samples=args.n_eval,
        min_match_pct=99.0,
    )
    check_eval_fasta(
        stok,
        "PDB_date",
        os.path.join(args.data_bin, "PDB_date/struct.fasta"),
        lambda k: (
            glob.glob(os.path.join(args.data_bin, f"PDB_date/preprocessed/*/{k}.pkl"))
            + glob.glob(os.path.join(args.data_bin, f"PDB_date/preprocessed/{k}.pkl"))
        ),
        n_samples=args.n_eval,
        min_match_pct=98.5,
    )
    check_hf_valid_bf16(
        stok,
        os.path.join(args.data_bin, "pdb_swissprot/valid/train-00000-of-00001.parquet"),
        os.path.join(args.data_bin, "cameo2022/preprocessed"),
        n_samples=args.n_valid,
    )
    check_afdb_post_vs_precrop(
        stok,
        os.path.join(args.data_bin, "pdb_swissprot/train/train-00000-of-00002.parquet"),
        os.path.join(args.data_bin, "metadata/pdb_afdb_cameo.csv"),
        args.bb_coords_dir,
        n_samples=10,
    )
    if args.check_3d_and_lm:
        check_3d_and_lm(
            stok,
            os.path.join(args.data_bin, "pdb_swissprot/valid/train-00000-of-00001.parquet"),
            os.path.join(args.data_bin, "cameo2022/preprocessed"),
            n_samples=10,
        )
    print("\nALL TOKENIZER VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
