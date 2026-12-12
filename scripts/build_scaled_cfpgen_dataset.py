#!/usr/bin/env python
"""Build scaled ~86K-94K ConditionalDPLM-2 training parquet for CFP-Gen.

Combines three (optionally four) structure-token tiers for CFP-Gen's
``train.pkl`` (95,627 proteins), fixing all four bugs discovered in the
August 2026 tokenization attempt:
  1. Uses ``torch.autocast("cuda", dtype=torch.bfloat16)`` by default to match
     DPLM-2's HF ``pdb_swissprot`` generation precision (eliminating systematic
     per-bit sign bias; ``--precision fp32`` also supported).
  2. Tokenizes FULL uncropped structures first and applies ``remove_lowconf_ends``
     (pLDDT > 70) AFTER tokenization (synchronized across ``struct_seq``,
     ``aa_seq``, and ``plddt`` — fixing both the 36-41% pre-crop GVP context
     error and the N-terminal ``aa_seq[:L]`` front-slice misalignment bug).
  3. Runs ``batch_size=1`` (zero padding drift across GVP-Transformer).
  4. Correctly transposes CFP-Gen's ``uniprot_bb_coords/{uid}.npy`` from
     atom-major ``(4, L, 3)`` to residue-major ``(L, 4, 3)`` ``(N, CA, C, O)``.

Tiers ingested in priority order (no duplicates, zero valid/test leakage):
  - Tier 1: HF ``pdb_swissprot/train/*.parquet`` (45,696 shipped DPLM-2 rows)
  - Tier 2: ``data-bin/metadata/pdb_afdb_cameo.csv`` extra ``afdb_swissprot``
            rows (+3,525 shipped DPLM-2 rows, post-cropped at pLDDT > 70)
  - Tier 3: CFP-Gen ``uniprot_bb_coords/{uid}.npy`` (~36.6K re-tokenized rows)
  - Tier 4 (optional, ``--afdb-dir``): AFDB v4 ``.pdb.gz`` files for any
            remaining IDs not covered by Tiers 1-3.

Never modifies ``joined_train_safe.parquet``; writes a new output parquet
schema-compatible with ``AnnotatedProteinDataset`` (plus a ``token_source``
provenance column).

Usage:
    python scripts/build_scaled_cfpgen_dataset.py \
        --output data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet
"""
import argparse
import gzip
import multiprocessing as mp
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA = pa.schema([
    ("pdb_name", pa.string()),
    ("aa_seq", pa.string()),
    ("struct_seq", pa.string()),
    ("length", pa.int64()),
    ("seq_len", pa.int64()),
    ("avg_plddt", pa.float64()),
    ("plddt_std", pa.float64()),
    ("split", pa.string()),
    ("ipr_mapped", pa.list_(pa.int64())),
    ("go_f_mapped", pa.list_(pa.int64())),
    ("uniprot_id", pa.string()),
    ("token_source", pa.string()),
])


def _extract_uid(pdb_name: str) -> str:
    if isinstance(pdb_name, str) and pdb_name.startswith("AF-"):
        m = re.match(r"AF-([A-Z0-9]+)-F\d", pdb_name)
        if m:
            return m.group(1)
    return str(pdb_name)


def _format_struct_seq(codes) -> str:
    return ",".join(f"{int(c):04d}" for c in codes)


def _remove_lowconf_ends(codes, aa_seq: str, plddts: np.ndarray, threshold: float = 70.0):
    """Exact mirror of tokenized_protein.py:remove_lowconf_ends (post-tokenization)."""
    idx = np.where(plddts > threshold)[0]
    if len(idx) == 0:
        return None, None, None
    s = int(idx[0])
    e = int(idx[-1]) + 1
    return codes[s:e], aa_seq[s:e], plddts[s:e]


def _tokenize_bb_worker(args_tuple):
    """GPU worker process for Tier 3 (`uniprot_bb_coords/*.npy`) tokenization."""
    worker_id, gpu_id, items, bb_coords_dir, precision, out_shard_path = args_tuple
    import torch
    from byprot.models.utils import get_struct_tokenizer

    device = f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu"
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    if dev_type == "cuda":
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    stok = get_struct_tokenizer("airkingbd/struct_tokenizer", eval_mode=True).to(device)
    use_bf16 = precision == "bf16"

    rows = []
    skipped_shape = 0
    skipped_nan = 0
    skipped_err = 0
    t0 = time.time()

    for idx, (uid, aa_seq, ipr_mapped, go_f_mapped) in enumerate(items, 1):
        npy_path = os.path.join(bb_coords_dir, f"{uid}.npy")
        try:
            arr = np.load(npy_path).astype(np.float32)
            L = len(aa_seq)
            if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] != 4 * L:
                skipped_shape += 1
                continue
            if not np.isfinite(arr).all():
                skipped_nan += 1
                continue
            # CFP-Gen uniprot_bb_coords stores atom-major (4, L, 3) = (N, CA, C, O).
            coords = arr.reshape(4, L, 3).transpose(1, 0, 2).copy()
            ca = coords[:, 1, :]
            bb_center = ca.sum(axis=0) / (L + 1e-5)
            coords = coords - bb_center[None, None, :]

            pos = torch.from_numpy(coords).unsqueeze(0).to(device)
            mask = torch.ones(1, L, dtype=torch.float32, device=device)
            pad_mask = torch.zeros(1, L, dtype=torch.bool, device=device)

            with torch.no_grad():
                if use_bf16:
                    with torch.autocast(dev_type, dtype=torch.bfloat16):
                        enc_out = stok.encoder(
                            backb_positions=pos, mask=mask, padding_mask=pad_mask
                        )["out"]
                        z = stok.pre_quant(enc_out)
                else:
                    enc_out = stok.encoder(
                        backb_positions=pos, mask=mask, padding_mask=pad_mask
                    )["out"]
                    z = stok.pre_quant(enc_out)
                _, _, (_, _, ids) = stok.quantize(z, mask=mask.bool(), return_loss=False)

            tok_list = ids[0].cpu().tolist()
            if len(tok_list) != L:
                skipped_err += 1
                continue

            rows.append({
                "pdb_name": f"AF-{uid}-F1-model_v4",
                "aa_seq": aa_seq,
                "struct_seq": _format_struct_seq(tok_list),
                "length": L,
                "seq_len": L,
                "avg_plddt": None,
                "plddt_std": None,
                "split": "afdb_swissprot",
                "ipr_mapped": ipr_mapped,
                "go_f_mapped": go_f_mapped,
                "uniprot_id": uid,
                "token_source": "retok_bb_coords",
            })
        except Exception as e:
            skipped_err += 1
            if skipped_err <= 5:
                print(f"  [worker {worker_id} err] {uid}: {e}", file=sys.stderr, flush=True)

        if idx % 2000 == 0 or idx == len(items):
            dt = time.time() - t0
            rate = idx / max(dt, 1e-3)
            print(
                f"  [Tier 3 worker {worker_id} on {device}] {idx:,}/{len(items):,} "
                f"({100.0*idx/len(items):.1f}%) ok={len(rows):,} "
                f"skip_shape={skipped_shape} skip_nan={skipped_nan} skip_err={skipped_err} "
                f"({rate:.1f} prot/s)",
                flush=True,
            )

    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, out_shard_path)
    return {
        "worker_id": worker_id,
        "written": len(rows),
        "skipped_shape": skipped_shape,
        "skipped_nan": skipped_nan,
        "skipped_err": skipped_err,
        "shard_path": out_shard_path,
    }


def _tokenize_afdb_worker(args_tuple):
    """Optional Tier 4 worker: AFDB v4 .pdb.gz -> full-chain tokenize -> post-crop."""
    worker_id, gpu_id, items, afdb_dir, precision, min_len, max_len, plddt_threshold, out_shard_path = args_tuple
    import torch
    from byprot.datamodules.pdb_dataset import utils as du
    from byprot.datamodules.pdb_dataset.pdb_datamodule import collate_fn
    from byprot.models.utils import get_struct_tokenizer

    device = f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu"
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    if dev_type == "cuda":
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    stok = get_struct_tokenizer("airkingbd/struct_tokenizer", eval_mode=True).to(device)
    use_bf16 = precision == "bf16"

    rows = []
    skipped = 0
    for idx, (uid, ipr_mapped, go_f_mapped) in enumerate(items, 1):
        pdb_gz = os.path.join(afdb_dir, f"AF-{uid}-F1-model_v4.pdb.gz")
        if not os.path.exists(pdb_gz):
            skipped += 1
            continue
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False, mode="wb") as tmp:
                with gzip.open(pdb_gz, "rb") as f:
                    shutil.copyfileobj(f, tmp)
                tmp_path = tmp.name
            raw_feats, _ = du.process_pdb_file(tmp_path)
            plddts = raw_feats["b_factors"][:, 1].astype(np.float32)
            # Tokenize FULL uncropped chain (do NOT inject plddt into process_chain!)
            feats = stok.process_chain(raw_feats)
            aa_full = du.aatype_to_seq(feats["aatype"].tolist())
            batch = collate_fn([feats])
            pos = batch["all_atom_positions"].to(device)
            mask = batch["res_mask"].to(device)
            L_full = int(pos.shape[1])
            pad_mask = torch.zeros(1, L_full, dtype=torch.bool, device=device)
            with torch.no_grad():
                if use_bf16:
                    with torch.autocast(dev_type, dtype=torch.bfloat16):
                        enc_out = stok.encoder(
                            backb_positions=pos, mask=mask, padding_mask=pad_mask
                        )["out"]
                        z = stok.pre_quant(enc_out)
                else:
                    enc_out = stok.encoder(
                        backb_positions=pos, mask=mask, padding_mask=pad_mask
                    )["out"]
                    z = stok.pre_quant(enc_out)
                _, _, (_, _, ids) = stok.quantize(z, mask=mask.bool(), return_loss=False)
            codes_full = ids[0].cpu().tolist()
            if len(codes_full) != len(aa_full) or len(plddts) != len(aa_full):
                skipped += 1
                continue
            # Synchronized post-tokenization end-crop (fixes both pre-crop & front-slice bugs!)
            codes_c, aa_c, pl_c = _remove_lowconf_ends(codes_full, aa_full, plddts, threshold=plddt_threshold)
            if codes_c is None:
                skipped += 1
                continue
            L = len(codes_c)
            if L < min_len or L > max_len:
                skipped += 1
                continue
            rows.append({
                "pdb_name": f"AF-{uid}-F1-model_v4",
                "aa_seq": aa_c,
                "struct_seq": _format_struct_seq(codes_c),
                "length": L,
                "seq_len": L,
                "avg_plddt": float(pl_c.mean()),
                "plddt_std": float(pl_c.std()),
                "split": "afdb_swissprot",
                "ipr_mapped": ipr_mapped,
                "go_f_mapped": go_f_mapped,
                "uniprot_id": uid,
                "token_source": "retok_afdb_v4",
            })
        except Exception:
            skipped += 1
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, out_shard_path)
    return {"worker_id": worker_id, "written": len(rows), "skipped": skipped, "shard_path": out_shard_path}


def verify_final_table(table: pa.Table, forbidden_ids: set, min_len: int):
    print("\nRunning strict final integrity assertions ...")
    n = table.num_rows
    assert n > 0, "Output table is empty!"

    uids = table.column("uniprot_id").to_pylist()
    aa_seqs = table.column("aa_seq").to_pylist()
    struct_seqs = table.column("struct_seq").to_pylist()
    lengths = table.column("length").to_pylist()
    iprs = table.column("ipr_mapped").to_pylist()
    gos = table.column("go_f_mapped").to_pylist()
    sources = table.column("token_source").to_pylist()

    # 1. Zero duplicate uniprot_ids
    uid_set = set(uids)
    assert len(uid_set) == n, f"Found {n - len(uid_set)} duplicate uniprot_ids!"

    # 2. Zero leakage with valid/test
    leaked = uid_set & forbidden_ids
    assert not leaked, f"DATA LEAKAGE: {len(leaked)} train IDs overlap with valid/test!"

    # 3. Exact alignment, 4-digit vocab range [0000..8191], non-empty annotations
    for i in range(n):
        aa = aa_seqs[i]
        ss = struct_seqs[i]
        L = lengths[i]
        codes = ss.split(",")
        assert len(codes) == len(aa) == L, (
            f"Row {i} ({uids[i]}): len(struct)={len(codes)}, len(aa)={len(aa)}, length={L}"
        )
        assert L >= min_len or sources[i] == "hf_pdb_swissprot", (
            f"Row {i} ({uids[i]}): length={L} < min_len={min_len}"
        )
        assert bool(iprs[i]) or bool(gos[i]), f"Row {i} ({uids[i]}): empty annotations!"
        for c in codes:
            assert len(c) == 4 and c.isdigit() and 0 <= int(c) <= 8191, (
                f"Row {i} ({uids[i]}): invalid struct code {c!r}"
            )

    from collections import Counter
    src_counts = Counter(sources)
    print(f"  PASS: {n:,} rows, 0 duplicates, 0 valid/test leaks, 100% aligned & valid 4-digit codes.")
    print(f"  Provenance breakdown: {dict(src_counts)}")


def main():
    ap = argparse.ArgumentParser(description="Build scaled ConditionalDPLM-2 CFP-Gen training parquet.")
    ap.add_argument(
        "--cfpgen-dir",
        default="/home/cherry/dev/phd/cfpgen/data-bin/uniprotKB/cfpgen_general_dataset",
    )
    ap.add_argument(
        "--hf-parquet",
        action="append",
        default=None,
        help="HF pdb_swissprot train parquet(s); defaults to both local shards.",
    )
    ap.add_argument(
        "--metadata-csv",
        default="data-bin/metadata/pdb_afdb_cameo.csv",
    )
    ap.add_argument(
        "--bb-coords-dir",
        default="/home/cherry/dev/phd/cfpgen/data-bin/uniprotKB/uniprot_bb_coords",
    )
    ap.add_argument(
        "--afdb-dir",
        default=None,
        help="Optional Tier 4 directory containing AF-{uid}-F1-model_v4.pdb.gz files.",
    )
    ap.add_argument(
        "--output",
        default="data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet",
    )
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--plddt-crop-threshold", type=float, default=70.0)
    ap.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU IDs (e.g. '0,1'). Defaults to all visible CUDA GPUs.",
    )
    ap.add_argument(
        "--max-tier3",
        type=int,
        default=None,
        help="Optional cap on Tier 3 proteins (for smoke tests).",
    )
    args = ap.parse_args()

    if not args.hf_parquet:
        args.hf_parquet = [
            "data-bin/pdb_swissprot/train/train-00000-of-00002.parquet",
            "data-bin/pdb_swissprot/train/train-00001-of-00002.parquet",
        ]

    # Guard: never allow overwriting joined_train_safe.parquet!
    assert os.path.basename(args.output) != "joined_train_safe.parquet", (
        "Refusing to overwrite joined_train_safe.parquet; choose a new output path."
    )

    t_start = time.time()

    # ------------------------------------------------------------------
    # 0. Load CFP-Gen train/valid/test splits & check leakage
    # ------------------------------------------------------------------
    print("Loading CFP-Gen splits ...")
    train_entries = pickle.load(open(os.path.join(args.cfpgen_dir, "train.pkl"), "rb"))
    valid_entries = pickle.load(open(os.path.join(args.cfpgen_dir, "valid.pkl"), "rb"))
    test_entries = pickle.load(open(os.path.join(args.cfpgen_dir, "test.pkl"), "rb"))
    forbidden_ids = {x["uniprot_id"] for x in valid_entries} | {x["uniprot_id"] for x in test_entries}

    cfp_by_id = {}
    n_unannotated = 0
    n_leaked_in_train = 0
    for x in train_entries:
        uid = x["uniprot_id"]
        if uid in forbidden_ids:
            n_leaked_in_train += 1
            continue
        ipr = list(x.get("ipr_mapped") or [])
        go = list(x.get("go_f_mapped") or [])
        if not ipr and not go:
            n_unannotated += 1
            continue
        cfp_by_id[uid] = {
            "sequence": x["sequence"],
            "ipr_mapped": [int(v) for v in ipr],
            "go_f_mapped": [int(v) for v in go],
        }
    print(
        f"  CFP-Gen train eligible: {len(cfp_by_id):,} / {len(train_entries):,} "
        f"(dropped unannotated={n_unannotated}, valid/test overlap={n_leaked_in_train})"
    )

    all_rows = []
    seen_uids = set()

    # ------------------------------------------------------------------
    # 1. Tier 1: HF pdb_swissprot (shipped DPLM-2 tokens)
    # ------------------------------------------------------------------
    print("\n[Tier 1] Ingesting HF pdb_swissprot train parquets ...")
    t1_count = 0
    for pf_path in args.hf_parquet:
        tbl = pq.read_table(
            pf_path,
            columns=["pdb_name", "aa_seq", "struct_seq", "length", "seq_len", "avg_plddt", "plddt_std", "split"],
        )
        for name, aa, sseq, ln, sln, apl, pstd, sp in zip(
            tbl.column("pdb_name").to_pylist(),
            tbl.column("aa_seq").to_pylist(),
            tbl.column("struct_seq").to_pylist(),
            tbl.column("length").to_pylist(),
            tbl.column("seq_len").to_pylist(),
            tbl.column("avg_plddt").to_pylist(),
            tbl.column("plddt_std").to_pylist(),
            tbl.column("split").to_pylist(),
        ):
            uid = _extract_uid(name)
            if uid not in cfp_by_id or uid in seen_uids or not sseq or not aa:
                continue
            codes = sseq.split(",")
            if len(codes) != len(aa):
                continue
            cfp = cfp_by_id[uid]
            L = len(codes)
            all_rows.append({
                "pdb_name": str(name),
                "aa_seq": str(aa),
                "struct_seq": _format_struct_seq(codes),
                "length": L,
                "seq_len": int(sln) if sln is not None else L,
                "avg_plddt": float(apl) if apl is not None else None,
                "plddt_std": float(pstd) if pstd is not None else None,
                "split": str(sp) if sp is not None else "afdb_swissprot",
                "ipr_mapped": cfp["ipr_mapped"],
                "go_f_mapped": cfp["go_f_mapped"],
                "uniprot_id": uid,
                "token_source": "hf_pdb_swissprot",
            })
            seen_uids.add(uid)
            t1_count += 1
    print(f"  Tier 1 ingested: {t1_count:,} shipped rows.")

    # ------------------------------------------------------------------
    # 2. Tier 2: DPLM-2 pdb_afdb_cameo.csv extra shipped rows (post-cropped)
    # ------------------------------------------------------------------
    if args.metadata_csv and os.path.isfile(args.metadata_csv):
        print(f"\n[Tier 2] Scanning {args.metadata_csv} for extra shipped afdb_swissprot rows ...")
        t2_count = 0
        t2_skip = 0
        usecols = ["pdb_name", "split", "struct_seq", "aa_seq", "avg_plddt", "plddt"]
        for chunk in pd.read_csv(args.metadata_csv, usecols=usecols, chunksize=50000):
            sub = chunk[(chunk["split"] == "afdb_swissprot") & chunk["struct_seq"].notna()]
            for _, r in sub.iterrows():
                name = str(r["pdb_name"])
                uid = _extract_uid(name)
                if uid not in cfp_by_id or uid in seen_uids:
                    continue
                sseq = str(r["struct_seq"]).strip()
                aa = str(r["aa_seq"]).strip() if pd.notna(r["aa_seq"]) else ""
                if not sseq or not aa:
                    t2_skip += 1
                    continue
                codes = sseq.split(",")
                if len(codes) != len(aa):
                    t2_skip += 1
                    continue
                # Apply DPLM-2's exact post-tokenization remove_lowconf_ends(threshold=70)
                if pd.notna(r["plddt"]) and str(r["plddt"]).strip():
                    pl_arr = np.array([float(v) for v in str(r["plddt"]).split(",")], dtype=np.float32)
                    if len(pl_arr) == len(codes):
                        codes, aa, pl_arr = _remove_lowconf_ends(
                            codes, aa, pl_arr, threshold=args.plddt_crop_threshold
                        )
                        if codes is None:
                            t2_skip += 1
                            continue
                        avg_pl = float(pl_arr.mean())
                        std_pl = float(pl_arr.std())
                    else:
                        avg_pl = float(r["avg_plddt"]) if pd.notna(r["avg_plddt"]) else None
                        std_pl = None
                else:
                    avg_pl = float(r["avg_plddt"]) if pd.notna(r["avg_plddt"]) else None
                    std_pl = None
                L = len(codes)
                if L < args.min_len or L > args.max_len:
                    t2_skip += 1
                    continue
                cfp = cfp_by_id[uid]
                all_rows.append({
                    "pdb_name": name,
                    "aa_seq": aa,
                    "struct_seq": _format_struct_seq(codes),
                    "length": L,
                    "seq_len": L,
                    "avg_plddt": avg_pl,
                    "plddt_std": std_pl,
                    "split": "afdb_swissprot",
                    "ipr_mapped": cfp["ipr_mapped"],
                    "go_f_mapped": cfp["go_f_mapped"],
                    "uniprot_id": uid,
                    "token_source": "csv_pdb_afdb",
                })
                seen_uids.add(uid)
                t2_count += 1
        print(f"  Tier 2 ingested: {t2_count:,} shipped rows (skipped={t2_skip:,}).")

    # ------------------------------------------------------------------
    # 3. Tier 3: CFP-Gen uniprot_bb_coords/*.npy (multi-GPU B=1 tokenization)
    # ------------------------------------------------------------------
    import torch
    if args.gpus is not None:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    else:
        n_gpus = torch.cuda.device_count()
        gpu_ids = list(range(n_gpus)) if n_gpus > 0 else [-1]

    tier3_tables = []
    if args.bb_coords_dir and os.path.isdir(args.bb_coords_dir):
        print(f"\n[Tier 3] Finding remaining CFP-Gen IDs in {args.bb_coords_dir} ...")
        bb_files = {f[:-4] for f in os.listdir(args.bb_coords_dir) if f.endswith(".npy")}
        tier3_items = []
        t3_len_filtered = 0
        for uid, cfp in cfp_by_id.items():
            if uid in seen_uids or uid not in bb_files:
                continue
            L = len(cfp["sequence"])
            if L < args.min_len or L > args.max_len:
                t3_len_filtered += 1
                continue
            tier3_items.append((uid, cfp["sequence"], cfp["ipr_mapped"], cfp["go_f_mapped"]))
        if args.max_tier3 is not None:
            tier3_items = tier3_items[: args.max_tier3]
        print(
            f"  Tier 3 candidates: {len(tier3_items):,} (filtered by len not in "
            f"[{args.min_len}, {args.max_len}]: {t3_len_filtered:,}); "
            f"running on GPUs={gpu_ids}, precision={args.precision}, B=1 ..."
        )

        if tier3_items:
            shard_dir = tempfile.mkdtemp(prefix="dplm2_tier3_shards_")
            try:
                n_w = len(gpu_ids)
                chunks = [tier3_items[i::n_w] for i in range(n_w)]
                worker_args = [
                    (
                        i,
                        gpu_ids[i],
                        chunks[i],
                        args.bb_coords_dir,
                        args.precision,
                        os.path.join(shard_dir, f"tier3_shard_{i}.parquet"),
                    )
                    for i in range(n_w)
                    if chunks[i]
                ]
                if len(worker_args) == 1:
                    stats_list = [_tokenize_bb_worker(worker_args[0])]
                else:
                    ctx = mp.get_context("spawn")
                    with ctx.Pool(processes=len(worker_args)) as pool:
                        stats_list = pool.map(_tokenize_bb_worker, worker_args)
                for st in stats_list:
                    t_sh = pq.read_table(st["shard_path"])
                    tier3_tables.append(t_sh)
                    seen_uids.update(t_sh.column("uniprot_id").to_pylist())
                tot_t3 = sum(st["written"] for st in stats_list)
                tot_sk_sh = sum(st["skipped_shape"] for st in stats_list)
                tot_sk_nan = sum(st["skipped_nan"] for st in stats_list)
                tot_sk_err = sum(st["skipped_err"] for st in stats_list)
                print(
                    f"  Tier 3 complete: {tot_t3:,} rows written "
                    f"(skipped: shape={tot_sk_sh}, nan={tot_sk_nan}, err={tot_sk_err})."
                )
            finally:
                shutil.rmtree(shard_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 4. Optional Tier 4: AFDB v4 .pdb.gz for any remaining IDs
    # ------------------------------------------------------------------
    tier4_tables = []
    if args.afdb_dir and os.path.isdir(args.afdb_dir):
        tier4_items = [
            (uid, cfp["ipr_mapped"], cfp["go_f_mapped"])
            for uid, cfp in cfp_by_id.items()
            if uid not in seen_uids
        ]
        print(f"\n[Tier 4] Processing {len(tier4_items):,} remaining IDs from {args.afdb_dir} ...")
        if tier4_items:
            shard_dir = tempfile.mkdtemp(prefix="dplm2_tier4_shards_")
            try:
                n_w = len(gpu_ids)
                chunks = [tier4_items[i::n_w] for i in range(n_w)]
                worker_args = [
                    (
                        i,
                        gpu_ids[i],
                        chunks[i],
                        args.afdb_dir,
                        args.precision,
                        args.min_len,
                        args.max_len,
                        args.plddt_crop_threshold,
                        os.path.join(shard_dir, f"tier4_shard_{i}.parquet"),
                    )
                    for i in range(n_w)
                    if chunks[i]
                ]
                if len(worker_args) == 1:
                    stats_list = [_tokenize_afdb_worker(worker_args[0])]
                else:
                    ctx = mp.get_context("spawn")
                    with ctx.Pool(processes=len(worker_args)) as pool:
                        stats_list = pool.map(_tokenize_afdb_worker, worker_args)
                for st in stats_list:
                    t_sh = pq.read_table(st["shard_path"])
                    tier4_tables.append(t_sh)
                    seen_uids.update(t_sh.column("uniprot_id").to_pylist())
                print(f"  Tier 4 complete: {sum(st['written'] for st in stats_list):,} rows written.")
            finally:
                shutil.rmtree(shard_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 5. Assemble, strictly verify, and write atomically
    # ------------------------------------------------------------------
    tables = [pa.Table.from_pylist(all_rows, schema=SCHEMA)] + tier3_tables + tier4_tables
    final_table = pa.concat_tables(tables)
    verify_final_table(final_table, forbidden_ids, args.min_len)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = str(out_path) + ".tmp"
    pq.write_table(final_table, tmp_out, compression="snappy")
    os.replace(tmp_out, str(out_path))
    elapsed = time.time() - t_start
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\nWrote {final_table.num_rows:,} rows ({size_mb:.1f} MB) to {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
