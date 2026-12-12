# Implementation Plan: DPLM-2 Structure Tokenizer Verification & CFP-Gen ~86K–94K Data Scaling

## 1. Executive Summary & Forensic Resolution

Thorough read-only diagnostics across DPLM-2's shipped benchmarks ([cameo2022/struct.fasta](../data-bin/cameo2022/struct.fasta), [PDB_date/struct.fasta](../data-bin/PDB_date/struct.fasta), [scaffolding-pdbs/struct_seq.fasta](../data-bin/scaffolding-pdbs/struct_seq.fasta)), DPLM-2's HuggingFace training/validation parquets ([pdb_swissprot](../data-bin/pdb_swissprot/)), DPLM-2's raw metadata CSV ([pdb_afdb_cameo.csv](../data-bin/metadata/pdb_afdb_cameo.csv)), and CFP-Gen's backbone coordinates ([uniprot_bb_coords](../../cfpgen/data-bin/uniprotKB/uniprot_bb_coords/)) have **completely resolved the tokenizer mismatch mystery**.

### Verdict
**`airkingbd/struct_tokenizer` IS 100% the exact tokenizer checkpoint advertised in the DPLM-2 paper (`0` missing / `0` unexpected keys, no EMA mismatch).** It reproduces DPLM-2's official inference/evaluation FASTAs at **99.1%–100.0% per-residue exact token match**, and matches DPLM-2's HuggingFace `pdb_swissprot` training/validation tokens down to the **exact hardware `bfloat16` floor (~4.5%)**, with **indistinguishable 3D reconstruction (0.459 Å CA-RMSD / 0.9858 TM-score)** and **indistinguishable DPLM-2 650M folding & inverse-folding perplexity**.

---

## 2. Root-Cause Evidence (Why the Aug 2026 Attempt Failed)

### Finding 1 — `airkingbd/struct_tokenizer` reproduces DPLM-2's official eval FASTAs at 99.1%–100%
Using `tokenize_pdb.py`'s exact FP32 + TF32 path (`torch.set_float32_matmul_precision("high")`, `batch_size=1`):

| Local DPLM-2 Benchmark | Exact-Protein Match | Per-Residue Match | Diff Pattern | Max `|z|` on Flipped Bits |
|---|---|---|---|---|
| `cameo2022` (30 structs, `.pkl` → `struct.fasta`) | **10 / 30 (100% bit-exact)** | **99.49%** (`40 / 7,898` diffs) | 100% Hamming-1 | `median 0.0014`, `max 0.0158` (vs `1.275` on matching bits) |
| `PDB_date` (20 structs, `.pkl` → `struct.fasta`) | **8 / 20 (100% bit-exact)** | **99.08%** (`34 / 3,705` diffs) | 33 H1, 1 H2 | Near-zero LFQ boundary only |
| `scaffolding-pdbs` (`*_reference.pdb` → `struct_seq.fasta`) | `2kl8`: **100.0%** (`0/85`) | **99.2%–100%** (`1bcf`: 1/158, `1qjg`: 1/125) | 100% Hamming-1 | Near-zero LFQ boundary only |

### Finding 2 — Even ByteDance's own `pdb_swissprot/valid` differs from `cameo2022/struct.fasta` by 11.3% (Proof of `bf16` + unmasked `pre_quant`)
Comparing ByteDance's own two shipped tokenizations of the **exact same 128 CAMEO2022 proteins** (`data-bin/pdb_swissprot/valid` = `pdb_afdb_cameo.csv` vs `data-bin/cameo2022/struct.fasta`):
- **0 / 128 exact matches**, **`3,006 / 26,600 (11.30%)` differing residues**, split into two completely disjoint populations:
  1. **370 / 370 (`Hamming >= 4`)**: occur **100% exclusively at missing coordinates (`bb_mask == 0`)**. `cameo2022/struct.fasta` outputs `0000` (from [structok_lfq.py:158](../src/byprot/models/structok/structok_lfq.py#L158) `pre_quant = pre_quant * mask[..., None]`), whereas `pdb_swissprot` was generated **before** that zero-masking line was added. Removing `* mask[..., None]` on `7fh0_B` reproduces **10 / 10 consecutive non-zero missing-residue tokens** (`3193, 7417, 7609, 7601, 6577, 6577, 7569, 7568, 7568, 6577`) **bit-for-bit** ($p < 10^{-39}$), mathematically proving the checkpoint weights are identical.
  2. **2,636 / 2,636 (`Hamming 1–3`)**: occur at modeled residues (`bb_mask == 1`) because ByteDance tokenized `pdb_swissprot` under **`torch.autocast("cuda", dtype=torch.bfloat16)`** (Lightning `bf16-mixed`), whereas `cameo2022/struct.fasta` was generated in **FP32 + TF32**.
     - Running our tokenizer in **FP32** against `pdb_swissprot/valid` yields **10.00%** diffs with huge systematic per-bit sign biases (`+143` on bit 3, `-69` on bit 4, `-60` on bit 6).
     - Switching to **`torch.autocast("cuda", dtype=torch.bfloat16)`** eliminates 100% of the systematic per-bit bias (`[1, -4, -10, +13, -1, +6, ...]`, pure zero-mean noise) and cuts the diff rate down to **4.55%–6.13%**.

### Finding 3 — The remaining ~4.5% diff in `bf16` is the exact cross-GPU hardware floor
Running the **exact same code, PyTorch build, and weights** across local devices on 10 CAMEO2022 proteins (2,354 residues, unmasked):

| Comparison | Differing Residues | Diff % | Hamming Distribution |
|---|---|---|---|
| `gpu0_fp32` vs `cpu_fp32` (self-drift) | `0 / 2,354` | **0.00%** | `{}` |
| `gpu0_fp32` vs `gpu0_bf16` (precision shift alone) | `186 / 2,354` | **7.90%** | `{1: 180, 2: 6}` |
| `gpu0_fp32` vs ByteDance `pdb_swissprot/valid` | `189 / 2,354` | **8.03%** | `{1: 181, 2: 8}` |
| `gpu0_bf16` (RTX 3090) vs `gpu1_bf16` (RTX A4500) (**local self-drift**) | `99 / 2,354` | **4.21%** | `{1: 96, 2: 3}` |
| `gpu0_bf16` vs `cpu_bf16` (**local self-drift**) | `111 / 2,354` | **4.72%** | `{1: 109, 2: 2}` |
| **`gpu0_bf16` vs ByteDance `pdb_swissprot/valid`** | **`107 / 2,354`** | **4.55%** | **`{1: 105, 2: 2}`** |

Because `bfloat16` has only 7 mantissa bits and cuBLAS selects different GEMM split-K reduction tiles per GPU SM count (RTX 3090 = 82 SMs, RTX A4500 = 56 SMs, A100 = 108 SMs), ~4.2%–4.7% Hamming-1 flips on borderline `|z| ≈ 0.015` bits is the irreducible hardware floor of `bf16` through a 20-layer GVP-Transformer.

### Finding 4 — Four real bugs in the Aug 2026 tokenization scripts (which caused 36%–41% errors & shifted sequences)
1. **Crop-BEFORE vs. Crop-AFTER tokenization (massive — 36.4%–41.3% error!):** On 15 cropped AFDB proteins (`6,407` residues), `pdb_afdb_cameo.csv` stores the **full uncropped** `struct_seq`, and [tokenized_protein.py:28-62](../src/byprot/datamodules/dataset/tokenized_protein.py#L28-L62) runs `remove_lowconf_ends(..., threshold=70)` **AFTER** tokenization. Cropping or NaN-masking low-pLDDT residues *before* GVP-Transformer encoding alters the 3D k-NN graph and attention context across the whole chain:
   - Pre-crop (`prepare_afdb_struct_tokens.py` / `v2` `crop_by_conf`): **36.43% diffs** (`2,334 / 6,407`)
   - Pre-crop + internal `pLDDT <= 70` NaN masking (Aug 2026 "Method C"): **41.28% diffs** (`2,645 / 6,407`)
   - **Post-crop (tokenize FULL uncropped → slice `[s:e]`):** **8.72% diffs** (`559 / 6,407`, dropping to ~4.8%–5.0% on individual chains).
2. **N-terminal `aa_seq` misalignment bug (`prepare_afdb_struct_tokens.py:393` & `v2:159`):** Both scripts sliced `aa_seq = cfp["sequence"][:L]` from index 0 instead of `[s:e]`. Auditing [missing_afdb_struct_tokens.parquet](../data-bin/cfpgen_dplm2_joined/missing_afdb_struct_tokens.parquet) shows **16,532 / 36,076 rows (45.8%)** were cropped and hit by this bug, shifting `aa_seq` out of register with `struct_seq` whenever N-terminal residues were cropped. **Therefore `missing_afdb_struct_tokens.parquet` must NOT be used as-is.**
3. **Un-updated `seq_length` in `PdbDataset.process_chain` ([pdb_datamodule.py:453](../src/byprot/datamodules/pdb_dataset/pdb_datamodule.py#L453)) + Batch padding drift (`B=8` vs `B=1`):** Batching with padding introduces **3.77%** extra token flips on CAMEO2022 (`B=8` vs `B=1`); single-item (`batch_size=1`) or exact-same-length batching avoids padding drift completely.
4. **CFP-Gen `uniprot_bb_coords/{uid}.npy` layout:** Saved as `(4*L, 3)` in **atom-major** order `(4, L, 3)` (`N, CA, C, O`, verified by bond lengths: `N-CA = 1.488 Å`, `CA-C = 1.521 Å`, `C=O = 1.218 Å`), requiring `.reshape(4, L, 3).transpose(1, 0, 2)` to match DPLM-2's `[L, 4, 3]` `(N, CA, C, O)` input.

### Finding 5 — Downstream 3D & DPLM-2 650M Equivalence (Zero Quality Degradation)

**3D Reconstruction (`stok.detokenize` on 15 CAMEO2022 proteins):**

| Token Source | vs Native GT CA-RMSD | vs Native GT TM-score | vs `parquet_shipped` CA-RMSD | vs `parquet_shipped` TM-score |
|---|---|---|---|---|
| `parquet_shipped` (HF valid) | `2.624 Å` | `0.8507` | `0.000 Å` | `1.0000` |
| `fasta_shipped` (`cameo2022/struct.fasta`) | `2.777 Å` | `0.8443` | `0.574 Å` | `0.9836` |
| `ours_fp32_tf32` (`B=1`) | `2.810 Å` | `0.8413` | `0.622 Å` | `0.9787` |
| **`ours_bf16` (`B=1`)** | **`2.664 Å`** | **`0.8489`** | **`0.459 Å`** | **`0.9858`** |

**DPLM-2 650M Zero-Shot Downstream Performance:**

| Dataset & Token Source | Inverse-Folding NLL | Inverse-Folding PPL | 1-Step AAR | Forward-Folding NLL | Folding Top-1 |
|---|---|---|---|---|---|
| **CAMEO2022 (20 structs):** `parquet_shipped` | `1.6103` | `5.004` | `49.80%` | `5.4518` | `9.21%` |
| `fasta_shipped` | `1.6103` | `5.005` | `50.20%` | `5.6926` | `9.01%` |
| `ours_fp32_tf32` | `1.6105` | `5.005` | `50.02%` | `5.6921` | `9.07%` |
| `ours_bf16_unmasked` | **`1.6056`** | **`4.981`** | **`50.41%`** | **`5.4452`** | **`9.19%`** |
| **AFDB `pdb_swissprot` (20 structs):** `parquet_shipped` | `1.3373` | `3.809` | `57.94%` | `4.2294` | `17.76%` |
| `ours_fp32_tf32` | **`1.3298`** | **`3.780`** | **`58.35%`** | `4.2352` | `17.53%` |
| `ours_bf16` | `1.3341` | `3.797` | `58.12%` | `4.2393` | `17.49%` |

Both `ours_bf16` and `ours_fp32_tf32` are **completely indistinguishable** from DPLM-2's shipped tokens to DPLM-2 650M!

---

## 3. CFP-Gen Dataset Scaling Audit (45.7K → ~86K–94K)

Local assets currently on disk for CFP-Gen's `train.pkl` (**95,627** proteins):

| Tier | Source (Local Path) | Count | Token Provenance | Notes |
|---|---|---|---|---|
| **Tier 1** | HF `pdb_swissprot` (`data-bin/pdb_swissprot/train/`) | **45,696** | 100% Shipped DPLM-2 | Current `joined_train_safe.parquet` (`avg_plddt > 85`, post-cropped at `pLDDT > 70`) |
| **Tier 2** | DPLM-2 raw metadata (`data-bin/metadata/pdb_afdb_cameo.csv`) extra | **+3,525** | **100% Shipped DPLM-2** | Newly discovered! `avg_plddt ∈ [70.0, 92.0]`, median `81.8`; full uncropped `struct_seq` + `plddt` present → apply exact `remove_lowconf_ends(..., 70)` post-crop! (**49,221 shipped total!**) |
| **Tier 3** | CFP-Gen `uniprot_bb_coords/*.npy` (NOT in Tier 1∪2) | **+36,850** | Re-tokenized with fixed pipeline | Already on disk (`4.0 GB`); `36,839` have `len <= 1024`, `34,235` have `len <= 512`; **zero external download**, **~10 min on 2 local GPUs** |
| **Subtotal (Local, Zero-Download)** | **Tier 1 ∪ Tier 2 ∪ Tier 3** | **86,071** (90.0%) | 57.2% shipped + 42.8% freshly re-tokenized | **`83,456` with `len <= 512`**; **`82,472` with `[60, 512]`**; exact 1:1 `aa_seq`↔`struct_seq` alignment (`AnnotatedProteinDataset` handles `>512` via aligned random 512-crop) |
| **Tier 4 (Optional)** | Remaining `9,556` IDs via AFDB v4 tarball (`swissprot_pdb_v4.tar`, ~24 GB) or AlphaFold DB API fetch | **+~8,000** | Re-tokenized with fixed pipeline | Note: `/home/cherry/dev/phd/swissprot_pdb_v4/` is no longer on local disk; fetching the missing ~9.5K AFDB PDBs (or re-downloading the tarball) would bring total coverage to **~94K / 95.6K (98.4%)** AND provide per-residue pLDDT arrays for Tier 3+4. |

> [!NOTE]
> CFP-Gen's `valid.pkl` (831) and `test.pkl` (8,309) also have **82.0%–82.3%** coverage in `uniprot_bb_coords/` (and even higher when unioned with HF/CSV), so the same fixed pipeline can optionally generate clean structure-tokenized evaluation parquets for Table 2 functional inverse folding without data leakage.

---

## 4. Proposed Strictly-Additive Implementation Plan

All changes will be added cleanly on branch `exp/sota-conditioning-extensions`. **Zero existing files, scripts, configs, or `joined_train_safe.parquet` will be modified or overwritten.**

### Step 1 — Add Tokenizer Verification Suite (Standalone Script)
- **Create:** `scripts/verify_struct_tokenizer.py`
- **Purpose:** Reproducible regression/verification harness that proves on local data:
  1. `airkingbd/struct_tokenizer` reproduces `cameo2022/struct.fasta` & `PDB_date/struct.fasta` at `>=99.0%` per-residue match in `fp32_tf32` (`B=1`).
  2. `airkingbd/struct_tokenizer` reproduces `pdb_swissprot/valid` (unmasked `bf16`) within the hardware `bf16` floor (`<=6.5%`, near-zero per-bit sign bias).
  3. Post-crop vs. pre-crop check on cropped AFDB entries (`uniprot_bb_coords` + `pdb_afdb_cameo.csv`).
  4. Optional `--check-3d-and-lm` flag to verify `detokenize` CA-RMSD / TM-score and DPLM-2 650M NLL parity.

### Step 2 — Add Fixed Multi-Source Tokenization & Scaled Parquet Builder
- **Create:** `scripts/build_scaled_cfpgen_dataset.py`
- **Design (fixing all 4 Aug 2026 bugs):**
  1. **Tier 1 (HF `pdb_swissprot`):** Ingest all `45,696` CFP-Gen train matches directly from `data-bin/pdb_swissprot/train/*.parquet` (preserving exact shipped `struct_seq`, `aa_seq`, `avg_plddt`, `plddt_std`, `length`).
  2. **Tier 2 (`pdb_afdb_cameo.csv` extra `3,525`):** Ingest non-overlapping `afdb_swissprot` rows with non-null `struct_seq`, apply DPLM-2's exact post-tokenization `remove_lowconf_ends(threshold=70)` synchronously to `struct_seq`, `aa_seq`, and `plddt`, and assert `len(struct_seq.split(",")) == len(aa_seq) == length` + 4-digit zero-padding.
  3. **Tier 3 (`uniprot_bb_coords/*.npy` remaining `~36.8K`):**
     - Load `(4*L, 3)` → validate `shape[0] == 4 * len(aa_seq)` and `np.isfinite(arr).all()` (log & skip the ~0.5% shape mismatches cleanly).
     - Reshape `(4, L, 3).transpose(1, 0, 2)` → `[L, 4, 3]` `(N, CA, C, O)`.
     - CA-center identically to `du.parse_chain_feats` (`coords - ca.sum(0) / (L + 1e-5)`).
     - Tokenize **FULL uncropped structure** at **`batch_size=1`** (or exact-same-length buckets with zero padding!) using `--precision bf16` (default, matching `pdb_swissprot` with zero per-bit bias) or `--precision fp32` across both local GPUs (`cuda:0` + `cuda:1` via 2-shard multiprocessing, ~6–10 min for 36.8K proteins).
     - Format tokens as zero-padded 4-digit comma-separated strings (`f"{int(t):04d}"`), strictly matching `DPLM2Tokenizer`.
     - *(If Tier 4 AFDB `.pdb.gz` dir is optionally supplied via `--afdb-dir`: parse with `du.process_pdb_file`, extract full `aa_seq` + `plddt`, tokenize FULL uncropped at `B=1`, then apply synchronized `[s:e]` post-crop to `struct_seq`, `aa_seq`, and `plddt` — completely eliminating the `[:L]` front-slice bug!)*
  4. **Provenance & Validation Guards:**
     - Add a `token_source` column (`"hf_pdb_swissprot"`, `"csv_pdb_afdb"`, `"retok_bb_coords"`, `"retok_afdb_v4"`) while keeping 100% schema compatibility with `AnnotatedProteinDataset` (`pdb_name`, `aa_seq`, `struct_seq`, `length`, `seq_len`, `avg_plddt`, `plddt_std`, `split`, `ipr_mapped`, `go_f_mapped`, `uniprot_id`).
     - Assert before writing: (a) zero duplicate `uniprot_id`s, (b) zero overlap with CFP-Gen `valid.pkl` / `test.pkl` (prevent any test leakage!), (c) 100% `len(struct_seq.split(",")) == len(aa_seq) == length`, (d) 100% 4-digit codes in `0000..8191`, (e) 100% non-empty `ipr_mapped` or `go_f_mapped`.
  5. **Output Parquet (additive, never touches `joined_train_safe.parquet`):**
     - Write to `data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet` (or `_94k.parquet` if Tier 4 is included).

### Step 3 — Add Opt-In Scaled Training Configs (Local & Meluxina)
- **Create additive configs** (zero edits to existing 45K configs):
  - `configs/experiment/dplm2/cond_dplm2_650m_cfpgen_scaled_meluxina.yaml` (base ProCALM+FiLM on scaled parquet)
  - `configs/experiment/dplm2/ablations/cond_dplm2_650m_cross_attn_lq_scaled_meluxina.yaml` (Stage B1 CrossAttn-LQ on scaled parquet)
  - `configs/experiment/dplm2/ablations/cond_dplm2_650m_track_decoupled_scaled_meluxina.yaml` (Stage B2 Track-Decoupled on scaled parquet)
- Also document the Meluxina `scp` / `rsync` upload command for the new scaled parquet in `scripts/meluxina/` (new additive note or doc section if desired).

### Step 4 — End-to-End Verification Plan
1. Run `scripts/verify_struct_tokenizer.py` — verify all tokenizer assertions pass.
2. Run `scripts/build_scaled_cfpgen_dataset.py` — generate the scaled parquet and verify all 5 integrity assertions (zero duplicates, zero `valid`/`test` leakage, 100% `aa_seq`/`struct_seq` length & 4-digit vocab match).
3. Run a random 100-sample **DPLM-2 650M inverse-folding NLL / 1-step AAR sanity check** comparing Tier 1 (`hf_pdb_swissprot`), Tier 2 (`csv_pdb_afdb`), and Tier 3 (`retok_bb_coords`) rows in the generated parquet to confirm zero distributional shift across tiers.
4. Run `AnnotatedProteinDataset` + `ConditionalDPLM2DataModule` + 2-step `fast_dev_run` smoke test against the new scaled parquet.
5. Re-run `scripts/debug/phase0_gauntlet.py` to confirm **23/23 ALL GREEN** (zero regressions to existing pipeline).

---

## 5. Open Decisions Before Proceeding

Please reply with your preferences on these three choices (or say "go with recommended"):

1. **Dataset Coverage Tier:**
   - **(Recommended) Option A — Local Zero-Download (`~86,000` train proteins):** Tier 1 HF (`45,696`) + Tier 2 CSV (`3,525`) + Tier 3 `uniprot_bb_coords` (`~36,600`), ready immediately in ~10 min on our 2 local GPUs with no 24 GB download.
   - **Option B — Maximum Coverage (`~94,000` train proteins):** Also download the missing ~9.5K AFDB v4 PDBs (via AlphaFold DB API or `swissprot_pdb_v4.tar`) to recover the remaining ~8K proteins and obtain pLDDT arrays for all re-tokenized entries.
2. **Tokenization Precision for Re-Tokenized Tiers:**
   - **(Recommended) `autocast_bf16`:** Matches `pdb_swissprot`'s exact generation precision (zero systematic per-bit bias, 0.459 Å / TM=0.9858 vs shipped parquet).
   - **`fp32_tf32`:** Matches `tokenize_pdb.py` / `cameo2022/struct.fasta` at 99.5% with 0.00% CPU/GPU FP32 drift (identical DPLM-2 NLL).
3. **Sequence Length Filter for Newly Tokenized Proteins:**
   - **(Recommended) Keep `len <= 1024` (min `>= 30`, ~86K rows):** `AnnotatedProteinDataset` already handles `>512` via aligned random 512-crops (same as DPLM-2 pretraining), maximizing functional diversity.
   - **Strict `[60, 512]` (~82.5K rows):** Drops proteins outside `[60, 512]` to mirror DPLM-2's paper filter strictly.
