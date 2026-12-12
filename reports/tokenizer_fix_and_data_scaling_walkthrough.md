# Walkthrough: Docker Cleanup, DPLM-2 Tokenizer Verification & 85.3K CFP-Gen Dataset Scaling

All tasks from [tokenizer_fix_and_data_scaling_plan.md](../plans/tokenizer_fix_and_data_scaling_plan.md) are complete and verified on branch `exp/sota-conditioning-extensions` with **zero modifications** to existing pipeline code or `joined_train_safe.parquet`.

---

## 1. Docker Disk Cleanup
- **Removed:** `pieris98/dplm:cu121-torch220-cond` (57.4 GB), 3 dangling `<none>` images (130.5 GB), and 244.9 GB of stale Docker build cache.
- **Preserved:** `pieris98/dplm:cu121-torch220-cond-eval` (38.6 GB) and `coolmaksat/deepgose:latest` (11.9 GB).
- **Disk impact on `/`:** Available space increased from **94 GB (90% used)** → **324 GB (63% used)** (**+230 GB freed**).

---

## 2. Added Files (Strictly Additive on `exp/sota-conditioning-extensions`)
- [scripts/verify_struct_tokenizer.py](../scripts/verify_struct_tokenizer.py) — Standalone 5-check regression & verification harness for `airkingbd/struct_tokenizer`.
- [scripts/build_scaled_cfpgen_dataset.py](../scripts/build_scaled_cfpgen_dataset.py) — Multi-tier dual-GPU dataset builder fixing all four August 2026 bugs (`autocast_bf16`, full-chain tokenize before synchronized `pLDDT > 70` post-crop, `batch_size=1` zero padding drift, and `(4, L, 3) -> (L, 4, 3)` backbone transpose).
- [configs/experiment/dplm2/cond_dplm2_650m_cfpgen_scaled_meluxina.yaml](../configs/experiment/dplm2/cond_dplm2_650m_cfpgen_scaled_meluxina.yaml) — Base ProCALM+FiLM Meluxina config on the 85.3K dataset.
- [configs/experiment/dplm2/ablations/cond_dplm2_650m_cross_attn_lq_scaled_meluxina.yaml](../configs/experiment/dplm2/ablations/cond_dplm2_650m_cross_attn_lq_scaled_meluxina.yaml) — Stage B1+C2 (`cross_attn_lq` + KL anchor + aux GO/IPR) Meluxina config on the 85.3K dataset.
- [configs/experiment/dplm2/ablations/cond_dplm2_650m_track_decoupled_scaled_meluxina.yaml](../configs/experiment/dplm2/ablations/cond_dplm2_650m_track_decoupled_scaled_meluxina.yaml) — Stage B2+C2 (`track_decoupled_procalm` + KL anchor + aux GO/IPR) Meluxina config on the 85.3K dataset.

---

## 3. Generated Scaled Dataset
- **Output:** [data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet](../data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet) (**85,314 rows**, **100.2 MB** — **+86.7%** scale over the 45,696-row `joined_train_safe.parquet`, which remains untouched).
- **Tier provenance breakdown:**

| Tier (`token_source`) | Rows | Share | Provenance & Processing |
|---|---:|---:|---|
| `hf_pdb_swissprot` | `45,696` | 53.6% | Shipped DPLM-2 HuggingFace `pdb_swissprot` train split |
| `csv_pdb_afdb` | `3,525` | 4.1% | Shipped DPLM-2 `pdb_afdb_cameo.csv` extra rows, synchronized post-crop at `pLDDT > 70` |
| `retok_bb_coords` | `36,093` | 42.3% | Freshly tokenized from CFP-Gen `uniprot_bb_coords` (`B=1`, `autocast_bf16`, full uncropped, `len ∈ [30, 1024]`, 0 errors; cleanly skipped 433 shape-mismatch & 185 NaN files) |
| **Total** | **85,314** | **100.0%** | `0` duplicates, `0` valid/test leaks, `100%` `aa_seq`↔`struct_seq` aligned 4-digit codes (`0000..8191`) |

---

## 4. Verification Results

### A. Tokenizer Reproduction Suite (`scripts/verify_struct_tokenizer.py --check-3d-and-lm`)
- **Check 1 (Checkpoint / eval):** `0` missing / `0` unexpected keys, `use_ema=False`, all submodules in `eval()` — **PASS**
- **Check 2 (Official eval FASTAs, `fp32_tf32`, `B=1`):**
  - `cameo2022` (20 structs): **99.512%** per-residue exact match (`5,508 / 5,535`, 7/20 bit-exact, 100% Hamming-1 with `med |z| = 0.00155`) — **PASS**
  - `PDB_date` (20 structs): **99.055%** per-residue exact match (`3,670 / 3,705`, 7/20 bit-exact) — **PASS**
- **Check 3 (HF `pdb_swissprot/valid`, `autocast_bf16`, unmasked):** **6.201%** diff (`510 / 8,225`, 0 Hamming≥3, zero systematic bit bias) — **PASS**
- **Check 4 (AFDB post-crop vs pre-crop):** `10.62%` post-crop vs `38.66%` pre-crop — **PASS**
- **Check 5 (3D detokenize & DPLM-2 650M NLL on 10 CAMEO2022 structs):**
  - 3D vs shipped parquet: **CA-RMSD = 0.318 Å**, **TM-score = 0.9941**
  - DPLM-2 650M: `invfold_NLL = 1.5837` (vs shipped `1.5917`), `fold_NLL = 5.2218` (vs shipped `5.2318`) — **PASS**

### B. Per-Tier DPLM-2 650M Sanity Check on `joined_train_scaled_86k.parquet`
`AnnotatedProteinDataset` loaded **85,314 / 85,314** rows cleanly (`train = 81,049`, `valid = 4,265`). Across 40 random proteins (`len ∈ [60, 512]`) per tier under frozen DPLM-2 650M:

| Tier | `n` | Median Len | InvFold NLL | InvFold PPL | 1-Step AAR | Fold NLL | Fold Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hf_pdb_swissprot` *(seen in DPLM-2 pretraining)* | 40 | 262 | `0.8829` | `2.418` | `72.20%` | `2.7720` | `36.81%` |
| `csv_pdb_afdb` *(lower pLDDT 70–85)* | 40 | 172 | `1.5873` | `4.890` | `50.50%` | `4.7093` | `15.04%` |
| **`retok_bb_coords` *(unseen, freshly tokenized)*** | **40** | **248** | **`1.2246`** | **`3.403`** | **`61.27%`** | **`3.7678`** | **`25.38%`** |

### C. End-to-End Training & Regression Checks
- **`fast_dev_run=2` (`cond_dplm2_650m_cross_attn_lq_scaled_meluxina` on `cuda:1`):** Completed cleanly (`val/loss=0.864`, `val/ppl=2.213`, `val/aatype_index_acc=0.55`, `val/struct_index_acc=0.274`, `train/kl_anchor_loss=0.152`, `train/aux_func_loss=0.695`).
- **`scripts/debug/phase0_gauntlet.py`:** **23/23 ALL GREEN** (zero regressions).

---

## 5. Next Step for Meluxina Launch
Copy the 100 MB parquet to Meluxina (`rsync` / `scp` into `data-bin/cfpgen_dplm2_joined/joined_train_scaled_86k.parquet`), `git pull` branch `exp/sota-conditioning-extensions`, and launch any scaled run via:
```bash
EXPERIMENT=dplm2/ablations/cond_dplm2_650m_cross_attn_lq_scaled_meluxina \
  sbatch scripts/meluxina/cond_dplm2_ablation_train.sbatch
```
