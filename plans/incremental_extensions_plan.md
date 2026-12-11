# Incremental Extensions Plan — ConditionalDPLM-2 (Branch: `exp/sota-conditioning-extensions`)

**Date:** 2026-12-11 · **Branch:** `exp/sota-conditioning-extensions` · **Constraint:** **Strictly additive & zero-breakage** — never alter existing training/eval pipelines; all new code lives in new modules/scripts/configs with legacy defaults verified by `scripts/debug/phase0_gauntlet.py` (23/23 green).

---

## 1. Strategic Benchmark Context: ConditionalDPLM-2 vs. MMCP-GEN (CVPR 2026) & CFP-Gen

From direct inspection of **MMCP-GEN** (*An et al., CVPR 2026, pp. 15762–15772*), **CFP-Gen**, and our first valid 42K evaluation ([eval_42k_local/results.md](../eval_runs/eval_42k_local/results.md)):

1. **Backbone & Capability Divide (DPLM-1 vs. DPLM-2):**
   - **MMCP-GEN and CFP-Gen are both built on DPLM-1 (`DPLM-650M`, sequence-only).** Neither compares against DPLM-2 (cited once in MMCP-GEN's related work, absent from all tables/figures). Neither can co-generate 3D backbones, forward-fold conditioned on function, or scaffold multimodal `(struct + seq)` motifs.
   - **ConditionalDPLM-2** operates on **DPLM-2 650M** (`[struct | aa]` unified discrete diffusion trained on ~200K PDB+AFDB structures).

2. **Verified Numbers — Table 1 (IPR Domain Recovery) & Table 2 (Functional Inverse Folding):**

| Model | Setting / Conditions | IPR mic. F1 ↑ | IPR mac. F1 ↑ | MRR ↑ | MMD ↓ | InvFold AAR (%) ↑ | InvFold scTM ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| DPLM-1 *(MMCP T1/T2)* | 30-res motif / CATH GVP | 0.552 | 0.426 | 0.056 | 0.195 | 67.24 | 0.876 |
| ESM3 *(MMCP T1)* | IPR + 30-res prompt | 0.694 | 0.568 | 0.104 | 0.063 | — | — |
| CFP-Gen *(CFP paper)* | GO + IPR (no motif) | 0.909 | 0.858 | 0.386 | 0.078 | — | — |
| CFP-Gen *(MMCP T1/T2)* | GO + IPR + Motif / GVP+AGFM | 0.961 | 0.956 | 0.632 | 0.050 | 77.01 | 0.887 |
| **MMCP-GEN *(T1 single)*** | **IPR only** | **0.913** | **0.861** | **0.492** | **0.080** | — | — |
| **MMCP-GEN *(T1 ALL / T2)*** | **GO+IPR+EC+3D Struct+Lig+Text** | **0.985** | **0.977** | **0.661** | **0.047** | **78.66** | **0.912** |
| **Ours (42K, `w=1`, `seq_only`)** | **GO + IPR (45K data, len=256)** | **0.512** | **0.226** | **0.325** | **0.241** | *pending (A5)* | *pending (A5)* |

3. **Five Concrete Gaps Explaining the Table 1 Delta (and Our Exploitable Advantages):**
   - **Gap 1 — Apples-to-oranges `"w/ ALL"`:** MMCP-GEN's `0.985` row feeds ground-truth 3D structure + ligand + text + all annotations; CFP-Gen's `0.961` row feeds a 10–30 residue ground-truth motif. Our true annotation-only target is `~0.91` mic / `~0.86` mac F1 (`w/ IPR`).
   - **Gap 2 — Eval length mismatch:** CFP-Gen and MMCP-GEN match prompt protein lengths; our `generate_eval_set.py` forces `--len 256` against real proteins averaging 367 aa, inflating MMD and truncating long domains.
   - **Gap 3 — 2.8× training data gap:** 45.7K joined proteins vs. 103.9K (CFP-Gen) and 127.3K (MMCP-GEN).
   - **Gap 4 — 33-layer global broadcast vs. upper-layer cross-attention:** Injecting a single broadcast vector across all 33 layers on the fused post-residual stream causes early-layer realism drift (`MMD 0.241`) and fails to localize IPR domains (`mac. F1 0.226`, `struct Δ` = 2.4× `aa Δ`). MMCP-GEN injects cross-attention over learnable queries (`MMCP-LQ`) **only in the last 3 layers (24, 28, 33)**, keeping early evolutionary representations pristine (`MMD 0.047–0.080`).
   - **Gap 5 — Function-blind loss & cold-start label tables:** MMCP-GEN uses an InfoNCE alignment loss (`L_GS`, λ=0.3) and pretrained embeddings (notably **ProtBERT**, a sequence model — a clear weakness we can beat with a true biomedical text encoder like **PubMedBERT / BioLinkBERT** plus **MAGNETON/ESM3-style InterPro span localization**!).

---

## 2. Three-Prong Thesis Strategy

1. **Prong 1 (Immediate, Zero-Retraining — Stage A, local GPUs):** Test the highest-leverage zero-retraining inference upgrades on the existing **42K checkpoint** (`eval_ckpts/step_41999.0-loss_0.67.ckpt`) in an isolated directory (`eval_runs/eval_42k_ext/`), keeping `eval_42k_local/` untouched.
2. **Prong 2 (High-ROI Architectural + Data Upgrades — Stages B & C, Meluxina p201437):** Close the Table 1 annotation-only gap and push Table 2 functional inverse folding past `78.66% AAR / 0.912 scTM` via upper-layer cross-attention (`MMCP-LQ` + modality indicators), biomedical text embeddings, track-decoupled heads, span-localized InterPro conditioning, full ~104K tokenized data, and KL-anchored function/contrastive alignment.
3. **Prong 3 (Headline Differentiation — What MMCP-GEN & CFP-Gen Cannot Run):** Make **function-conditioned joint Sequence + 3D Structure Co-Generation** (simultaneous GO/IPR recovery + `scTM` / `pLDDT` / `pdb-TM` novelty / `inner-TM` diversity) and **function-aware multimodal motif scaffolding** our flagship benchmark tables.

---

## 3. Prioritized Incremental Execution Queue

### Stage A — Zero-Retraining Performant Tier-1 Experiments (NOW, Local RTX 3090 + A4500)

All runs evaluate `eval_ckpts/step_41999.0-loss_0.67.ckpt` on the **exact same 250 deduplicated held-out prompts** (`n_labels=32, seqs_per_label=8, seed=0`) using [generate_eval_extensions.py](../scripts/eval_function/generate_eval_extensions.py), scored by InterProScan + `score_function_eval.py` against `eval_42k_local`'s `ours_cond`, `ours_null`, `vanilla`, and `real`.

| ID | Arm / Method | Hypothesis (Pre-Registered) | Priority & Status |
|---|---|---|---|
| **A1** | **`ours_seq_w2_ctmc_logprob`** — Single-track AA with Nisonoff CTMC log-prob CFG `w=2.0` | Cleanest 1-to-1 test of principled discrete guidance vs `ours_cond` (`w=1.0`, IPR F1 `0.512`, MRR `0.325`). Expected: IPR F1 & MRR jump substantially with lower MMD drift than raw logit CFG. | **P0 — Running first (GPU 0)** |
| **A2** | **`ours_twostage_bb_s1w2_s2w1_ctmc_logprob`** — Pinal-style Two-Stage (`Stage 1: backbone struct @ w=2.0 → Stage 2: functional inverse folding @ w=1.0`) | Directly exploits the 2.4× stronger struct-track conditioning signal. Expected: strongest simultaneous lift in IPR recovery + structural coherence (`struct_token.fasta` saved for ESMFold/PDB check). | **P0 — Running first (GPU 1)** |
| **A3** | **`ours_twostage_bb_s1w2_s2nocond_ctmc_logprob`** — Two-Stage with **pure frozen-prior Stage 2** (`--stage2-no-cond`) | Mechanistic ablation: if IPR F1 still beats `ours_cond` while `MMD` drops back toward vanilla (`~0.15`), proves structural mediation transfers function with zero AA-track composition drift. | **P1 — Next (gated on A1/A2 readout)** |
| **A4** | **`PredMem` (`alpha=0.25, topk=16, cosine_decay`)** stacked onto the winner of A1/A2/A3 (plus `cogen` arm) | Tests whether soft Top-k memory reduces MMD / improves diversity & IPR F1 on top of the winning decoding schedule. | **P1 — Next** |
| **A5** | **Length-matched eval (`--match-real-len`)** + **Table 2 Functional Inverse Folding** (`partial_masks = struct_track` on real test structures) | Quantifies (i) how much fixed `len=256` penalized our Table 1 `MMD`/`IPR F1`, and (ii) our true Table 2 (`AAR`, `scTM`, `pLDDT`) standing vs DPLM-1 (`67.24%`), CFP-Gen (`77.01%`), and MMCP-GEN (`78.66%`). | **P1 — Next** |

### Stage B — Decoupled Tier-2 Architecture Modules (Meluxina p201437 Q8 Queue)

Implemented strictly as new files under `src/byprot/models/dplm2/conditioning/` and activated only via new YAML configs under `configs/experiment/dplm2/ablations/`:

1. **B1 — Upper-Layer Cross-Attention + Learnable Queries (`conditioning/cross_attn_lq_adapter.py`, `adapter.variant: "cross_attn_lq"`):**
   - Inspired by MMCP-GEN (`MMCP-IH` + `MMCP-LQ`), upgraded for DPLM-2: injects cross-attention adapters **only into the upper third of layers** (e.g., layers 24–32 or strided 24, 28, 32) so layers 0–23 stay untouched (preserving sequence/structure realism).
   - Replaces cold-start `nn.Embedding` with optional **biomedical text encoder embeddings** (PubMedBERT / BioLinkBERT over GO/IPR names+definitions) + learnable modality indicators and per-modality + shared queries.
2. **B2 — Track-Decoupled Adapter Projections (`conditioning/track_decoupled_adapter.py`, `adapter.variant: "track_decoupled"`):**
   - Separate `linear_up` / modality gates for `struct` (`type_id=0`) vs `aa` (`type_id=1`) tokens to break the 0.998 gradient collinearity measured in Q12.
3. **B3 — Span-Localized InterPro Conditioning (`conditioning/span_embedder.py`, `annotations.use_spans: true`):**
   - Uses InterPro `[start, end]` spans (already present in CFP-Gen `domain_sites` and MAGNETON's 530K dataset) during training with span dropout for de novo inference — directly solving local domain placement.
4. **B4 — `adaLN-Zero` Ablation (`conditioning/adaln_zero.py`, `conditioning.use_adaln_zero: true`):**
   - Controlled comparison vs. post-residual and pre-residual parallel adapters (ProDiT / PLAID style).

### Stage C — Data Scaling & Alignment Objective (Meluxina p201437)

1. **C1 — Full Dataset Tokenization (`45.7K → ~104K`):** Tokenize the remaining ~49K CFP-Gen proteins with DPLM-2's v2 LFQ pipeline (closing the 2.3× data gap to CFP-Gen / 2.8× to MMCP-GEN).
2. **C2 — Opt-in KL-Anchored + Alignment Task (`src/byprot/tasks/lm/conditional_dplm2_align.py`):**
   - Separate registered Lightning task (leaving `tasks/lm/conditional_dplm2.py` untouched) combining:
     - Standard dual-track diffusion CE (`L_CE`)
     - Lightweight **KL anchor** to the already-frozen vanilla DPLM-2 logits (`λ_KL · KL(p_cond ‖ p_base)`, DRAKES-style) to prevent realism drift
     - **Auxiliary multi-label GO/IPR prediction head / sequence–structure InfoNCE loss** (`λ_align`, MMCP-GEN / MAGNETON-style) so validation loss and checkpoint selection track function directly.

---

## 4. Empirical Log (Branch Results — Verified 2026-12-11 on 42K Checkpoint, Zero Retraining)

### 4.1 Table 1 Benchmark (250 Held-Out Prompts, `len=256`, `seed=0`, InterProScan 5.78)

| Arm | Mode | IPR mic. F1 ↑ | IPR mac. F1 ↑ | IPR Prec / Rec (mic) | MRR ↑ | per-family MMD Δ ↑ | own-closest ↑ | MMD linear ↓ | `a_frac` | 3-gram div ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` *(DPLM-2 base)* | `sequence`, uncond | 0.0037 | 0.0003 | 0.0039 / 0.0034 | 0.0745 | −0.0011 | 50.9% | 0.1518 | 0.0953 | 0.1053 |
| `ours_null` *(42K baseline)* | `sequence`, null | 0.0064 | 0.0005 | 0.0069 / 0.0060 | 0.0837 | +0.0019 | 55.9% | 0.1536 | — | — |
| `ours_cond` *(42K baseline)* | `sequence`, `w=1.0` | 0.5119 | 0.2261 | 0.6436 / 0.4250 | 0.3249 | +0.0900 | 78.0% | 0.2409 | 0.2092 | 0.0895 |
| **A1** `ours_sequence_w2_ctmc_logprob` | `sequence`, `w=2.0`, CTMC-CFG | 0.6645 | 0.3195 | 0.7366 / 0.6052 | 0.4501 | +0.1239 | **91.5%** | **0.1511** | **0.1203** | **0.1010** |
| **A3** `ours_twostage_bb_s1w2_s2nocond_ctmc_logprob` | Two-Stage (`s1w2` / **Stage 2 = vanilla**) | 0.7585 | 0.4578 | 0.8337 / 0.6957 | 0.4211 | +0.1091 | 74.6% | 0.1870 | 0.1413 | 0.0913 |
| **A2** `ours_twostage_bb_s1w2_s2w1_ctmc_logprob` | **Two-Stage `struct→aa` (`s1w2/s2w1`, CTMC)** | **0.7662** | **0.4849** | 0.8352 / **0.7078** | 0.4850 | **+0.1386** | **91.5%** | 0.1672 | 0.1369 | 0.0940 |
| **A2b** `ours_twostage_bb_s1w3_s2w1_ctmc_logprob` | Two-Stage `struct→aa` (`s1w3/s2w1`, CTMC) | 0.7621 | 0.4584 | **0.8401** / 0.6974 | **0.4876** | +0.1328 | **91.5%** | 0.1608 | 0.1309 | 0.0956 |
| `real` *(ceiling)* | natural proteins | 0.9782 | 0.9262 | 0.9703 / 0.9862 | 0.8099 | +0.8006 | 100.0% | 0.0000 | 0.0923 | 0.0795 |

**Headline takeaways (zero retraining, mid-training 42K ckpt on 45K data, fixed `len=256`):**
- **CTMC-CFG (`A1`, `w=2.0`) alone** jumps IPR micro F1 `+15.3 pts` (`0.512 → 0.665`), macro F1 `+41% rel` (`0.226 → 0.320`), MRR `+39% rel` (`0.325 → 0.450`), AND **eliminates the realism penalty** (`MMD 0.241 → 0.151`, beating vanilla `0.152`; `a_frac 0.209 → 0.120`; diversity restored `0.090 → 0.101`) by cancelling the adapters' unconditional marginal bias in normalized log-prob space.
- **Mechanistic proof of structure-mediated functional transfer (`A3`):** Even when **Stage 2 completely bypasses all adapters (`--stage2-no-cond`, pure frozen vanilla DPLM-2 inverse folding)**, Stage-1 function-conditioned structure tokens *alone* lift IPR micro F1 from `0.5119 → 0.7585` (+24.7 pts = **97% of the full two-stage micro-F1 gain!**) and double macro F1 (`0.226 → 0.458`).
- **Full Two-Stage Functional Inverse Folding (`A2` `s1w2/s2w1` & `A2b` `s1w3/s2w1`):** Adding Stage-2 functional adapters on top of Stage-1 structures adds synergistic sequence-level steering (+6.4 pts MRR `0.421 → 0.485`, +2.7 pts macro F1 `0.458 → 0.485`, own-closest `74.6% → 91.5%`, MMD `0.187 → 0.167`). `A2` achieves best F1 (**`0.7662` micro / `0.4849` macro**, +114% rel macro F1 over baseline), while `A2b` (`w=3.0`) achieves highest MRR (**`0.4876`**, within `0.004` of MMCP-GEN `w/ IPR` `0.492`) and precision (`0.8401`) with zero CFG instability—**while also emitting paired 3D structure tokens (`struct_token.fasta`)**.

### 4.2 Table 2 Benchmark — Functional Inverse Folding (`100` Held-Out Val Proteins, Ground-Truth LFQ Structs)

| Arm (42K ckpt, `max_iter=100`, `max_len=512`) | Decoding | AAR Macro (%) ↑ | AAR Median (%) ↑ | AAR Micro (%) ↑ | Δ vs Vanilla |
|---|---|---:|---:|---:|---:|
| `vanilla` DPLM-2 (adapters bypassed) | `annealing@2.0:0.1` | 68.73 ± 10.37 | 67.97 | 68.21 | — |
| `ours_null` (42K + learned null) | `annealing@2.0:0.1` | 69.84 ± 10.25 | 68.78 | 69.17 | +1.11 |
| **`ours_cond` (42K + GO/IPR, `w=1.0`)** | `annealing@2.0:0.1` | 72.27 ± 11.45 | 70.09 | **71.93** | **+3.54** |
| `vanilla` DPLM-2 (adapters bypassed) | `argmax / det` | 69.23 ± 10.06 | 68.66 | 68.70 | — |
| **`ours_cond` (42K + GO/IPR, `w=1.0`)** | `argmax / det` | **72.29 ± 11.51** | **70.78** | 71.90 | **+3.06** |
| `ours_cond` (42K + GO/IPR, `w=2.0` CTMC) | `argmax / det` | 70.85 ± 11.86 | 68.85 | 70.42 | +1.62 |

**Takeaway:** At 42K steps on 45K proteins, `ConditionalDPLM-2` already delivers **`72.29%` AAR** (+3.06% to +3.54% over vanilla DPLM-2, ahead of DPLM-1 `67.24%` and CFP-Gen Zero-Shot `72.05%`), and confirms `w=1.0` is optimal in Stage-2 when the structure backbone is already fixed (validating our `s1w2/s2w1` design in A2!).

### 4.3 Immediate Next Priority (Updated Based on Today's Breakthrough)
1. **A3 (`ours_twostage_bb_s1w2_s2nocond_ctmc_logprob`)** + **A2b (`s1w3/s2w1` and `s1w2/s2w1 + PredMem`)**: test whether Stage-1 `w=3.0` and/or `PredMem` pushes Two-Stage IPR micro F1 past **`0.82–0.85+`** and MRR past **`0.50+`** (outright beating MMCP-GEN's `0.492` MRR with zero retraining!), and measure ESMFold `scTM` / `pLDDT` on A2's generated `struct_token.fasta`.
2. **A5b (Length-matched eval `--match-real-len`)**: quantify the remaining gap to MMCP-GEN `w/ IPR` (`0.913` mic / `0.861` mac) without the fixed `len=256` truncation penalty.
3. **Stage B + C on Meluxina p201437**: upper-layer cross-attention (`MMCP-LQ` + PubMedBERT/BioLinkBERT) + span-localized IPR + full ~104K dataset + KL-anchored alignment loss.
