# SOTA Conditional Modality Methods for Protein Language Models
### Deep Research & Decoupled Implementation Blueprint for ConditionalDPLM-2

**Date:** 2026-12-03 · **Context:** PhD thesis on *parallel multi-modal function-conditional adapters for DPLM-2* (650M discrete absorbing-diffusion multimodal PLM over paired `[struct | aa]` tokens).  
**Scope:** SOTA conditioning architectures, tokenization schemes, and guidance/alignment methods **beyond ProCALM and CFP-Gen** (covering 2023–2026 literature across discrete diffusion PLMs, continuous/latent diffusion PLMs, and autoregressive/LLM PLMs), plus a **strictly additive, zero-breakage implementation blueprint**.

---

## 1. Thesis Context & Live Empirical Bottlenecks

From the current project state ([RESEARCH_STATE.md](../RESEARCH_STATE.md), [conditional_dplm2_architecture.md](../plans/conditional_dplm2_architecture.md), [weekly_meeting_2026-11-10.md](weekly_meeting_2026-11-10.md), [meetings.md](../plans/meetings.md)), **ConditionalDPLM-2** attaches frozen-base, near-zero-init, per-layer `ParallelAdapterLayer` modules (borrowed from ProCALM) fed by multi-hot GO/IPR embeddings with CFG null dropout (borrowed from CFP-Gen).

Following the Oct 2026 pretrained-loading fix and 42K-step campaign on Karolina, **four concrete technical bottlenecks** define what a better SOTA conditioning method must solve:

1. **Track & Granularity Asymmetry (live finding, Nov 2026):** Global broadcast adapters help the **structure track 2.4× more than the amino-acid track** (`struct Δ = −0.041` vs `aatype Δ = −0.017`; 3.4× more struct argmax flips; per-layer gradients nearly collinear at cosine `0.998`). Broadcasting a single protein-level vector identically to every position conveys fold/superfamily class to structure tokens, but gives weak positional leverage for residue identity and localized InterPro domains.
2. **Realism–Conditioning Drift & Residual Compounding:** By 42K steps, adapter updates reach ~16% of the residual-stream norm, diversity drops 33%, and `val/loss` decouples from generation quality. Because DPLM-2 adapters read the *fused post-residual stream* across all 33 layers, updates compound more aggressively than in ProCALM's pre-residual GPT-J block.
3. **Multi-Condition Compositionality & Open-Vocabulary Extensibility:** Composing heterogeneous modalities (GO, IPR, EC, Pfam, free-text descriptions, retrieved fragments/motifs) without retraining the frozen 650M backbone or losing single-condition fidelity.
4. **Unanchored Dual-Track Diffusion & Guidance:** Standard logit-space CFG on discrete masked diffusion has no theoretical guarantee against off-manifold overshoot, and memoryless `[MASK]` resets degrade unanchored sequence-structure co-generation.

---

## 2. SOTA Landscape Outside ProCALM & CFP-Gen

Below are **six distinct paradigms** from 2023–2026 SOTA literature, ordered by architectural proximity and direct actionability for ConditionalDPLM-2.

---

### Paradigm A: Modality-Composable Adapters, Learnable Queries & Cross-Attention on Frozen PLMs
*(Closest direct competitors to the parallel-adapter thesis)*

#### 1. **MMCP-GEN** *(An, Lin, Tan, Wang — CVPR 2026, pp. 15762–15772)* — Multi-Modal, Multi-Condition Protein Sequence Generation
- **Backbone:** Frozen **DPLM-1 (`DPLM-650M`)** — sequence-only discrete diffusion (does **not** build on or benchmark against DPLM-2, and cannot co-generate 3D structures).
- **Conditioning Mechanism:** Explicitly designed to overcome rigid, isolated encoders and backbone retraining when adding new modalities (3D structure via GVP-Transformer, ligands via SchNet, GO/IPR/EC + free text via frozen ProtBERT):
  - **MMCP-LQ (Learnable Queries):** Uses Q-Former/Perceiver-style learnable query tokens ($K_s = K_m = 4$) to project arbitrary external conditioning modalities into a unified, fixed-length conditioning sequence—allowing new modalities to be plugged in with minimal tuning and **zero backbone retraining**.
  - **MMCP-IH (Modality-Indicator Heads):** Prepends a trainable modality-indicator token $t^{(m)}$ to each modality stream so heterogeneous modalities compose without semantic confusion.
  - **Upper-Layer Cross-Attention Placement:** Inserts lightweight cross-attention adapters **only in the last third of the stack (layers 24, 28, 33 of 33)**, preserving early evolutionary representations (`MMD 0.038–0.080`).
  - **MMCP-GS (Joint Generation-and-Scoring):** Adds a sequence–structure InfoNCE alignment loss ($\lambda = 0.3$) on top of diffusion CE.
- **Verified Benchmarks (127,342 proteins):** Table 1 IPR recovery: `0.913` mic. F1 / `0.861` mac. F1 / `0.492` MRR (`w/ IPR` only) and `0.985` / `0.977` / `0.661` (`w/ ALL` incl. 3D structure + ligand + text). Table 2 Functional Inverse Folding: `78.66%` AAR / `0.912` scTM / `86.88` pLDDT (vs CFP-Gen `77.01%` / `0.887` and DPLM-1 `67.24%` / `0.876`).
- **Why it matters & how we can beat it:** See [plans/incremental_extensions_plan.md](../plans/incremental_extensions_plan.md) for the exact gap analysis and 3-prong strategy (replacing ProtBERT-on-English with a true biomedical text encoder, adding span-localized InterPro conditioning, exploiting DPLM-2's native 200K-structure LFQ prior for Table 2, and owning joint seq+struct co-generation which MMCP-GEN cannot run).

#### 2. **proseLM** *(Profluent, 2025)* — Per-Layer Continuous Structural Adapters on Frozen PLMs
- **Backbone:** Frozen autoregressive PLM (ProGen2 family).
- **Conditioning Mechanism:** Inserts lightweight bottleneck adapter layers *after every transformer block* of the frozen PLM (structurally very similar to ProCALM/ConditionalDPLM-2), but feeds **per-residue continuous embeddings** $h_{CE}$ from a causal 3D structural + non-protein atomic encoder (ligands, ions, DNA/RNA) concatenated with low-rank $h_{LM}$.
- **Key Result:** Preserves evolutionary priors while achieving >70% interface residue recovery and wet-lab validated gains (50% base-editing boost; 2.2 nM PD-1 binder).
- **Why it matters:** Demonstrates that **post-layer bottleneck adapters on a frozen PLM work exceptionally well when the conditioning input is position-specific** ($[B, L, c_s]$ rather than broadcast $[B, 1, c_s]$).

#### 3. **EiRA** *(2025–2026)* & **EnzyControl (`EnzyAdapter`)** *(2025)*
- **EiRA:** Wraps a pretrained PLM with an **external cross-attention module** to condition on biomolecular context (DNA/RNA interfaces) without corrupting base weights.
- **EnzyControl (`EnzyAdapter`):** Injects a lightweight modular adapter into a pretrained flow-matching backbone (FrameFlow) conditioned on MSA-annotated catalytic sites and small-molecule substrate geometries, demonstrating modular functional control without full retraining.

---

### Paradigm B: `adaLN-Zero` / `FiLM` & Multimodal Diffusion Transformers (`DiT` / `MMDiT`)
*(The dominant conditioning mechanism in 2025–2026 protein diffusion transformers)*

#### 4. **ProDiT** *(Jing, Sappington, Berger / MIT — Nature Machine Intelligence, Nov 2026)*
- **Backbone:** 321M-parameter, 30-block plain Diffusion Transformer unifying **continuous Cα coordinate diffusion** and **discrete masked amino-acid diffusion** in one network (no 2D pair track; trained on 128M AFDB + UniProtKB entries).
- **Conditioning Mechanism:** Conditions on ~465 Gene Ontology (GO) molecular function terms (plus diffusion timesteps) via **adaLN-Zero** (adaptive LayerNorm scale $\gamma$, shift $\beta$, and zero-initialized residual gate $\alpha$ inside every transformer block). Also supports **multi-state functional sampling** (e.g., allosteric switches).
- **Why it matters:** Directly mirrors DPLM-2's dual-modality (`struct` + `aa`) diffusion without 2D tracks, and shows `adaLN-Zero` scales cleanly to hundreds of GO terms. Crucially, unlike additive post-residual adapters (where `‖Δh‖` can grow unchecked), `adaLN-Zero` modulates normalized activations *inside* the attention/FFN sub-blocks.

#### 5. **PLAID** *(Lu et al. — NeurIPS 2024 / 2025)* & **DiMA** *(2025)* — Latent-Space Protein Diffusion
- **PLAID (Protein Latent Induced Diffusion):** Performs continuous diffusion in the compressed latent space of ESMFold/CHEAP (decoding both all-atom structure and sequence). Uses a **DiT with `adaLN-Zero` + CFG** conditioned on **GO terms + taxonomy**. Because latents can be extracted from sequence-only databases, it trains on $10^2$–$10^4\times$ more proteins than PDB.
- **DiMA:** Universal continuous latent diffusion over frozen PLM embeddings (ESM-2, ESMc, SaProt, CHEAP) supporting family, motif, and fold conditioning.
- **Why it matters:** Establishes an alternative paradigm to discrete-token conditioning (diffusing in frozen PLM latent space), and validates `adaLN-Zero` + CFG for compositional GO + taxonomy prompts.

#### 6. **Proteina** *(ICLR 2025 Oral)*, **La-Proteina** *(ICLR 2026)*, **MuseDrift** & **TaxDiff** *(2025–2026)*
- **Proteina / La-Proteina (NVIDIA):** Scales transformer flow-matching with **hierarchical fold-class conditioning**, **LoRA fine-tuning**, and CFG; *La-Proteina* adds per-residue latent variables for all-atom sequence-structure co-design up to 800 residues.
- **MuseDrift / TaxDiff:** Use **FiLM** (Feature-wise Linear Modulation) and patchify-attention blocks inside sequence diffusion models to steer evolutionary manifolds and taxonomic lineages.

---

### Paradigm C: Native Per-Residue Function Tokenization & Unified Multimodal Tracks
*(Directly solves the Global-vs-Local / IPR-Domain granularity gap)*

#### 7. **ESM3** *(Hayes et al., EvolutionaryScale — Science 2025)*
- **Backbone:** Bidirectional masked generative / discrete diffusion transformer (1.4B–98B) jointly modeling sequence, structure (dVAE tokens + first-layer Geometric Attention), and function.
- **Conditioning Mechanism:** **Per-residue discrete function tracks** summed into the shared token embedding at the input layer:
  $$\text{Input}_i = E_{\text{seq}}(s_i) + E_{\text{struct}}(z_i) + E_{\text{func}}(f_i) + E_{\text{pos/time}}$$
  InterPro and GO annotations are **localized to residue spans** (catalytic sites, binding pockets, domain boundaries) and discretized via keyword/LSH multi-hot token tracks. Missing modalities use sentinel mask tokens.
- **Why it matters:** ESM3 is the clearest proof of *why* global broadcast adapters struggle on IPR domains while succeeding on global fold/struct signals. Even without full ESM3-style pretraining, **span-level / residue-level IPR masks** can be fed into an opt-in adapter variant so each residue receives only the IPR embeddings active at its span (plus global GO).

#### 8. **ProtDiff** *(NeurIPS 2026)* & **PromptProtein** *(ICLR 2023)*
- **ProtDiff:** Masked Diffusion Language Model (MDLM) conditioned on a discrete vocabulary of **InterPro function tokens** with CFG, targeting zero-shot directed protein generation without 3D structural inputs.
- **PromptProtein:** Uses dedicated multi-level sentinel prompt tokens (`<MLM>`, `<CRD>`, `<PPI>`) to steer a transformer across primary, secondary, tertiary, and quaternary levels.

---

### Paradigm D: Staged / Structure-Mediated Function Conditioning
*(Directly explains and exploits the Nov 2026 track-asymmetry discovery)*

#### 9. **Pinal** *(Dai et al., 2024–2025 — 16B)*
- **Backbone:** Two-stage Text → Structure → Sequence foundation model.
- **Conditioning Mechanism:**
  1. **Stage 1 (`T2struct`):** Translates natural-language functional descriptions into discrete **Foldseek 3Di structural tokens**.
  2. **Stage 2 (`SaProt-T`):** Generates the amino-acid sequence conditioned jointly on the generated structural tokens **and** the original text prompt.
- **Why it matters:** Pinal's core scientific argument is that **direct `function → sequence` mapping is massively under-constrained**, whereas **`function → structure` narrows the search space dramatically**, making subsequent `structure + function → sequence` (functional inverse folding) far easier.  
  **The Nov 2026 track-asymmetry probe (`struct Δ` = 2.4× `aatype Δ`) independently rediscovered this exact phenomenon inside DPLM-2.** Because DPLM-2 supports arbitrary per-modality noise schedules $(t_z, t_s)$, **Pinal-style two-stage decoding can be tested on the existing 42K checkpoint with ZERO retraining**: first denoise `struct` tokens conditioned on GO/IPR (where the adapters are already 2.4× stronger), then run functional inverse folding (`struct` clean → denoise `aa` conditioned on `struct` + GO/IPR).

---

### Paradigm E: Inference-Time Guidance, Self-Conditioning & RL Reward Alignment for Discrete Diffusion PLMs
*(Zero-retraining or lightweight post-training methods — several explicitly validated on DPLM / DPLM-2)*

#### 10. **Predictive Memory (`PredMem`, 2026)** — Training-Free Co-Generation Stabilizer
- **Tested directly on:** **DPLM-2 (+3.6%)**, **DPLM-2.1 (+17.7%)**, and **ESM3 (+48.7%)**.
- **Mechanism:** Fixes the **memoryless `[MASK]` reset pathology** in iterative masked decoding. At each denoising step, uncommitted `[MASK]` positions receive an affine interpolation of the previous step's probability-weighted **Top-$k$ expectation embedding** rather than being wiped to a blank `[MASK]`.
- **Why it matters:** Drop-in, zero-training inference upgrade for ConditionalDPLM-2 that directly counteracts unanchored co-generation drift and repetitive collapse.

#### 11. **Discrete Feynman-Kac Correctors (`DFKC`, 2026)** — SMC Steering for Masked Diffusion
- **Tested directly on:** **DPLM-650M**.
- **Mechanism:** Adapts Feynman-Kac Sequential Monte Carlo (SMC) correctors to discrete CTMCs, steering a frozen masked diffusion PLM toward high-reward functional or stability regions at inference time with **zero retraining**.

#### 12. **Exact Discrete Guidance** *(Nisonoff et al., ICLR 2025)*
- **Mechanism:** Formulates principled classifier and classifier-free guidance for discrete state-space diffusion/flow models via Continuous-Time Markov Chains (CTMCs), modifying single-dimension transition rates rather than heuristically extrapolating raw logits (`uncond + w*(cond - uncond)`).
- **Why it matters:** Explains why naive logit-space CFG can exhibit non-monotone overshoot in discrete diffusion and provides a mathematically principled replacement.

#### 13. **SVDD** *(Li, Uehara, Levine, Regev et al., NeurIPS 2024/2025)* & **PepTune (`MCTG`, ICLR 2025)**
- **SVDD (Soft Value-Based Decoding):** Derivative-free inference-time guidance using a soft value function over intermediate noisy states—allows plugging **black-box, non-differentiable biological oracles** (e.g., DeepGO-SE, InterProScan/HMMER, CLEAN) directly into discrete diffusion decoding.
- **PepTune (MCTG):** Uses Monte Carlo Tree Guidance on a masked diffusion PLM to navigate multi-objective Pareto trade-offs (e.g., function recovery vs. sequence naturalness/diversity) without retraining.

#### 14. **DRAKES** *(Wang et al., ICLR 2025)* & **GRPO for Discrete Diffusion (`Prot2RNA`, 2025–2026)**
- **DRAKES:** Fine-tunes pretrained discrete diffusion models via direct reward backpropagation through the denoising trajectory using the **Gumbel-Softmax trick**, explicitly anchored by a **KL-divergence penalty** to the pretrained base model.
- **Why it matters:** Directly solves two core training issues: (a) **function-blind `val/loss`** (optimizing a differentiable GO/IPR predictor reward directly on generated trajectories) and (b) **generation drift** (explicit KL penalty to frozen DPLM-2 prevents diversity/manifold drift).

---

### Paradigm F: Autoregressive & LLM-Based Conditional PLMs
*(Reference baselines for text/instruction conditioning, preference alignment, and retrieval)*

| Method | Backbone | Conditioning Mechanism | Key Lesson for ConditionalDPLM-2 |
|---|---|---|---|
| **ProGen / ZymCTRL** | AR Decoder (738M–6B) | Prepended discrete metadata / EC control tags (full pretraining) | Strong in-distribution control, but closed vocabulary & massive compute (15k A100-h). |
| **CtrlProt** *(2025)* | Pretrained Protein LLM | **Prefix-tuning + Multi-Listwise Preference Optimization** | Explicitly balances **function compliance vs. structural stability** via ranking alignment—a clean template for fixing realism-vs-conditioning tradeoffs. |
| **ProteinDT** *(2023/2025)* | T5 AR / Discrete Diffusion | **ProteinCLAP** contrastive alignment + **ProteinFacilitator** latent translator | Bridges free-text descriptions to continuous protein latents (plugs straight into `ProjectionMLP`). |
| **ProLLaMA / InstructProtein / ProtTeX** | LLM (Llama-2 / OPT / Decoder) | Instruction tuning, KG-derived prompts, or unified text+seq+struct discrete tokens | Shows how to unify natural-language reasoning with protein tokens, though weaker than diffusion PLMs at bidirectional infilling & motif scaffolding. |
| **ProDVA** *(2025)* | AR PLM + FAISS | Retrieval-backed dynamic fragment vocabulary + InfoNCE alignment | Already in roadmap ([prodva_pdfbench_notes.md](../plans/prodva_pdfbench_notes.md)); retrieved domain fragments can be injected via DPLM-2's native masked inpainting. |

---

## 3. Master Comparative Matrix

| Method | Paradigm | Backbone | Conditioning Injection | Frozen Base? | Multi-Condition Composable? | Granularity (Global vs. Local) | Open-Vocab / Text Ready? |
|---|---|---|---|---|---|---|---|
| **Current ConditionalDPLM-2** | Discrete Diffusion | DPLM-2 650M (`[struct\|aa]`) | Per-layer parallel bottleneck adapter (post-residual) + CFG | Yes | Yes (summed parallel adapters) | **Global broadcast only** | Yes (`ProjectionMLP`) |
| **MMCP-GEN** *(2025–26)* | Discrete Diffusion | Diffusion PLM | Learnable queries (`MMCP-LQ`) + Modality-Indicator Heads (`MMCP-IH`) | Yes | **Yes (extensible, disentangled)** | **Global + Local** (cross-attn) | Yes |
| **ProDiT** *(Nov 2026)* | Continuous+Discrete Diff | 321M DiT (`Cα + aa`) | **`adaLN-Zero`** per block + multi-state sampling | No (full) | Yes (GO embeddings) | Global (GO) + Motif | Partial |
| **PLAID** *(2024–25)* | Latent Diffusion | ESMFold/CHEAP DiT | **`adaLN-Zero`** + CFG | Frozen AE | Yes (GO + Taxonomy) | Global | Partial |
| **ESM3** *(2025)* | Masked Generative | 1.4B–98B Transformer | **Summed per-residue discrete tracks** (LSH/keyword) | No (full) | Yes (native multi-track) | **Per-residue / Span-level** | Keywords/InterPro |
| **ProtDiff** *(2026)* | Discrete Diffusion | MDLM | Function tokens + CFG | No | Yes (InterPro vocab) | Global / Token-level | Closed vocab |
| **Pinal** *(2024–25)* | Two-Stage AR/MLM | T2struct + SaProt-T (16B) | **Staged:** Text → 3Di Struct → (Struct+Text) → Seq | No | Yes (Text + Struct) | Global → Structural | **Yes (Free text)** |
| **proseLM** *(2025)* | AR PLM | ProGen2 | Per-layer bottleneck adapters with **per-residue** $h_{CE}$ | **Yes** | Yes (Struct + Ligand/DNA) | **Per-residue / Atomistic** | Continuous space |
| **EnzyControl** *(2025)* | Flow Matching | FrameFlow | Modular `EnzyAdapter` (catalytic site + substrate) | **Yes** | Yes | **Active-site / Local** | Continuous (substrate) |
| **PredMem** *(2026)* | Inference-Time | **DPLM-2 / 2.1 / ESM3** | Soft Top-$k$ expectation self-conditioning on `[MASK]` | **Yes (0 train)** | N/A (wraps any cond) | Per-residue | N/A |
| **DFKC / SVDD / Nisonoff** *(2025–26)* | Inference Guidance | **DPLM-650M** / CTMCs | SMC Feynman-Kac / Soft Value / Exact CTMC rate guidance | **Yes (0 train)** | **Yes (multi-oracle)** | Arbitrary (oracle-defined) | Yes (via scorer) |
| **DRAKES** *(2025)* | RL Fine-Tuning | Discrete Diffusion PLM | Gumbel-Softmax reward backprop + **KL anchor** | Partial / LoRA | Yes (multi-reward) | Arbitrary (reward-defined) | Yes |
| **CtrlProt** *(2025)* | AR + Alignment | Protein LLM | Prefix-tuning + Multi-listwise preference optimization | Yes (prefix) | Yes (function + stability) | Global | Yes |

---

## 4. Decoupled & Strictly Additive Implementation Blueprint

> [!IMPORTANT]
> **Zero-Breakage Contract:** Every extension below is designed to be **100% decoupled and complementary** to the existing training and evaluation pipelines.
> 1. **Branch isolation:** Develop all code additions on a dedicated feature branch (e.g., `exp/sota-conditioning-extensions`) branched off `main`.
> 2. **Strictly additive:** Prefer **new files** (standalone scripts, new conditioning modules, new configs under `configs/experiment/dplm2/ablations/`). Where an existing file must expose a hook (e.g., an optional dataclass field or CLI flag), the default value **must** preserve bit-identical legacy behavior.
> 3. **Regression gate:** Every extension must leave [scripts/debug/phase0_gauntlet.py](../scripts/debug/phase0_gauntlet.py) **23/23 green** on the existing `cond_dplm2_650m_cfpgen*.yaml` configs with zero changes to existing checkpoints, manifest formats, or eval scripts.

### Tier 1: Zero-Retraining Extensions on the 42K Checkpoint *(100% Standalone Files)*

| Extension | Inspiration | New File(s) Only (Zero Edits to Existing Pipeline) | How It Integrates Without Breaking Anything |
|---|---|---|---|
| **Two-Stage `struct → aa` Decoding** | **Pinal** + Nov 2026 track-asymmetry probe | `scripts/eval_function/generate_two_stage.py` | Loads any existing `ConditionalDPLM2` checkpoint via the standard loader, runs Stage 1 (`struct` track unmasked with GO/IPR + CFG, `aa` masked), then Stage 2 (`struct` locked via `partial_masks`, `aa` denoised with GO/IPR + CFG). Writes standard `aatype.fasta` + `manifest.json` arm so `score_function_eval.py`, IPS, and DeepGO-SE score it unmodified. |
| **Predictive Memory (`PredMem`) Sampler** | **PredMem** *(2026)* | `src/byprot/models/dplm2/conditioning/predmem_sampler.py` + standalone CLI `scripts/eval_function/generate_predmem.py` | Wraps `ConditionalDPLM2.forward_decoder` externally using a soft Top-$k$ expectation buffer over uncommitted `[MASK]` positions. Never touches `dplm2.py` or `dplm2_conditional.py`; outputs standard eval arm files. |
| **Principled CTMC / SVDD Guidance** | **Nisonoff** *(ICLR 2025)* / **SVDD** / **DFKC** | `src/byprot/models/dplm2/conditioning/discrete_guidance.py` + standalone CLI `scripts/eval_function/generate_guided.py` | Implements CTMC transition-rate CFG and/or derivative-free SVDD candidate scoring as an external sampler loop around `ConditionalDPLM2.forward_decoder`. Existing logit CFG remains untouched. |

### Tier 2: Q8 Architectural Ablations *(New Modules + Opt-In Config Variants)*

All new architectures live as standalone classes under `src/byprot/models/dplm2/conditioning/` and are activated **only** via new experiment configs in `configs/experiment/dplm2/ablations/` (existing `cond_dplm2_650m_cfpgen*.yaml` files remain untouched):

| Ablation | Inspiration | New Module(s) | Opt-In Config Hook (Default = Legacy) | Problem Solved |
|---|---|---|---|---|
| **Track-Decoupled Adapters** | **MMCP-GEN (`MMCP-IH`)** + 0.998 gradient collinearity | `conditioning/track_decoupled_adapter.py` (`TrackDecoupledAdapterLayer`) | `adapter.variant: "track_decoupled"` (default: `"procalm"`) | Separate `linear_up` / modality gates for `struct` (`type_id=0`) vs `aa` (`type_id=1`) tokens so the higher-loss `struct` track stops drowning out `aa` gradients. |
| **Per-Condition Cross-Attention / Learnable Queries** | **MMCP-GEN (`MMCP-LQ`)** + **proseLM** | `conditioning/cross_attn_adapter.py` (`CrossAttnAdapterLayer`) | `adapter.variant: "cross_attn"` (default: `"procalm"`) | Keeps each GO/IPR label as a separate condition token `[B, K, c_s]` instead of summing; each residue attends selectively to active functional tokens inside the low-rank bottleneck—enabling position-selective multi-domain conditioning without requiring ground-truth spans at inference. |
| **Span-Localized IPR Input** | **ESM3** + **proseLM** | `conditioning/span_embedder.py` (`SpanAnnotationEmbedder`) | `annotations.use_spans: true` (default: `false`) | Supplies `[B, L, c_s]` per-residue IPR embeddings on known domain spans during training (with span dropout for de novo generation) while keeping GO global. |
| **`adaLN-Zero` Modulation** | **ProDiT** / **PLAID** | `conditioning/adaln_zero.py` (`AdaLNZeroModulator`) | `conditioning.use_adaln_zero: true` (default: `false`) | Modulates normalized pre-attention / pre-FFN activations inside transformer blocks rather than adding unbounded residuals (`dh_max ≈ 16%`). |

### Tier 3: Training-Objective Extension *(Opt-In KL Anchor / Reward Alignment)*

- **New file:** `src/byprot/tasks/lm/conditional_dplm2_kl.py` (subclasses `ConditionalDPLM2TrainingTask` and registers as a separate task name, e.g. `lm/conditional_dplm2_kl`, leaving `tasks/lm/conditional_dplm2.py` 100% untouched).
- **Mechanism (inspired by `DRAKES` & `CtrlProt`):** Adds an opt-in `kl_anchor_weight > 0` term computing $\lambda_{\text{KL}} \cdot \mathrm{KL}(p_{\text{cond}} \parallel p_{\text{base}})$ against the already-frozen base `self.net` (adapter-bypassed pass), preventing residual-norm runaway and diversity collapse while optionally supporting a differentiable function-classifier auxiliary loss.

---

## 5. Key Literature References (2023–2026)

- **ProDiT:** Jing, Sappington, Berger et al. — *Protein Diffusion Transformer*, Nature Machine Intelligence (Nov 2026).
- **MMCP-GEN:** *Multi-Modal, Multi-Condition Protein Sequence Generation* (CVF / OpenReview, 2025–2026).
- **ESM3:** Hayes et al. — *Simulating 500 million years of evolution with a language model*, Science (2025).
- **PLAID:** Lu et al. — *Tokenized and Continuous Latent Diffusion for All-Atom Protein Generation*, NeurIPS (2024/2025).
- **Pinal:** Dai et al. — *Toward De Novo Protein Design from Natural Language*, bioRxiv (2024–2025).
- **proseLM:** Profluent Research — *Structure-Encoded Protein Language Models via Adapters* (2025).
- **ProtDiff:** *Function-Conditioned Masked Diffusion Models for Directed Protein Generation*, NeurIPS (2026).
- **PredMem:** *Predictive Memory for Multimodal Protein Co-Generation* (2026).
- **DFKC:** *Discrete Feynman-Kac Correctors* (2026).
- **Discrete Guidance:** Nisonoff et al. — *Unlocking Guidance for Discrete State-Space Diffusion and Flow Models*, ICLR (2025).
- **DRAKES:** Wang et al. — *Fine-Tuning Discrete Diffusion Models via Reward Optimization with Applications to DNA and Protein Design*, ICLR (2025).
- **SVDD:** Li, Uehara, Levine, Regev et al. — *Derivative-Free Guidance in Continuous and Discrete Diffusion Models with Soft Value-Based Decoding*, NeurIPS (2024/2025).
- **PepTune:** Tang et al. — *De Novo Generation of Therapeutic Peptides with Multi-Objective-Guided Discrete Diffusion*, ICLR (2025).
- **Proteina / La-Proteina:** Geffner et al. (NVIDIA) — ICLR (2025 Oral / 2026).
- **EnzyControl:** *Adding Functional and Substrate-Specific Control for Enzyme Backbone Generation* (2025).
- **CtrlProt:** *Multi-Attribute Controllable Protein Generation via Preference Optimization* (2025).
- **DiMA:** *Diffusion on Language Model Encodings for Protein Sequence Generation* (2025).
