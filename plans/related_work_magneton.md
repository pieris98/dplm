# Related work: MAGNETON — substructure-aware protein encoding (comparison with our position-aware conditioning)

*Notes from reading "Greater than the Sum of Its Parts: Building Substructure
into Protein Encoding Models" (Calef et al., ICLR 2026, Zitnik Lab, HMS).
Sources: [arXiv 2512.18114](https://arxiv.org/abs/2512.18114),
[project page](https://zitniklab.hms.harvard.edu/projects/Magneton),
[code](https://github.com/rcalef/magneton),
[datasets on HF](https://huggingface.co/datasets/rcalef/magneton-data).
Compiled 2026-11-10 during the Q13 function-claim survey; updated after the
full-paper read.*

---

## What MAGNETON is

A **representation-learning framework** — *not* a generative conditioned
model. "Substructure-tuning": supervised fine-tuning that makes pretrained
protein **encoders** recognize InterPro substructures (domains, homologous
superfamilies, conserved/binding/active sites) from residue embeddings.

- **Base models (6)**: ESM2-150M, ESM2-650M, ESM-C 300M, ESM-C 600M,
  SaProt-650M, ProSST-2048 (sequence-only + sequence+structure encoders;
  pure structural models excluded as underperforming).
- **Mechanism (no architectural modification)**: frozen-architecture forward →
  residue embeddings → **mean-pool over each annotated substructure's
  residues** → a **single-hidden-layer MLP (hidden dim = base model dim) per
  substructure class** → per-class cross-entropy, summed (multi-task).
  **Full encoder fine-tuning** regularized with **elastic weight
  consolidation (EWC)** against catastrophic forgetting of the pretrained
  objective; LoRA noted as compatible for larger models.
- **The objective is model-agnostic** — "requiring only residue-level
  embeddings".

## Data

- **530,601 SwissProt proteins** with AlphaFold DB v4 structures;
  **InterPro 103.0** annotations + DSSP secondary structure; >1.7 M
  annotations across **13,075 substructure types** in **6 classes**
  (homologous superfamily, domain, conserved site, binding site, active
  site, DSSP 8-class).
- Per-protein records: `entries[]` each with InterPro accession, type,
  name, representative flag, and **positions as [start, end] residue
  intervals** (e.g. `[[133, 266]]`).
- Filter: substructures with **≥ 75 occurrences**; splits via AFDB50
  clusters (>50 % identity + 90 % overlap same-split).
- Released: `huggingface.co/datasets/rcalef/magneton-data` + code +
  **substructure-tuned checkpoints** (reproducible on 1–4 A100s).

## Evaluation (13 tasks — recognition-side, no generation)

| Scale | Task | Metric |
|---|---|---|
| Interaction | Human PPI | Accuracy |
| Protein | GO (BP/CC/MF) + EC prediction | Fmax |
| Protein | Subcellular + binary localization | Accuracy |
| Protein | Thermostability | Spearman ρ |
| Substructure | Substructure classification | Macro accuracy |
| Residue | Contact prediction | Precision@L |
| Residue | Variant effect (zero-shot DMS) | Spearman ρ |
| Residue | Binding-residue categorization | Fmax |
| Residue | Functional-site prediction | AUROC |

Effects of substructure-tuning: gains on **EC, GO:MF, thermostability**;
neutral-to-negative on localization and variant/contact tasks; tighter
embedding clustering of same-type substructures (including types never seen
during tuning).

---

## Comparison with our position-aware conditioning proposal

| Axis | MAGNETON | Our proposal (span-gated adapters) |
|---|---|---|
| **Direction** | **Recognition**: sequence → which substructures | **Generation**: substructures (+spans) → sequence |
| **Model class** | Encoder-only PLMs (ESM2/SaProt/ProSST/ESM-C) | Discrete diffusion LM (DPLM-2) with generation |
| **Injection mechanism** | Training objective: pooled-residue classification heads + EWC | Conditioning input: span-gated per-position adapter labels |
| **Architecture change** | none (frozen architecture, task heads only) | none to the base; adapter input pathway extended |
| **Track decomposition** | n/a (single-sequence + SaProt encoding; no dual-track) | DPLM-2-specific (struct vs aatype tracks) |
| **Data** | 530,601 InterPro-annotated proteins (spans) | 45 K CFP-Gen-joined proteins; **domain spans available but currently discarded** |
| **Evaluation** | 13 recognition tasks, no generation | function-conditioned generation (IPS/DeepGO/steering) |

**Three concrete bridges:**

1. **Eval instrument (immediate)**: a MAGNETON-style substructure classifier
   (pooled-residue embeddings → per-class MLP, trained on real sequences +
   spans) is a **position-aware scorer** for our generations — it can test
   whether span-gated generations are *recognized as containing the
   annotated domain at the annotated span*, which raw IPS recovery cannot
   measure. This is the strongest version of the N1/Q11 position-recovery
   metric.
2. **Training-data bridge**: their 530 K InterPro-span dataset (released on
   HF) could supplement CFP-Gen's `domain_sites` for span-gated training —
   same annotation type (InterPro accessions + [start, end]), larger and
   SwissProt-anchored.
3. **Precedent for the claim**: their finding that substructure-level
   supervision improves EC/GO:MF (function tasks) while staying
   neutral-to-positive elsewhere is the recognition-side counterpart of our
   hypothesis that span-level conditioning improves function-relevant
   generation — citable as independent motivation.

**What remains ours alone**: the dual-track (struct/aatype) diffusion
generation, the adapter-based conditioning pathway, and the
track-asymmetry decomposition — MAGNETON has no generation and no
struct/aa decomposition, so our track findings are not comparable to
anything in their work.

---

## For Q13 (the airtight function claim)

MAGNETON's protocol adds a **recognition-side complement** to the claim:

> "Sequences generated with span-gated GO/IPR conditioning are recognized by
> a substructure classifier **at the annotated spans** — the generation-side
> demonstration that the conditioning writes real, positionally-correct
> substructure into the output."

This requires training their pooled-embedding classifier on real
sequences + spans (their released tuned checkpoints are for their own
encoders, but the recipe is model-agnostic — the paper states the objective
requires only residue-level embeddings).

## Effort notes

- Their code is open (rcalef/magneton) — adapting the classifier head for
  our eval is moderate (~1 week) but optional: the core claim can stand on
  IPS/DeepGO recovery alone, with the substructure-classifier eval as the
  position-aware extension.
- Their EWC trick (protecting the pretrained objective during supervised
  tuning) is the recognition-side analog of our frozen base + adapters —
  worth citing when motivating the adapter design.
