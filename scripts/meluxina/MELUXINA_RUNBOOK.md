# Meluxina Runbook — Conditional DPLM-2 Smoke Test & Full Run

Copy-paste commands for everything on Meluxina, in order. Assumes you land
on a **login node** with access to the `gpu` partition.

**Project paths (this project has no `$SCRATCH`) — updated for the NEW project p201437 (2026-11-09):**

| Var | Path | Use |
|---|---|---|
| `$HOME` | `/home/users/<your-uid>` | small stuff only (quota-limited) — **verify: `echo $HOME`** (new project may map a different uid) |
| `$PROJECT` | `/project/home/p201437` | **the SIF, HF cache, run artifacts** (large quota) — **verify: `echo $PROJECT`** |

**Key idea:** the Apptainer jobs bind-mount only your repo's *code*
(`src/`, `configs/`, `scripts/`, the CLI scripts) over the image — so a
`git pull` updates code without rebuilding the image — while the image's
**compiled openfold CUDA kernels** and **baked-in 45K dataset** remain
visible. Do NOT bind the whole repo dir over `/workspace/dplm`; that
shadows the compiled artifacts and breaks openfold
(`ModuleNotFoundError: attn_core_inplace_cuda`).

---

## Returning with a NEW project allocation (2026-11) — read first

A fresh Meluxina project changes exactly three things: the **account id** in
the sbatch headers (the old headers carry `p201437`), the **`$PROJECT` path**,
and nothing else — the SIF, repo, and asset layout steps below are unchanged.

1. The sbatch headers already carry the new account (`p201437`, updated
   2026-11-09 in this repo — `git pull` to get it).
2. **Transfers into the new project** — MINIMAL with the `-eval` image
   (obonet, go.obo, and the cfpgen_eval split are baked into
   `pieris98/dplm:cu121-torch220-cond-eval`): only the DeepGO data, the ESM
   cache, and the 42K ckpt are needed.
   ```bash
   # DeepGO-SE data (16 GB): download DIRECTLY on the Meluxina login
   # (bio2vec is reachable; no Karolina relay needed):
   wget -c -O $PROJECT/dplm-repo/eval/deepgo2/data.tar.gz \
     "https://bio2vec.net/data/deepgo/deepgo2/data.tar.gz" \
     && mkdir -p $PROJECT/dplm-repo/eval/deepgo2 \
     && tar -xzf $PROJECT/dplm-repo/eval/deepgo2/data.tar.gz -C $PROJECT/dplm-repo/eval/deepgo2

   # ESM-2 3B cache (5.7 GB, from the local workstation):
   rsync -av ~/.cache/esm_torch_hub meluxina:<NEW_PROJECT>/dplm-repo/eval/esm_torch_hub/

   # the 42K checkpoint from Karolina (2.9 GB — relay via local):
   rsync -av --progress karolina:/scratch/project/eu-26-85/dplm-logs/cond_dplm2_650m_cfpgen_meluxina/checkpoints/step_41999.0-loss_0.67.ckpt eval_ckpts/
   rsync -av --progress eval_ckpts/step_41999.0-loss_0.67.ckpt meluxina:<NEW_PROJECT>/dplm-logs/cond_dplm2_650m_cfpgen_meluxina/checkpoints/
   ```
   (local `eval/interproscan-5.78-109.0/` was lost — install fresh from EBI,
   Step 4b below; do NOT copy the Oct 28-29 `-vN` checkpoint duplicates from
   Karolina — they are the wasted FRESH-cycle re-trainings, see the runbook's
   FRESH warning and the debug plan's post-launch queue)
3. **InterProScan install** (Step 4b): EBI HTTPS download + md5 + extraction +
   java ≥ 11 — the hardened flow lives in
   `scripts/karolina/setup_data.sh` step 4 (env-driven: run it with
   `DPLM_BASE=$PROJECT` on Meluxina and only step 4 matters, or copy the
   wget/md5/extract block manually).
4. **Training campaign resumes from 42K**: place `step_41999.0-loss_0.67.ckpt`
   under the checkpoints dir (transfers above) and submit Step 5 with
   `-- train.ckpt_path=<absolute path to it>` — the LR schedule continues from
   step 42K. A fresh 100K restart is equally valid (the 42K ckpt is a correct
   post-fix model; the choice is wall-time: resume ≈ 25 h, fresh ≈ 43 h on
   1×4-GPU node).

---

## Step 0 — One-time environment prep (login node)

```bash
module load Apptainer

# Writable dirs on PROJECT
mkdir -p $PROJECT/dplm-runs $PROJECT/hf-cache

# wandb — export once per shell (or add to ~/.bashrc)
export WANDB_API_KEY=<your-key>
# If you prefer no online logging: instead `export WANDB_MODE=offline`

# Sanity: check GPU partition access
sinfo -p gpu

# Confirm the paths
echo "HOME=$HOME  PROJECT=$PROJECT"
```

## Step 1 — Pull the Docker image into an Apptainer SIF (login node, ~10-20 min)

```bash
cd $PROJECT
apptainer pull dplm_cond.sif docker://pieris98/dplm:cu121-torch220-cond
ls -lh $PROJECT/dplm_cond.sif   # expect ~57 GB
```

## Step 2 — Clone the repo (login node)

```bash
mkdir -p $PROJECT/dplm-repo && cd $PROJECT/dplm-repo
git clone https://github.com/<your-account>/dplm.git .
git checkout main
```

> ⚠️ From your LOCAL machine first — make sure everything is on GitHub:
> ```bash
> cd ~/dev/phd/dplm
> git status                 # should be clean
> git log --oneline -3       # conditional-run + meluxina commits on top
> git push origin main
> ```

## Step 3 — Quick container sanity check (login node, no GPU)

```bash
cd $PROJECT/dplm-repo

apptainer exec \
  --bind $PROJECT/dplm-repo/src:/workspace/dplm/src \
  --bind $PROJECT/dplm-repo/configs:/workspace/dplm/configs \
  $PROJECT/dplm_cond.sif \
  python -c "
import wandb, torch
from byprot.models.dplm2 import ConditionalDPLM2
from byprot.datamodules.dataset.annotated_protein import AnnotatedProteinDataset
import pyarrow.parquet as pq
t = pq.read_table('/workspace/dplm/data-bin/cfpgen_dplm2_joined/joined_train_safe.parquet', columns=['uniprot_id'])
print('wandb', wandb.__version__)
print('dataset rows:', t.num_rows)   # expect 45696
print('ALL IMPORTS + DATASET OK')
"
```

Expected last lines: `dataset rows: 45696` and `ALL IMPORTS + DATASET OK`.
(The CUDA-not-found / CPU-accelerator warnings are normal on a login node —
compute nodes get GPUs via `--nv`. The `df: ~/.triton/...` lines are
harmless noise.)

---

## Step 4 — Submit the smoke test (the actual validation)

```bash
cd $PROJECT/dplm-repo
export DPLM_SIF=$PROJECT/dplm_cond.sif
export WANDB_API_KEY=<your-key>   # if not already in ~/.bashrc

sbatch scripts/meluxina/cond_dplm2_smoke.sbatch
```

What it does (30 min, 1 node × 4 A100s):
1. GPU visibility inside the container (`nvidia-smi`)
2. Dataset visibility (row-count check)
3. **40 training steps** of 4-GPU DDP bf16 with wandb logging
4. **Conditional generation** (4 sequences, GO label 5) from the smoke ckpt

Watch it:

```bash
squeue -u $USER                                   # job status
tail -f logs/slurm/cond_dplm2_smoke_<JOBID>.out   # live log
```

Note: SLURM's stdout (`logs/slurm/...`) is written by the *host* shell into
the repo checkout; training checkpoints / wandb / generation outputs are
written by the *container* into `$PROJECT/dplm-logs`, `$PROJECT/dplm-wandb`,
`$PROJECT/dplm-gen` respectively (bind-mounted — see reference below).

### Smoke-test pass criteria (in the `.out` file)

| Check | Look for |
|---|---|
| GPUs visible | `nvidia-smi` table listing 4× A100 |
| Dataset | `dataset rows: 45696` and `dataset OK` |
| DDP initialized | no NCCL/RANK errors |
| Training ran | `Validation Info @ ... global step 20` and `step 40`, **finite** val/loss (≈2.5-3.0) |
| wandb | run URL printed; metrics in the dashboard |
| Generation | `Loaded 802 ... keys`, 4 sequences saved, `generation OK` |
| Final line | `SMOKE TEST PASSED — safe to submit the full run` |

If anything fails, the traceback is in the `.out`/`.err` — bring it back and we debug.

---

## Step 5 — Submit the FULL training run

```bash
cd $PROJECT/dplm-repo

# 1 node (4 GPUs), 24h wall time, ~100K steps:
sbatch scripts/meluxina/cond_dplm2_train.sbatch

# OR 2 nodes (8 GPUs) — halved wall time:
sbatch --nodes=2 scripts/meluxina/cond_dplm2_train.sbatch

# OR with overrides:
sbatch scripts/meluxina/cond_dplm2_train.sbatch -- train.lr=1e-4 trainer.max_steps=50000
```

Monitor:

```bash
squeue -u $USER
tail -f logs/slurm/cond_dplm2_<JOBID>.out
# wandb dashboard: https://wandb.ai/<entity>/CondDPLM2_650m
# checkpoints land in: $PROJECT/dplm-logs/<run-name>/checkpoints/

# After ~1 hour — loss should be trending down from ~2.9:
grep "Validation Info" logs/slurm/cond_dplm2_<JOBID>.out | tail -5
```

---

## How the container mounting works (reference)

The sbatches source `scripts/meluxina/common.sh`, which runs:

```
apptainer exec --nv \
  --bind $PROJECT/dplm-repo/src:/workspace/dplm/src \        # fresh code
  --bind $PROJECT/dplm-repo/configs:/workspace/dplm/configs \
  --bind $PROJECT/dplm-repo/scripts:/workspace/dplm/scripts \
  --bind $PROJECT/dplm-repo/train.py:/workspace/dplm/train.py \
  --bind $PROJECT/dplm-repo/generate_conditional_dplm2.py:... \
  --bind $PROJECT/dplm-logs:/workspace/dplm/logs \           # persistent ckpts
  --bind $PROJECT/dplm-wandb:/workspace/dplm/wandb \         # wandb local logs
  --bind $PROJECT/dplm-gen:/workspace/dplm/generation-results \
  --bind $PROJECT/dplm_run_<jobid>/hf:/opt/huggingface \     # writable HF cache
  --bind $PROJECT/dplm_run_<jobid>/tmp:/tmp \
  --pwd /workspace/dplm \
  $PROJECT/dplm_cond.sif \
  python train.py ...
```

- `--nv` exposes the NVIDIA drivers (GPU access).
- **What stays from the image:** compiled `vendor/openfold` (CUDA kernels),
  the 45K dataset, all Python packages, the pretrained model caches.
- **What comes from your repo:** `src/`, `configs/`, `scripts/`, CLI scripts.
- Storage base resolution: `DPLM_BASE` (default `$PROJECT`, falls back to
  `$HOME`). Override with `export DPLM_BASE=...` if needed.

---

## Function-eval pipeline (`eval_pipeline.sbatch`)

One GPU job runs the whole chain: generation (dplm container) → InterProScan
(host, Java) → DeepGO-SE (own sandbox, `--nv`) → scoring (dplm container).
Login nodes disable user namespaces and don't carry modules into batch shells,
so **all of it must run inside an allocation** — the sbatch handles that.

```bash
# obonet for the scorer: image tags built after 2026-11-09 BAKE it — the
# pylibs install below is only needed for the original cu121-torch220-cond tag
# (kept OUT of that image via PYTHONPATH; works with sandbox dirs and SIFs):
python3 -m pip install --target <repo>/eval/pylibs "obonet==1.2.0"

# Full run (generation w=1 for 4 arms + CFG sweep 2/4/8 → IPS → DeepGO-SE → score):
sbatch scripts/meluxina/eval_pipeline.sbatch

# Variants:
RUN_NAME=fn_eval_lora CKPT=logs/.../last.ckpt sbatch --export=ALL scripts/meluxina/eval_pipeline.sbatch
SWEEP="" sbatch --export=ALL scripts/meluxina/eval_pipeline.sbatch      # no CFG sweep
SKIP_GENERATE=1 sbatch --export=ALL scripts/meluxina/eval_pipeline.sbatch  # re-score existing FASTAs only
```

- Every stage **skips existing outputs** — a timed-out job is resumed by
  resubmitting the same command.

Interactive variant (first-time debugging / poking at arms):

```bash
scripts/meluxina/interactive.sh evalsh   # 1 GPU, qos=short, 4 h, HOST shell on the node,
                                         # java + apptainer ready, stage helpers loaded
# inside evalsh (every helper skips finished outputs):
eval_generate eval_runs/fn_eval_v1 logs/cond_dplm2_650m_cfpgen/checkpoints/step_99999.0-loss_1.95.ckpt
for a in ours_cond ours_null vanilla real; do eval_ips eval_runs/fn_eval_v1 $a; eval_dg eval_runs/fn_eval_v1 $a; done
eval_score eval_runs/fn_eval_v1 ours_cond,ours_null,vanilla,real
```

> **Two gotchas encoded here.** (1) Shells are placed on the compute node via
> `srun --pty` — `salloc` alone would run the shell on the *login* node while
> merely holding the allocation (no GPUs there). (2) The dplm container's
> bash is the image's own (ancient 4.4) and inside it there is **no
> apptainer** (containers cannot nest) and **no java/IPS** — eval tools must
> run in the **host** shell of the allocation; the dplm container stays
> one-shot (`run_in_container`) for generation and scoring. The automated
> `eval_pipeline.sbatch` runs the identical sequence headlessly.
- Budget under `qos=short` (6 h): generation is the fast part; **InterProScan
  on our degenerate arms can take ~25 min/arm** (PANTHER stage matches
  thousands of HMMs on low-complexity sequences — slow, not hung). 7 arms +
  sweep fits in ~4–5 h; drop the sweep if in a hurry.
- Required asset layout under the repo checkout (see RESEARCH_STATE.md §4.3):
  `eval/{interproscan-5.78-109.0, deepgo2/data, deepgose_sandbox, esm_torch_hub, go.obo, cfpgen_eval/{test.pkl,go_mapping.pkl,ipr_mapping.pkl}, pylibs/}`.
- Results land in `eval_runs/<RUN_NAME>/results.{json,md}`; `common.sh`
  auto-binds `eval/` (read-only), `eval_runs/` (writable) and adds
  `eval/pylibs` to `PYTHONPATH` when those dirs exist — training jobs are
  unaffected.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: attn_core_inplace_cuda` | You bound the whole repo over `/workspace/dplm` — use `common.sh`'s per-directory binds (or re-run via the sbatch scripts) |
| `ERROR: Apptainer image not found` | `export DPLM_SIF=$PROJECT/dplm_cond.sif` (or do Step 1) |
| Dataset rows = 0 / file not found | The sbatch runs with `--pwd /workspace/dplm` inside the image — the baked-in dataset should be found; if not, check `apptainer exec ... ls /workspace/dplm/data-bin/cfpgen_dplm2_joined/` |
| NCCL errors in DDP | Stale port; `export MASTER_PORT=29501` and resubmit |
| wandb 401/403 | `WANDB_API_KEY` not exported in the submission shell |
| OOM during training | `sbatch ... -- datamodule.max_tokens=3000` |
| Code changes not picked up | `git pull` in `$PROJECT/dplm-repo` |
| Read-only filesystem errors for logs | Expected inside the image; logs/wandb/gen go to the `$PROJECT` binds — submit via the sbatch scripts, which set them up |
| `$PROJECT` quota exceeded | SIF (57G) + HF cache are the big items; `du -sh $PROJECT/*` |
| Eval job: `FATAL: sklearn/obonet unavailable` | Run the login-node one-time `pip install --target eval/pylibs obonet==1.2.0` (see eval section above) |
| Eval job: InterProScan "slow" (>10 min/arm) | Expected on our arms — PANTHER vs low-complexity sequences; watch `hmmscan`/`hmmsearch` processes, they are running |
| Eval job: `apptainer: command not found` in a stage | Only the guarded discovery in `common.sh` runs at source time; the DeepGO-SE stage assumes it on PATH after that — if it still fails, export `APPTAINER_BIN=<easybuild bin dir>` |
| Scorer GO columns missing in `results.md` | Check the `--obo` block didn't skip: `import obonet` must succeed (pylibs install above); check the glob matched the `aatype_preds_*.tsv.gz` files |
