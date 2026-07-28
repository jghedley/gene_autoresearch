# Gene Prompt AutoResearch

A reproducible AutoResearch loop for improving a general gene-description policy. The fixed pipeline turns public gene metadata into descriptions, embeds those descriptions, predicts held-out perturbation responses, and keeps a candidate policy only when its validation `primary_score` strictly improves.

This public package contains the Replogle K562 NCBI/HGNC v3 condition. It deliberately excludes downloaded datasets, model weights, generated descriptions and embeddings, historical searches, and validation artifacts.

## How the loop works

```text
canonical policy
    -> three required baselines
    -> agent proposes one policy-level hypothesis
    -> immutable Plan is written
    -> active_policy.md is edited
    -> descriptions, embeddings, and validation score are generated
    -> keep only a strict score improvement
    -> repeat for the frozen candidate budget
```

The Python controller evaluates one candidate at a time. A coding/research agent supplies the scientific proposal by following [`AGENTS.md`](AGENTS.md) and [`program.md`](program.md), writing the Plan, and editing only the workspace's `active_policy.md` during the search.

## Requirements

- Linux, Git, and [uv](https://docs.astral.sh/uv/)
- Python 3.10 or newer (Python 3.12 is selected in `.python-version`)
- Enough disk space for the approximately 2.9 GB perturbation dataset and model caches
- An NVIDIA CUDA GPU for the configured embedding model
- An OpenAI-compatible Chat Completions server for description generation

The fixed embedding model is [`nvidia/llama-embed-nemotron-8b`](https://huggingface.co/nvidia/llama-embed-nemotron-8b), pinned by revision in the main config. Its weights are roughly 15 GB before runtime overhead. The example 27B description model is substantially larger. Two GPUs are convenient: one for the generation server and one for embeddings. A smaller OpenAI-compatible description model can be used, but that is a different experimental condition and should use a new config and workspace.

## 1. Install the environment

From the repository root:

```bash
uv sync --extra data --extra dev
```

This installs the package, H5AD support, and the test dependencies. Model weights are downloaded by their respective tools on first use.

## 2. Prepare the public data and metadata

```bash
uv run python scripts/prepare_replogle_k562.py \
  --ncbi-email you@example.org
```

The email is optional but recommended for NCBI E-utilities requests. The command:

1. downloads the filtered Replogle K562 essential-gene release from Harvard Dataverse;
2. downloads the current [HGNC complete-set TSV](https://hgnc.genenames.org/download/);
3. derives the dataset gene list and HGNC alias/previous-symbol candidates; and
4. downloads NCBI Gene ESummary metadata with checkpoint/resume support.

It creates the exact paths used by the checked-in configs:

```text
data/raw/replogle_k562/perturb_processed.h5ad
data/metadata/hgnc_complete_set.txt
raw/gene_summaries/ncbi_hgnc_expanded/replogle_k562/gene_to_ncbi_summary.json
```

These inputs are intentionally ignored by Git. The helper is resumable. Do not use `--force-dataset` or `--force-hgnc` unless you intentionally want to replace an existing input before starting a new experimental condition.

## 3. Start a description-generation server

Any local server implementing the OpenAI Chat Completions API can be used. The checked-in config expects:

```text
base URL: http://127.0.0.1:8000/v1
API key:  local
model ID: gene-describer
```

For example, in a separate vLLM environment and terminal:

```bash
uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python vllm

CUDA_VISIBLE_DEVICES=1 .venv-vllm/bin/vllm serve Qwen/Qwen3.5-27B \
  --served-model-name gene-describer \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --host 127.0.0.1 \
  --port 8000 \
  --api-key local \
  --dtype bfloat16 \
  --max-model-len 8192
```

Choose flags that fit your hardware. If you change the model, wrapper, generation settings, metadata, embedding settings, predictor, split, or scoring code, treat the result as a new condition with a new config and workspace.

## 4. Configure the search before initialization

Open [`configs/autoresearch_replogle_k562_ncbi_v3.yaml`](configs/autoresearch_replogle_k562_ncbi_v3.yaml) and set:

```yaml
autoresearch_v3:
  candidate_budget: 20
```

The value must be an integer of at least 3. It is frozen into the workspace manifest by `init`; never change it for an initialized workspace.

The config embeds on `cuda:0`. Adjust `embedding_device` before initialization if needed. Once baseline execution begins, the config and all runtime-critical files are frozen for that workspace.

## 5. Initialize a unique workspace

Every independent experiment must use a new, never-reused path:

```bash
export AUTORESEARCH_WORKSPACE="workspaces/$(date -u +%Y%m%dT%H%M%SZ)-replogle-k562"

uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace "$AUTORESEARCH_WORKSPACE" \
  init
```

`init` does not generate descriptions or run validation. It copies the canonical [`prompts/original_description_policy.md`](prompts/original_description_policy.md) into the workspace, creates immutable `trial-000`, initializes the append-only ledgers, and freezes hashes and the candidate budget.

## 6. Run the mandatory baselines

Keep the generation server running, then use the embedding GPU for the controller:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace "$AUTORESEARCH_WORKSPACE" \
  baselines
```

This reruns and archives, in order:

1. gene name only;
2. gene name plus raw NCBI/HGNC metadata; and
3. generated-policy `trial-000` from the canonical policy.

Candidate 1 is blocked until all three rows exist. Baseline execution can resume a valid prefix after interruption.

Inspect state at any time without running an experiment:

```bash
uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace "$AUTORESEARCH_WORKSPACE" \
  status
```

## 7. Evaluate candidates

Before editing the policy, read `status`, the best policy snapshot, earlier Plans and Outcomes, aggregate diagnostics, and scores. Never inspect per-validation-gene performance or perturbation outcomes when designing descriptions.

Create the immutable Plan first at, for example, `$AUTORESEARCH_WORKSPACE/iterations/candidate-001-plan.yaml`:

```yaml
candidate_id: candidate-001
move_type: local
current_best_parent_snapshot: workspaces/EXPERIMENT_ID/policies/trial-000.md
coherent_hypothesis: More selective mechanism wording will improve gene distinction.
representation_dimensions:
  - mechanistic specificity
intended_description_effect: Replace broad functional wording with direct mechanisms.
main_risk: Useful process-level context may be omitted.
hypothesis_family_id: mechanism-selection
formulation_id: a
```

Copy the exact `Best snapshot` path reported by `status` into `current_best_parent_snapshot`. Then edit only:

```text
$AUTORESEARCH_WORKSPACE/active_policy.md
```

Evaluate it:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace "$AUTORESEARCH_WORKSPACE" \
  evaluate-candidate \
  --plan "$AUTORESEARCH_WORKSPACE/iterations/candidate-001-plan.yaml" \
  --policy "$AUTORESEARCH_WORKSPACE/active_policy.md"
```

The controller archives the exact candidate and all run artifacts, writes its Outcome and ledger row, keeps it only on a strict validation improvement, and restores `active_policy.md` to the global best. Run `status` before every next Plan. Complete exactly the configured candidate budget.

### Move schedule

- `local`: change exactly one representation dimension.
- `multi_axis`: change two or three related dimensions implementing one hypothesis.
- `structural`: write a complete coherent policy from the fixed scientific and safety constraints.

A multi-axis move is required by candidate 2 and a structural move by candidate 3 unless each occurred earlier. Three consecutive discards require `multi_axis`; five or more require `structural`. See [`program.md`](program.md) for all formulation caps, state rules, and research boundaries.

## Using a coding agent

Start the agent from this repository root and give it a terminal goal such as:

```text
Follow AGENTS.md and program.md exactly. Run one new Replogle K562 NCBI v3
AutoResearch experiment in a unique workspace for the configured candidate
budget. Prepare every immutable Plan before editing active_policy.md, run all
required baselines, and do not use outcome data to write descriptions.
```

The checked-in `AGENTS.md` is deliberately strict. Git is not the experiment state machine: do not make per-candidate commits, and never use repository-wide reset or checkout commands to restore a candidate.

## Outputs

Each workspace owns all of its state:

```text
active_policy.md
policies/
iterations/
results_detailed.tsv
results.tsv
generated/
embeddings/
runs/
manifests/
diagnostics/
cache/
harness_results.csv
workspace_manifest.json
```

`results_detailed.tsv`, immutable policy snapshots, and hashes are authoritative. `results.tsv` is a compact regenerated view.

## Validation

Run the focused unit suite:

```bash
uv run --extra data --extra dev pytest -q
```

A lightweight controller smoke test that does not need the dataset, models, or generation server is:

```bash
uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace workspaces/smoke-init \
  init

uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace workspaces/smoke-init \
  status
```

Use a fresh workspace for the real experiment; do not reuse `workspaces/smoke-init`.

## Repository layout

```text
AGENTS.md                         agent-facing invariants
program.md                        full human-written protocol
experiment.py                     fixed single-experiment harness
configs/                          fixed v3 and baseline conditions
prompts/original_description_policy.md
scripts/autoresearch_v3.py        workspace controller
scripts/prepare_replogle_k562.py  public-input preparation
src/gene_prompt_autoresearch/     generation, embedding, evaluation, provenance
tests/                            focused unit tests
```

## Publishing to GitHub

Review the files and choose a software license before publishing. No license is selected in this folder because that legal choice belongs to the repository owner. Then:

```bash
git init
git add .
git status
git commit -m "Initial public AutoResearch release"
git branch -M main
git remote add origin git@github.com:YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

Do not add downloaded inputs, model weights, workspaces, or historical result artifacts; `.gitignore` excludes them by default.

## Data, model, and scientific-use notes

- The download helper records the Harvard Dataverse source identifier used by the original project.
- HGNC and NCBI metadata are public upstream resources that can change; every run hashes its exact local inputs.
- Model weights have their own licenses and terms. Review the license for both the embedding and generation models you choose.
- The included score is validation-only. Do not optimize on final-test results, validation-gene identities, individual gene outcomes, differential expression, or perturbation signatures.
- This is research software, not clinical software.
