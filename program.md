# AutoResearch Program

The goal is to maximise validation `primary_score` by improving a general,
reusable gene-description generation policy. Every independent experiment has a
new workspace, the same canonical starting policy, three freshly evaluated
baselines, and exactly the candidate budget declared before initialization.

## Experiment Sequence

For every new workspace:

1. copy `prompts/original_description_policy.md` to the workspace active policy;
2. snapshot that unchanged policy as `policies/trial-000.md`;
3. rerun the gene-name-only baseline;
4. rerun the gene-name + NCBI/HGNC baseline;
5. rerun generated-policy `trial-000` from the canonical snapshot;
6. use `trial-000` as the initial accepted incumbent;
7. run exactly the configured candidate budget from the current best accepted
   policy; and
8. restore only the active policy from the best snapshot after rejection/crash.

Historical best policies must never replace the canonical starting policy. They
may be evaluated as optional comparison baselines, but cannot become the initial
incumbent or bypass the required three-baseline sequence.

## Candidate Budget

Set `autoresearch_v3.candidate_budget` in the main config before `init`. The
budget must be an integer of at least 3 so the early multi-axis and structural
deadlines remain enforceable. If omitted, it defaults to 20 for backward
compatibility.

Initialization records the exact budget in `workspace_manifest.json`. The
budget is immutable once the workspace is initialized: changing it requires a
new config condition and a new workspace, including freshly evaluated required
baselines. Never extend, shorten, or reinterpret a completed or in-progress
workspace by editing its config or manifest.

## Research Boundary

Generate descriptions uniformly across genes using only supplied public gene
metadata. Omit unsupported biological claims. Never use observed perturbation
signatures, differential expression, validation/test labels, individual
validation-gene outcomes, dataset-output information, or final-test results to
write or interpret descriptions. Optimize the general policy, never individual
gene descriptions. Validation `primary_score` is the only keep/discard
objective.

The Replogle K562 NCBI-only definition is:

- main config: `configs/autoresearch_replogle_k562_ncbi_v3.yaml`;
- canonical policy: `prompts/original_description_policy.md`;
- gene-name baseline config: `configs/baseline_gene_name.yaml`;
- gene-name + NCBI/HGNC config:
  `configs/baseline_ncbi_replogle_hgnc.yaml`;
- metadata: current NCBI Gene ESummary/HGNC source;
- wrapper: current fixed `multi-source-v1` wrapper; and
- validation split: sorted 9-fold KFold with seed 0.

Do not modify historical result directories. Metadata or wrapper ablations are
separate conditions in separate workspaces.

## Workspace Isolation

Every independent experiment must pass a new path with `--workspace`. That
workspace owns its:

- `active_policy.md`;
- `policies/`, `iterations/`, `results_detailed.tsv`, and `results.tsv`;
- `generated/` and `embeddings/`;
- `runs/`, `manifests/`, `diagnostics/`, and `cache/`; and
- `harness_results.csv` leaderboard.

Never point two independent experiments at the same workspace. The runner
redirects the historical output paths from both baseline configs into the
selected workspace, so their original description, embedding, run, and
leaderboard files are not overwritten.

## Initialization

The `init` command performs no generation, embedding, or evaluation. It:

1. verifies the canonical policy and both required baseline configs;
2. creates the workspace directories, append-only detailed ledger, and compact
   results view;
3. copies the canonical policy to `active_policy.md`;
4. writes the immutable `policies/trial-000.md` snapshot; and
5. records config, canonical-policy, baseline-config, and workspace hashes in
   `workspace_manifest.json`.

The canonical source and `trial-000` snapshot hashes must match. If the
workspace manifest conflicts with the current config, canonical policy, baseline
configs, or workspace path, stop rather than mutating the old experiment.

## Required Baselines

Run `baselines` before candidate trial 1. It executes and records these exact
runs in order:

1. `baseline-gene-name-only` from `configs/baseline_gene_name.yaml`;
2. `baseline-gene-name-ncbi-hgnc` from
   `configs/baseline_ncbi_replogle_hgnc.yaml`; and
3. generated-policy `trial-000` from the unchanged canonical policy using the
   main v3 config.

The runner verifies that the two external baseline configs match the main
dataset, data directory, predictor, fold count, seed, and embedding model. It
uses their declared scientific conditions while overriding only workspace-local
artifact/provenance paths, the explicit split identifier, runtime archiving, and
the experiment-condition identifier.

Every baseline row and archive must include:

- description path and SHA-256;
- embedding path and SHA-256;
- validation `primary_score`;
- aggregate metrics and score files;
- run ID and immutable run summary;
- runtime manifest path and hash;
- condition hash;
- cache record path and cache-hit values; and
- baseline config path.

The two non-policy baselines must write `NA` to both `policy_file` and
`policy_hash`. Generated-policy `trial-000` records its exact canonical
snapshot and hash with status `accepted`. Non-policy scores are comparison
references only and never participate in incumbent selection.

The baseline command may resume a valid prefix after an interrupted run. It must
not run after candidate search begins, reorder baseline rows, duplicate a
completed baseline, or enable trial 1 until all three required rows exist.

## Frozen Runtime And Provenance

Once baseline execution begins, freeze the config, harness, controller,
metadata/resolver, prompt wrapper, generation, embedding, predictor, evaluation,
scoring, dataset, and splits. The repository need not be clean;
runtime-critical hashes define the condition.

Every baseline and candidate run archives an immutable runtime manifest and
effective config, policy when applicable, run summary, score, aggregate metrics,
and cache record. Manifests record and hash:

- source config and all effective parameters;
- metadata files and HGNC resolver;
- wrapper, generation client, and metadata-loading code;
- exact policy where applicable;
- embedding, dataset-loading, predictor, evaluation, and scoring code;
- dataset file and fold/split identifiers;
- concrete generation model identity returned by the server;
- generation seed, concurrency, temperature, maximum tokens, retries,
  checkpoints, and chat-template/extra-body settings;
- embedding model/revision, batching, sequence length, precision, normalization,
  device, and ordering;
- Python, package lock, PyTorch, CUDA, and GPU information; and
- Git HEAD plus runtime-critical working-tree hashes.

Generation cache keys include model identity, request seed, wrapper/code hashes,
metadata/resolver hashes, policy hash, and chat-template settings.
Embedding/evaluation cache keys include their code, settings, dataset, split,
and upstream artifact hashes.

## State And Restoration

The append-only `results_detailed.tsv`, immutable policy snapshots, and hashes
are authoritative. `results.tsv` is a derived, human-facing table with only
`commit`, `primary_score`, `corr_top20`, `corr_top50`, `corr_top100`, `mae`,
`status`, and `description`. The runner rebuilds it from the detailed ledger and
archived metrics/manifests after every append. Existing workspaces whose
`results.tsv` still contains the old detailed schema are migrated losslessly to
`results_detailed.tsv` before the compact view is written. Git commits and
repository-wide restoration are forbidden as trial state. Never use
`git reset`, `git checkout`, or commands that can
alter unrelated experiments.

After the required baselines, `trial-000` is the global best. Start every
candidate from the current best accepted snapshot. A kept candidate becomes the
new global best and remains active, so improvements accumulate. A discarded or
crashed candidate restores only `active_policy.md` from the global-best
snapshot and verifies its hash.

Archive without overwriting candidate policies, Plans, Outcomes, descriptions,
embeddings, diagnostics, manifests, run summaries, metrics, score files, cache
records, and detailed result rows. Both result tables contain exactly three
baseline rows and exactly the configured number of candidate rows after a
completed loop; the detailed table remains the source of experiment state.

## Candidate Moves

Each candidate tests one coherent biological representation hypothesis using
one of three move types.

### Local

Change exactly one representation dimension while preserving overall policy
structure, such as length, disease/phenotype filtering, conditional
localization, or consequence wording.

### Multi-Axis

Change two or three related dimensions together because they implement one
representation hypothesis. Explain their connection. Do not disguise unrelated
edits as a multi-axis move.

### Structural

Write a complete policy from the fixed scientific and safety constraints. It
may change sentence structure, length, ordering, consequence requirements,
mechanism/pathway emphasis, discriminative selection, and prose form. It need
not preserve incumbent wording, numbering, or required-content lists.

Preserve accepted principles semantically, not syntactically, and only when
relevant. Do not append clauses merely to preserve motifs. Keep policies
concise, coherent, and free of accumulated exceptions.

## Adaptive Proposal Schedule

- A `multi_axis` move must occur by trial 2 unless already tested.
- A `structural` move must occur by trial 3 unless already tested.
- After three consecutive discarded candidates, require `multi_axis`.
- After five or more consecutive discarded candidates, require `structural`.
- A kept candidate resets the failure count.
- Do not test more than two failed formulations of one hypothesis family.
- A structural near-miss may receive one independently worded second
  formulation.

A large candidate starts directly from the global best and does not require
accepted intermediate edits.

## Iteration Procedure

Before changing `active_policy.md`:

1. inspect the global-best snapshot, prior Plans, Outcomes, diagnostics, scores,
   and next-move directive;
2. write an immutable Plan containing candidate ID, move type, current
   global-best parent snapshot, coherent hypothesis, changed representation
   dimensions, intended description effect, main risk, hypothesis-family ID,
   and formulation ID;
3. confirm the active policy is based on the current best, then implement the
   candidate; and
4. run `evaluate-candidate`.

The runner validates the baseline gate, parent hash, Plan, schedule, candidate
budget, and formulation cap before evaluation. It then snapshots the candidate,
generates descriptions, embeds/evaluates, computes diagnostics, and applies:

```text
keep iff candidate_primary_score > incumbent_primary_score
```

Equal scores are discarded. The immutable Outcome records candidate and parent
scores, delta, decision, whether the intended text change occurred, what was
learned, failure count, and diagnostics path. Crashes count toward the configured
candidate budget but do not increment the scientific failure count.

## Diagnostics

For every candidate versus its accepted parent, compute outcome-blind aggregate
diagnostics without perturbation outcomes or per-validation-gene performance:

- word and sentence counts;
- vocabulary diversity and TF-IDF corpus homogeneity;
- mechanism/entity, complex/partner, pathway, localization, alias, disease,
  broad phenotype, and loss/reduction-consequence frequencies;
- same-gene embedding displacement;
- top-1 neighbor stability and top-10 neighbor Jaccard;
- mean pairwise cosine, global variance, effective rank, and spectral shares.

Diagnostics verify and interpret the intended representation change; they never
replace validation `primary_score`.

## Commands

Choose a new workspace path, then initialize without running an experiment:

```bash
uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace prompts/replogle_k562_ncbi_experiments/EXPERIMENT_ID init
```

With the generation server available, run all three required baselines:

```bash
uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace prompts/replogle_k562_ncbi_experiments/EXPERIMENT_ID baselines
```

For each candidate, write its Plan under the selected workspace, edit that
workspace's `active_policy.md`, then run:

```bash
uv run python scripts/autoresearch_v3.py \
  --config configs/autoresearch_replogle_k562_ncbi_v3.yaml \
  --workspace prompts/replogle_k562_ncbi_experiments/EXPERIMENT_ID \
  evaluate-candidate \
  --plan prompts/replogle_k562_ncbi_experiments/EXPERIMENT_ID/iterations/CANDIDATE-plan.yaml \
  --policy prompts/replogle_k562_ncbi_experiments/EXPERIMENT_ID/active_policy.md
```

Use `status` with the same config and workspace to inspect baseline completion,
the incumbent, candidate count, failure count, and required next move without
running an experiment.
