# Agent Instructions

`program.md` is the human-written AutoResearch protocol. Follow it exactly.
`experiment.py` is the fixed validation harness.

Use `configs/autoresearch_replogle_k562_ncbi_v3.yaml` with
`scripts/autoresearch_v3.py`. Every independent experiment must use a new,
distinct workspace, supplied with `--workspace`. Never reuse another
experiment's generated-description, embedding, run, manifest, result, or
leaderboard paths.

Every workspace starts from exactly
`prompts/original_description_policy.md`. The `init` command copies that file
to the workspace `active_policy.md` and creates the immutable
`policies/trial-000.md` snapshot. Never initialize a search from a historical
best policy. Historical policies are optional comparison baselines only and
cannot become the starting incumbent.

Before policy optimization, run the mandatory `baselines` command. It must
rerun and record, in order:

1. gene-name-only using `configs/baseline_gene_name.yaml`;
2. gene-name + NCBI/HGNC using
   `configs/baseline_ncbi_replogle_hgnc.yaml`; and
3. unchanged generated-policy `trial-000` using the canonical snapshot.

All three baselines must archive descriptions, embeddings, metrics, hashes,
runtime manifests, run summaries, cache records, and ledger rows inside the new
workspace. The two non-policy rows use `NA` for `policy_file`.
`trial-000` records its exact canonical snapshot and is the initial accepted
policy. Candidate trial 1 is forbidden until all three rows exist.

Before `init`, set `autoresearch_v3.candidate_budget` in the main config to the
required number of candidate trials; it must be an integer of at least 3 and
defaults to 20 when omitted. The initialized workspace manifest freezes that
budget. Never change the budget of an initialized workspace; use a new config
condition, workspace, and freshly evaluated required baselines instead.

After the baselines, run exactly the configured candidate budget with one global
incumbent and one active policy. During the loop, the only scientific file the
agent may edit is the workspace `active_policy.md`. Write the immutable Plan
before editing it. The runner archives each exact candidate policy, generated
descriptions, embeddings, diagnostics, runtime provenance, cache information,
Outcome, and append-only result row.

`results_detailed.tsv` is the append-only experiment-state ledger and retains
all paths, hashes, provenance, cache data, and parent/candidate fields.
`results.tsv` is the compact human-facing view containing only `commit`,
`primary_score`, `corr_top20`, `corr_top50`, `corr_top100`, `mae`, `status`, and
`description`; it is regenerated from the detailed ledger and archived run
artifacts. The detailed results ledger and policy hashes are the experiment
state. Git is not an experiment state machine: do not make per-candidate
commits and never use
`git reset`, `git checkout`, repo-wide restoration, or commands that affect
unrelated work. Start each candidate from the current global-best snapshot so
accepted improvements accumulate. After a discarded or crashed candidate,
restore only `active_policy.md` from the best accepted snapshot.

The goal is to maximise validation `primary_score` by improving a reusable,
general biological description policy. Generate descriptions uniformly using
only supplied public metadata. Never use perturbation signatures, differential
expression, validation/test labels, individual validation-gene outcomes,
dataset-output information, or final-test evaluation. Omit unsupported claims.
Keep a candidate if and only if its validation `primary_score` strictly
exceeds the incumbent score.

Every candidate Plan must specify one coherent hypothesis and one move type:

- `local`: change exactly one representation dimension while preserving the
  overall structure;
- `multi_axis`: change two or three related dimensions that jointly implement
  one representation hypothesis; or
- `structural`: write a complete coherent policy from the fixed scientific and
  safety constraints without preserving incumbent wording or format.

Do not reduce multi-axis proposals to unrelated clause additions. Structural
rewrites may change length, ordering, selection, consequence requirements,
mechanistic emphasis, and prose organization together. Preserve accepted
principles semantically and only when relevant. Keep the policy concise and
avoid accumulated exceptions.

The controller requires a multi-axis move by trial 2 and a structural move by
trial 3 unless each occurred earlier. After three consecutive discarded
candidates, require `multi_axis`; after five or more, require `structural`.
A kept candidate resets the failure count. Do not submit more than two failed
formulations from one required hypothesis-family ID. A structural near-miss may
receive one second, independently worded formulation.

Each Plan records candidate ID, move type, current global-best parent snapshot,
coherent hypothesis, representation dimensions, intended description-level
effect, main risk, hypothesis-family ID, and formulation ID. Each Outcome
records score and decision, whether the intended text change occurred, what was
learned for the next proposal, and the current consecutive-failure count.

Read prior Plans, Outcomes, aggregate diagnostics, and scores before selecting
the next hypothesis, but do not inspect perturbation outcomes or per-validation-
gene performance. Diagnostics are explanatory only; validation
`primary_score` remains the selection objective.

Once baseline execution begins, do not modify configs, controller, harness,
metadata/resolver, dataset/splits, wrapper, generation, embedding, predictor,
evaluation, or scoring code. Metadata or wrapper ablations require a separate
condition and workspace. Runtime-critical hashes, not repository cleanliness,
define the frozen experiment.
