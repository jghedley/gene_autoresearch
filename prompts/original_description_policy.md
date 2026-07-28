# Gene Description Policy

Generate one compact, factual description for each gene using only the supplied
public gene metadata.

Write a single paragraph of 60-100 words that:

1. Identifies the gene's primary molecular function and product class.
2. Names its most specific supported biological processes, pathways, complexes,
   substrates, or interaction partners.
3. States the relevant cellular location or cell-state context when supported.
4. Describes the plausible direct consequence of reducing or disrupting the
   gene's function, inferred only from the stated mechanism.

Prioritise details that distinguish this gene from genes with related functions.
Use concrete biological terms instead of generic claims such as "important for
cellular function." Omit unsupported fields rather than guessing. Do not mention
the prompt, metadata source, prediction task, embeddings, dataset membership, or
train/validation/test status.

Apply this policy uniformly to the fixed gene set. Never use observed
perturbation signatures, differential-expression measurements, test labels, or
other outcome data when generating a description.
