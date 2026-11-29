# UD-CHILDES-BG

The manually corrected dependency treebank contains 4,336 utterances: 2,481 child-directed speech (CDS) and 1,855 child speech (CS).

## Files and use

There are ten UTF-8 CoNLL-U files: `{ALE,BOG,ELI,SIM,TEF}_{cds,cs}.conllu`. Sentences are separated by blank lines. Comments retain `sent_id` identifiers (`UTT_...`), age, participant role and source text. Token rows use the ten CoNLL-U columns.

[Download the corpus ZIP](../downloads/UD-CHILDES-BG.zip?raw=true), or use the `.conllu` files in this directory directly. A CoNLL-U reader such as `pyconll` can read them; no parser or tokeniser needs to be run again.

Utterance-level metadata are in [`dfs/LabLing_stratified_with_manual_with_ids.csv`](../dfs/LabLing_stratified_with_manual_with_ids.csv). Match rows by utterance ID rather than row order. This original metadata file has two additional entries absent from the treebank: `UTT_020174` is marked invalid and `UTT_024525` has no usable tokens. The distributed corpus count is 4,336.

## Annotation and citation

The corrected layers include lemma, UPOS, morphological features, dependency head and dependency relation. See the [annotation workflow](../docs/annotation_workflow.md) and [citations](../docs/citations.md).

This is derived from the longitudinal Bulgarian LabLing corpus on CHILDES. Read the [data terms](../LICENSE-DATA) and [attribution and source notices](../NOTICE.md); the repository's code licence does not license the source transcripts.
