# PS-CHILDES-BG

The final thesis treebank contains 2,434 Bulgarian child-directed utterances with morphemically tokenised constituency trees: ALE 421, BOG 146, ELI 693, SIM 784 and TEF 390. It combines automatic conversion from manually corrected UD annotations with manual checking of approximately 15%, as described in the thesis and confirmed by the author for this version.

[Download the corpus ZIP](../downloads/PS-CHILDES-BG.zip?raw=true), or download the individual files here.

## Files and alignment

For each child, `{child}_cds` has four files:

- `.txt`: one bracketed constituency tree per line, in PTB-style notation.
- `.tokens`: the corresponding morphemic token sequence, one sentence per line.
- `.conllu`: retained source UD sentences. The nth sentence block corresponds to the nth tree and token line. Its `sent_id` is the stable source identifier. These are the dependency analyses retained by the conversion run, not dependencies over the new morphemic tokens. Five sentences retain `ю` → `йу` spellings from that conversion snapshot; join to the current UD corpus by `sent_id`, not by exact text.
- `.skipped.tsv`: original sentence index, source ID and conversion error for inputs excluded from this release.

The tree leaves match the `.tokens` lines exactly. Keep line order when pairing files; use the retained CoNLL-U IDs when joining to source metadata.

## Source and coverage

The source is the 2,481 CDS utterances in [UD-CHILDES-BG](../UD-CHILDES-BG_cs_and_cds/). Forty-seven inputs were excluded during conversion: 29 nonprojective cases, 15 root-nonprojective cases and 3 preterminal/analysis-alignment errors. Together, the retained and skipped IDs account for all source CDS sentences.

These files are unchanged copies of the author's final local `ps_childes_bg_cds_regenerated` data. Older conversion directories are development outputs and are not the final PS-CHILDES-BG release. Regenerating parses from code is not a replacement for the final manually checked files.

## Tools, citation and terms

See [conversion instructions](../docs/conversion.md), [citations](../docs/citations.md), [data terms](../LICENSE-DATA) and [source/annotation credits](../NOTICE.md). PTB-style tree notation here does not mean these sentences come from the Penn Treebank; the source is Bulgarian CHILDES.
