# UD-CHILDES-BG and PS-CHILDES-BG

Two Bulgarian child-language treebanks, with annotation, morphemic tokenisation and dependency-to-constituency conversion tools. Both derive from the longitudinal [CHILDES Bulgarian LabLing corpus](https://talkbank.org/childes/access/Slavic/Bulgarian/LabLing.html).

[Thesis snapshot: 29 November 2026](https://github.com/milamarcheva/UD-CHILDES-BG/tree/thesis-2026-11-29).

## Get UD-CHILDES-BG

**[Download UD-CHILDES-BG ZIP](downloads/UD-CHILDES-BG.zip?raw=true)** · [Browse the data](UD-CHILDES-BG_cs_and_cds/) · [Format and contents](UD-CHILDES-BG_cs_and_cds/README.md)

Manually corrected Universal Dependencies analyses: **4,336 utterances**, comprising **2,481 child-directed speech (CDS)** and **1,855 child speech (CS)** utterances. Ten UTF-8 CoNLL-U files cover five children. The existing data directory and sentence identifiers are unchanged.

## Get PS-CHILDES-BG

**[Download PS-CHILDES-BG ZIP](downloads/PS-CHILDES-BG.zip?raw=true)** · [Browse the data](PS-CHILDES-BG/) · [Format and contents](PS-CHILDES-BG/README.md)

**2,434 morphemically tokenised constituency trees** of Bulgarian CDS, derived from the corrected UD annotations. The treebank combines automatic conversion with manual checking of approximately 15%, as described in the thesis. Each child has aligned tree, token and retained-source CoNLL-U files, plus a report of excluded inputs.

`PS-CHILDES-BG/` is the final thesis dataset. Earlier conversion outputs, including `morphemic_constituency_structured/`, are retained as development material and should not be substituted for this release.

## Related data

The **350-utterance Bulgarian functional category induction (FCI) evaluation set** and its labels are available in [unsupervised-modeling-cds](https://github.com/milamarcheva/unsupervised-modeling-cds/tree/main/sample-data/bg_categoryinduction_gold).

The core downloads above contain CHILDES-derived data only. Book-based extensions are not part of these two corpora; see [data terms](LICENSE-DATA) before reusing any other data or historical files. [Excluded experimental files and source links](docs/data_exclusions.md).

## Tools and reproducibility

- `bg_morphtok.py`: Bulgarian morphemic tokenisation from UD analyses.
- `morphemic_constituency_bg.py`: linguistically augmented dependency-to-constituency conversion and morphemic tree construction.
- [Conversion instructions](docs/conversion.md): dependencies and commands for a new output directory.
- [Annotation and parser evaluation](docs/annotation_workflow.md): the original annotation workflow and evaluation commands.

No software installation is needed to use the downloads. To check the unpacked repository with Python 3.9 or later:

```bash
python3 validate_corpus_release.py
```

## Citation and licensing

Please cite the relevant UD-CHILDES-BG or PS-CHILDES-BG publication and the source LabLing/CHILDES corpus. [BibTeX and references](docs/citations.md).

Code and data have separate terms: [licence scope](LICENSE), [code](LICENSE-CODE), [data](LICENSE-DATA), and [source and contributor notices](NOTICE.md). Data are not covered by the code's CC0 dedication. Source-specific restrictions and the outstanding LabLing permission clarification are documented in `LICENSE-DATA`.
