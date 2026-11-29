# Tokenisation and constituency conversion

The distributed [PS-CHILDES-BG files](../PS-CHILDES-BG/) are the final thesis
version. They can be used directly, without installing these tools. The
commands below create new automatic parses; they do not reproduce later manual
checking or replace the released files.

## Install

From the repository root, use Python 3.9 or later in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import classla; classla.download('bg')"
```

The pinned dependencies were checked with Python 3.9.6. The last command
downloads the Bulgarian CLASSLA models. The conversion dependency is bundled
in `third_party/dep_to_const`; no sibling checkout is required. Its MIT licence
and provenance are included there. The tokenizer also uses the included
`conllufiles_sentences_lexicons/bg_lexicon_filtered.txt` word list by default.
BulStem is pinned to the exact published Git revision used in the checked
environment; installation requires Git. Older annotation/dataframe utilities
also use packages such as pandas and Stanza; `requirements.txt` covers the
core tokenisation and constituency-conversion pipeline.

## Convert CDS to morphemic constituency trees

```bash
for corpus in UD-CHILDES-BG_cs_and_cds/*_cds.conllu; do
  python morphemic_constituency_bg.py \
    --source_path "$corpus" \
    --output_path generated/PS-CHILDES-BG \
    --skip-errors \
    --write-kept-conllu
done
```

Each input produces `.txt` trees, `.tokens` yields, retained-source `.conllu`
and a `.skipped.tsv` report. The loop selects only child-directed speech;
the UD directory also contains child-speech files. Outputs go to a separate
`generated/` directory, preserving the final data. Use `--help` on either
`morphemic_constituency_bg.py` or `bg_morphtok.py` for additional options.

## Validate the released files

Validation uses only the Python standard library and does not download models:

```bash
python3 validate_corpus_release.py
```

It checks counts, sentence IDs, metadata, documented exclusions, tree brackets
and token/tree alignment. It is not a new linguistic annotation assessment.
The release manifest records the five retained-input spelling differences
between the PS conversion snapshot and the current UD files.

To rebuild the two downloadable archives after an intentional data or notice
update, run `python3 package_corpus_release.py`. The packager validates the
corpora first, includes attribution/licensing documents, and writes checksums.
