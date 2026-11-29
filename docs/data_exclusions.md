# Data outside the core release

The UD and PS downloads contain only the named CHILDES-derived treebanks.
Book-based training data are separate experimental resources. This update
removes the following book text, mixed-text exports and text-bearing logs
from the current published branch. Available working copies are retained
locally; no Git history is rewritten.

- `conllufiles_sentences_lexicons/bg_childrensbooks_2nd3rdgrade_min2max24.conllu`
- `conllufiles_sentences_lexicons/bg_childrensbooks_2nd3rdgrade_min2max24_morphtok.conllu`
- `conllufiles_sentences_lexicons/bg_childrensbooks_2nd3rdgrade_min2max24_morphtok_sents.txt`
- `conllufiles_sentences_lexicons/bg_lower_utterances.tsv`
- `conllufiles_sentences_lexicons/bg_lower_utterances_shuffled.tsv`
- `conllufiles_sentences_lexicons/bg_yields.txt`
- `conllufiles_sentences_lexicons/bg_yields_morphtok.txt`
- `dfs/bg_childrensbooks_2nd3rdgrade_min2max24.csv`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages_min2__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages_min2__lex-ready_lexicon__pp-0p1__pl-0p1.unparseable_ids.tsv`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages_min3__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages_min4__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `runs_of_mature_grammars_bg/bg_flat_pos_merged_percentages_min5__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `runs_of_mature_grammars_bg/bg_flat_pos_mv_percentages__lex-ready_lexicon__pp-0p1__pl-0p1.stderr`
- `training_grammars/bg_stderr_allcds.txt`
- `training_grammars/bg_stderr_allcds_min2.txt`
- `training_grammars/bg_stderr_mv.txt`

The [29 source links](book_sources.csv) are retained without book text.
The repository does not establish work-specific redistribution permission,
including translation rights. Processing scripts remain available for users
who hold the necessary rights. Local HMM and IO exports are also excluded
from this release because some combine these books with CHILDES.

The tokenizer's existing lexical inventory remains available for reproducible
processing. It is a word list, not book sentences, and is outside the code's
CC0 scope. See [data terms](../LICENSE-DATA).

Older commits can still contain the removed files. Their removal from the
current branch is not a claim that historical distribution has been cleared.
History removal or further rights clearance is a separate follow-up.
