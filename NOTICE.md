# Sources and attribution

## Bulgarian CHILDES source and modifications

The source is the longitudinal section of the **CHILDES Bulgarian LabLing
Corpus**, contributed by **Velka Popova and Dimitar Popov**, Laboratory of
Applied Linguistics, Konstantin Preslavsky University of Shumen:
[corpus description](https://talkbank.org/childes/access/Slavic/Bulgarian/LabLing.html),
[DOI: 10.21415/PHWH-J834](https://doi.org/10.21415/PHWH-J834).

UD-CHILDES-BG adds transcript normalisation, automatic Universal Dependencies
analysis and manual correction of selected utterances. PS-CHILDES-BG converts
selected projective child-directed utterances to constituency trees and adds
Bulgarian-specific structure and morphemic segmentation. These are modified
resources, not unaltered LabLing transcripts or an endorsement by the source
contributors. Corpus text retains its source rights.

The UD annotation team credited in the project is Mila Marcheva-Nash,
Yasena Chantova, Tsvetina Kirilova, Ivelina Pavlova, Tsvetelina Stefanova,
Yoana Vasileva and Weiwei Sun. PS-CHILDES-BG is credited to Mila Marcheva-Nash
and Weiwei Sun. See the [citations](docs/citations.md) for the
resource references.

Also cite MacWhinney, B. (2000), *The CHILDES Project: Tools for Analyzing Talk*,
3rd edition, Lawrence Erlbaum Associates, and acknowledge CHILDES support
from **NICHD HD082736**, as requested by
[TalkBank's citation guidance](https://talkbank.org/0share/citation.html).

## LabLing permission history

The [contributor form dated 17 August 2020](https://talkbank.org/childes/permissions/Slavic/Bulgarian/LabLing.pdf)
records permission-on-request and password protection for transcripts and
media, and describes four longitudinal children. The current corpus page
describes five and provides browsing/download links. No superseding
corpus-specific permission is recorded in this repository. This discrepancy
needs clarification before treating the full derived-text release as cleared;
the historical form alone does not establish today's access conditions.

The [current general rules](https://talkbank.org/0share/rules.html) name
CC BY-NC-SA 4.0 while their licence hyperlink still targets 3.0. Preserve the
terms supplied with the source version used. See [LICENSE-DATA](LICENSE-DATA)
for the distinction between the source licence and permitted adaptations.
The separate restriction on redistributing audio/video is not a blanket ban
on sharing CC-licensed text derivatives. Participant confidentiality remains
relevant independently of copyright.

## Third-party software

The dependency-to-constituency converter in `third_party/dep_to_const` is
derived from [Shunsuke Kando's dep-to-const](https://github.com/gifdog97/dep-to-const).
Its accompanying MIT licence, copyright notice and provenance apply instead
of the project's CC0 dedication. Other installed libraries and models retain
their own licences; the project dedication does not relicense them.

BulStem (Momchil Hardalov) is installed from the source revision pinned in
`requirements.txt`, under its Apache 2.0 licence:
[source and licence](https://github.com/milamarcheva/bulstem-py/tree/b24a182352977b61df7bff2f0998de046bbaa48f).

The tokenizer's word lists in `conllufiles_sentences_lexicons/` are data
resources, not CC0 software. The retained default `bg_lexicon_filtered.txt`
is a lexical inventory, not a distribution of book sentences; its presence
does not grant rights over the source works.

## Children's-literature extension

Some local experiments combine LabLing with children's books obtained through
[Chitanka](https://chitanka.info/collections/school). This extension is separate
from the two core treebanks. Chitanka's
[rights explanation](https://wiki.chitanka.info/За_Моята_библиотека)
distinguishes specifically licensed works from material whose rights remain
with authors, translators or others. Permission to use the site is not recorded
here as a blanket right to redistribute or relicense every book. Book text and
mixed text-bearing outputs require work-specific rights evidence before a
public data release; source links and processing code do not imply such a grant.

The core corpus ZIP files exclude book-based and mixed experimental outputs.
Removing such files from the current branch does not erase their copies in
older Git history. This release does not certify that historical copies have
been cleared for redistribution.

Source notices reviewed on 29 November 2026.
