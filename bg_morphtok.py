from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_BULSTEM_REPO = SCRIPT_DIR.parent / "bulstem-py"
DEFAULT_LEXICON_PATH = (
    SCRIPT_DIR / "conllufiles_sentences_lexicons" / "bg_lexicon_filtered.txt"
)

LEXICON_RE = re.compile(r"^\s*[^ ]+\s+[^ ]+\s+([A-Z]+)\s+-->\s+(.+?)\s*$")
CYRILLIC_WORD_RE = re.compile(r"^[А-Яа-яЁёЍѝ]+(?:-[А-Яа-яЁёЍѝ]+)*$")
VOWELS = set("аеиоуъюяАЕИОУЪЮЯ")
HYPHEN_PREFIX_RE = re.compile(r"^(по-|най-)([А-Яа-яЁёЍѝ]+(?:-[А-Яа-яЁёЍѝ]+)*)$")
CYRILLIC_CHAR_RE = re.compile(r"[А-Яа-яЁёЍѝ]")

NO_SEGMENT_UPOS = {
    "ADP",
    "ADV",
    "CCONJ",
    "INTJ",
    "PART",
    "PUNCT",
    "SCONJ",
    "SYM",
    "X",
}
ARTICLE_SUFFIXES = ("ите", "ото", "ата", "ият", "ия", "ът", "ят", "та", "то", "те", "а", "я")
REDUCED_ARTICLE_SUFFIXES = ("та", "то", "те")
UNSPLITTABLE_MORPHEME_TOKENS = {"дето"}
ADJ_ENDING_SUFFIXES = ("а", "я", "о", "е", "и")
PLURAL_NOUN_SUFFIXES = ("ове", "та", "и", "е")
COUNT_NOUN_SUFFIXES = ("а", "я")
ARTICLE_POS = {"ADJ", "DET", "NOUN", "PRON"}
VERB_POS = {"VERB", "AUX"}
NOMINAL_POS = {"ADJ", "NOUN", "PROPN", "NUM"}
LEMMA_BASE_UPOS = {"PROPN", "NOUN", "ADJ", "NUM"}
NOMINAL_NUMBER_UPOS = {"ADJ", "DET", "NOUN", "NUM", "PRON", "PROPN"}
IRREGULAR_NOUN_PLURALS = {
    # These plurals use a suppletive or stem-changing plural base. Treat the
    # plural surface as the lexical noun base so definite forms split only the
    # article, e.g. деца + та rather than дет + цата or дърве + тата.
    "брат": {"братя"},
    "дете": {"деца"},
    "дърво": {"дървета"},
    "око": {"очи"},
    "ръка": {"ръце"},
    "ухо": {"уши"},
    "цвете": {"цветя"},
    "човек": {"хора"},
}
CYRILLIC_CONFUSABLE_TRANSLATION = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "x": "х",
        "y": "у",
    }
)
HMM_OUTPUT_COLUMNS = [
    "datasource",
    "orig",
    "low_nonpunct",
    "simple_length",
    "nominal_number",
    "nominal_definiteness",
    "present_verbal_person_number",
    "inferential_mood",
    "past_tense",
    "future_particle",
    "prepositions",
    "tokenised_morphStem",
    "tokenised_morphLemma",
]
HMM_FLAG_COLUMNS = [
    "nominal_number",
    "nominal_definiteness",
    "present_verbal_person_number",
    "inferential_mood",
    "past_tense",
    "future_particle",
    "prepositions",
]
HMM_PREPOSITIONS = {"на", "за"}
LABLING_HMM_TEXT_COLUMNS = (
    "Manually_corrected",
    "UtterancesCyrillicCleanedNormalised",
    "UtterancesCyrillicCleaned",
    "UtterancesCyrillic",
)
BOOKS_HMM_TEXT_COLUMNS = ("MainSentencised", "Utt")
HMM_PLURAL_NOUN_SUFFIXES = ("ове", "та", "и", "е", "а", "я")
INFERENTIAL_SUFFIXES = {
    "л",
    "ла",
    "ло",
    "ли",
    "ал",
    "ала",
    "ало",
    "али",
    "ел",
    "ела",
    "ело",
    "ели",
    "ил",
    "ила",
    "ило",
    "или",
    "ял",
    "яла",
    "яло",
    "яли",
}
PRESENT_PERSON_NUMBER_SUFFIXES = {
    "м",
    "ш",
    "е",
    "и",
    "ем",
    "им",
    "ме",
    "те",
    "ете",
    "ите",
    "ат",
    "ят",
    "т",
}


@dataclass(frozen=True)
class TokenAnalysis:
    text: str
    lemma: str
    upos: str
    feats: dict[str, str]


@dataclass
class ConlluSentence:
    sent_id: str | None
    text: str | None
    metadata: dict[str, str]
    analyses: list[TokenAnalysis]
    forms: list[str]


def is_conllu_word_id(token_id: str) -> bool:
    return "-" not in token_id and "." not in token_id


def parse_conllu_metadata_line(line: str) -> tuple[str, str] | None:
    if not line.startswith("#"):
        return None
    content = line[1:].strip()
    if "=" not in content:
        return None
    key, value = content.split("=", 1)
    return key.strip(), value.strip()


class PosLexicon:
    def __init__(self, by_pos: dict[str, set[str]] | None = None):
        self._by_pos = by_pos or {}

    @classmethod
    def from_file(cls, path: Path | None) -> "PosLexicon":
        if path is None or not path.is_file():
            return cls()

        by_pos: dict[str, set[str]] = {}
        with path.open("r", encoding="utf-8") as infile:
            for raw_line in infile:
                match = LEXICON_RE.match(raw_line.rstrip("\n"))
                if not match:
                    continue

                pos, word = match.groups()
                by_pos.setdefault(pos, set()).add(word.lower())

        return cls(by_pos)

    def contains(self, upos: str, word: str) -> bool:
        return word.lower() in self._by_pos.get(upos, set())

    def is_available(self) -> bool:
        return bool(self._by_pos)


def parse_feats(feats_str: str | None) -> dict[str, str]:
    if not feats_str or feats_str == "_":
        return {}

    feats: dict[str, str] = {}
    for part in feats_str.split("|"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        # A few handwritten test rows use the shortened plural value `Plu`;
        # normalize it so the segmentation rules do not depend on that typo.
        if key == "Number" and value == "Plu":
            value = "Plur"
        feats[key] = value
    return feats


def normalize(text: str) -> str:
    lowered = text.lower()
    # Some manually edited CSV rows mix Latin lookalikes into otherwise
    # Bulgarian strings (for example Latin `o` inside `малко`). Normalize
    # those confusables so comparisons stay script-stable.
    if CYRILLIC_CHAR_RE.search(lowered):
        return lowered.translate(CYRILLIC_CONFUSABLE_TRANSLATION)
    return lowered


def should_keep_unsplit(analysis: TokenAnalysis) -> bool:
    return normalize(analysis.text) in UNSPLITTABLE_MORPHEME_TOKENS


def low_nonpunct(text: str) -> str:
    lowered = text.lower()
    without_punct = "".join(
        char if char.isalnum() or char.isspace() else " "
        for char in lowered
    )
    return re.sub(r"\s+", " ", without_punct).strip()


def simple_length(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def lemma_core(text: str) -> str:
    if not text or text == "_":
        return ""
    if "-(" in text:
        return text.split("-(", 1)[0]
    return text


def strip_prefix_if_present(text: str, prefix: str) -> str:
    if text.lower().startswith(prefix):
        return text[len(prefix) :]
    return text


def is_cyrillic_word(text: str) -> bool:
    return bool(CYRILLIC_WORD_RE.fullmatch(text))


def has_vowel(text: str) -> bool:
    return any(char in VOWELS for char in text)


def is_titlecase_token(text: str) -> bool:
    return bool(text) and text[0].isupper()


def is_lemma_form(analysis: TokenAnalysis) -> bool:
    lemma = analysis.lemma or analysis.text
    return normalize(analysis.text) == normalize(lemma)


def is_definite_propn(analysis: TokenAnalysis) -> bool:
    return analysis.upos == "PROPN" and analysis.feats.get("Definite") == "Def"


def is_definite_num(analysis: TokenAnalysis) -> bool:
    return analysis.upos == "NUM" and analysis.feats.get("Definite") == "Def"


def is_definite_exception_token(analysis: TokenAnalysis) -> bool:
    return is_definite_propn(analysis) or is_definite_num(analysis)


def split_hyphen_prefix(text: str) -> tuple[str, str] | None:
    match = HYPHEN_PREFIX_RE.fullmatch(text)
    if not match:
        return None
    return match.group(1), match.group(2)


def import_bulstemmer():
    import_error = None

    try:
        from bulstem.stem import BulStemmer

        return BulStemmer
    except ImportError as exc:
        import_error = exc

    if LOCAL_BULSTEM_REPO.is_dir():
        local_repo = str(LOCAL_BULSTEM_REPO)
        if local_repo not in sys.path:
            sys.path.insert(0, local_repo)

        try:
            from bulstem.stem import BulStemmer

            return BulStemmer
        except ImportError as exc:
            import_error = exc

    raise ImportError(
        "Could not import 'bulstem'. Install it in the active environment or keep "
        f"the local checkout at {LOCAL_BULSTEM_REPO} available."
    ) from import_error


def build_stemmer(rules: str, min_freq: int, left_context: int):
    BulStemmer = import_bulstemmer()
    return BulStemmer.from_file(
        rules,
        min_freq=min_freq,
        left_context=left_context,
    )


def import_classla():
    try:
        import classla

        return classla
    except ImportError as exc:
        raise ImportError(
            "Could not import 'classla'. Install it first with `pip install classla`, "
            "then download the Bulgarian models with `classla.download('bg')`."
        ) from exc


def build_pipeline(
    download_models: bool = False,
    use_gpu: bool = False,
    tokenize_pretokenized: bool = False,
):
    classla = import_classla()
    if download_models:
        classla.download("bg")

    try:
        return classla.Pipeline(
            "bg",
            processors="tokenize,pos,lemma",
            use_gpu=use_gpu,
            tokenize_pretokenized=tokenize_pretokenized,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize the CLASSLA Bulgarian pipeline. Make sure "
            "`classla.download('bg')` has been run for the same environment."
        ) from exc


def analyses_from_doc(doc) -> list[TokenAnalysis]:
    analyses: list[TokenAnalysis] = []

    for sentence in getattr(doc, "sentences", []):
        for word in getattr(sentence, "words", []):
            text = getattr(word, "text", "") or ""
            lemma = getattr(word, "lemma", "") or text
            upos = getattr(word, "upos", "") or "X"
            feats = parse_feats(getattr(word, "feats", None))
            analyses.append(TokenAnalysis(text=text, lemma=lemma, upos=upos, feats=feats))

    return analyses


def conllu_sentences_from_lines(lines: Iterable[str]) -> list[ConlluSentence]:
    sentences: list[ConlluSentence] = []
    metadata: dict[str, str] = {}
    analyses: list[TokenAnalysis] = []
    forms: list[str] = []

    def flush_sentence():
        nonlocal metadata, analyses, forms
        if not analyses:
            metadata = {}
            forms = []
            return
        sentences.append(
            ConlluSentence(
                sent_id=metadata.get("sent_id"),
                text=metadata.get("text"),
                metadata=dict(metadata),
                analyses=analyses,
                forms=forms,
            )
        )
        metadata = {}
        analyses = []
        forms = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if not line:
            flush_sentence()
            continue
        if line.startswith("#"):
            parsed = parse_conllu_metadata_line(line)
            if parsed is not None:
                key, value = parsed
                metadata[key] = value
            continue

        columns = line.split("\t")
        if len(columns) != 10:
            continue

        token_id, form, lemma, upos, _xpos, feats, _head, _deprel, _deps, _misc = columns
        if not is_conllu_word_id(token_id):
            continue

        analyses.append(
            TokenAnalysis(
                text=form or "",
                lemma=(lemma if lemma and lemma != "_" else form) or "",
                upos=upos or "X",
                feats=parse_feats(feats),
            )
        )
        forms.append(form or "")

    flush_sentence()
    return sentences


def analyses_from_conllu_lines(lines: Iterable[str]) -> list[list[TokenAnalysis]]:
    return [sentence.analyses for sentence in conllu_sentences_from_lines(lines)]


def lexical_base_ok(
    analysis: TokenAnalysis,
    base: str,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> bool:
    base_lower = normalize(base)
    lemma_lower = normalize(analysis.lemma or analysis.text)

    if base_lower == lemma_lower:
        return True
    if is_irregular_plural_base(analysis, base):
        return True
    if base_lower == bulstem_stem:
        return True
    if lexicon.contains(analysis.upos, base_lower):
        return True

    # DT/PRON forms are often absent from the local lexicon; allow them if the
    # base still looks like a real Bulgarian word.
    if analysis.upos in {"DET", "PRON"} and has_vowel(base) and len(base) >= 2:
        return True

    return False


def looks_like_reduced_definite_form(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
) -> bool:
    if analysis.upos not in {"ADJ", "DET", "PRON"}:
        return False

    surface = analysis.text
    surface_lower = normalize(surface)

    for suffix in REDUCED_ARTICLE_SUFFIXES:
        if not surface_lower.endswith(suffix):
            continue

        base = surface[: len(surface) - len(suffix)]
        if len(base) < 2 or not has_vowel(base):
            continue
        if lexicon.contains(analysis.upos, base):
            return True

    return False


def split_article_suffix(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> tuple[str, str] | None:
    explicit_definite = analysis.feats.get("Definite") == "Def"
    reduced_definite = looks_like_reduced_definite_form(analysis, lexicon)

    if not explicit_definite and not reduced_definite:
        return None

    if analysis.upos not in ARTICLE_POS and not (
        analysis.upos == "VERB" and analysis.feats.get("VerbForm") == "Part"
    ) and not is_definite_exception_token(analysis):
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    candidates: list[tuple[int, int, str, str]] = []

    for suffix in ARTICLE_SUFFIXES:
        if not surface_lower.endswith(suffix):
            continue
        if not explicit_definite and suffix not in REDUCED_ARTICLE_SUFFIXES:
            continue

        base = surface[: len(surface) - len(suffix)]
        if len(base) < 2 or not has_vowel(base):
            continue
        if not lexical_base_ok(analysis, base, lexicon, bulstem_stem):
            continue

        score = 0
        base_lower = normalize(base)
        lemma_lower = normalize(analysis.lemma or analysis.text)
        if base_lower == lemma_lower:
            score = 3
        elif base_lower == bulstem_stem:
            score = 2
        elif lexicon.contains(analysis.upos, base):
            score = 1
        elif analysis.upos in {"DET", "PRON"} and has_vowel(base):
            score = 1

        if score <= 0:
            continue
        candidates.append((score, len(suffix), base, surface[-len(suffix) :]))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, base, suffix = candidates[0]
    return base, suffix


def article_suffix_candidates(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
) -> list[tuple[str, str]]:
    explicit_definite = analysis.feats.get("Definite") == "Def"
    reduced_definite = looks_like_reduced_definite_form(analysis, lexicon)

    if not explicit_definite and not reduced_definite:
        return []

    if analysis.upos not in ARTICLE_POS and not (
        analysis.upos == "VERB" and analysis.feats.get("VerbForm") == "Part"
    ) and not is_definite_exception_token(analysis):
        return []

    surface = analysis.text
    surface_lower = normalize(surface)
    candidates: list[tuple[str, str]] = []

    for suffix in ARTICLE_SUFFIXES:
        if not surface_lower.endswith(suffix):
            continue
        if not explicit_definite and suffix not in REDUCED_ARTICLE_SUFFIXES:
            continue

        base = surface[: len(surface) - len(suffix)]
        if len(base) < 2 or not has_vowel(base):
            continue
        candidates.append((base, surface[-len(suffix) :]))

    return candidates


def split_adjectival_ending(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> tuple[str, str] | None:
    if analysis.upos != "ADJ":
        return None
    if analysis.feats.get("Definite") == "Def":
        return None
    if is_titlecase_token(analysis.text):
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    number = analysis.feats.get("Number")
    if number != "Plur":
        return None

    suffix = "и"
    if surface_lower.endswith(suffix):
        base = surface[: len(surface) - len(suffix)]
        if len(base) >= 2 and has_vowel(base) and lexical_base_ok(analysis, base, lexicon, bulstem_stem):
            return base, surface[-len(suffix) :]

    return None


def split_plural_det_pron_ending(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> tuple[str, str] | None:
    if analysis.upos not in {"DET", "PRON"}:
        return None
    if analysis.feats.get("Definite") == "Def":
        return None
    if analysis.feats.get("Number") != "Plur":
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    suffix = "и"
    if not surface_lower.endswith(suffix):
        return None

    base = surface[: len(surface) - len(suffix)]
    if len(base) < 2 or not has_vowel(base):
        return None
    if not lexical_base_ok(analysis, base, lexicon, bulstem_stem):
        return None

    return base, surface[-len(suffix) :]


def noun_base_score(
    analysis: TokenAnalysis,
    base: str,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> int:
    base_lower = normalize(base)
    lemma_lower = normalize(analysis.lemma or analysis.text)

    if base_lower == lemma_lower:
        return 3
    if is_irregular_plural_base(analysis, base):
        return 3
    if base_lower == bulstem_stem:
        return 2
    if lexicon.contains("NOUN", base):
        return 1
    return 0


def split_plural_noun(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> tuple[str, str] | None:
    if analysis.upos != "NOUN":
        return None
    number = analysis.feats.get("Number")
    if number not in {"Plur", "Count"}:
        return None
    if analysis.feats.get("Definite") == "Def":
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    if is_irregular_plural_base(analysis, surface):
        return None
    candidates: list[tuple[int, int, str, str]] = []
    suffixes = COUNT_NOUN_SUFFIXES if number == "Count" else PLURAL_NOUN_SUFFIXES

    # Count forms like шанс-а should only be split when the morphology marks
    # them as Number=Count; the same surface suffix can also be a definite
    # article under Definite=Def and is handled by the article rule above.
    for suffix in suffixes:
        if not surface_lower.endswith(suffix):
            continue

        base = surface[: len(surface) - len(suffix)]
        if len(base) < 2 or not has_vowel(base):
            continue

        score = noun_base_score(analysis, base, bulstem_stem, lexicon)
        if score <= 0:
            continue

        candidates.append((score, len(suffix), base, surface[-len(suffix) :]))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, base, suffix = candidates[0]
    return base, suffix


def nominal_candidate_score(
    analysis: TokenAnalysis,
    base: str,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> int:
    base_lower = normalize(base)
    lemma_lower = normalize(analysis.lemma or analysis.text)

    if base_lower == lemma_lower:
        return 3
    if is_irregular_plural_base(analysis, base):
        return 3
    if base_lower == bulstem_stem:
        return 2
    if lexicon.contains(analysis.upos, base):
        return 1
    if analysis.upos in {"PROPN", "NUM"} and len(base) >= 2 and has_vowel(base):
        return 1
    return 0


def is_irregular_plural_base(analysis: TokenAnalysis, base: str) -> bool:
    if analysis.upos != "NOUN":
        return False
    if analysis.feats.get("Number") != "Plur":
        return False
    lemma_lower = normalize(analysis.lemma or analysis.text)
    return normalize(base) in IRREGULAR_NOUN_PLURALS.get(lemma_lower, set())


def strip_definite_feat(feats: dict[str, str]) -> dict[str, str]:
    remaining = dict(feats)
    remaining.pop("Definite", None)
    return remaining


def nominal_surface_form_ok(analysis: TokenAnalysis) -> bool:
    surface = analysis.text
    if len(surface) < 2 or not has_vowel(surface):
        return False

    if analysis.upos == "ADJ":
        number = analysis.feats.get("Number")
        gender = analysis.feats.get("Gender")
        surface_lower = normalize(surface)
        if number == "Plur":
            return surface_lower.endswith("и")
        if gender == "Fem":
            return surface_lower.endswith(("а", "я"))
        if gender == "Neut":
            return surface_lower.endswith(("о", "е"))
        return True

    if analysis.upos == "NOUN":
        number = analysis.feats.get("Number")
        if number == "Plur":
            surface_lower = normalize(surface)
            return surface_lower.endswith(PLURAL_NOUN_SUFFIXES)
        if number == "Count":
            surface_lower = normalize(surface)
            return surface_lower.endswith(COUNT_NOUN_SUFFIXES)
        return True

    if analysis.upos in {"PROPN", "NUM"}:
        return True

    return False


PRESENT_CONJUGATION_THEME = {
    "first": "е",
    "second": "и",
    "third": "",
}
PAST_FINITE_SUFFIXES = {"х", "ха", "хме", "хте", "ше"}


def lemma_present_stem_candidates(analysis: TokenAnalysis) -> set[str]:
    """Return plausible present-tense verb stems derived from the lemma.

    Bulgarian verb lemmas are normally the 1sg present form. For 1st/2nd
    conjugation this usually ends in -а/-я (чета, говоря), while many 3rd
    conjugation lemmas end in -м (искам, стрелям). These candidates let us
    validate splits such as говор + и + ш even though the lexical lemma is
    говоря, not говори.
    """
    lemma = normalize(analysis.lemma or analysis.text)
    candidates: set[str] = set()
    if len(lemma) >= 3 and lemma.endswith(("а", "я", "м")):
        candidates.add(lemma[:-1])
    return {
        candidate
        for candidate in candidates
        if len(candidate) >= 2 and has_vowel(candidate)
    }


def infer_present_conjugation(analysis: TokenAnalysis) -> str | None:
    """Infer Bulgarian present conjugation class from lemma/form evidence."""
    feats = analysis.feats
    if not (feats.get("VerbForm") == "Fin" and feats.get("Tense") == "Pres"):
        return None

    surface = normalize(analysis.text)
    lemma = normalize(analysis.lemma or analysis.text)
    person = feats.get("Person")
    number = feats.get("Number")

    if lemma.endswith("м"):
        return "third"

    if person == "3" and number == "Sing":
        if surface.endswith("е"):
            return "first"
        if surface.endswith("и"):
            return "second"
        if surface.endswith(("а", "я")):
            return "third"

    if number == "Sing" and person == "2":
        if surface.endswith("еш"):
            return "first"
        if surface.endswith("иш"):
            return "second"
    if number == "Plur" and person == "1":
        if surface.endswith("ем"):
            return "first"
        if surface.endswith("им"):
            return "second"
        if surface.endswith("ме"):
            return "third"
    if number == "Plur" and person == "2":
        if surface.endswith("ете"):
            return "first"
        if surface.endswith("ите"):
            return "second"
        if surface.endswith("те"):
            return "third"

    return None


def verb_stem_candidate_ok(
    analysis: TokenAnalysis,
    base: str,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> bool:
    base_lower = normalize(base)
    if len(base_lower) < 2 or not has_vowel(base_lower):
        return False
    if base_lower in lemma_present_stem_candidates(analysis):
        return True
    if base_lower == bulstem_stem:
        return True
    if lexicon.contains("VERB", base_lower):
        return True
    return (
        analysis.feats.get("VerbForm") == "Fin"
        and analysis.feats.get("Tense") == "Pres"
    )


def split_present_verb_by_conjugation(
    analysis: TokenAnalysis,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> list[str] | None:
    """Split finite present verbs with conjugation-aware present endings."""
    if analysis.upos not in VERB_POS:
        return None
    feats = analysis.feats
    if not (feats.get("VerbForm") == "Fin" and feats.get("Tense") == "Pres"):
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    person = feats.get("Person")
    number = feats.get("Number")
    conj = infer_present_conjugation(analysis)

    if (person, number) == ("3", "Plur"):
        if conj == "third":
            if not surface_lower.endswith("т"):
                return None
            base = surface[:-1]
            if not verb_stem_candidate_ok(analysis, base, bulstem_stem, lexicon):
                return None
            return [base, surface[-1:]]

        for tail in ("ят", "ат"):
            if not surface_lower.endswith(tail):
                continue
            base = surface[: -len(tail)]
            if verb_stem_candidate_ok(analysis, base, bulstem_stem, lexicon):
                return [base, surface[-len(tail) :]]
        return None

    if conj not in {"first", "second"}:
        return None

    theme = PRESENT_CONJUGATION_THEME[conj]
    ending_by_slot = {
        ("2", "Sing"): "ш",
        ("3", "Sing"): "",
        ("1", "Plur"): "м",
        ("2", "Plur"): "те",
    }
    ending = ending_by_slot.get((person, number))
    if ending is None:
        return None
    tail = theme + ending
    if not surface_lower.endswith(tail):
        return None
    base = surface[: len(surface) - len(tail)]
    if not verb_stem_candidate_ok(analysis, base, bulstem_stem, lexicon):
        return None
    return [base, surface[-len(tail) :]]


def allowed_verb_suffixes(analysis: TokenAnalysis) -> set[str]:
    feats = analysis.feats
    suffixes: set[str] = set()
    verb_form = feats.get("VerbForm")
    person = feats.get("Person")
    number = feats.get("Number")
    mood = feats.get("Mood")
    tense = feats.get("Tense")

    if verb_form == "Fin":
        if person == "1" and number == "Sing" and tense == "Pres":
            suffixes.add("м")
        if person == "2" and number == "Sing":
            suffixes.update({"ш", "и"})
        if person == "1" and number == "Plur":
            suffixes.update({"ме", "ем", "им"})
        if person == "2" and number == "Plur":
            suffixes.update({"те", "ете", "ите"})
        if person == "3" and number == "Plur":
            suffixes.update({"ат", "ят", "т"})
        if tense in {"Past", "Imp"} or mood == "Ind":
            suffixes.update({"х", "ха", "хме", "хте", "ше"})
        if tense == "Past":
            suffixes.add("и")
        if mood == "Imp":
            suffixes.update({"й", "йте", "и"})

    if verb_form == "Part":
        suffixes.update(
            {
                "л",
                "ла",
                "ло",
                "ли",
                "ал",
                "ала",
                "ало",
                "али",
                "ел",
                "ела",
                "ело",
                "ели",
                "ил",
                "ила",
                "ило",
                "или",
                "ял",
                "яла",
                "яло",
                "яли",
            }
        )

    if verb_form == "Ger":
        suffixes.add("йки")

    return suffixes


def is_past_finite_analysis(analysis: TokenAnalysis) -> bool:
    return (
        analysis.feats.get("VerbForm") == "Fin"
        and analysis.feats.get("Tense") in {"Past", "Imp"}
    )


def looks_like_past_finite_base(base: str) -> bool:
    base_lower = normalize(base)
    if len(base_lower) < 2 or not has_vowel(base_lower):
        return False
    return base_lower.endswith(tuple(VOWELS))


def verb_base_score(
    analysis: TokenAnalysis,
    base: str,
    bulstem_stem: str,
    lexicon: PosLexicon,
    suffix: str | None = None,
) -> int:
    base_lower = normalize(base)
    lemma_lower = normalize(analysis.lemma or analysis.text)

    if base_lower == lemma_lower:
        return 3
    if base_lower == bulstem_stem:
        return 2
    if lexicon.contains("VERB", base):
        return 1
    if (
        suffix in PAST_FINITE_SUFFIXES
        and is_past_finite_analysis(analysis)
        and looks_like_past_finite_base(base)
    ):
        return 1
    return 0


def split_verb_suffix(
    analysis: TokenAnalysis,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> tuple[str, str] | None:
    if analysis.upos not in VERB_POS:
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    if bulstem_stem == surface_lower and normalize(analysis.lemma or analysis.text) == surface_lower:
        return None

    candidates: list[tuple[int, int, str, str]] = []
    for suffix in sorted(allowed_verb_suffixes(analysis), key=len, reverse=True):
        if not surface_lower.endswith(suffix):
            continue

        base = surface[: len(surface) - len(suffix)]
        if len(base) < 2 or not has_vowel(base):
            continue

        score = verb_base_score(analysis, base, bulstem_stem, lexicon, suffix)
        if score <= 0:
            continue

        candidates.append((score, len(suffix), base, surface[-len(suffix) :]))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, base, suffix = candidates[0]
    return base, suffix


def replace_base_with_lemma(
    analysis: TokenAnalysis,
    split_parts: tuple[str, str],
    base_form: str,
) -> list[str]:
    return replace_first_segment_with_lemma(analysis, list(split_parts), base_form)


def replace_first_segment_with_lemma(
    analysis: TokenAnalysis,
    segments: list[str],
    base_form: str,
) -> list[str]:
    # Keep the existing surface-derived stem by default. In lemma mode, only
    # nominal/adjectival segmentations swap the leftmost lexical base for the
    # analysis lemma; verbs continue to keep the stem-like base.
    if len(segments) < 2:
        return segments
    if base_form not in {"lemma", "lemma-nominalonly"}:
        return segments
    if analysis.upos not in LEMMA_BASE_UPOS:
        return segments

    lemma = analysis.lemma or analysis.text
    if not lemma or lemma == "_":
        return segments

    return [lemma, *segments[1:]]


def surface_stem(stemmer, text: str) -> str:
    bulstem_stem = normalize(stemmer.stem(text))
    if bulstem_stem:
        return bulstem_stem
    return normalize(text)


def segment_nominal_parts(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
    separate_morphemes: bool,
) -> list[str] | None:
    if analysis.upos not in NOMINAL_POS and analysis.upos not in {"DET", "PRON"}:
        return None

    bulstem_stem = surface_stem(stemmer, analysis.text)

    layered_article = split_article_layers(
        analysis,
        stemmer,
        lexicon,
        base_form,
        bulstem_stem,
    )
    if layered_article is not None:
        if separate_morphemes:
            return layered_article
        return [layered_article[0], "".join(layered_article[1:])]

    article_split = split_article_suffix(analysis, lexicon, bulstem_stem)
    if article_split is not None:
        return replace_base_with_lemma(analysis, article_split, base_form)

    plural_noun_split = split_plural_noun(analysis, lexicon, bulstem_stem)
    if plural_noun_split is not None:
        return replace_base_with_lemma(analysis, plural_noun_split, base_form)

    adjectival_split = split_adjectival_ending(analysis, lexicon, bulstem_stem)
    if adjectival_split is not None:
        return replace_base_with_lemma(analysis, adjectival_split, base_form)

    return None


def split_article_layers(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
    bulstem_stem: str,
) -> list[str] | None:
    # In separate-morphemes mode, prefer article splits that expose an
    # additional nominal suffix layer, e.g. хубав + и + те over хубав + ите.
    best_parts: list[str] | None = None
    best_rank: tuple[int, int, int, int] | None = None

    for base, suffix in article_suffix_candidates(analysis, lexicon):
        residual_analysis = TokenAnalysis(
            text=base,
            lemma=analysis.lemma,
            upos=analysis.upos,
            feats=strip_definite_feat(analysis.feats),
        )
        residual_parts = split_residual_nominal_parts(
            residual_analysis,
            stemmer,
            lexicon,
            base_form,
        )

        if len(residual_parts) == 1:
            candidate_score = nominal_candidate_score(
                analysis, base, lexicon, bulstem_stem)
            if candidate_score <= 0 and not nominal_surface_form_ok(residual_analysis):
                continue
        else:
            candidate_score = nominal_candidate_score(
                analysis, base, lexicon, bulstem_stem)

        # Prefer analyses that expose more suffix layers, and for nominal and
        # adjectival forms prefer a residual base that still looks like a valid
        # standalone surface form such as клета/голяма/широко over a flatter
        # split like клет + ата or широк + ото.
        surface_bonus = 1 if nominal_surface_form_ok(residual_analysis) else 0
        rank = (len(residual_parts), surface_bonus, candidate_score, -len(suffix))
        candidate_parts = [*residual_parts, suffix]
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_parts = candidate_parts

    if best_parts is None:
        return None
    return replace_first_segment_with_lemma(analysis, best_parts, base_form)


def split_residual_nominal_parts(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
) -> list[str]:
    bulstem_stem = surface_stem(stemmer, analysis.text)

    plural_noun_split = split_plural_noun(analysis, lexicon, bulstem_stem)
    if plural_noun_split is not None:
        return replace_base_with_lemma(analysis, plural_noun_split, base_form)

    adjectival_split = split_adjectival_ending(analysis, lexicon, bulstem_stem)
    if adjectival_split is not None:
        return replace_base_with_lemma(analysis, adjectival_split, base_form)

    # Definite plural DET/PRON forms such as моите are split in two stages:
    # first моите -> мои + те, then residual мои -> мо + и.
    det_pron_plural_split = split_plural_det_pron_ending(
        analysis, lexicon, bulstem_stem
    )
    if det_pron_plural_split is not None:
        return replace_base_with_lemma(analysis, det_pron_plural_split, base_form)

    return [analysis.text]


def is_nominal_participle_like(analysis: TokenAnalysis) -> bool:
    return (
        analysis.upos == "VERB"
        and analysis.feats.get("VerbForm") == "Part"
        and analysis.feats.get("Voice") != "Act"
    )


def has_nominal_number_feature(analysis: TokenAnalysis) -> bool:
    number = analysis.feats.get("Number")
    if number not in {"Plur", "Count", "Ptan"}:
        return False
    return analysis.upos in NOMINAL_NUMBER_UPOS or is_nominal_participle_like(analysis)


def has_nominal_definiteness_feature(analysis: TokenAnalysis) -> bool:
    return analysis.feats.get("Definite") == "Def"


def is_present_verbal_person_number_analysis(analysis: TokenAnalysis) -> bool:
    return (
        analysis.upos in VERB_POS
        and analysis.feats.get("VerbForm") == "Fin"
        and analysis.feats.get("Tense") == "Pres"
        and analysis.feats.get("Person") is not None
        and analysis.feats.get("Number") is not None
    )


def is_inferential_analysis(analysis: TokenAnalysis) -> bool:
    return (
        analysis.upos in VERB_POS
        and analysis.feats.get("VerbForm") == "Part"
        and analysis.feats.get("Tense") == "Past"
        and analysis.feats.get("Voice") == "Act"
    )


def is_past_tense_analysis_hmm(analysis: TokenAnalysis) -> bool:
    return (
        analysis.upos in VERB_POS
        and analysis.feats.get("VerbForm") == "Fin"
        and analysis.feats.get("Tense") in {"Past", "Imp"}
    )


def is_future_particle(analysis: TokenAnalysis) -> bool:
    if normalize(analysis.text) != "ще":
        return False
    lemma = normalize(lemma_core(analysis.lemma or analysis.text))
    return analysis.upos in {"AUX", "PART", "VERB"} or lemma in {"ще", "ща"}


def is_hmm_preposition(analysis: TokenAnalysis) -> bool:
    return normalize(analysis.text) in HMM_PREPOSITIONS


def hmm_lexical_base(
    analysis: TokenAnalysis,
    stemmer,
    base_form: str,
) -> str:
    if base_form == "lemma":
        lemma = analysis.lemma or analysis.text
        if lemma and lemma != "_":
            return lemma
    return surface_stem(stemmer, analysis.text)


def replace_hmm_base_with_lemma(
    analysis: TokenAnalysis,
    segments: list[str],
    base_form: str,
) -> list[str]:
    if base_form != "lemma" or len(segments) < 2:
        return segments
    lemma = analysis.lemma or analysis.text
    if not lemma or lemma == "_":
        return segments
    return [lemma, *segments[1:]]


def lemma_absorbs_hmm_split(
    analysis: TokenAnalysis,
    segments: list[str] | tuple[str, ...],
    base_form: str,
) -> bool:
    if base_form != "lemma" or len(segments) < 2:
        return False
    lemma = normalize(analysis.lemma or analysis.text)
    if not lemma:
        return False
    return lemma == normalize("".join(segments))


def split_nominal_number_hmm(
    analysis: TokenAnalysis,
    lexicon: PosLexicon,
    bulstem_stem: str,
) -> tuple[str, str] | None:
    if not has_nominal_number_feature(analysis):
        return None
    if analysis.feats.get("Definite") == "Def":
        return None

    if analysis.upos == "NOUN":
        number = analysis.feats.get("Number")
        surface = analysis.text
        surface_lower = normalize(surface)
        if is_irregular_plural_base(analysis, surface):
            return None

        suffixes = COUNT_NOUN_SUFFIXES if number == "Count" else HMM_PLURAL_NOUN_SUFFIXES
        candidates: list[tuple[int, int, str, str]] = []
        for suffix in suffixes:
            if not surface_lower.endswith(suffix):
                continue
            base = surface[: len(surface) - len(suffix)]
            if len(base) < 2 or not has_vowel(base):
                continue
            score = noun_base_score(analysis, base, bulstem_stem, lexicon)
            if score <= 0:
                continue
            candidates.append((score, len(suffix), base, surface[-len(suffix) :]))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        _, _, base, suffix = candidates[0]
        return base, suffix

    adjectival_split = split_adjectival_ending(analysis, lexicon, bulstem_stem)
    if adjectival_split is not None:
        return adjectival_split

    det_pron_split = split_plural_det_pron_ending(analysis, lexicon, bulstem_stem)
    if det_pron_split is not None:
        return det_pron_split

    if analysis.upos not in {"PROPN", "NUM"} and not is_nominal_participle_like(analysis):
        return None

    surface = analysis.text
    surface_lower = normalize(surface)
    suffix = "и"
    if not surface_lower.endswith(suffix):
        return None

    base = surface[: len(surface) - len(suffix)]
    if len(base) < 2 or not has_vowel(base):
        return None

    if is_nominal_participle_like(analysis):
        return base, surface[-len(suffix) :]

    if not lexical_base_ok(analysis, base, lexicon, bulstem_stem):
        return None

    return base, surface[-len(suffix) :]


def split_residual_nominal_parts_hmm(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
) -> list[str]:
    bulstem_stem = surface_stem(stemmer, analysis.text)
    number_split = split_nominal_number_hmm(analysis, lexicon, bulstem_stem)
    if number_split is not None:
        if lemma_absorbs_hmm_split(analysis, number_split, base_form):
            return [analysis.text]
        return replace_hmm_base_with_lemma(analysis, list(number_split), base_form)
    return [analysis.text]


def split_article_layers_hmm(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
    bulstem_stem: str,
) -> list[str] | None:
    best_parts: list[str] | None = None
    best_rank: tuple[int, int, int, int] | None = None

    for base, suffix in article_suffix_candidates(analysis, lexicon):
        residual_analysis = TokenAnalysis(
            text=base,
            lemma=analysis.lemma,
            upos=analysis.upos,
            feats=strip_definite_feat(analysis.feats),
        )
        residual_parts = split_residual_nominal_parts_hmm(
            residual_analysis,
            stemmer,
            lexicon,
            base_form,
        )

        if len(residual_parts) == 1:
            candidate_score = nominal_candidate_score(
                analysis,
                base,
                lexicon,
                bulstem_stem,
            )
            if candidate_score <= 0 and not nominal_surface_form_ok(residual_analysis):
                continue
        else:
            candidate_score = nominal_candidate_score(
                analysis,
                base,
                lexicon,
                bulstem_stem,
            )

        surface_bonus = 1 if nominal_surface_form_ok(residual_analysis) else 0
        rank = (len(residual_parts), surface_bonus, candidate_score, -len(suffix))
        candidate_parts = [*residual_parts, suffix]
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_parts = candidate_parts

    if best_parts is None:
        return None
    if lemma_absorbs_hmm_split(analysis, best_parts, base_form):
        return None
    return replace_hmm_base_with_lemma(analysis, best_parts, base_form)


def segment_nominal_parts_hmm(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
) -> list[str] | None:
    parts, _flags = segment_nominal_parts_hmm_with_flags(
        analysis,
        stemmer,
        lexicon,
        base_form,
    )
    return parts


def segment_nominal_parts_hmm_with_flags(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str,
) -> tuple[list[str] | None, set[str]]:
    if analysis.upos not in NOMINAL_NUMBER_UPOS and analysis.feats.get("VerbForm") != "Part":
        return None, set()

    bulstem_stem = surface_stem(stemmer, analysis.text)

    layered_article = split_article_layers_hmm(
        analysis,
        stemmer,
        lexicon,
        base_form,
        bulstem_stem,
    )
    if layered_article is not None:
        flags = {"nominal_definiteness"}
        if len(layered_article) >= 3:
            flags.add("nominal_number")
        return layered_article, flags

    article_split = split_article_suffix(analysis, lexicon, bulstem_stem)
    if article_split is not None:
        if lemma_absorbs_hmm_split(analysis, article_split, base_form):
            return None, set()
        return (
            replace_hmm_base_with_lemma(analysis, list(article_split), base_form),
            {"nominal_definiteness"},
        )

    number_split = split_nominal_number_hmm(analysis, lexicon, bulstem_stem)
    if number_split is not None:
        if lemma_absorbs_hmm_split(analysis, number_split, base_form):
            return None, set()
        return (
            replace_hmm_base_with_lemma(analysis, list(number_split), base_form),
            {"nominal_number"},
        )

    return None, set()


def split_present_verbal_person_number_hmm(
    analysis: TokenAnalysis,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> tuple[str, str] | list[str] | None:
    if not is_present_verbal_person_number_analysis(analysis):
        return None

    present_split = split_present_verb_by_conjugation(
        analysis,
        bulstem_stem,
        lexicon,
    )
    if present_split is not None:
        return present_split

    verb_split = split_verb_suffix(analysis, bulstem_stem, lexicon)
    if verb_split is None:
        return None
    if verb_split[1] not in PRESENT_PERSON_NUMBER_SUFFIXES:
        return None
    return verb_split


def split_inferential_hmm(
    analysis: TokenAnalysis,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> tuple[str, str] | None:
    if not is_inferential_analysis(analysis):
        return None
    verb_split = split_verb_suffix(analysis, bulstem_stem, lexicon)
    if verb_split is None:
        return None
    if verb_split[1] not in INFERENTIAL_SUFFIXES:
        return None
    return verb_split


def split_past_tense_hmm(
    analysis: TokenAnalysis,
    bulstem_stem: str,
    lexicon: PosLexicon,
) -> tuple[str, str] | None:
    if not is_past_tense_analysis_hmm(analysis):
        return None
    verb_split = split_verb_suffix(analysis, bulstem_stem, lexicon)
    if verb_split is None:
        return None
    suffix = verb_split[1]
    if suffix in PAST_FINITE_SUFFIXES:
        return verb_split
    if analysis.feats.get("Tense") == "Past" and suffix == "и":
        return verb_split
    return None


def segment_analysis_hmm(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
) -> list[str]:
    segments, _flags = segment_analysis_hmm_with_flags(
        analysis,
        stemmer,
        lexicon,
        base_form=base_form,
    )
    return segments


def segment_analysis_hmm_with_flags(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
) -> tuple[list[str], set[str]]:
    text = analysis.text
    if not text:
        return [text], set()
    if analysis.upos == "PUNCT":
        return [text], set()
    if should_keep_unsplit(analysis):
        return [text], set()
    if split_hyphen_prefix(text) is not None:
        return [text], set()

    flags: set[str] = set()
    if is_future_particle(analysis):
        flags.add("future_particle")
        return [text], flags
    if is_hmm_preposition(analysis):
        flags.add("prepositions")
    if not is_cyrillic_word(text):
        return [text], flags

    nominal_segments, nominal_flags = segment_nominal_parts_hmm_with_flags(
        analysis,
        stemmer,
        lexicon,
        base_form=base_form,
    )
    if nominal_segments is not None:
        return nominal_segments, flags | nominal_flags

    bulstem_stem = surface_stem(stemmer, text)

    present_split = split_present_verbal_person_number_hmm(
        analysis,
        bulstem_stem,
        lexicon,
    )
    if present_split is not None:
        return (
            replace_hmm_base_with_lemma(analysis, list(present_split), base_form),
            flags | {"present_verbal_person_number"},
        )

    inferential_split = split_inferential_hmm(
        analysis,
        bulstem_stem,
        lexicon,
    )
    if inferential_split is not None:
        return (
            replace_hmm_base_with_lemma(analysis, list(inferential_split), base_form),
            flags | {"inferential_mood"},
        )

    past_split = split_past_tense_hmm(
        analysis,
        bulstem_stem,
        lexicon,
    )
    if past_split is not None:
        return (
            replace_hmm_base_with_lemma(analysis, list(past_split), base_form),
            flags | {"past_tense"},
        )

    return [text], flags


def tokenize_analyses_hmm(
    analyses: list[TokenAnalysis],
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
) -> str:
    output_tokens: list[str] = []
    for analysis in analyses:
        if not should_emit_token(analysis):
            continue
        output_tokens.extend(
            normalize(token)
            for token in segment_analysis_hmm(
                analysis,
                stemmer,
                lexicon,
                base_form=base_form,
            )
        )

    return " ".join(token for token in output_tokens if token)


def segment_analysis(
    analysis: TokenAnalysis,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> list[str]:
    text = analysis.text
    if not text:
        return [text]
    if should_keep_unsplit(analysis):
        return [text]
    hyphen_prefix_split = split_hyphen_prefix(text)
    if hyphen_prefix_split is not None:
        prefix, remainder = hyphen_prefix_split
        remainder_analysis = TokenAnalysis(
            text=remainder,
            lemma=analysis.lemma,
            upos=analysis.upos,
            feats=analysis.feats,
        )
        return [prefix, *segment_analysis(
            remainder_analysis,
            stemmer,
            lexicon,
            base_form=base_form,
            separate_morphemes=separate_morphemes,
        )]
    # Proper nouns and numerals stay unsplit by default. The only exception is
    # when they are explicitly marked as definite, in which case they can take
    # the article split rule.
    if analysis.upos in NO_SEGMENT_UPOS and not is_definite_exception_token(analysis):
        return [text]
    if not is_cyrillic_word(text):
        return [text]
    if (
        analysis.upos not in VERB_POS
        and is_lemma_form(analysis)
        and analysis.feats.get("Definite") != "Def"
        and not looks_like_reduced_definite_form(analysis, lexicon)
    ):
        return [text]
    if (
        is_lemma_form(analysis)
        and analysis.upos in VERB_POS
        and analysis.feats.get("VerbForm") != "Fin"
    ):
        return [text]
    if (
        analysis.feats.get("Definite") != "Def"
        and analysis.upos in {"ADJ", "DET", "NOUN", "PRON"}
        and lexicon.contains("PROPN", text)
    ):
        return [text]

    nominal_segments = segment_nominal_parts(
        analysis,
        stemmer,
        lexicon,
        base_form=base_form,
        separate_morphemes=separate_morphemes,
    )
    if nominal_segments is not None:
        return nominal_segments

    bulstem_stem = surface_stem(stemmer, text)

    article_split = split_article_suffix(analysis, lexicon, bulstem_stem)
    if article_split is not None:
        return replace_base_with_lemma(analysis, article_split, base_form)

    plural_noun_split = split_plural_noun(analysis, lexicon, bulstem_stem)
    if plural_noun_split is not None:
        return replace_base_with_lemma(analysis, plural_noun_split, base_form)

    adjectival_split = split_adjectival_ending(analysis, lexicon, bulstem_stem)
    if adjectival_split is not None:
        return replace_base_with_lemma(analysis, adjectival_split, base_form)

    present_verb_split = split_present_verb_by_conjugation(
        analysis,
        bulstem_stem,
        lexicon,
    )
    if present_verb_split is not None:
        return present_verb_split

    verb_split = split_verb_suffix(analysis, bulstem_stem, lexicon)
    if verb_split is not None:
        return replace_base_with_lemma(analysis, verb_split, base_form)

    return [text]


def should_emit_token(analysis: TokenAnalysis) -> bool:
    return analysis.upos != "PUNCT"


def tokenize_analyses(
    analyses: list[TokenAnalysis],
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> str:
    output_tokens: list[str] = []
    for analysis in analyses:
        if not should_emit_token(analysis):
            continue
        output_tokens.extend(
            normalize(token)
            for token in segment_analysis(
                analysis,
                stemmer,
                lexicon,
                base_form=base_form,
                separate_morphemes=separate_morphemes,
            )
        )

    return " ".join(token for token in output_tokens if token)


def tokenize_doc(
    doc,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> str:
    analyses = analyses_from_doc(doc)
    return tokenize_analyses(
        analyses,
        stemmer,
        lexicon,
        base_form=base_form,
        separate_morphemes=separate_morphemes,
    )


def tokenize_sentence(
    text: str,
    pipeline,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> str:
    doc = pipeline(text)
    return tokenize_doc(
        doc,
        stemmer,
        lexicon,
        base_form=base_form,
        separate_morphemes=separate_morphemes,
    )


def process_conllu_lines(
    lines: Iterable[str],
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> list[str]:
    output_lines: list[str] = []

    for analyses in analyses_from_conllu_lines(lines):
        output_lines.append(
            tokenize_analyses(
                analyses,
                stemmer,
                lexicon,
                base_form=base_form,
                separate_morphemes=separate_morphemes,
            )
        )

    return output_lines


def process_lines(
    lines: Iterable[str],
    pipeline,
    stemmer,
    lexicon: PosLexicon,
    base_form: str = "stem",
    separate_morphemes: bool = False,
) -> list[str]:
    output_lines: list[str] = []

    for raw_line in lines:
        content = raw_line.rstrip("\r\n")
        if not content.strip():
            output_lines.append("")
            continue
        output_lines.append(
            tokenize_sentence(
                content,
                pipeline,
                stemmer,
                lexicon,
                base_form=base_form,
                separate_morphemes=separate_morphemes,
            )
        )

    return output_lines


def find_conllu_files(source_path: Path) -> list[Path]:
    if source_path.is_file() and source_path.suffix == ".conllu":
        return [source_path]
    if source_path.is_dir():
        return sorted(source_path.glob("**/*.conllu"))
    return []


def load_conllu_sentences_from_source(source_path: Path) -> list[ConlluSentence]:
    sentences: list[ConlluSentence] = []
    for conllu_path in find_conllu_files(source_path):
        lines = conllu_path.read_text(encoding="utf-8").splitlines()
        sentences.extend(conllu_sentences_from_lines(lines))
    return sentences


def conllu_sentence_lookup(sentences: list[ConlluSentence]) -> dict[str, ConlluSentence]:
    lookup: dict[str, ConlluSentence] = {}
    for sentence in sentences:
        if sentence.sent_id:
            lookup[sentence.sent_id] = sentence
    return lookup


def load_hmm_csv_index(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.is_file():
        return {}

    with path.open("r", encoding="utf-8", newline="") as infile:
        reader = csv.DictReader(infile)
        index: dict[str, dict[str, str]] = {}
        for row in reader:
            datasource = (row.get("datasource") or "").strip()
            if not datasource:
                continue
            index[datasource] = {
                column: row.get(column, "")
                for column in HMM_OUTPUT_COLUMNS
            }
    return index


def auto_hmm_csv_columns(
    fieldnames: list[str],
    id_column: str | None = None,
    text_column: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    fields = set(fieldnames)

    resolved_id_column = id_column
    if resolved_id_column is None:
        if "utterance_id" in fields:
            resolved_id_column = "utterance_id"
        elif "SourceLink" in fields:
            resolved_id_column = "SourceLink"

    if resolved_id_column is None:
        raise ValueError(
            "Could not infer a CSV datasource column. Pass --csv-id-column."
        )

    if text_column is not None:
        return resolved_id_column, (text_column,)

    if "utterance_id" in fields:
        return resolved_id_column, LABLING_HMM_TEXT_COLUMNS
    if "SourceLink" in fields:
        return resolved_id_column, BOOKS_HMM_TEXT_COLUMNS

    raise ValueError(
        "Could not infer a CSV text column. Pass --csv-text-column."
    )


def csv_row_text(row: dict[str, str], text_columns: tuple[str, ...]) -> str:
    for column in text_columns:
        value = (row.get(column) or "").strip()
        if value.lower() == "invalid":
            continue
        if value:
            return value
    return ""


def sentence_has_target_prepositions(text: str) -> bool:
    return any(token in HMM_PREPOSITIONS for token in low_nonpunct(text).split())


def summarize_analyses_hmm(
    analyses: list[TokenAnalysis],
    stemmer,
    lexicon: PosLexicon,
) -> tuple[dict[str, bool], str, str]:
    flags = {column: False for column in HMM_FLAG_COLUMNS}
    stem_tokens: list[str] = []
    lemma_tokens: list[str] = []

    for analysis in analyses:
        if not should_emit_token(analysis):
            continue
        stem_segments, segment_flags = segment_analysis_hmm_with_flags(
            analysis,
            stemmer,
            lexicon,
            base_form="stem",
        )
        stem_tokens.extend(normalize(token) for token in stem_segments if token)
        for column in segment_flags:
            flags[column] = True

    # Sentence-level HMM flags are defined by the lemma-mode tokenisation that
    # is written to tokenised_morphLemma. This prevents categories from being
    # marked True when a morpheme only surfaces in stem mode but is absorbed by
    # the CoNLL-U lemma and therefore not tokenised in the lemma output.
    flags = {column: False for column in HMM_FLAG_COLUMNS}
    for analysis in analyses:
        if not should_emit_token(analysis):
            continue
        lemma_segments, lemma_flags = segment_analysis_hmm_with_flags(
            analysis,
            stemmer,
            lexicon,
            base_form="lemma",
        )
        lemma_tokens.extend(normalize(token) for token in lemma_segments if token)
        for column in lemma_flags:
            flags[column] = True

    return (
        flags,
        " ".join(stem_tokens),
        " ".join(lemma_tokens),
    )


def generic_hmm_row(
    datasource: str,
    orig: str,
    analyses: list[TokenAnalysis],
    stemmer,
    lexicon: PosLexicon,
) -> dict[str, object]:
    lowered = low_nonpunct(orig)
    flags, tokenised_morph_stem, tokenised_morph_lemma = summarize_analyses_hmm(
        analyses,
        stemmer,
        lexicon,
    )
    row: dict[str, object] = {
        "datasource": datasource,
        "orig": orig,
        "low_nonpunct": lowered,
        "simple_length": simple_length(lowered),
        "nominal_number": flags["nominal_number"],
        "nominal_definiteness": flags["nominal_definiteness"],
        "present_verbal_person_number": flags["present_verbal_person_number"],
        "inferential_mood": flags["inferential_mood"],
        "past_tense": flags["past_tense"],
        "future_particle": flags["future_particle"],
        "prepositions": flags["prepositions"],
        "tokenised_morphStem": tokenised_morph_stem,
        "tokenised_morphLemma": tokenised_morph_lemma,
    }
    return {column: row[column] for column in HMM_OUTPUT_COLUMNS}


def cached_hmm_row(
    cached_row: dict[str, str],
    datasource: str,
    orig: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        column: cached_row.get(column, "")
        for column in HMM_OUTPUT_COLUMNS
    }
    row["datasource"] = datasource
    if orig:
        lowered = low_nonpunct(orig)
        row["orig"] = orig
        row["low_nonpunct"] = lowered
        row["simple_length"] = simple_length(lowered)
        row["prepositions"] = sentence_has_target_prepositions(orig)
    return row


def reconstruct_conllu_sentence_text(sentence: ConlluSentence) -> str:
    return " ".join(form for form in sentence.forms if form)


def datasource_for_sentence(sentence: ConlluSentence, sentence_index: int) -> str:
    return sentence.sent_id or f"sentence_{sentence_index:06d}"


def hmm_row_from_conllu_sentence(
    sentence: ConlluSentence,
    sentence_index: int,
    stemmer,
    lexicon: PosLexicon,
) -> dict[str, object]:
    orig = sentence.text or reconstruct_conllu_sentence_text(sentence)
    return generic_hmm_row(
        datasource_for_sentence(sentence, sentence_index),
        orig,
        sentence.analyses,
        stemmer,
        lexicon,
    )


def hmm_dataframe_from_conllu(
    lines: Iterable[str],
    stemmer,
    lexicon: PosLexicon,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sentence_index, sentence in enumerate(conllu_sentences_from_lines(lines), start=1):
        rows.append(
            hmm_row_from_conllu_sentence(
                sentence,
                sentence_index,
                stemmer,
                lexicon,
            )
        )
    return rows


def hmm_dataframe_from_csv(
    csv_path: Path,
    stemmer,
    lexicon: PosLexicon,
    *,
    pipeline=None,
    pipeline_builder=None,
    cached_rows: dict[str, dict[str, str]] | None = None,
    conllu_sentences: list[ConlluSentence] | None = None,
    csv_id_column: str | None = None,
    csv_text_column: str | None = None,
) -> list[dict[str, object]]:
    cached_rows = cached_rows or {}

    with csv_path.open("r", encoding="utf-8", newline="") as infile:
        reader = csv.DictReader(infile)
        if reader.fieldnames is None:
            return []
        id_column, text_columns = auto_hmm_csv_columns(
            reader.fieldnames,
            id_column=csv_id_column,
            text_column=csv_text_column,
        )
        input_rows = list(reader)

    sentence_lookup = conllu_sentence_lookup(conllu_sentences or [])
    aligned_conllu_sentences = list(conllu_sentences or [])
    sent_id_conllu_sentences = [
        sentence
        for sentence in aligned_conllu_sentences
        if sentence.sent_id
    ]
    if sent_id_conllu_sentences and len(sent_id_conllu_sentences) == len(input_rows):
        aligned_conllu_sentences = sent_id_conllu_sentences

    align_by_index = bool(
        aligned_conllu_sentences
        and len(aligned_conllu_sentences) == len(input_rows)
    )

    output_rows: list[dict[str, object] | None] = [None] * len(input_rows)
    unresolved: list[tuple[int, str, str]] = []

    for row_index, row in enumerate(input_rows, start=1):
        datasource = (row.get(id_column) or "").strip() or f"sentence_{row_index:06d}"
        orig = csv_row_text(row, text_columns)

        cached = cached_rows.get(datasource)
        if cached is not None:
            output_rows[row_index - 1] = cached_hmm_row(cached, datasource, orig)
            continue

        sentence = sentence_lookup.get(datasource)
        if sentence is not None:
            output_rows[row_index - 1] = generic_hmm_row(
                datasource,
                orig or sentence.text or reconstruct_conllu_sentence_text(sentence),
                sentence.analyses,
                stemmer,
                lexicon,
            )
            continue

        if align_by_index:
            aligned_sentence = aligned_conllu_sentences[row_index - 1]
            output_rows[row_index - 1] = generic_hmm_row(
                datasource,
                orig
                or aligned_sentence.text
                or reconstruct_conllu_sentence_text(aligned_sentence),
                aligned_sentence.analyses,
                stemmer,
                lexicon,
            )
            continue

        unresolved.append((row_index - 1, datasource, orig))

    if unresolved:
        if pipeline is None:
            if pipeline_builder is None:
                raise RuntimeError(
                    "CLASSLA is required to parse CSV rows that are not covered by "
                    "the cached HMM rows or the supplied CoNLL-U sentences."
                )
            pipeline = pipeline_builder()

        for row_index, datasource, orig in unresolved:
            doc = pipeline(orig)
            analyses = analyses_from_doc(doc)
            output_rows[row_index] = generic_hmm_row(
                datasource,
                orig,
                analyses,
                stemmer,
                lexicon,
            )

    return [row for row in output_rows if row is not None]


def write_csv_rows(
    rows: list[dict[str, object]],
    columns: list[str],
    output_file: Path | None,
) -> None:
    if output_file is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bulgarian morphemic tokeniser driven by CLASSLA analyses and "
            "BulStem stems."
        )
    )
    parser.add_argument(
        "sentence",
        nargs="*",
        help="Sentence to morphemically tokenise. If omitted, read from --input-file or stdin.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="UTF-8 text file with one sentence per line.",
    )
    parser.add_argument(
        "--input-conllu",
        type=Path,
        default=None,
        help=(
            "Optional CoNLL-U file. If set, use FORM/LEMMA/UPOS/FEATS from the "
            "dependency parse instead of running CLASSLA. In --input-csv HMM mode, "
            "this can also be a directory of .conllu files used for sent_id lookup."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional CSV input for HMM mode.",
    )
    parser.add_argument(
        "--csv-id-column",
        default=None,
        help="CSV column to use as the HMM datasource key. Defaults to utterance_id or SourceLink.",
    )
    parser.add_argument(
        "--csv-text-column",
        default=None,
        help="CSV column to use as the sentence text in HMM mode.",
    )
    parser.add_argument(
        "--reuse-hmm-csv",
        type=Path,
        default=None,
        help="Optional existing HMM CSV whose datasource rows should be reused before parsing.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Optional UTF-8 output file.",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=DEFAULT_LEXICON_PATH,
        help="Optional CHILDES-derived lexicon used for conservative base checks.",
    )
    parser.add_argument(
        "--bulstem-rules",
        default="stem-context-2",
        help="BulStem rule set or path to a BulStem rules file.",
    )
    parser.add_argument(
        "--bulstem-min-freq",
        type=int,
        default=2,
        help="BulStem minimum rule frequency.",
    )
    parser.add_argument(
        "--bulstem-left-context",
        type=int,
        default=2,
        help="BulStem left context size.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Run classla.download('bg') before building the pipeline.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Allow CLASSLA to use a GPU if available.",
    )
    parser.add_argument(
        "--base-form",
        choices=("stem", "lemma", "lemma-nominalonly"),
        default="stem",
        help="Stem keeps the surface-minus-suffix base; lemma and lemma-nominalonly replace that base with the analysis lemma only for segmented PROPN/NOUN/ADJ/NUM tokens.",
    )
    parser.add_argument(
        "--separate-morphemes",
        action="store_true",
        help="For nominals (ADJ/NOUN/PROPN/NUM), split stacked functional morphemes such as plural plus definiteness into separate tokens when the morphology supports it.",
    )
    parser.add_argument(
        "--hmm_tokenisation",
        action="store_true",
        help=(
            "Emit the CoNLL-U-only HMM/dissertation CSV output. This mode "
            "uses existing CoNLL-U analyses when available and otherwise falls "
            "back to CLASSLA for CSV rows."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="For a single input sentence, print both the morphtok output and the CLASSLA CoNLL-U analysis.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if args.input_csv is not None and not args.hmm_tokenisation:
        print(
            "--input-csv is only supported with --hmm_tokenisation.",
            file=sys.stderr,
        )
        return 2

    if args.hmm_tokenisation and args.input_conllu is None and args.input_csv is None:
        print(
            "--hmm_tokenisation requires --input-conllu or --input-csv.",
            file=sys.stderr,
        )
        return 2

    try:
        stemmer = build_stemmer(
            rules=args.bulstem_rules,
            min_freq=args.bulstem_min_freq,
            left_context=args.bulstem_left_context,
        )
    except Exception as exc:
        print(f"Could not initialize BulStem: {exc}", file=sys.stderr)
        return 1

    lexicon = PosLexicon.from_file(args.lexicon)

    pipeline = None
    needs_pipeline = (
        not args.hmm_tokenisation
        and args.input_conllu is None
        and args.input_csv is None
    )
    if needs_pipeline:
        try:
            pipeline = build_pipeline(
                download_models=args.download_models,
                use_gpu=args.use_gpu,
            )
        except Exception as exc:
            print(f"Could not initialize CLASSLA: {exc}", file=sys.stderr)
            return 1

    if args.input_csv is not None:
        conllu_sentences: list[ConlluSentence] | None = None
        if args.input_conllu is not None:
            conllu_sentences = load_conllu_sentences_from_source(args.input_conllu)

        cached_rows = load_hmm_csv_index(args.reuse_hmm_csv)

        try:
            rows = hmm_dataframe_from_csv(
                args.input_csv,
                stemmer,
                lexicon,
                pipeline_builder=lambda: build_pipeline(
                    download_models=args.download_models,
                    use_gpu=args.use_gpu,
                ),
                cached_rows=cached_rows,
                conllu_sentences=conllu_sentences,
                csv_id_column=args.csv_id_column,
                csv_text_column=args.csv_text_column,
            )
        except Exception as exc:
            print(f"Could not process HMM CSV input: {exc}", file=sys.stderr)
            return 1

        write_csv_rows(rows, HMM_OUTPUT_COLUMNS, args.output_file)
        return 0

    if args.input_conllu is not None:
        if args.input_conllu.is_dir():
            print(
                "Directory --input-conllu is only supported together with --input-csv.",
                file=sys.stderr,
            )
            return 2
        lines = args.input_conllu.read_text(encoding="utf-8").splitlines()
        if args.hmm_tokenisation:
            rows = hmm_dataframe_from_conllu(lines, stemmer, lexicon)
            write_csv_rows(rows, HMM_OUTPUT_COLUMNS, args.output_file)
            return 0
        output_lines = process_conllu_lines(
            lines,
            stemmer,
            lexicon,
            base_form=args.base_form,
            separate_morphemes=args.separate_morphemes,
        )
        output_text = "\n".join(output_lines) + "\n"
        if args.output_file is not None:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(output_text, encoding="utf-8")
        else:
            sys.stdout.write(output_text)
        return 0

    if args.input_file is not None:
        lines = args.input_file.read_text(encoding="utf-8").splitlines()
        output_lines = process_lines(
            lines,
            pipeline,
            stemmer,
            lexicon,
            base_form=args.base_form,
            separate_morphemes=args.separate_morphemes,
        )
        output_text = "\n".join(output_lines) + "\n"
        if args.output_file is not None:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(output_text, encoding="utf-8")
        else:
            sys.stdout.write(output_text)
        return 0

    if args.sentence:
        sentence = " ".join(args.sentence)
        doc = pipeline(sentence)
        output = tokenize_doc(
            doc,
            stemmer,
            lexicon,
            base_form=args.base_form,
            separate_morphemes=args.separate_morphemes,
        )
        if args.debug:
            debug_output = f"morphtok: {output}\n\nconllu:\n{doc.to_conll()}"
            if args.output_file is not None:
                args.output_file.parent.mkdir(parents=True, exist_ok=True)
                args.output_file.write_text(debug_output, encoding="utf-8")
            else:
                print(debug_output)
            return 0
        if args.output_file is not None:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
        return 0

    stdin_lines = sys.stdin.read().splitlines()
    output_lines = process_lines(
        stdin_lines,
        pipeline,
        stemmer,
        lexicon,
        base_form=args.base_form,
        separate_morphemes=args.separate_morphemes,
    )
    output_text = "\n".join(output_lines) + "\n"
    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(output_text, encoding="utf-8")
    else:
        sys.stdout.write(output_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
