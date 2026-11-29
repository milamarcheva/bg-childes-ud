from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pyconll


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "morphemic_constituency_bg.py"


def load_module():
    repo_root = str(REPO_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    spec = importlib.util.spec_from_file_location(
        "morphemic_constituency_bg",
        MODULE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class DummyStemmer:
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def stem(self, text: str) -> str:
        return self.mapping.get(text, text)


def analysis(module, text: str, lemma: str, upos: str, feats: dict[str, str]):
    return module.bg_morphtok.TokenAnalysis(
        text=text,
        lemma=lemma,
        upos=upos,
        feats=feats,
    )


def test_parse_args_accepts_morphtok_module_flag():
    module = load_module()
    args = module.parse_args(
        [
            "--source_path",
            "input.conllu",
            "--output_path",
            "out",
            "--morphtok-module",
            "bg_morphtok_verbtypes",
        ]
    )

    assert args.morphtok_module == "bg_morphtok_verbtypes"


def test_configure_morphtok_switches_module():
    module = load_module()

    module.configure_morphtok("bg_morphtok_verbtypes")

    assert module.bg_morphtok.__name__ == "bg_morphtok"
    assert module.MORPHEMIC_NOMINAL_UPOS == module.bg_morphtok.NOMINAL_POS | {
        "DET",
        "PRON",
    }


def test_rewrite_constituency_tree_handles_aux_verb_and_plural_definite_noun():
    module = load_module()
    tree = (
        "(ROOT (SQ (NOUNP (NOUN Баба)) "
        "(VERBP (VERBP (WHNP (DET какво)) (VERBP (AUX ще) (VERB направи))) "
        "(ADPP (ADP от) (NOUNP (NOUN гъбките))))))"
    )
    analyses = [
        analysis(module, "Баба", "баба", "NOUN", {"Number": "Sing"}),
        analysis(module, "какво", "какво", "DET", {"PronType": "Int"}),
        analysis(module, "ще", "ще", "AUX", {"VerbForm": "Fin"}),
        analysis(
            module,
            "направи",
            "направя",
            "VERB",
            {"Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Past", "VerbForm": "Fin"},
        ),
        analysis(module, "от", "от", "ADP", {}),
        analysis(
            module,
            "гъбките",
            "гъбка",
            "NOUN",
            {"Definite": "Def", "Number": "Plur"},
        ),
    ]
    stemmer = DummyStemmer(
        {
            "Баба": "баба",
            "какво": "какво",
            "ще": "ще",
            "направи": "направ",
            "от": "от",
            "гъбките": "гъбк",
            "гъбки": "гъбк",
        }
    )

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    expected = (
        "(ROOT (SQ (NOUNP (NOUN баба)) "
        "(VERBP (VERBP (WHNP (DET какво)) "
        "(VERBP (AUX ще) (VERBP (VERB (VB направ) (AGR и))))) "
        "(ADPP (ADP от) (NOUNP (NNDEF (NNS (NOUN гъбк) (DIV и)) (DET те)))))))"
    )
    assert actual == expected
    assert module.tree_yield(module.parse_bracket_tree(actual)) == [
        "баба",
        "какво",
        "ще",
        "направ",
        "и",
        "от",
        "гъбк",
        "и",
        "те",
    ]


def test_rewrite_constituency_tree_handles_verb_agreement_and_definite_noun():
    module = load_module()
    tree = "(ROOT (SQ (VERBP (VERBP (VERB Искаш) (PART ли)) (NOUNP (NOUN книжката)))))"
    analyses = [
        analysis(
            module,
            "Искаш",
            "иска",
            "VERB",
            {"Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Pres", "VerbForm": "Fin"},
        ),
        analysis(module, "ли", "ли", "PART", {}),
        analysis(
            module,
            "книжката",
            "книжка",
            "NOUN",
            {"Definite": "Def", "Gender": "Fem", "Number": "Sing"},
        ),
    ]
    stemmer = DummyStemmer(
        {
            "Искаш": "иска",
            "ли": "ли",
            "книжката": "книжка",
        }
    )

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    expected = (
        "(ROOT (SQ (VERBP (VERBP (VERB (VB иска) (AGR ш)) (PART ли)) "
        "(NOUNP (NNDEF (NOUN книжка) (DET та))))))"
    )
    assert actual == expected


def test_rewrite_constituency_tree_handles_irregular_plural_noun():
    module = load_module()
    tree = (
        "(ROOT (SQ (VERBP (WHNP (DET Какво)) (VERB правят)) "
        "(NOUNP (NOUN децата))))"
    )
    analyses = [
        analysis(module, "Какво", "какво", "DET", {"PronType": "Int"}),
        analysis(
            module,
            "правят",
            "правя",
            "VERB",
            {"Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"},
        ),
        analysis(
            module,
            "децата",
            "дете",
            "NOUN",
            {"Definite": "Def", "Number": "Plur"},
        ),
    ]
    stemmer = DummyStemmer(
        {
            "Какво": "какво",
            "правят": "прав",
            "децата": "дет",
            "деца": "дет",
        }
    )

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    expected = (
        "(ROOT (SQ (VERBP (WHNP (DET какво)) (VERB (VB прав) (AGR ят))) "
        "(NOUNP (NNDEF (NNS деца) (DET та)))))"
    )
    assert actual == expected


def test_rewrite_constituency_tree_handles_definite_plural_possessive_determiner():
    module = load_module()
    tree = "(ROOT (VERBP (NOUNP (PRON Те)) (VERBP (VERBP (AUX са) (DET моите)) (PUNCT .))))"
    analyses = [
        analysis(
            module,
            "Те",
            "аз",
            "PRON",
            {"Case": "Nom", "Number": "Plur", "Person": "3", "PronType": "Prs"},
        ),
        analysis(
            module,
            "са",
            "съм",
            "AUX",
            {"Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"},
        ),
        analysis(
            module,
            "моите",
            "мой",
            "DET",
            {"Definite": "Def", "Number": "Plur", "Person": "1", "Poss": "Yes", "PronType": "Prs"},
        ),
        analysis(module, ".", ".", "PUNCT", {}),
    ]
    stemmer = DummyStemmer(
        {
            "Те": "те",
            "са": "са",
            "моите": "мо",
            "мои": "мо",
        }
    )

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    expected = (
        "(ROOT (VERBP (NOUNP (PRONS (PRON те))) "
        "(VERBP (VERBP (AUX са) (DETDEF (DETS (DET мо) (DIV и)) (DET те))) "
        "(PUNCT .))))"
    )
    assert actual == expected
    assert module.tree_yield(module.parse_bracket_tree(actual)) == [
        "те",
        "са",
        "мо",
        "и",
        "те",
        ".",
    ]


def test_rewrite_constituency_tree_preserves_root_interjection_sister_structure():
    module = load_module()
    tree = "(ROOT (INTJP (INTJ Ква-ква)) (NOUNP (NOUN патката)))"
    analyses = [
        analysis(module, "Ква-ква", "ква-ква", "INTJ", {}),
        analysis(
            module,
            "патката",
            "патка",
            "NOUN",
            {"Definite": "Def", "Gender": "Fem", "Number": "Sing"},
        ),
    ]
    stemmer = DummyStemmer(
        {
            "Ква-ква": "ква-ква",
            "патката": "патка",
        }
    )

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    expected = "(ROOT (INTJP (INTJ ква-ква)) (NOUNP (NNDEF (NOUN патка) (DET та))))"
    assert actual == expected


def test_rewrite_constituency_tree_keeps_deto_unsplit():
    module = load_module()
    tree = "(ROOT (SBAR (PRON дето) (AUX е)))"
    analyses = [
        analysis(module, "дето", "който", "PRON", {"PronType": "Rel"}),
        analysis(
            module,
            "е",
            "съм",
            "AUX",
            {
                "Mood": "Ind",
                "Number": "Sing",
                "Person": "3",
                "Tense": "Pres",
                "VerbForm": "Fin",
            },
        ),
    ]
    stemmer = DummyStemmer({"дето": "де", "е": "е"})

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        module.bg_morphtok.PosLexicon(),
    )

    assert actual == "(ROOT (SBAR (PRON дето) (AUX е)))"


def test_rewrite_constituency_tree_treats_reduced_possessive_article_as_det():
    module = load_module()
    tree = "(ROOT (VERBP (AUX е) (NOUNP (DET мойта) (NOUN игра))))"
    analyses = [
        analysis(
            module,
            "е",
            "съм",
            "AUX",
            {
                "Mood": "Ind",
                "Number": "Sing",
                "Person": "3",
                "Tense": "Pres",
                "VerbForm": "Fin",
            },
        ),
        analysis(
            module,
            "мойта",
            "мой",
            "DET",
            {"Definite": "Ind", "Gender": "Fem", "Number": "Sing", "Person": "1", "Poss": "Yes", "PronType": "Prs"},
        ),
        analysis(
            module,
            "игра",
            "игра",
            "NOUN",
            {"Definite": "Ind", "Gender": "Fem", "Number": "Sing"},
        ),
    ]
    stemmer = DummyStemmer({"е": "е", "мойта": "мой", "игра": "игра"})
    lexicon = module.bg_morphtok.PosLexicon({"DET": {"мой"}})

    actual = module.rewrite_constituency_tree(
        tree,
        analyses,
        stemmer,
        lexicon,
    )

    assert actual == "(ROOT (VERBP (AUX е) (NOUNP (DETDEF (DET мой) (DET та)) (NOUN игра))))"


class DummyToken:
    def __init__(self, token_id: str):
        self.id = token_id


class DummySentenceToken:
    def __init__(
        self,
        token_id: str,
        form: str,
        lemma: str,
        upos: str,
        feats: dict[str, str] | None = None,
    ):
        self.id = token_id
        self.form = form
        self.lemma = lemma
        self.upos = upos
        self.feats = feats or {}

    def is_multiword(self) -> bool:
        return False


class DummySentence(list):
    def __init__(self, sent_id: str, tokens: list[DummySentenceToken]):
        super().__init__(tokens)
        self.id = sent_id


def test_sentence_analyses_from_pyconll_backfills_empty_feats_only():
    module = load_module()
    sentence = DummySentence(
        "UTT_FEATS",
        [
            DummySentenceToken("1", "Нали", "нали", "PART"),
            DummySentenceToken("2", "направихме", "направя", "VERB"),
            DummySentenceToken("3", "мамо", "мама", "NOUN", {"Case": "Voc"}),
        ],
    )

    def fake_predictor(surface_tokens):
        assert surface_tokens == ["Нали", "направихме", "мамо"]
        return [
            analysis(module, "Нали", "друг", "ADV", {}),
            analysis(
                module,
                "направихме",
                "друга-лема",
                "NOUN",
                {
                    "Aspect": "Perf",
                    "Mood": "Ind",
                    "Number": "Plur",
                    "Person": "1",
                    "Tense": "Past",
                    "VerbForm": "Fin",
                    "Voice": "Act",
                },
            ),
            analysis(module, "мамо", "друг", "ADJ", {"Gender": "Masc"}),
        ]

    analyses = module.sentence_analyses_from_pyconll(
        sentence,
        missing_feats_predictor=fake_predictor,
    )

    assert analyses[0].lemma == "нали"
    assert analyses[0].upos == "PART"
    assert analyses[0].feats == {}

    assert analyses[1].lemma == "направя"
    assert analyses[1].upos == "VERB"
    assert analyses[1].feats == {
        "Aspect": "Perf",
        "Mood": "Ind",
        "Number": "Plur",
        "Person": "1",
        "Tense": "Past",
        "VerbForm": "Fin",
        "Voice": "Act",
    }

    assert analyses[2].lemma == "мама"
    assert analyses[2].upos == "NOUN"
    assert analyses[2].feats == {"Case": "Voc"}


def test_build_structured_pos_tree_retries_without_question_normalization():
    module = load_module()
    sentence = [DummyToken("1"), DummyToken("2"), DummyToken("3"), DummyToken("4")]
    structured_bad = "(SQ (VERBP (CCONJ И) (VERBP (PRON ги) (VERB прави))) (WHNP (DET какво)))"
    structured_good = "(VERBP (VERBP (CCONJ И) (DET какво)) (VERBP (PRON ги) (VERB прави)))"

    converter = SimpleNamespace(
        NotContainRootError=RuntimeError,
        NonProjError=RuntimeError,
        RootNonProjError=RuntimeError,
        sentence_tokens=lambda sentence, exclude_punct: sentence,
        nonprojective_included=lambda sentence: False,
        rootcross_included=lambda sentence: False,
        extract_head=lambda sentence: sentence[-1],
        generate_tokens=lambda sentence, exclude_punct=False: "И какво ги прави",
        sentence_has_question_mark=lambda sentence: True,
        get_pos_nt=lambda token, preterminal=False: "X",
        right_converter=object(),
        flat_converter=object(),
    )

    def structured_converter(sentence, head_token, get_nt, question_context=None):
        if question_context and question_context.get("matrix_question"):
            return structured_bad
        return structured_good

    def general_converter(converter_fn, sentence, get_nt, exclude_punct=False):
        raise AssertionError("Fallback converters should not be reached here.")

    converter.structured_converter = structured_converter
    converter.general_converter = general_converter

    actual = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert actual == structured_good


def test_build_structured_pos_tree_falls_back_to_order_preserving_converter():
    module = load_module()
    sentence = [DummyToken("1"), DummyToken("2"), DummyToken("3"), DummyToken("4"), DummyToken("5")]
    structured_bad = "(VERBP (VERBP (AUX е) (ADPP (ADP на) (NOUNP (NOUN снимка)))) (DET тази))"
    right_good = "(NOUNP (PRON Кой) (NOUNP (AUX е) (NOUNP (ADP на) (NOUNP (DET тази) (NOUN снимка)))))"

    converter = SimpleNamespace(
        NotContainRootError=RuntimeError,
        NonProjError=RuntimeError,
        RootNonProjError=RuntimeError,
        sentence_tokens=lambda sentence, exclude_punct: sentence,
        nonprojective_included=lambda sentence: False,
        rootcross_included=lambda sentence: False,
        extract_head=lambda sentence: sentence[-1],
        generate_tokens=lambda sentence, exclude_punct=False: "Кой е на тази снимка",
        sentence_has_question_mark=lambda sentence: True,
        get_pos_nt=lambda token, preterminal=False: "X",
        right_converter=object(),
        flat_converter=object(),
    )

    def structured_converter(sentence, head_token, get_nt, question_context=None):
        return structured_bad

    def general_converter(converter_fn, sentence, get_nt, exclude_punct=False):
        if converter_fn is converter.right_converter:
            return right_good
        raise AssertionError("Flat fallback should not be needed for this test.")

    converter.structured_converter = structured_converter
    converter.general_converter = general_converter

    actual = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert actual == right_good


def test_build_structured_pos_tree_removes_rootseq_wrapper():
    module = load_module()
    sentence = [DummyToken("1"), DummyToken("2"), DummyToken("3")]
    structured_tree = "(INTJP (ROOTSEQ (INTJ айда) (INTJP (INTJ пляс))) (NOUN ръчички))"

    converter = SimpleNamespace(
        NotContainRootError=RuntimeError,
        NonProjError=RuntimeError,
        RootNonProjError=RuntimeError,
        sentence_tokens=lambda sentence, exclude_punct: sentence,
        nonprojective_included=lambda sentence: False,
        rootcross_included=lambda sentence: False,
        extract_head=lambda sentence: sentence[1],
        generate_tokens=lambda sentence, exclude_punct=False: "айда пляс ръчички",
        sentence_has_question_mark=lambda sentence: False,
        get_pos_nt=lambda token, preterminal=False: "X",
        right_converter=object(),
        flat_converter=object(),
        structured_converter=lambda sentence, head_token, get_nt, question_context=None: structured_tree,
        general_converter=lambda converter_fn, sentence, get_nt, exclude_punct=False: (_ for _ in ()).throw(
            AssertionError("Fallback converters should not be reached here.")
        ),
    )

    actual = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=True,
    )

    assert actual == "(ROOT (INTJP (INTJ айда) (INTJP (INTJ пляс)) (NOUN ръчички)))"
    assert "ROOTSEQ" not in actual


def test_assert_surface_yield_handles_root_level_forest():
    module = load_module()

    tree_str = "(PART Да) (ADPP (ADP за) (NOUNP (NOUN бала)))"
    module.assert_surface_yield(tree_str, ["Да", "за", "бала"])


def test_build_structured_pos_tree_keeps_nominal_modifiers_inside_case_marked_copular_predicate():
    module = load_module()
    converter = module.load_dep_to_const_converter(module.DEFAULT_DEP_TO_CONST_ROOT)
    corpus = pyconll.load_from_file(
        str(REPO_ROOT / "UD-CHILDES-BG_cs_and_cds" / "SIM_cds.conllu")
    )

    sentence = None
    for candidate in corpus:
        if getattr(candidate, "id", None) == "UTT_026427":
            sentence = candidate
            break

    assert sentence is not None

    tree_str = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert module.surface_tree_yield(tree_str) == ["Кой", "е", "на", "тази", "снимка"]
    assert "(ADP на) (NOUNP (DET тази) (NOUN снимка))" in tree_str


def test_build_structured_pos_tree_preserves_fronted_question_modifier_order():
    module = load_module()
    converter = module.load_dep_to_const_converter(module.DEFAULT_DEP_TO_CONST_ROOT)
    corpus = pyconll.load_from_file(
        str(REPO_ROOT / "UD-CHILDES-BG_cs_and_cds" / "ALE_cds.conllu")
    )

    sentence = None
    for candidate in corpus:
        if getattr(candidate, "id", None) == "UTT_003821":
            sentence = candidate
            break

    assert sentence is not None

    tree_str = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert module.surface_tree_yield(tree_str) == [
        "И",
        "какво",
        "ги",
        "прави",
        "мама",
        "мърморана",
        "котенцата",
    ]
    assert "(CCONJ И) (WHNP (DET какво))" in tree_str


def test_build_structured_pos_tree_handles_split_age_predicate_question():
    module = load_module()
    converter = module.load_dep_to_const_converter(module.DEFAULT_DEP_TO_CONST_ROOT)
    corpus = pyconll.load_from_file(
        str(REPO_ROOT / "UD-CHILDES-BG_cs_and_cds" / "ALE_cds.conllu")
    )

    sentence = None
    for candidate in corpus:
        if getattr(candidate, "id", None) == "UTT_000001":
            sentence = candidate
            break

    assert sentence is not None

    tree_str = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert module.surface_tree_yield(tree_str) == [
        "Саше",
        "на",
        "колко",
        "си",
        "годинки",
    ]
    assert "(ADPP (ADP на) (WHQP (ADV колко)))" in tree_str
    assert "(VERB си) (NOUN годинки)" in tree_str


def test_build_structured_pos_tree_wraps_single_token_question_nominal_inside_sq():
    module = load_module()
    converter = module.load_dep_to_const_converter(module.DEFAULT_DEP_TO_CONST_ROOT)
    # Keep this regression independent of the archived projective-only export.
    corpus = pyconll.load_from_string(
        "# sent_id = 129\n"
        "# text = Костенурки ?\n"
        "1\tКостенурки\tкостенурка\tNOUN\tNcmpi\tDefinite=Ind|Gender=Masc|Number=Plur\t0\troot\t_\t_\n"
        "2\t?\t?\tPUNCT\tpunct\t_\t1\tpunct\t_\t_\n"
    )

    sentence = None
    for candidate in corpus:
        if getattr(candidate, "id", None) == "129":
            sentence = candidate
            break

    assert sentence is not None

    tree_str = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert tree_str == "(SQ (NOUNP (NOUN Костенурки)))"
    assert module.surface_tree_yield(tree_str) == ["Костенурки"]


def test_build_structured_pos_tree_keeps_single_token_wh_question_projection():
    module = load_module()
    token = DummySentenceToken("1", "Какво", "какво", "DET")
    sentence = [token]

    converter = SimpleNamespace(
        NotContainRootError=RuntimeError,
        NonProjError=RuntimeError,
        RootNonProjError=RuntimeError,
        sentence_tokens=lambda sentence, exclude_punct: sentence,
        nonprojective_included=lambda sentence: False,
        rootcross_included=lambda sentence: False,
        extract_head=lambda sentence: sentence[0],
        generate_tokens=lambda sentence, exclude_punct=False: "Какво",
        sentence_has_question_mark=lambda sentence: True,
        get_pos_nt=lambda token, preterminal=False: "DET" if preterminal else "DETP",
        right_converter=object(),
        flat_converter=object(),
        structured_converter=lambda sentence, head_token, get_nt, question_context=None: (
            "(SQ (WHNP (DET Какво)))"
        ),
    )

    def general_converter(converter_fn, sentence, get_nt, exclude_punct=False):
        raise AssertionError("Fallback converters should not be reached here.")

    converter.general_converter = general_converter

    actual = module.build_structured_pos_tree(
        sentence,
        converter,
        exclude_punct=True,
        add_root=False,
    )

    assert actual == "(SQ (WHNP (DET Какво)))"
