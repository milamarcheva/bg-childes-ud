from __future__ import annotations

import argparse
from functools import lru_cache
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DEP_TO_CONST_ROOT = SCRIPT_DIR / "third_party" / "dep_to_const"
DEFAULT_MORPHTOK_MODULE = "bg_morphtok"
MORPHTOK_MODULE_CHOICES = ("bg_morphtok", "bg_morphtok_verbtypes")
MORPHTOK_MODULE_ALIASES = {"bg_morphtok_verbtypes": "bg_morphtok"}
TREE_TOKEN_RE = re.compile(r"\(|\)|[^()\s]+")


def load_morphtok_module(module_name: str):
    resolved_module_name = MORPHTOK_MODULE_ALIASES.get(module_name, module_name)
    return importlib.import_module(resolved_module_name)


bg_morphtok = load_morphtok_module(DEFAULT_MORPHTOK_MODULE)
MORPHEMIC_NOMINAL_UPOS = bg_morphtok.NOMINAL_POS | {"DET", "PRON"}


def configure_morphtok(module_name: str) -> None:
    global bg_morphtok, MORPHEMIC_NOMINAL_UPOS

    bg_morphtok = load_morphtok_module(module_name)
    MORPHEMIC_NOMINAL_UPOS = bg_morphtok.NOMINAL_POS | {"DET", "PRON"}
    missing_feats_pipeline.cache_clear()


@dataclass
class BracketTree:
    label: str
    children: list["BracketTree | str"]

    def to_string(self) -> str:
        parts: list[str] = []
        for child in self.children:
            if isinstance(child, BracketTree):
                parts.append(child.to_string())
            else:
                parts.append(child)
        return f"({self.label} {' '.join(parts)})"


def parse_bracket_tree(tree_str: str) -> BracketTree:
    tokens = TREE_TOKEN_RE.findall(tree_str)
    index = 0

    def parse_node() -> BracketTree:
        nonlocal index
        if index >= len(tokens) or tokens[index] != "(":
            raise ValueError("Expected '(' while parsing tree.")
        index += 1
        if index >= len(tokens):
            raise ValueError("Unexpected end of tree after '('.")

        label = tokens[index]
        index += 1
        children: list[BracketTree | str] = []
        while index < len(tokens) and tokens[index] != ")":
            if tokens[index] == "(":
                children.append(parse_node())
            else:
                children.append(tokens[index])
                index += 1

        if index >= len(tokens) or tokens[index] != ")":
            raise ValueError("Expected ')' while parsing tree.")
        index += 1
        return BracketTree(label, children)

    tree = parse_node()
    if index != len(tokens):
        raise ValueError("Unexpected trailing tokens after tree parse.")
    return tree


def tree_yield(tree: BracketTree | str) -> list[str]:
    if isinstance(tree, str):
        return [tree]

    leaves: list[str] = []
    for child in tree.children:
        leaves.extend(tree_yield(child))
    return leaves


class SurfaceYieldMismatchError(AssertionError):
    """Raised when a constituency tree changes the sentence's token order."""


def is_phrase_projection_label(label: str | None) -> bool:
    if not label:
        return False
    if label in {"SBAR", "VOC", "SQ"}:
        return True
    return label.endswith("P")


def surface_tree_yield(tree_str: str) -> list[str]:
    # Some dep-to-const outputs surface root-level sibling trees rather than a
    # single top-level node, e.g. "(PART Да) (ADPP ...)". Wrap them in a
    # temporary ROOT so yield validation can still inspect the left-to-right
    # terminals without forcing a fallback to a different converter.
    return tree_yield(parse_bracket_tree(f"(ROOT {tree_str})"))


def normalize_rootseq_tree(tree: BracketTree) -> BracketTree:
    normalized_children: list[BracketTree | str] = []
    for child in tree.children:
        if not isinstance(child, BracketTree):
            normalized_children.append(child)
            continue

        normalized_child = normalize_rootseq_tree(child)
        if child.label == "ROOTSEQ":
            normalized_children.extend(normalized_child.children)
            continue
        normalized_children.append(normalized_child)

    label = "ROOT" if tree.label == "ROOTSEQ" else tree.label
    return BracketTree(label, normalized_children)


def normalize_rootseq_tree_str(tree_str: str, *, add_root: bool) -> str:
    wrapped_tree = parse_bracket_tree(f"(ROOT {tree_str})")
    normalized_tree = normalize_rootseq_tree(wrapped_tree)

    if add_root:
        return normalized_tree.to_string()

    children_strs: list[str] = []
    for child in normalized_tree.children:
        if isinstance(child, BracketTree):
            children_strs.append(child.to_string())
        else:
            children_strs.append(child)
    return " ".join(children_strs)


def assert_surface_yield(tree_str: str, expected_tokens: list[str]) -> None:
    actual_tokens = surface_tree_yield(tree_str)
    if actual_tokens != expected_tokens:
        raise SurfaceYieldMismatchError(
            f"Yield mismatch: expected {expected_tokens}, got {actual_tokens} "
            f"for tree {tree_str}"
        )


def wrap_single_token_tree(tree_str: str, token, converter_module) -> str:
    phrase_label = converter_module.get_pos_nt(token)
    preterminal_label = converter_module.get_pos_nt(token, preterminal=True)

    tree = parse_bracket_tree(tree_str)
    if not is_phrase_projection_label(tree.label):
        return BracketTree(phrase_label, [tree]).to_string()

    if len(tree.children) != 1:
        return tree.to_string()

    child = tree.children[0]
    if isinstance(child, str):
        lexical_tree = BracketTree(preterminal_label, [child])
        if phrase_label == tree.label:
            return BracketTree(tree.label, [lexical_tree]).to_string()
        return BracketTree(tree.label, [BracketTree(phrase_label, [lexical_tree])]).to_string()

    if is_phrase_projection_label(child.label):
        return tree.to_string()

    if phrase_label == tree.label:
        return tree.to_string()

    return BracketTree(tree.label, [BracketTree(phrase_label, [child])]).to_string()


def is_preterminal(tree: BracketTree) -> bool:
    return len(tree.children) == 1 and isinstance(tree.children[0], str)


def sanitize_surface(text: str) -> str:
    return (
        text.replace("(", "-LRB-")
        .replace(")", "-RRB-")
        .replace("（", "-LRB-")
        .replace("）", "-RRB-")
        .replace(" ", "")
    )


def normalize_segment(segment: str) -> str:
    return sanitize_surface(bg_morphtok.normalize(segment))


def filtered_analyses(
    analyses: list[bg_morphtok.TokenAnalysis],
    *,
    exclude_punct: bool,
) -> list[bg_morphtok.TokenAnalysis]:
    if not exclude_punct:
        return analyses
    return [analysis for analysis in analyses if analysis.upos != "PUNCT"]


def segments_for_analysis(
    analysis: bg_morphtok.TokenAnalysis,
    stemmer,
    lexicon: bg_morphtok.PosLexicon,
    *,
    base_form: str,
) -> list[str]:
    return [
        normalize_segment(segment)
        for segment in bg_morphtok.segment_analysis(
            analysis,
            stemmer,
            lexicon,
            base_form=base_form,
            separate_morphemes=True,
        )
    ]


def morpheme_tokens_for_analyses(
    analyses: list[bg_morphtok.TokenAnalysis],
    stemmer,
    lexicon: bg_morphtok.PosLexicon,
    *,
    base_form: str,
) -> list[str]:
    tokens: list[str] = []
    for analysis in analyses:
        tokens.extend(
            segments_for_analysis(
                analysis,
                stemmer,
                lexicon,
                base_form=base_form,
            )
        )
    return tokens


def prefix_label(prefix: str) -> str:
    if prefix == "най-":
        return "SUP"
    if prefix == "по-":
        return "CMP"
    return "PFX"


def nominal_definite_label(upos: str) -> str:
    if upos == "ADJ":
        return "JJDEF"
    if upos in {"NOUN", "PROPN", "NUM"}:
        return "NNDEF"
    return f"{upos}DEF"


def nominal_plural_label(upos: str) -> str:
    if upos == "ADJ":
        return "JJS"
    if upos in {"NOUN", "PROPN", "NUM"}:
        return "NNS"
    if upos == "PRON":
        return "PRONS"
    return f"{upos}S"


def is_article_segment(segment: str) -> bool:
    return segment in {normalize_segment(suffix) for suffix in bg_morphtok.ARTICLE_SUFFIXES}


def has_reduced_article_segment(
    analysis: bg_morphtok.TokenAnalysis,
    segments: list[str],
) -> bool:
    return (
        analysis.upos in {"ADJ", "DET", "PRON"}
        and len(segments) >= 2
        and segments[-1] in {normalize_segment(suffix) for suffix in bg_morphtok.REDUCED_ARTICLE_SUFFIXES}
    )


def nominal_plural_suffix_label(
    analysis: bg_morphtok.TokenAnalysis,
    segment: str,
) -> str:
    if analysis.feats.get("Number") == "Count":
        return "COUNT"
    return "DIV"


def lexical_child(preterminal_label: str, segment: str) -> BracketTree:
    return BracketTree(preterminal_label, [segment])


def build_default_split_tree(preterminal_label: str, segments: list[str]) -> BracketTree:
    if len(segments) == 1:
        return BracketTree(preterminal_label, [segments[0]])

    children: list[BracketTree | str] = [lexical_child(preterminal_label, segments[0])]
    children.extend(BracketTree("AFF", [segment]) for segment in segments[1:])
    return BracketTree(preterminal_label, children)


def build_verb_tree(preterminal_label: str, segments: list[str]) -> BracketTree:
    if len(segments) == 1:
        return BracketTree(preterminal_label, [segments[0]])

    # Verbal morphemes are represented as lexical base plus agreement or other
    # inflectional material, e.g. VERB -> VB + AGR.
    children: list[BracketTree | str] = [BracketTree("VB", [segments[0]])]
    children.extend(BracketTree("AGR", [segment]) for segment in segments[1:])
    return BracketTree(preterminal_label, children)


def build_plural_nominal_tree(
    preterminal_label: str,
    analysis: bg_morphtok.TokenAnalysis,
    core_segments: list[str],
) -> BracketTree:
    plural_label = nominal_plural_label(analysis.upos)
    if len(core_segments) == 1:
        # Irregular plurals like деца/очи are already plural lexical bases.
        if analysis.upos == "NOUN" and bg_morphtok.is_irregular_plural_base(
            analysis, core_segments[0]
        ):
            return BracketTree(plural_label, [core_segments[0]])
        return BracketTree(plural_label, [lexical_child(preterminal_label, core_segments[0])])

    children: list[BracketTree | str] = [lexical_child(preterminal_label, core_segments[0])]
    for segment in core_segments[1:]:
        children.append(
            BracketTree(nominal_plural_suffix_label(analysis, segment), [segment])
        )
    return BracketTree(plural_label, children)


def build_nominal_core_tree(
    preterminal_label: str,
    analysis: bg_morphtok.TokenAnalysis,
    core_segments: list[str],
) -> BracketTree:
    if not core_segments:
        return BracketTree(preterminal_label, [""])

    if analysis.feats.get("Number") in {"Plur", "Count"}:
        return build_plural_nominal_tree(preterminal_label, analysis, core_segments)

    return build_default_split_tree(preterminal_label, core_segments)


def build_nominal_tree(
    preterminal_label: str,
    analysis: bg_morphtok.TokenAnalysis,
    segments: list[str],
) -> BracketTree:
    article_segment = None
    core_segments = list(segments)
    has_article_suffix = (
        analysis.feats.get("Definite") == "Def"
        or has_reduced_article_segment(analysis, core_segments)
    )

    # Definite nominals project a dedicated outer layer with the article as its
    # right-hand child. The inner core may itself be plural or count-marked.
    if (
        has_article_suffix
        and len(core_segments) >= 2
        and is_article_segment(core_segments[-1])
    ):
        article_segment = core_segments.pop()

    core_tree = build_nominal_core_tree(preterminal_label, analysis, core_segments)
    if article_segment is None:
        return core_tree

    return BracketTree(
        nominal_definite_label(analysis.upos),
        [core_tree, BracketTree("DET", [article_segment])],
    )


def build_prefixed_tree(
    preterminal_label: str,
    prefixes: list[str],
    core_tree: BracketTree,
) -> BracketTree:
    children: list[BracketTree | str] = [
        BracketTree(prefix_label(prefix), [prefix]) for prefix in prefixes
    ]
    children.append(core_tree)
    return BracketTree(preterminal_label, children)


def build_morphemic_preterminal(
    preterminal_label: str,
    analysis: bg_morphtok.TokenAnalysis,
    segments: list[str],
) -> BracketTree:
    if not segments:
        return BracketTree(preterminal_label, [""])

    prefixes: list[str] = []
    core_segments = list(segments)
    while core_segments and core_segments[0] in {"по-", "най-"}:
        prefixes.append(core_segments.pop(0))

    if not core_segments:
        core_tree = BracketTree(preterminal_label, prefixes)
    elif analysis.upos in bg_morphtok.VERB_POS:
        core_tree = build_verb_tree(preterminal_label, core_segments)
    elif analysis.upos in MORPHEMIC_NOMINAL_UPOS:
        core_tree = build_nominal_tree(preterminal_label, analysis, core_segments)
    else:
        core_tree = build_default_split_tree(preterminal_label, core_segments)

    if not prefixes:
        return core_tree
    return build_prefixed_tree(preterminal_label, prefixes, core_tree)


def is_split_verbal_preterminal(tree: BracketTree) -> bool:
    if tree.label not in {"VERB", "AUX"}:
        return False
    return any(isinstance(child, BracketTree) for child in tree.children)


def postprocess_verbal_wrappers(tree: BracketTree) -> BracketTree:
    rewritten_children: list[BracketTree | str] = []
    for child in tree.children:
        if isinstance(child, BracketTree):
            rewritten_children.append(postprocess_verbal_wrappers(child))
        else:
            rewritten_children.append(child)

    tree = BracketTree(tree.label, rewritten_children)
    if tree.label != "VERBP":
        return tree

    has_aux_child = any(
        isinstance(child, BracketTree)
        and child.label == "AUX"
        and is_preterminal(child)
        for child in tree.children
    )
    if not has_aux_child:
        return tree

    adjusted_children: list[BracketTree | str] = []
    for child in tree.children:
        if isinstance(child, BracketTree) and child.label == "VERB" and is_split_verbal_preterminal(child):
            adjusted_children.append(BracketTree("VERBP", [child]))
        else:
            adjusted_children.append(child)
    return BracketTree(tree.label, adjusted_children)


def rewrite_tree_with_morphemes(
    tree: BracketTree,
    analyses: list[bg_morphtok.TokenAnalysis],
    stemmer,
    lexicon: bg_morphtok.PosLexicon,
    *,
    base_form: str,
    state: dict[str, int] | None = None,
) -> BracketTree:
    if state is None:
        state = {"index": 0}

    if is_preterminal(tree):
        if state["index"] >= len(analyses):
            raise ValueError("Preterminal/analysis alignment ran out of analyses.")
        analysis = analyses[state["index"]]
        state["index"] += 1
        segments = segments_for_analysis(
            analysis,
            stemmer,
            lexicon,
            base_form=base_form,
        )
        return build_morphemic_preterminal(tree.label, analysis, segments)

    rewritten_children: list[BracketTree | str] = []
    for child in tree.children:
        if isinstance(child, BracketTree):
            rewritten_children.append(
                rewrite_tree_with_morphemes(
                    child,
                    analyses,
                    stemmer,
                    lexicon,
                    base_form=base_form,
                    state=state,
                )
            )
        else:
            rewritten_children.append(child)
    return BracketTree(tree.label, rewritten_children)


def rewrite_constituency_tree(
    tree_str: str,
    analyses: list[bg_morphtok.TokenAnalysis],
    stemmer,
    lexicon: bg_morphtok.PosLexicon,
    *,
    base_form: str = "stem",
) -> str:
    tree = parse_bracket_tree(tree_str)
    rewritten = rewrite_tree_with_morphemes(
        tree,
        analyses,
        stemmer,
        lexicon,
        base_form=base_form,
    )
    rewritten = postprocess_verbal_wrappers(rewritten)
    expected_yield = morpheme_tokens_for_analyses(
        analyses,
        stemmer,
        lexicon,
        base_form=base_form,
    )
    actual_yield = tree_yield(rewritten)
    assert actual_yield == expected_yield, (
        f"Morphemic yield mismatch: expected {expected_yield}, got {actual_yield}"
    )
    return rewritten.to_string()


def load_dep_to_const_converter(dep_to_const_root: Path):
    converter_path = dep_to_const_root / "src" / "converter.py"
    if not converter_path.is_file():
        raise FileNotFoundError(
            f"Could not find dep-to-const converter at {converter_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "dep_to_const_converter",
        converter_path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_structured_pos_tree(
    sentence,
    converter_module,
    *,
    exclude_punct: bool,
    add_root: bool,
) -> str:
    kept_tokens = converter_module.sentence_tokens(sentence, exclude_punct)
    if len(kept_tokens) == 0:
        raise converter_module.NotContainRootError
    if converter_module.nonprojective_included(kept_tokens):
        raise converter_module.NonProjError
    if converter_module.rootcross_included(kept_tokens):
        raise converter_module.RootNonProjError

    head_token = converter_module.extract_head(kept_tokens)
    if head_token is None:
        raise converter_module.NotContainRootError

    expected_tokens = converter_module.generate_tokens(
        kept_tokens,
        exclude_punct=False,
    ).split()
    matrix_question = converter_module.sentence_has_question_mark(sentence)
    default_context = {
        "matrix_question": matrix_question,
        "root_id": head_token.id,
    }
    fallback_context = {
        "matrix_question": False,
        "root_id": head_token.id,
    }

    candidates: list[tuple[str, Callable[[], str]]] = [
        (
            "structured",
            lambda: converter_module.structured_converter(
                kept_tokens,
                head_token,
                converter_module.get_pos_nt,
                question_context=default_context,
            ).rstrip(),
        )
    ]
    if matrix_question:
        candidates.append(
            (
                "structured-no-question-normalization",
                lambda: converter_module.structured_converter(
                    kept_tokens,
                    head_token,
                    converter_module.get_pos_nt,
                    question_context=fallback_context,
                ).rstrip(),
            )
        )
    candidates.extend(
        [
            (
                "right-branching-fallback",
                lambda: converter_module.general_converter(
                    converter_module.right_converter,
                    sentence,
                    converter_module.get_pos_nt,
                    exclude_punct=exclude_punct,
                ),
            ),
            (
                "flat-fallback",
                lambda: converter_module.general_converter(
                    converter_module.flat_converter,
                    sentence,
                    converter_module.get_pos_nt,
                    exclude_punct=exclude_punct,
                ),
            ),
        ]
    )

    tree_str = None
    first_surface_mismatch: SurfaceYieldMismatchError | None = None
    first_other_error: Exception | None = None
    chosen_strategy = None
    for strategy, builder in candidates:
        try:
            candidate_tree = builder()
            assert_surface_yield(candidate_tree, expected_tokens)
        except SurfaceYieldMismatchError as exc:
            if first_surface_mismatch is None:
                first_surface_mismatch = exc
            continue
        except Exception as exc:  # pragma: no cover - defensive fallback capture
            if first_other_error is None:
                first_other_error = exc
            continue

        tree_str = candidate_tree
        chosen_strategy = strategy
        break

    if tree_str is None:
        if first_surface_mismatch is not None:
            raise first_surface_mismatch
        if first_other_error is not None:
            raise first_other_error
        raise RuntimeError("Could not build a surface-order-preserving constituency tree.")

    if chosen_strategy != "structured":
        sent_id = getattr(sentence, "id", None) or "unknown"
        print(
            "[fallback] "
            f"{sent_id}: using {chosen_strategy} to preserve dependency token "
            "order before morpheme splitting",
            file=sys.stderr,
        )

    if len(kept_tokens) == 1:
        tree_str = wrap_single_token_tree(tree_str, kept_tokens[0], converter_module)
    return normalize_rootseq_tree_str(tree_str, add_root=add_root)


@lru_cache(maxsize=1)
def missing_feats_pipeline():
    # Reuse one pretokenized CLASSLA pipeline for FEATS backfilling.
    return bg_morphtok.build_pipeline(tokenize_pretokenized=True)


def predict_sentence_analyses(surface_tokens: list[str]) -> list[bg_morphtok.TokenAnalysis]:
    doc = missing_feats_pipeline()(" ".join(surface_tokens))
    return bg_morphtok.analyses_from_doc(doc)


def backfill_empty_feats_from_parser(
    sentence,
    analyses: list[bg_morphtok.TokenAnalysis],
    *,
    predictor: Callable[[list[str]], list[bg_morphtok.TokenAnalysis]] | None = None,
) -> list[bg_morphtok.TokenAnalysis]:
    if not any(not analysis.feats for analysis in analyses):
        return analyses

    if predictor is None:
        predictor = predict_sentence_analyses

    predicted = predictor([analysis.text for analysis in analyses])
    sent_id = getattr(sentence, "id", None) or "unknown"
    if len(predicted) != len(analyses):
        print(
            f"[missing-feats-skip] {sent_id}: parser returned {len(predicted)} "
            f"tokens for {len(analyses)} CoNLL-U words",
            file=sys.stderr,
        )
        return analyses

    for gold_analysis, predicted_analysis in zip(analyses, predicted):
        if gold_analysis.text != predicted_analysis.text:
            print(
                "[missing-feats-skip] "
                f"{sent_id}: parser token mismatch {predicted_analysis.text!r} "
                f"!= {gold_analysis.text!r}",
                file=sys.stderr,
            )
            return analyses

    filled_count = 0
    merged: list[bg_morphtok.TokenAnalysis] = []
    for gold_analysis, predicted_analysis in zip(analyses, predicted):
        if gold_analysis.feats or not predicted_analysis.feats:
            merged.append(gold_analysis)
            continue
        merged.append(
            bg_morphtok.TokenAnalysis(
                text=gold_analysis.text,
                lemma=gold_analysis.lemma,
                upos=gold_analysis.upos,
                feats=predicted_analysis.feats,
            )
        )
        filled_count += 1

    if filled_count:
        print(
            "[missing-feats] "
            f"{sent_id}: filled FEATS for {filled_count} token(s) while "
            "preserving lemma and UPOS",
            file=sys.stderr,
        )
    return merged


def sentence_analyses_from_pyconll(
    sentence,
    *,
    missing_feats_predictor: Callable[[list[str]], list[bg_morphtok.TokenAnalysis]] | None = None,
) -> list[bg_morphtok.TokenAnalysis]:
    def token_feats(token) -> dict[str, str]:
        raw_feats = getattr(token, "feats", None)
        if not raw_feats:
            return {}
        if isinstance(raw_feats, str):
            return bg_morphtok.parse_feats(raw_feats)

        try:
            items = raw_feats.items()
        except AttributeError:
            return bg_morphtok.parse_feats(str(raw_feats))

        feats: dict[str, str] = {}
        for key, values in items:
            if not values:
                continue
            if isinstance(values, (set, list, tuple)):
                value = ",".join(sorted(str(value) for value in values))
            else:
                value = str(values)
            if key == "Number" and value == "Plu":
                value = "Plur"
            feats[key] = value
        return feats

    analyses: list[bg_morphtok.TokenAnalysis] = []
    for token in sentence:
        if token.is_multiword():
            continue
        analyses.append(
            bg_morphtok.TokenAnalysis(
                text=token.form or "",
                lemma=(token.lemma if token.lemma and token.lemma != "_" else token.form) or "",
                upos=token.upos or "X",
                feats=token_feats(token),
            )
        )
    return backfill_empty_feats_from_parser(
        sentence,
        analyses,
        predictor=missing_feats_predictor,
    )


def sentence_to_morphemic_constituency(
    sentence,
    converter_module,
    stemmer,
    lexicon: bg_morphtok.PosLexicon,
    *,
    exclude_punct: bool,
    add_root: bool,
    base_form: str,
) -> tuple[str, str]:
    analyses = filtered_analyses(
        sentence_analyses_from_pyconll(sentence),
        exclude_punct=exclude_punct,
    )
    structured_tree = build_structured_pos_tree(
        sentence,
        converter_module,
        exclude_punct=exclude_punct,
        add_root=add_root,
    )
    morphemic_tree = rewrite_constituency_tree(
        structured_tree,
        analyses,
        stemmer,
        lexicon,
        base_form=base_form,
    )
    morpheme_tokens = " ".join(
        morpheme_tokens_for_analyses(
            analyses,
            stemmer,
            lexicon,
            base_form=base_form,
        )
    )
    return morphemic_tree, morpheme_tokens


def find_conllu_files(source_path: Path) -> list[Path]:
    if source_path.is_file() and source_path.suffix == ".conllu":
        return [source_path]
    return sorted(source_path.glob("**/*.conllu"))


def output_base_path(source_path: Path, conllu_file: Path, output_root: Path) -> Path:
    if source_path.is_file():
        relative = Path(conllu_file.stem)
    else:
        relative = conllu_file.relative_to(source_path).with_suffix("")
    return output_root / relative


def convert_conllu_files(args) -> None:
    try:
        import pyconll
    except ImportError as exc:
        raise ImportError(
            "Could not import 'pyconll'. Install it in the active environment."
        ) from exc

    converter_module = load_dep_to_const_converter(args.dep_to_const_root)
    lexicon = bg_morphtok.PosLexicon.from_file(args.lexicon)
    stemmer = bg_morphtok.build_stemmer(
        rules=args.bulstem_rules,
        min_freq=args.bulstem_min_freq,
        left_context=args.bulstem_left_context,
    )

    source_path = Path(args.source_path)
    output_root = Path(args.output_path)

    for conllu_file in find_conllu_files(source_path):
        corpus = pyconll.load_from_file(str(conllu_file))
        base_path = output_base_path(source_path, conllu_file, output_root)
        base_path.parent.mkdir(parents=True, exist_ok=True)

        parse_path = base_path.with_suffix(".txt")
        tokens_path = Path(str(base_path) + ".tokens")
        kept_conllu_path = (
            base_path.with_suffix(".conllu") if args.write_kept_conllu else None
        )
        skipped_path = (
            Path(str(base_path) + ".skipped.tsv") if args.skip_errors else None
        )
        converted_count = 0
        skipped_rows: list[tuple[int, str, str, str]] = []

        with parse_path.open("w", encoding="utf-8") as parse_out, tokens_path.open(
            "w", encoding="utf-8"
        ) as token_out:
            kept_out = None
            if kept_conllu_path is not None:
                kept_out = kept_conllu_path.open("w", encoding="utf-8")
            try:
                for sent_index, sentence in enumerate(corpus, start=1):
                    try:
                        constituency_tree, output_tokens = sentence_to_morphemic_constituency(
                            sentence,
                            converter_module,
                            stemmer,
                            lexicon,
                            exclude_punct=not args.include_punct,
                            add_root=args.add_root,
                            base_form=args.base_form,
                        )
                    except Exception as exc:
                        if not args.skip_errors:
                            raise
                        sent_id = getattr(sentence, "id", None) or f"sent_{sent_index}"
                        error_message = str(exc) or repr(exc)
                        skipped_rows.append(
                            (
                                sent_index,
                                sent_id,
                                type(exc).__name__,
                                error_message,
                            )
                        )
                        print(
                            f"[skip] {conllu_file.name} sentence {sent_index} "
                            f"({sent_id}): {type(exc).__name__}: {error_message}",
                            file=sys.stderr,
                        )
                        continue

                    converted_count += 1
                    parse_out.write(constituency_tree)
                    parse_out.write("\n")
                    token_out.write(output_tokens)
                    token_out.write("\n")

                    if kept_out is not None:
                        kept_out.write(sentence.conll().rstrip())
                        kept_out.write("\n\n")
            finally:
                if kept_out is not None:
                    kept_out.close()

        if skipped_path is not None:
            with skipped_path.open("w", encoding="utf-8") as skipped_out:
                skipped_out.write("sentence_index\tsent_id\terror_type\terror_message\n")
                for sent_index, sent_id, error_type, error_message in skipped_rows:
                    safe_message = error_message.replace("\t", " ").replace("\n", " ")
                    skipped_out.write(
                        f"{sent_index}\t{sent_id}\t{error_type}\t{safe_message}\n"
                    )

        if args.skip_errors:
            print(
                f"[done] {conllu_file.name}: converted {converted_count}, "
                f"skipped {len(skipped_rows)}"
            )
        else:
            print(f"[done] {conllu_file.name}: converted {converted_count}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Bulgarian CoNLL-U parses into morphemically tokenized "
            "constituency parses by combining dep-to-const structured POS trees "
            "with bg_morphtok segmentation."
        )
    )
    parser.add_argument("--source_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument(
        "--morphtok-module",
        choices=MORPHTOK_MODULE_CHOICES,
        default=DEFAULT_MORPHTOK_MODULE,
        help=(
            "Tokenizer module used for morphemic segmentation. "
            "Default: bg_morphtok."
        ),
    )
    parser.add_argument(
        "--dep-to-const-root",
        type=Path,
        default=DEFAULT_DEP_TO_CONST_ROOT,
        help="Path to a dep-to-const checkout. Defaults to the bundled converter.",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=None,
        help="Optional CHILDES-derived lexicon for the selected morpheme tokenizer.",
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
        "--base-form",
        choices=("stem", "lemma", "lemma-nominalonly"),
        default="stem",
        help="Passed through to bg_morphtok for the lexical base choice.",
    )
    parser.add_argument(
        "--include-punct",
        action="store_true",
        help="Keep punctuation in the structured parse and morpheme yield.",
    )
    parser.add_argument(
        "--add-root",
        dest="add_root",
        action="store_true",
        default=True,
        help="Wrap each sentence in a top-level ROOT node. Default: enabled.",
    )
    parser.add_argument(
        "--no-add-root",
        dest="add_root",
        action="store_false",
        help="Do not wrap each sentence in ROOT.",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help=(
            "Skip sentences that fail dep-to-const or morphemic rewriting and "
            "continue converting the rest."
        ),
    )
    parser.add_argument(
        "--write-kept-conllu",
        action="store_true",
        help=(
            "Write the successfully converted sentences to a matching .conllu "
            "file in the output directory. Useful for aligned viewer generation."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_morphtok(args.morphtok_module)
    if args.lexicon is None:
        args.lexicon = bg_morphtok.DEFAULT_LEXICON_PATH
    convert_conllu_files(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
