import os
from pathlib import Path
import re
import unicodedata
try:
    from pyconll.util import find_nonprojective_deps
except ImportError:
    find_nonprojective_deps = None

try:
    from nltk.tree import Tree
except ImportError:
    class Tree:
        def __init__(self, label, children):
            self.label = label
            self.children = children

        def pformat(self, margin=70):
            child_str = ' '.join(
                child.pformat(margin=margin) if isinstance(child, Tree) else str(child)
                for child in self.children)
            return f'({self.label} {child_str})'

class NonProjError(Exception):
    pass


class RootNonProjError(Exception):
    pass


class CFContainedError(Exception):
    pass


class ContainNoneError(Exception):
    pass


class NotContainRootError(Exception):
    pass


TREE_LEAF_RE = re.compile(r'\([^()\s]+ ([^()\s]+)\)')


def keep_token(token, exclude_punct=False):
    if token.is_multiword():
        return False
    if not exclude_punct:
        return True
    return not (token.upos == 'PUNCT' and token.form != '-')


def sentence_tokens(sentence, exclude_punct=False):
    return [token for token in sentence if keep_token(token, exclude_punct)]


def nonprojective_included(sentence):
    kept_ids = {int(token.id) for token in sentence}
    arcs = []
    for token in sentence:
        try:
            dep = int(token.id)
            head = int(token.head)
        except (TypeError, ValueError):
            continue
        if head == 0:
            continue
        # If the head was filtered out (e.g., punctuation removal), ignore the arc.
        if head not in kept_ids:
            continue
        start, end = sorted((dep, head))
        arcs.append((start, end))
    for i in range(len(arcs)):
        a_start, a_end = arcs[i]
        for j in range(i + 1, len(arcs)):
            b_start, b_end = arcs[j]
            if (a_start < b_start < a_end < b_end) or (b_start < a_start < b_end < a_end):
                return True
    return False


def original_nonprojective_included(sentence):
    if find_nonprojective_deps is None:
        return nonprojective_included(sentence)
    try:
        return len(find_nonprojective_deps(sentence)) != 0
    except Exception:
        return nonprojective_included(sentence)

# Since pyconll package sometimes fail to censor non-projective dependency tree that contains crossing above root edge,
# function for handling this exception is defined here
def rootcross_included(sentence):
    if extract_head(sentence) is None:
        raise NotContainRootError
    root_id = int(extract_head(sentence).id)

    def is_crossing_root(token_id, head_id):
        return (token_id < root_id
                and root_id < head_id) or (token_id > root_id
                                           and root_id > head_id)

    for token in sentence:
        if token.is_multiword():
            continue
        try:
            head_id = int(token.head)
        except (TypeError, ValueError):
            continue
        if is_crossing_root(int(token.id), head_id):
            return True

    return False


def Cf_included(s):
    if s is None:
        raise ContainNoneError
    for c in s:
        if unicodedata.category(c) == "Cf":
            return True
    return False


def sentence_to_str(sentence):
    s = ""
    for token in sentence:
        if token.form is not None:
            s += token.form
            s += " "
    return s.rstrip()


def get_token_with_id(sentence, token_id):
    for token in sentence:
        if str(token_id) == token.id:
            return token


def extract_head(sentence):
    for token in sentence:
        if token.deprel == 'root':
            return token


def extract_children(sentence, parent_token):
    child_list = [int(parent_token.id)]
    for token in sentence:
        if token.head == parent_token.id:
            child_list.append(int(token.id))
    return sorted(child_list)


def extract_left_children(sentence, parent_token):
    child_list = extract_children(sentence, parent_token)
    return list(filter(lambda c_id: c_id < int(parent_token.id), child_list))


def extract_right_children(sentence, parent_token):
    child_list = extract_children(sentence, parent_token)
    return list(filter(lambda c_id: c_id > int(parent_token.id), child_list))


# 1. If a sentence includes control character, then raise Error because preprocess.py does not expect it. (This is not a sanitization, so ideally this procedure should be in other function.)
# 2. Convert all the parens into -LRB- or -RRB- to resolve ambiguity of phrase structure.
# 3. Remove space in form because preprocess.py expect each forms do not contain any space.
# - Space is contained at least in French_GSD, but they are numeric, therefore possibly not problematic.
def sanitize_form(form):
    if Cf_included(form):
        raise CFContainedError
    # if ' ' in form:
    #     logger.info(f'Space included in the form: {form}')
    return form.replace('(', '-LRB-').replace(')', '-RRB-').replace('（', '-LRB-').replace('）', '-RRB-').replace(' ', '')


def create_leaf(preterminal_nt, form):
    return f'({preterminal_nt} {sanitize_form(form)}) '


def create_leaf_with_Tree(preterminal_nt, form):
    return Tree(preterminal_nt, [sanitize_form(form)])


def get_X_nt(token, preterminal=False):
    return 'X'


def get_X_nt_og(token, preterminal=False):
    return 'X'


def get_pos_nt(token, preterminal=False):
    if preterminal:
        return f'{token.upos}'
    if token.upos in {'NOUN', 'PROPN', 'PRON'}:
        return 'NOUNP'
    return f'{token.upos}P'


def get_pos_nt_og(token, preterminal=False):
    return f'{token.upos}P'


def get_merge_pos_nt(token, preterminal=False):
    return get_pos_nt(token, preterminal).replace('PRON', 'NOUN').replace(
        'PROPN', 'NOUN').replace('DET', 'NOUN')


def get_merge_pos_nt_og(token, preterminal=False):
    return get_pos_nt_og(token, preterminal).replace(
        'PRONP', 'NOUNP').replace('PROPNP', 'NOUNP').replace('DETP', 'NOUNP')


def get_dep_nt(token, preterminal=False):
    return f'{token.deprel}'


def get_dep_nt_og(token, preterminal=False):
    return f'{token.deprel}'


SUBJECT_DEPRELS = {'nsubj', 'csubj'}
CORE_ARGUMENT_DEPRELS = {'obj', 'expl'}
INDIRECT_OBJECT_DEPRELS = {'iobj'}
CLAUSAL_COMPLEMENT_DEPRELS = {'ccomp', 'xcomp'}
PREDICATE_SUPPORT_DEPRELS = {'aux', 'cop'}
HIGH_ATTACHMENT_DEPRELS = {'discourse', 'vocative'}
NOMINAL_UPOS = {'NOUN', 'PROPN', 'PRON', 'DET', 'NUM', 'ADJ'}
COORDINATION_PUNCT_FORMS = {',', ';'}
SBAR_DEPRELS = CLAUSAL_COMPLEMENT_DEPRELS | {'acl', 'advcl'}
INTERROGATIVE_FORMS = {
    'кой', 'кого', 'коя', 'кое', 'кои',
    'какъв', 'каква', 'какво', 'какви',
    'чий', 'чия', 'чие', 'чии',
    'колко',
    'къде', 'кога', 'как', 'защо',
}
QUESTION_PARTICLE_FORMS = {'ли'}
NOMINAL_CONSTITUENT_UPOS = {'NOUN', 'PROPN', 'PRON'}


def base_deprel(token):
    return token.deprel.split(':', 1)[0]


def build_child_map(sentence):
    child_map = {token.id: [] for token in sentence}
    for token in sentence:
        child_map.setdefault(token.head, []).append(token)
    for children in child_map.values():
        children.sort(key=lambda child: int(child.id))
    return child_map


def build_subtree_spans(token, child_map, spans):
    if token.id in spans:
        return spans[token.id]

    start = int(token.id)
    end = int(token.id)
    for child in child_map.get(token.id, []):
        child_start, child_end = build_subtree_spans(child, child_map, spans)
        start = min(start, child_start)
        end = max(end, child_end)

    spans[token.id] = (start, end)
    return spans[token.id]


def span_for_token(token, spans):
    return spans[token.id]


def leaf_tree(token, get_nt):
    return create_leaf_with_Tree(get_nt(token, preterminal=True), token.form)


def branch_phrase(label, trees):
    tree = trees[0]
    for subtree in trees[1:]:
        tree = Tree(label, [tree, subtree])
    return tree


def collapse_components(label, components):
    if len(components) == 1:
        return components[0][3]

    segments = []
    current_kind = None
    current_trees = []

    for _, _, kind, tree in sorted(components, key=lambda item: (item[0], item[1])):
        if current_kind is None or kind == current_kind:
            current_kind = kind
            current_trees.append(tree)
            continue
        segments.append(branch_phrase(label, current_trees))
        current_kind = kind
        current_trees = [tree]

    segments.append(branch_phrase(label, current_trees))
    return branch_phrase(label, segments)


def attach_components_recursively(label, components):
    ordered_components = sorted(components, key=lambda item: (item[0], item[1]))
    tree = ordered_components[0][3]
    for _, _, _, subtree in ordered_components[1:]:
        tree = Tree(label, [tree, subtree])
    return tree


def right_branch_components(label, components):
    ordered_components = sorted(components, key=lambda item: (item[0], item[1]))
    tree = ordered_components[-1][3]
    for _, _, _, subtree in reversed(ordered_components[:-1]):
        tree = Tree(label, [subtree, tree])
    return tree


def wrap_special_attachment(token, tree):
    # Vocatives should keep their own projection even when they are realized by
    # a single nominal leaf, so they attach like other high clausal material.
    if base_deprel(token) == 'vocative':
        return Tree('VOC', [tree])
    return tree


def is_root_token(token, context):
    return bool(context) and not context.get('matrix_question') and token.id == context.get('root_id')


def wrap_root_high_tree(tree):
    # When a high attachment is floated all the way to the artificial ROOT level,
    # give bare interjections a phrase projection instead of leaving them inside
    # the nominal phrase they modified.
    if tree_label(tree) == 'INTJ':
        return Tree('INTJP', [tree])
    return tree


def format_tree_output(tree):
    if tree_label(tree) == 'ROOTSEQ':
        return ' '.join(
            child.pformat(margin=1e100) if isinstance(child, Tree) else str(child)
            for child in tree_children(tree)
        )
    return tree.pformat(margin=1e100)


def tree_children(tree):
    if hasattr(tree, 'children'):
        return tree.children
    return list(tree)


def tree_label(tree):
    if hasattr(tree, 'label'):
        label = tree.label
        return label() if callable(label) else label
    return None


def sentence_has_question_mark(sentence):
    for token in sentence:
        if token.is_multiword():
            continue
        if token.form == '?':
            return True
    return False


def is_matrix_question_root(token, context):
    if not context:
        return False
    return context.get('matrix_question') and token.id == context.get('root_id')


def is_interrogative_candidate(token, context):
    if not context or not context.get('matrix_question'):
        return False
    return token.form.lower() in INTERROGATIVE_FORMS


def get_question_phrase_label(token):
    if token.form.lower() == 'колко' or token.upos == 'NUM':
        return 'WHQP'
    if token.upos == 'ADV':
        return 'WHADVP'
    if token.upos in {'PRON', 'DET'}:
        return 'WHNP'
    return None


def get_nominal_phrase_label(token, get_nt):
    label = get_nt(token)
    if label in {'NOUNP', 'PROPNP', 'PRONP'}:
        return 'NOUNP'
    return label


def is_nominal_constituent_token(token):
    return token.upos in NOMINAL_CONSTITUENT_UPOS


def is_nominal_constituent_relation(token):
    return (base_deprel(token) in SUBJECT_DEPRELS
            or base_deprel(token) in CORE_ARGUMENT_DEPRELS
            or base_deprel(token) in INDIRECT_OBJECT_DEPRELS
            or base_deprel(token) == 'nmod'
            or token.deprel == 'root')


def wrap_nominal_constituent(token, tree, get_nt):
    if not is_nominal_constituent_token(token):
        return tree

    phrase_label = get_nominal_phrase_label(token, get_nt)
    if not phrase_label.endswith('P'):
        return tree
    if is_phrase_projection_label(tree_label(tree)):
        return tree
    return Tree(phrase_label, [tree])


def is_wh_nominal_modifier(parent_token, child, context):
    if not is_interrogative_candidate(child, context):
        return False
    if parent_token.upos not in {'NOUN', 'PROPN'}:
        return False
    if child.upos not in {'DET', 'PRON', 'NUM'} and child.form.lower() != 'колко':
        return False
    return base_deprel(child) in {'det', 'amod', 'nummod'}


def wrap_question_projection(token, tree, children, context):
    if not is_interrogative_candidate(token, context):
        return tree

    phrase_label = get_question_phrase_label(token)
    if phrase_label is None:
        return tree

    # Keep clause heads themselves as clauses; matrix extraction handles them
    # separately when they function as the interrogative predicate head.
    if children and is_clause_head(token, children):
        return tree

    return Tree(phrase_label, [tree])


def wraps_as_sbar(parent_token, child):
    child_deprel = base_deprel(child)

    # Clause-like verbal/adjectival dependents should project an SBAR layer
    # under verbal or adjectival predicates.
    if child_deprel in {'ccomp', 'xcomp', 'advcl'}:
        return parent_token.upos in {'VERB', 'AUX', 'ADJ'}

    # Clause-like nominal dependents such as acl/acl:relcl should project SBAR
    # inside the noun phrase headed by the modified nominal.
    if child_deprel == 'acl':
        return parent_token.upos in NOMINAL_UPOS

    return False


def build_attached_child_tree(sentence,
                              parent_token,
                              child,
                              get_nt,
                              child_map,
                              spans,
                              children=None,
                              context=None,
                              suppress_question_wrap=False):
    child_tree = build_structured_tree(
        sentence, child, get_nt, child_map, spans, children, context,
        suppress_question_wrap=suppress_question_wrap)
    if is_nominal_constituent_relation(child):
        child_tree = wrap_nominal_constituent(child, child_tree, get_nt)
    if wraps_as_sbar(parent_token, child):
        return Tree('SBAR', [child_tree])
    return child_tree


def component_for_tree(start, end, kind, tree):
    return (start, end, kind, tree)


def component_for_token(token, kind, tree, spans):
    start, end = span_for_token(token, spans)
    return component_for_tree(start, end, kind, tree)


def is_subject_child(token):
    return base_deprel(token) in SUBJECT_DEPRELS


def is_conjunct_child(token):
    return base_deprel(token) == 'conj'


def is_core_argument_child(token):
    return base_deprel(token) in CORE_ARGUMENT_DEPRELS


def is_indirect_object_child(token):
    return base_deprel(token) in INDIRECT_OBJECT_DEPRELS


def is_clausal_complement_child(token):
    return base_deprel(token) in CLAUSAL_COMPLEMENT_DEPRELS


def is_auxiliary_child(token):
    return base_deprel(token) in PREDICATE_SUPPORT_DEPRELS


def is_nominal_seed_modifier_child(token):
    return base_deprel(token) in {'det', 'amod', 'nummod'}


def is_negative_particle_child(token):
    return token.upos == 'PART' and token.form.lower() == 'не'


def is_question_particle_child(token):
    return token.upos == 'PART' and token.form.lower() in QUESTION_PARTICLE_FORMS


def is_high_attachment_child(token):
    if is_question_particle_child(token):
        return False
    return base_deprel(token) in HIGH_ATTACHMENT_DEPRELS or token.upos == 'INTJ'


def is_coordination_marker(token):
    if base_deprel(token) == 'cc':
        return True
    return base_deprel(token) == 'punct' and token.form in COORDINATION_PUNCT_FORMS


def is_clause_head(token, children):
    if token.upos in {'VERB', 'AUX'}:
        return True
    return any(is_subject_child(child) or base_deprel(child) == 'cop'
               for child in children)


def get_clause_phrase_label(token, children, get_nt):
    phrase_label = get_nominal_phrase_label(token, get_nt)

    # POS-style labels should still project a verbal phrase for finite,
    # auxiliary-headed, and copular clauses, even when the lexical head is
    # nonverbal (for example an adverb with an AUX copula child).
    if phrase_label.endswith('P'):
        if token.upos in {'VERB', 'AUX'}:
            return 'VERBP'
        if any(base_deprel(child) == 'cop' and child.upos == 'AUX'
               for child in children):
            return 'VERBP'

    return phrase_label


def is_adpositional_nominal(token, children):
    if token.upos not in NOMINAL_UPOS:
        return False
    return any(base_deprel(child) == 'case' for child in children)


def get_structured_phrase_label(token, children, get_nt):
    if is_clause_head(token, children):
        return get_clause_phrase_label(token, children, get_nt)

    if is_adpositional_nominal(token, children):
        case_children = [child for child in children if base_deprel(child) == 'case']
        return get_nt(case_children[0])

    return get_nominal_phrase_label(token, get_nt)


def get_nonverbal_clause_label(token, children, get_nt):
    if is_adpositional_nominal(token, children):
        case_children = [child for child in children if base_deprel(child) == 'case']
        return get_nt(case_children[0])
    return get_nominal_phrase_label(token, get_nt)


def build_projection_tree(sentence, token, get_nt, child_map, spans, children,
                          context=None):
    if not children:
        return leaf_tree(token, get_nt)

    if is_clause_head(token, children):
        return build_clause_tree(
            sentence, token, get_nt, child_map, spans, children, context)

    if is_adpositional_nominal(token, children):
        return build_adpositional_tree(
            sentence, token, get_nt, child_map, spans, children, context)

    return build_generic_tree(
        sentence, token, get_nt, child_map, spans, children, context)


def build_coordination_tree(sentence, token, get_nt, child_map, spans, children,
                            context=None):
    conjunct_children = [child for child in children if is_conjunct_child(child)]
    if not conjunct_children:
        return None

    base_children = [child for child in children if not is_conjunct_child(child)]
    coord_tree = build_projection_tree(
        sentence, token, get_nt, child_map, spans, base_children, context)
    coord_label = get_structured_phrase_label(token, base_children, get_nt)
    coord_start = min(
        [int(token.id)] + [span_for_token(child, spans)[0] for child in base_children])
    coord_end = max(
        [int(token.id)] + [span_for_token(child, spans)[1] for child in base_children])

    # Treat conjuncts as phrase-level coordination rather than ordinary dependents.
    # This yields structures like conjunct + cc + conjunct, and extends naturally
    # to additional conjuncts even when no overt coordinator is present.
    for conjunct in sorted(conjunct_children, key=lambda child: span_for_token(child, spans)):
        conjunct_children_all = child_map.get(conjunct.id, [])
        marker_children = [
            child for child in conjunct_children_all if is_coordination_marker(child)
        ]
        conjunct_core_children = [
            child for child in conjunct_children_all if not is_coordination_marker(child)
        ]

        marker_components = [
            component_for_token(
                child,
                'marker',
                build_structured_tree(
                    sentence, child, get_nt, child_map, spans, context=context),
                spans)
            for child in marker_children
        ]
        conjunct_tree = build_structured_tree(
            sentence, conjunct, get_nt, child_map, spans, conjunct_core_children,
            context=context)
        step_components = [
            component_for_tree(coord_start, coord_end, 'coord', coord_tree),
            *marker_components,
            component_for_token(conjunct, 'conj', conjunct_tree, spans),
        ]
        ordered_step = sorted(step_components, key=lambda item: (item[0], item[1]))
        coord_tree = Tree(coord_label, [component[3] for component in ordered_step])
        coord_start = min(component[0] for component in step_components)
        coord_end = max(component[1] for component in step_components)

    return coord_tree


def build_structured_tree(sentence, token, get_nt, child_map, spans,
                          children=None, context=None,
                          suppress_question_wrap=False):
    if children is None:
        children = child_map.get(token.id, [])
    if not children:
        leaf = leaf_tree(token, get_nt)
        if not suppress_question_wrap:
            leaf = wrap_question_projection(
                token, leaf, children, context)
        return wrap_special_attachment(token, leaf)

    # Clause heads need clause-specific ordering and argument logic before any
    # coordination shortcut. If we coordinate them too early, later copulas,
    # particles, and adverbs can get trapped inside an overlapping base span
    # and surface after the conjunct.
    if not is_clause_head(token, children):
        coordination_tree = build_coordination_tree(
            sentence, token, get_nt, child_map, spans, children, context)
        if coordination_tree is not None:
            question_tree = coordination_tree
            if not suppress_question_wrap:
                question_tree = wrap_question_projection(
                    token, question_tree, children, context)
            return wrap_special_attachment(token, question_tree)

    tree = build_projection_tree(
        sentence, token, get_nt, child_map, spans, children, context)
    if not suppress_question_wrap:
        tree = wrap_question_projection(token, tree, children, context)
    return wrap_special_attachment(token, tree)


def build_generic_tree(sentence, token, get_nt, child_map, spans, children=None,
                       context=None):
    if children is None:
        children = child_map.get(token.id, [])
    if not children:
        return leaf_tree(token, get_nt)

    phrase_label = get_nt(token)
    core_children = [child for child in children if not is_high_attachment_child(child)]
    high_children = [child for child in children if is_high_attachment_child(child)]
    wh_nominal_child_ids = {
        child.id for child in core_children
        if is_wh_nominal_modifier(token, child, context)
    }

    # Default fallback: keep token order, but build binary local structure instead
    # of adding every dependent as a flat sibling.
    core_components = [
        component_for_tree(int(token.id), int(token.id), 'core',
                           leaf_tree(token, get_nt))
    ]
    for child in core_children:
        core_components.append(
            component_for_token(
                child,
                'core',
                build_attached_child_tree(
                    sentence, token, child, get_nt, child_map, spans,
                    context=context,
                    suppress_question_wrap=child.id in wh_nominal_child_ids),
                spans))

    core_tree = collapse_components(phrase_label, core_components)
    if wh_nominal_child_ids:
        core_tree = Tree('WHNP', tree_children(core_tree))
    if not high_children:
        return core_tree

    core_start = min(component[0] for component in core_components)
    core_end = max(component[1] for component in core_components)
    high_components = [
        component_for_token(
            child,
            'high',
            build_attached_child_tree(
                sentence, token, child, get_nt, child_map, spans,
                context=context),
            spans)
        for child in high_children
    ]

    # Discourse, vocatives, and interjections should sit higher than the phrase
    # they decorate. When several such items are siblings, attach them one by
    # one at the clause edge instead of grouping them into a single constituent.
    # If one falls inside the core span, surface order still wins locally.
    if all(component[1] < core_start or component[0] > core_end
           for component in high_components):
        root_core_tree = wrap_nominal_constituent(token, core_tree, get_nt)
        outer_components = high_components + [
            component_for_tree(core_start, core_end, 'phrase', root_core_tree)
        ]
        if is_root_token(token, context):
            ordered_outer = sorted(outer_components, key=lambda item: (item[0], item[1]))
            return Tree(
                'ROOTSEQ',
                [
                    wrap_root_high_tree(component[3]) if component[2] == 'high' else component[3]
                    for component in ordered_outer
                ],
            )
        outer_tree = attach_components_recursively(phrase_label, outer_components)
        if wh_nominal_child_ids:
            return Tree('WHNP', tree_children(outer_tree))
        return outer_tree

    full_tree = collapse_components(phrase_label, core_components + high_components)
    if wh_nominal_child_ids:
        return Tree('WHNP', tree_children(full_tree))
    return full_tree


def build_adpositional_tree(sentence, token, get_nt, child_map, spans, children,
                            context=None):
    case_children = [child for child in children if base_deprel(child) == 'case']
    other_children = [child for child in children if base_deprel(child) != 'case']
    high_children = [child for child in other_children if is_high_attachment_child(child)]
    nominal_children = [child for child in other_children if not is_high_attachment_child(child)]

    first_case_start = min(span_for_token(child, spans)[0] for child in case_children)
    prefix_children = [
        child for child in nominal_children
        if span_for_token(child, spans)[1] < first_case_start
    ]
    nominal_core_children = [
        child for child in nominal_children
        if child not in prefix_children
    ]

    # If a nominal is introduced by an adposition/case marker, project an ADP/PP
    # layer above the nominal core instead of leaving it as a plain nominal phrase.
    # Keep any material that truly precedes the adposition outside the PP core so
    # coordinated sequences like "и на зайо байо" stay in surface order.
    nominal_core = build_generic_tree(
        sentence, token, get_nt, child_map, spans,
        children=nominal_core_children, context=context)
    nominal_core = wrap_nominal_constituent(token, nominal_core, get_nt)
    if is_interrogative_candidate(token, context):
        question_label = get_question_phrase_label(token)
        if question_label is not None:
            nominal_core = Tree(question_label, [nominal_core])
    phrase_label = get_nt(case_children[0])
    pp_components = [
        component_for_token(
            child,
            'adposition',
            build_structured_tree(
                sentence, child, get_nt, child_map, spans, context=context),
            spans)
        for child in case_children
    ]

    nominal_start = min(
        [int(token.id)] + [span_for_token(child, spans)[0] for child in nominal_core_children])
    nominal_end = max(
        [int(token.id)] + [span_for_token(child, spans)[1] for child in nominal_core_children])
    pp_components.append(
        component_for_tree(nominal_start, nominal_end, 'nominal', nominal_core))
    pp_tree = collapse_components(phrase_label, pp_components)
    pp_start = min(component[0] for component in pp_components)
    pp_end = max(component[1] for component in pp_components)

    if prefix_children:
        prefix_components = [
            component_for_token(
                child,
                'prefix',
                build_structured_tree(
                    sentence, child, get_nt, child_map, spans, context=context),
                spans)
            for child in prefix_children
        ]
        wrapped_pp_components = prefix_components + [
            component_for_tree(pp_start, pp_end, 'phrase', pp_tree)
        ]
        pp_tree = attach_components_recursively(phrase_label, wrapped_pp_components)
        pp_start = min(component[0] for component in wrapped_pp_components)
        pp_end = max(component[1] for component in wrapped_pp_components)

    if not high_children:
        return pp_tree

    high_components = [
        component_for_token(
            child,
            'high',
            build_structured_tree(
                sentence, child, get_nt, child_map, spans, context=context),
            spans)
        for child in high_children
    ]

    if all(component[1] < pp_start or component[0] > pp_end
           for component in high_components):
        outer_components = high_components + [
            component_for_tree(pp_start, pp_end, 'phrase', pp_tree)
        ]
        if is_root_token(token, context):
            ordered_outer = sorted(outer_components, key=lambda item: (item[0], item[1]))
            return Tree(
                'ROOTSEQ',
                [
                    wrap_root_high_tree(component[3]) if component[2] == 'high' else component[3]
                    for component in ordered_outer
                ],
            )
        return attach_components_recursively(phrase_label, outer_components)

    return collapse_components(phrase_label, pp_components + high_components)


def build_clause_tree(sentence, token, get_nt, child_map, spans, children,
                      context=None):
    question_children = []
    extracted_question_head = None
    remaining_children = list(children)
    high_question_children = []
    question_case_children = []
    adopted_question_case_children = []
    adopted_question_child_id = None
    if is_matrix_question_root(token, context):
        question_children = [
            child for child in children if is_interrogative_candidate(child, context)
        ]
        remaining_children = [
            child for child in children if child not in question_children
        ]
        # Keep interrogatives inside the clause assembly whenever they fall
        # within the span of the remaining clause material. If such a WH item
        # is extracted as a top-level sibling, later span sorting can place it
        # after a predicate chunk that already covers its original position,
        # yielding orders like "И ги прави какво" or "А ме нарече как".
        inline_question_children = []
        if question_children and remaining_children:
            remaining_start = min(
                [int(token.id)] +
                [span_for_token(child, spans)[0] for child in remaining_children]
            )
            remaining_end = max(
                [int(token.id)] +
                [span_for_token(child, spans)[1] for child in remaining_children]
            )
            inline_question_children = [
                child for child in question_children
                if not (
                    span_for_token(child, spans)[1] < remaining_start
                    or span_for_token(child, spans)[0] > remaining_end
                )
            ]
        if inline_question_children:
            question_children = [
                child for child in question_children
                if child not in inline_question_children
            ]
            remaining_children.extend(inline_question_children)
            remaining_children.sort(key=lambda child: int(child.id))
        if is_interrogative_candidate(token, context):
            question_case_children = [
                child for child in remaining_children if base_deprel(child) == 'case'
            ]
            remaining_children = [
                child for child in remaining_children if child not in question_case_children
            ]
            candidate_high_question_children = [
                child for child in remaining_children if is_high_attachment_child(child)
            ]
            remaining_children = [
                child for child in remaining_children
                if child not in candidate_high_question_children
            ]
            if remaining_children:
                remaining_start = min(
                    [int(token.id)] +
                    [span_for_token(child, spans)[0] for child in remaining_children])
                remaining_end = max(
                    [int(token.id)] +
                    [span_for_token(child, spans)[1] for child in remaining_children])
                high_question_children = [
                    child for child in candidate_high_question_children
                    if span_for_token(child, spans)[1] < remaining_start
                    or span_for_token(child, spans)[0] > remaining_end
                ]
                inline_high_question_children = [
                    child for child in candidate_high_question_children
                    if child not in high_question_children
                ]
                remaining_children.extend(inline_high_question_children)
                remaining_children.sort(key=lambda child: int(child.id))
            else:
                high_question_children = candidate_high_question_children
        if is_interrogative_candidate(token, context) and any(
                base_deprel(child) == 'cop' for child in remaining_children):
            question_label = get_question_phrase_label(token)
            if question_label is not None:
                question_tree = leaf_tree(token, get_nt)
                question_start = int(token.id)
                question_end = int(token.id)
                if question_case_children:
                    question_tree = build_adpositional_tree(
                        sentence, token, get_nt, child_map, spans,
                        question_case_children, context)
                    question_start = min(
                        [int(token.id)] +
                        [span_for_token(child, spans)[0] for child in question_case_children])
                    question_end = max(
                        [int(token.id)] +
                        [span_for_token(child, spans)[1] for child in question_case_children])
                if tree_label(question_tree) != question_label:
                    question_tree = Tree(question_label, [question_tree])
                extracted_question_head = component_for_tree(
                    question_start, question_end, 'question', question_tree)
        elif question_children and any(
                base_deprel(child) == 'cop' for child in remaining_children):
            root_case_children = [
                child for child in remaining_children if base_deprel(child) == 'case'
            ]
            if root_case_children:
                first_question_child = min(
                    question_children,
                    key=lambda child: span_for_token(child, spans))
                first_question_start = span_for_token(first_question_child, spans)[0]
                adopted_question_case_children = [
                    child for child in root_case_children
                    if span_for_token(child, spans)[1] < first_question_start
                ]
                if adopted_question_case_children:
                    adopted_question_child_id = first_question_child.id
                    remaining_children = [
                        child for child in remaining_children
                        if child not in adopted_question_case_children
                    ]

    non_high_children = [
        child for child in remaining_children if not is_high_attachment_child(child)
    ]
    high_children = [
        child for child in remaining_children if is_high_attachment_child(child)
    ]
    inline_high_children = []
    if non_high_children:
        non_high_start = min(
            [int(token.id)] +
            [span_for_token(child, spans)[0] for child in non_high_children])
        non_high_end = max(
            [int(token.id)] +
            [span_for_token(child, spans)[1] for child in non_high_children])
        inline_high_children = [
            child for child in high_children
            if not (span_for_token(child, spans)[1] < non_high_start
                    or span_for_token(child, spans)[0] > non_high_end)
        ]
        high_children = [
            child for child in high_children if child not in inline_high_children
        ]

    subject_children = [child for child in non_high_children if is_subject_child(child)]
    predicate_children = [
        child for child in non_high_children if child not in subject_children
    ]
    predicate_children.extend(inline_high_children)
    predicate_children.sort(key=lambda child: int(child.id))

    phrase_label = get_clause_phrase_label(token, children, get_nt)
    local_predicate_label = get_nonverbal_clause_label(
        token, remaining_children, get_nt)
    predicate_components, seeded_child_ids = build_clause_seed_components(
        sentence, token, get_nt, child_map, spans, remaining_children,
        predicate_children, context, extracted_question_head)

    for child in predicate_children:
        if child.id in seeded_child_ids:
            continue
        child_tree = build_attached_child_tree(
            sentence, token, child, get_nt, child_map, spans, context=context)
        if is_core_argument_child(child):
            kind = 'core'
        elif is_auxiliary_child(child):
            kind = 'aux'
        elif is_indirect_object_child(child):
            kind = 'iobj'
        elif is_negative_particle_child(child):
            kind = 'neg'
        elif is_question_particle_child(child):
            kind = 'qpart'
        elif is_clausal_complement_child(child):
            kind = 'clausal'
        else:
            kind = 'peripheral'
        predicate_components.append(
            component_for_token(child, kind, child_tree, spans))

    subject_components = [
        component_for_token(
            child,
            'subject',
            build_attached_child_tree(
                sentence, token, child, get_nt, child_map, spans,
                context=context),
            spans)
        for child in subject_children
    ]
    clause_components = build_clause_components(
        sentence, phrase_label, local_predicate_label,
        predicate_components, subject_components,
        extracted_question_head=extracted_question_head)
    question_components = []
    for child in question_children:
        question_tree = build_attached_child_tree(
            sentence, token, child, get_nt, child_map, spans, context=context)
        question_start, question_end = span_for_token(child, spans)

        if child.id == adopted_question_child_id:
            adopted_child_children = list(child_map.get(child.id, []))
            question_tree = build_adpositional_tree(
                sentence,
                child,
                get_nt,
                child_map,
                spans,
                adopted_child_children + adopted_question_case_children,
                context)
            question_start = min(
                [question_start] +
                [span_for_token(case_child, spans)[0]
                 for case_child in adopted_question_case_children])
            question_end = max(
                [question_end] +
                [span_for_token(case_child, spans)[1]
                 for case_child in adopted_question_case_children])

        question_components.append(
            component_for_tree(question_start, question_end, 'question', question_tree))
    question_components.extend([
        component_for_token(
            child,
            'high-question',
            build_attached_child_tree(
                sentence, token, child, get_nt, child_map, spans, context=context),
            spans)
        for child in high_question_children
    ])
    if question_components:
        # Keep extracted matrix WH material in its original surface position
        # relative to the remaining clause instead of wrapping the whole clause
        # as a single sibling, which can shuffle yields in copular questions
        # like "Тез кои са".
        clause_components = sorted(
            clause_components + question_components,
            key=lambda item: (item[0], item[1]))

    # Clause-level recursion should keep left-edge predicate material in place
    # while still grouping a subject with the predicate that follows it. This
    # yields shapes like "ADVP (NP VP)" instead of "(ADVP NP) VP".
    clause_tree = right_branch_components(phrase_label, clause_components)
    clause_start = min(component[0] for component in clause_components)
    clause_end = max(component[1] for component in clause_components)

    if not high_children:
        return clause_tree

    high_components = [
        component_for_token(
            child,
            'high',
            build_attached_child_tree(
                sentence, token, child, get_nt, child_map, spans,
                context=context),
            spans)
        for child in high_children
    ]

    # Attach discourse particles, vocatives, and interjections to the whole
    # clause whenever they occur at the clause edge. Keep sibling particles and
    # vocatives recursive rather than forcing them into one flat side constituent.
    if all(component[1] < clause_start or component[0] > clause_end
           for component in high_components):
        outer_components = high_components + [
            component_for_tree(clause_start, clause_end, 'clause', clause_tree)
        ]
        return attach_components_recursively(phrase_label, outer_components)

    return collapse_components(phrase_label, clause_components + high_components)


def build_clause_components_without_question(sentence, phrase_label,
                                             local_predicate_label,
                                             predicate_components,
                                             subject_components):
    ordered_subjects = sorted(subject_components, key=lambda item: (item[0], item[1]))
    if not ordered_subjects:
        return [build_predicate_chunk(
            sentence, phrase_label, local_predicate_label, predicate_components)]

    ordered_predicate = sorted(predicate_components, key=lambda item: (item[0], item[1]))
    clause_components = []
    pending_predicate = []
    predicate_index = 0

    # Keep clausal subjects separate from the verbal predicate, but do not let
    # that separation change the surface order. Predicate material that falls
    # between subjects stays in its own local predicate chunk.
    for subject_component in ordered_subjects:
        subject_start = subject_component[0]
        while (predicate_index < len(ordered_predicate)
               and ordered_predicate[predicate_index][1] < subject_start):
            pending_predicate.append(ordered_predicate[predicate_index])
            predicate_index += 1

        if pending_predicate:
            clause_components.append(
                build_predicate_chunk(
                    sentence, phrase_label, local_predicate_label,
                    pending_predicate))
            pending_predicate = []

        clause_components.append(subject_component)

    pending_predicate.extend(ordered_predicate[predicate_index:])
    if pending_predicate:
        clause_components.append(
            build_predicate_chunk(
                sentence, phrase_label, local_predicate_label,
                pending_predicate))

    return clause_components


def build_clause_components(sentence, phrase_label, local_predicate_label,
                            predicate_components, subject_components,
                            extracted_question_head=None):
    if extracted_question_head is None:
        return build_clause_components_without_question(
            sentence, phrase_label, local_predicate_label,
            predicate_components, subject_components)

    question_start, question_end = extracted_question_head[0], extracted_question_head[1]
    left_predicate = [
        component for component in predicate_components
        if component[1] < question_start
    ]
    right_predicate = [
        component for component in predicate_components
        if component[0] > question_end
    ]
    left_subjects = [
        component for component in subject_components
        if component[1] < question_start
    ]
    right_subjects = [
        component for component in subject_components
        if component[0] > question_end
    ]

    clause_components = []
    if left_predicate or left_subjects:
        clause_components.extend(
            build_clause_components_without_question(
                sentence, phrase_label, local_predicate_label,
                left_predicate, left_subjects))
    clause_components.append(extracted_question_head)
    if right_predicate or right_subjects:
        clause_components.extend(
            build_clause_components_without_question(
                sentence, phrase_label, local_predicate_label,
                right_predicate, right_subjects))

    return clause_components


def chunk_contains_verbal_material(sentence, predicate_components):
    component_spans = [(component[0], component[1]) for component in predicate_components]
    for token in sentence:
        if token.is_multiword():
            continue
        token_id = int(token.id)
        if token.upos not in {'VERB', 'AUX'}:
            continue
        if any(start <= token_id <= end for start, end in component_spans):
            return True
    return False


def ensure_phrase_projection(label, tree):
    if tree_label(tree) == label:
        return tree
    if label and label.endswith('P'):
        return Tree(label, [tree])
    return tree


def is_phrase_projection_label(label):
    if not label:
        return False
    if label in {'SBAR', 'VOC', 'SQ'}:
        return True
    return label.endswith('P')


def normalize_sq_children(tree):
    wh_labels = {'WHNP', 'WHADVP', 'WHQP'}
    if tree_label(tree) in wh_labels:
        current = tree_children(tree)[0] if len(tree_children(tree)) == 1 else None
        high_children = []
        while current is not None:
            current_children = list(tree_children(current))
            if len(current_children) != 2 or tree_label(current_children[1]) not in {'VOC', 'INTJ'}:
                break
            high_children.insert(0, current_children[1])
            current = current_children[0]
        if high_children and current is not None:
            return [Tree(tree_label(tree), [current]), *high_children]
        return [tree]

    children = list(tree_children(tree))
    if tree_label(tree) != 'VERBP' or not children:
        return children

    core_tree, trailing_high_children = strip_sq_high_suffix(tree)
    if trailing_high_children:
        if core_tree is None:
            return trailing_high_children
        return [core_tree, *trailing_high_children]

    # Only expose top-level clause daughters directly under SQ when the left edge
    # is already an extracted WH phrase. Otherwise keep the outer VERBP intact so
    # right-edge objects and other predicate material do not become clause-level
    # sisters of the predicate chunk. Subjects may still surface at clause level
    # when the structured clause builder placed them there before SQ wrapping.
    if any(tree_label(child) in wh_labels for child in children[:-1]):
        last_child = children[-1]
        if not is_phrase_projection_label(tree_label(last_child)):
            children[-1] = Tree('VERBP', [last_child])
        return children

    return [tree]


def build_predicate_chunk(sentence, phrase_label, local_predicate_label,
                          predicate_components):
    chunk_label = phrase_label
    if phrase_label == 'VERBP' and not chunk_contains_verbal_material(
            sentence, predicate_components):
        chunk_label = local_predicate_label

    if any(component[2] == 'core' for component in predicate_components):
        chunk_tree, chunk_start, chunk_end = build_staged_predicate_tree(
            chunk_label, predicate_components)
        return component_for_tree(chunk_start, chunk_end, 'predicate', chunk_tree)

    chunk_start = min(component[0] for component in predicate_components)
    chunk_end = max(component[1] for component in predicate_components)
    chunk_tree = collapse_components(chunk_label, predicate_components)
    return component_for_tree(chunk_start, chunk_end, 'predicate', chunk_tree)


def build_clause_seed_components(sentence, token, get_nt, child_map, spans,
                                 clause_children, predicate_children,
                                 context=None, extracted_question_head=None):
    case_children = [
        child for child in predicate_children if base_deprel(child) == 'case'
    ]
    has_cop_child = any(base_deprel(child) == 'cop' for child in clause_children)
    cop_children = [
        child for child in predicate_children if base_deprel(child) == 'cop'
    ]

    if extracted_question_head is not None and cop_children:
        cop_child = cop_children[0]
        return [component_for_token(
            cop_child, 'core', leaf_tree(cop_child, get_nt), spans)], {cop_child.id}

    interrogative_advmod_children = [
        child for child in predicate_children
        if base_deprel(child) == 'advmod' and is_interrogative_candidate(child, context)
    ]

    # Some age questions surface a split nominal predicate where the adposition
    # and interrogative quantifier precede the copula, but the nominal head
    # itself follows it: "на колко си годинки". If we seed the full PP around
    # the nominal head here, the head noun is forced left of the copula. Keep
    # the leading "на колко" chunk separate so the later auxiliary layer can
    # place the copula before the nominal head while preserving surface order.
    if (
        case_children
        and cop_children
        and interrogative_advmod_children
        and any(int(cop_child.id) < int(token.id) for cop_child in cop_children)
    ):
        pp_label = get_nt(case_children[0])
        pp_components = [
            component_for_token(
                child,
                'adposition',
                build_structured_tree(
                    sentence, child, get_nt, child_map, spans, context=context),
                spans)
            for child in case_children
        ]
        pp_components.extend(
            component_for_token(
                child,
                'modifier',
                build_attached_child_tree(
                    sentence, token, child, get_nt, child_map, spans,
                    context=context),
                spans)
            for child in interrogative_advmod_children
        )
        prefix_tree = collapse_components(pp_label, pp_components)
        prefix_start = min(component[0] for component in pp_components)
        prefix_end = max(component[1] for component in pp_components)
        token_component = component_for_tree(
            int(token.id),
            int(token.id),
            'core',
            leaf_tree(token, get_nt),
        )
        return [
            component_for_tree(prefix_start, prefix_end, 'core', prefix_tree),
            token_component,
        ], {child.id for child in [*case_children, *interrogative_advmod_children]}

    # In copular clauses headed by a case-marked nominal/pronominal predicate,
    # project the ADP phrase first so forms like "за кого" stay constituent
    # before they combine with the copula. Keep nominal modifiers such as
    # demonstratives and adjectives inside that seeded PP/NP core; otherwise
    # they get attached later as clause-level siblings and can surface as
    # "на снимка тази" or "с коса червената".
    if case_children and has_cop_child:
        seed_children = [
            child for child in predicate_children
            if (
                base_deprel(child) == 'case'
                or is_nominal_seed_modifier_child(child)
                or (
                    base_deprel(child) == 'advmod'
                    and is_interrogative_candidate(child, context)
                )
            )
        ]
        seed_tree = build_adpositional_tree(
            sentence, token, get_nt, child_map, spans, seed_children, context)
        seed_start = min(
            [int(token.id)] + [span_for_token(child, spans)[0] for child in seed_children])
        seed_end = max(
            [int(token.id)] + [span_for_token(child, spans)[1] for child in seed_children])
        return [component_for_tree(seed_start, seed_end, 'core', seed_tree)], {
            child.id for child in seed_children
        }

    return [component_for_tree(int(token.id), int(token.id), 'core',
                               leaf_tree(token, get_nt))], set()


def build_staged_predicate_tree(phrase_label, predicate_components):
    core_components = [
        component for component in predicate_components if component[2] == 'core'
    ]
    layered_components = {
        'aux': [component for component in predicate_components if component[2] == 'aux'],
        'iobj': [component for component in predicate_components if component[2] == 'iobj'],
        'neg': [component for component in predicate_components if component[2] == 'neg'],
        'qpart': [
            component for component in predicate_components if component[2] == 'qpart'
        ],
        'clausal': [component for component in predicate_components if component[2] == 'clausal'],
        'peripheral': [
            component for component in predicate_components
            if component[2] == 'peripheral'
        ],
    }

    current_tree = collapse_components(phrase_label, core_components)
    current_start = min(component[0] for component in core_components)
    current_end = max(component[1] for component in core_components)
    consumed_components = list(core_components)

    # Prefer the lexical predicate plus direct object nucleus first, then attach
    # indirect objects, auxiliaries/copulas, the negative particle "не",
    # question particles like "ли", clausal complements, and looser modifiers
    # recursively whenever they lie outside the current span. This keeps "не"
    # grouped with the verbal nucleus and lets "ли" preserve its surface slot
    # instead of attaching as a clause-edge discourse item.
    for layer_name in ['iobj', 'aux', 'neg', 'qpart', 'clausal', 'peripheral']:
        components = layered_components[layer_name]
        if not components:
            continue

        if all(component[1] < current_start or component[0] > current_end
               for component in components):
            outer_components = components + [
                component_for_tree(current_start, current_end, 'phrase', current_tree)
            ]
            # Keep the consumed component inventory in sync with the recursive
            # tree so later inside-span layers cannot rebuild the predicate
            # from a stale subset and accidentally drop earlier material.
            consumed_components.extend(components)
            current_tree = attach_components_recursively(
                phrase_label, outer_components)
            current_start = min(component[0] for component in outer_components)
            current_end = max(component[1] for component in outer_components)
        else:
            consumed_components.extend(components)
            if layer_name == 'aux':
                # When an auxiliary sits between a left object and the lexical
                # verb, prefer obj (aux verb) over ((obj aux) verb), while
                # still preserving terminal order.
                current_tree = right_branch_components(
                    phrase_label, consumed_components)
            else:
                current_tree = collapse_components(
                    phrase_label, consumed_components)
            current_start = min(component[0] for component in consumed_components)
            current_end = max(component[1] for component in consumed_components)

    return current_tree, current_start, current_end


def is_sq_high_attachment_tree(tree):
    return tree_label(tree) in {'VOC', 'INTJ'}


def strip_sq_high_suffix(tree):
    if is_sq_high_attachment_tree(tree):
        return None, [tree]

    if tree_label(tree) != 'VERBP':
        return tree, []

    children = list(tree_children(tree))
    if len(children) != 2:
        return tree, []

    left_child, right_child = children
    stripped_right, trailing_high_children = strip_sq_high_suffix(right_child)

    if stripped_right is None:
        if is_sq_high_attachment_tree(left_child):
            return None, [left_child, *trailing_high_children]
        return left_child, trailing_high_children

    if is_sq_high_attachment_tree(stripped_right):
        trailing_high_children = [stripped_right, *trailing_high_children]
        stripped_right = None

    if stripped_right is None:
        if is_sq_high_attachment_tree(left_child):
            return None, [left_child, *trailing_high_children]
        return left_child, trailing_high_children

    if trailing_high_children:
        return Tree('VERBP', [left_child, stripped_right]), trailing_high_children

    return tree, []


def structured_converter(sentence, head_token, get_nt, question_context=None):
    child_map = build_child_map(sentence)
    spans = {}
    build_subtree_spans(head_token, child_map, spans)
    context = question_context or {
        'matrix_question': False,
        'root_id': head_token.id,
    }
    context.setdefault('root_id', head_token.id)
    tree = build_structured_tree(
        sentence, head_token, get_nt, child_map, spans, context=context)
    if context.get('matrix_question'):
        tree = Tree('SQ', normalize_sq_children(tree))
    return format_tree_output(tree)


def tree_yield(tree_str):
    return TREE_LEAF_RE.findall(tree_str)


def flat_converter_og(sentence, token, get_nt):
    # This is the original upstream flat conversion: the recursion itself is
    # unchanged from gifdog97/dep-to-const, and the original label policy is
    # supplied separately via the *_og label helpers.
    children = extract_children(sentence, token)
    if len(children) == 1:
        return create_leaf(get_nt(token), token.form)
    constituency = f'({get_nt(token)} '
    for child_id in children:
        if child_id == int(token.id):
            sub_constituency = create_leaf(get_nt(token), token.form)
        else:
            sub_constituency = flat_converter_og(
                sentence, get_token_with_id(sentence, child_id), get_nt)
        constituency += sub_constituency
    return constituency.rstrip() + ') '


def flat_converter(sentence, token, get_nt):
    children = extract_children(sentence, token)
    if len(children) == 1:
        return create_leaf(get_nt(token, preterminal=True), token.form)
    constituency = f'({get_nt(token)} '
    for child_id in children:
        if child_id == int(token.id):
            sub_constituency = create_leaf(get_nt(token, preterminal=True), token.form)
        else:
            sub_constituency = flat_converter(
                sentence, get_token_with_id(sentence, child_id), get_nt)
        constituency += sub_constituency
    return constituency.rstrip() + ') '


def make_phrase_from_left(sentence, token, left_children_ids,
                          right_children_ids, get_nt):
    if left_children_ids == []:
        if right_children_ids == []:
            return create_leaf_with_Tree(get_nt(token, preterminal=True), token.form)
        else:
            r_token = get_token_with_id(sentence, right_children_ids.pop(-1))
            return Tree(get_nt(token), [
                make_phrase_from_left(sentence, token, left_children_ids,
                                      right_children_ids, get_nt),
                make_phrase_from_left(
                    sentence, r_token, extract_left_children(
                        sentence, r_token),
                    extract_right_children(sentence, r_token), get_nt)
            ])

    l_token = get_token_with_id(sentence, left_children_ids.pop(0))
    return Tree(get_nt(token), [
        make_phrase_from_left(
            sentence, l_token, extract_left_children(sentence, l_token),
            extract_right_children(sentence, l_token), get_nt),
        make_phrase_from_left(sentence, token, left_children_ids,
                              right_children_ids, get_nt)
    ])


def make_phrase_from_right(sentence, token, left_children_ids,
                           right_children_ids, get_nt):
    if right_children_ids == []:
        if left_children_ids == []:
            return create_leaf_with_Tree(get_nt(token, preterminal=True), token.form)
        else:
            l_token = get_token_with_id(sentence, left_children_ids.pop(0))
            return Tree(get_nt(token), [
                make_phrase_from_right(
                    sentence, l_token, extract_left_children(
                        sentence, l_token),
                    extract_right_children(sentence, l_token), get_nt),
                make_phrase_from_right(sentence, token, left_children_ids,
                                       right_children_ids, get_nt),
            ])
    r_token = get_token_with_id(sentence, right_children_ids.pop(-1))
    return Tree(get_nt(token), [
        make_phrase_from_right(sentence, token, left_children_ids,
                               right_children_ids, get_nt),
        make_phrase_from_right(
            sentence, r_token, extract_left_children(sentence, r_token),
            extract_right_children(sentence, r_token), get_nt)
    ])


def left_converter(sentence, head_token, get_nt):
    return make_phrase_from_left(sentence, head_token,
                                 extract_left_children(sentence, head_token),
                                 extract_right_children(sentence, head_token),
                                 get_nt).pformat(margin=1e100)


def right_converter(sentence, head_token, get_nt):
    return make_phrase_from_right(sentence, head_token,
                                  extract_left_children(sentence, head_token),
                                  extract_right_children(sentence, head_token),
                                  get_nt).pformat(margin=1e100)


def general_converter_og(converter, sentence, get_nt, exclude_punct=False):
    # Match upstream gifdog97/dep-to-const exactly by default: convert the raw
    # sentence object directly, without the newer local token filtering layer.
    # If the user explicitly asks for punctuation exclusion, keep that local
    # extension but restrict it to flat_og only.
    working_sentence = sentence if not exclude_punct else sentence_tokens(
        sentence, exclude_punct)
    if len(working_sentence) == 0:
        raise NotContainRootError
    if original_nonprojective_included(working_sentence):
        raise NonProjError
    if rootcross_included(working_sentence):
        raise RootNonProjError
    head_token = extract_head(working_sentence)
    if head_token is None:
        raise NotContainRootError
    return converter(working_sentence, head_token, get_nt).rstrip()


def general_converter(converter, sentence, get_nt, exclude_punct=False):
    if converter == flat_converter_og:
        return general_converter_og(
            converter, sentence, get_nt, exclude_punct=exclude_punct)

    matrix_question = sentence_has_question_mark(sentence)
    filtered_sentence = sentence_tokens(sentence, exclude_punct)
    if len(filtered_sentence) == 0:
        raise NotContainRootError
    if nonprojective_included(filtered_sentence):
        raise NonProjError
    if rootcross_included(filtered_sentence):
        raise RootNonProjError
    head_token = extract_head(filtered_sentence)
    if head_token is None:
        raise NotContainRootError
    if converter == structured_converter:
        tree_str = converter(
            filtered_sentence,
            head_token,
            get_nt,
            question_context={
                'matrix_question': matrix_question,
                'root_id': head_token.id,
            }).rstrip()
    else:
        tree_str = converter(filtered_sentence, head_token, get_nt).rstrip()

    expected_yield = generate_tokens(filtered_sentence, exclude_punct=False).split()
    actual_yield = tree_yield(tree_str)
    assert actual_yield == expected_yield, (
        f'Yield mismatch: expected {expected_yield}, got {actual_yield} for tree {tree_str}'
    )
    return tree_str


def generate_tokens(sentence, exclude_punct=False):
    plain_sentence = ""
    for token in sentence:
        if not keep_token(token, exclude_punct):
            continue
        plain_sentence += sanitize_form(token.form) + ' '
    return plain_sentence.rstrip()


def setup_functions(args):
    if args.convert_method == 'flat':
        converter = flat_converter
        labelers = (
            get_X_nt,
            get_pos_nt,
            get_merge_pos_nt,
            get_dep_nt,
        )
    elif args.convert_method == 'flat_og':
        converter = flat_converter_og
        # flat_og restores the original upstream flat labeling policy, where
        # POS-style labels are phrase labels even on leaf nodes.
        labelers = (
            get_X_nt_og,
            get_pos_nt_og,
            get_merge_pos_nt_og,
            get_dep_nt_og,
        )
    elif args.convert_method == 'left':
        converter = left_converter
        labelers = (
            get_X_nt,
            get_pos_nt,
            get_merge_pos_nt,
            get_dep_nt,
        )
    elif args.convert_method == 'right':
        converter = right_converter
        labelers = (
            get_X_nt,
            get_pos_nt,
            get_merge_pos_nt,
            get_dep_nt,
        )
    elif args.convert_method == 'structured':
        converter = structured_converter
        labelers = (
            get_X_nt,
            get_pos_nt,
            get_merge_pos_nt,
            get_dep_nt,
        )
    else:
        raise ValueError(f'Unknown convert_method: {args.convert_method}')

    if args.without_label:
        get_nt = labelers[0]
    elif args.use_pos_label:
        get_nt = labelers[1]
    elif args.use_merged_pos_label:
        get_nt = labelers[2]
    elif args.use_dep_label:
        get_nt = labelers[3]
    else:
        raise ValueError('One labeling flag must be selected.')

    return converter, get_nt


def get_method_str(args):
    convert_method_str = args.convert_method
    if args.without_label:
        label_method_str = 'X'
    elif args.use_pos_label:
        label_method_str = 'POS'
    elif args.use_merged_pos_label:
        label_method_str = 'M_POS'
    elif args.use_dep_label:
        label_method_str = 'DEP'
    else:
        raise ValueError('One labeling flag must be selected.')
    return f'{convert_method_str}-{label_method_str}'


def find_conllu_files(source_path):
    p = Path(source_path)
    if p.is_file() and p.suffix == '.conllu':
        return [p]
    return [conllu_file for conllu_file in p.glob('**/*.conllu')]


def generate_path_info(args):
    files_to_convert = find_conllu_files(args.source_path)
    method_str = get_method_str(args)
    return files_to_convert, method_str, os.path.join(args.output_path,
                                                      method_str)
