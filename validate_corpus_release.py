#!/usr/bin/env python3
"""Check the published UD/PS corpus files without changing them.

Uses only the Python standard library. This checks release integrity and
alignment, not the linguistic correctness of the annotations or UD compliance.
An optional JSON manifest is written only when --manifest is supplied and all
checks pass. File paths in the report are relative to this repository.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
UD_COUNTS = {
    "ALE_cds": 430, "ALE_cs": 379, "BOG_cds": 148, "BOG_cs": 97,
    "ELI_cds": 706, "ELI_cs": 121, "SIM_cds": 805, "SIM_cs": 922,
    "TEF_cds": 392, "TEF_cs": 336,
}
PS_COUNTS = {"ALE_cds": 421, "BOG_cds": 146, "ELI_cds": 693,
             "SIM_cds": 784, "TEF_cds": 390}
METADATA_ONLY_IDS = {"UTT_020174", "UTT_024525"}
TREE_PARTS = re.compile(r"\(|\)|[^\s()]+")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def display_path(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def conllu_sentences(path):
    sentences = []
    text = path.read_text(encoding="utf-8").strip()
    for block in re.split(r"\n\s*\n", text) if text else []:
        metadata, forms = {}, []
        for line in block.splitlines():
            if line.startswith("#"):
                key, separator, value = line[1:].strip().partition(" = ")
                if separator:
                    check(key not in metadata, f"{path.name}: repeated metadata key {key}")
                    metadata[key] = value
            else:
                fields = line.split("\t")
                check(len(fields) == 10, f"{path.name}: token row does not have 10 columns")
                if fields[0].isdigit():
                    forms.append(fields[1])
        check(metadata.get("sent_id"), f"{path.name}: sentence without sent_id")
        check(forms, f"{path.name}: {metadata['sent_id']} has no word tokens")
        sentences.append((metadata, forms))
    ids = [metadata["sent_id"] for metadata, _ in sentences]
    check(len(ids) == len(set(ids)), f"{path.name}: duplicate sent_id")
    return sentences


def tree_terminals(tree):
    """Parse one labelled bracketed tree, checking balance and nonempty nodes."""
    parts = TREE_PARTS.findall(tree)
    stack, terminals = [], []
    roots, index = 0, 0
    while index < len(parts):
        part = parts[index]
        if part == "(":
            index += 1
            check(index < len(parts) and parts[index] not in ("(", ")"),
                  "constituent has no label")
            if not stack:
                roots += 1
                check(parts[index] == "ROOT", "top-level label is not ROOT")
            stack.append(0)
        elif part == ")":
            check(stack, "unmatched closing bracket")
            check(stack.pop() > 0, "empty constituent")
            if stack:
                stack[-1] += 1
        else:
            check(stack, "terminal outside a constituent")
            terminals.append(part)
            stack[-1] += 1
        index += 1
    check(not stack, "unclosed constituent")
    check(roots == 1, f"expected one tree, found {roots}")
    return terminals


def validate(ud_dir, ps_dir, metadata_path):
    files = []
    with metadata_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"utterance_id", "Name", "Age", "Participant"}
        check(required <= set(reader.fieldnames or []), "metadata CSV lacks required columns")
        metadata_rows = list(reader)
    metadata = {row["utterance_id"]: row for row in metadata_rows}
    check(len(metadata) == len(metadata_rows), "metadata CSV has duplicate utterance_id")
    check(len(metadata_rows) == 4338, f"metadata CSV: expected 4338 rows, found {len(metadata_rows)}")
    files.append(metadata_path)

    check({p.stem for p in ud_dir.glob("*.conllu")} == set(UD_COUNTS),
          "UD directory must contain the ten documented CS/CDS CoNLL-U files")
    ud, all_ud_ids = {}, set()
    for stem, expected in UD_COUNTS.items():
        path = ud_dir / (stem + ".conllu")
        sentences = conllu_sentences(path)
        check(len(sentences) == expected,
              f"{path.name}: expected {expected} UD sentences, found {len(sentences)}")
        for comments, _ in sentences:
            sid = comments["sent_id"]
            check(sid not in all_ud_ids, f"duplicate UD sent_id across files: {sid}")
            all_ud_ids.add(sid)
            check(sid in metadata, f"{sid}: no metadata CSV row")
            row = metadata[sid]
            check(row["Name"] == stem.split("_")[0], f"{sid}: child/file mismatch")
            for csv_key, conllu_key in (("Age", "child_age"), ("Participant", "participant_role")):
                check(row[csv_key] == comments.get(conllu_key), f"{sid}: {csv_key} metadata mismatch")
        ud[stem] = sentences
        files.append(path)
    check(set(metadata) - all_ud_ids == METADATA_ONLY_IDS,
          "metadata-only IDs differ from the two documented exclusions")

    check({p.stem for p in ps_dir.glob("*.conllu")} == set(PS_COUNTS),
          "PS directory must contain the five documented CDS CoNLL-U files")
    ps_summary, error_types, surface_changes = {}, {}, []
    for stem, expected in PS_COUNTS.items():
        paths = {suffix: ps_dir / (stem + suffix)
                 for suffix in (".txt", ".tokens", ".conllu", ".skipped.tsv")}
        kept = conllu_sentences(paths[".conllu"])
        trees = paths[".txt"].read_text(encoding="utf-8").splitlines()
        tokens = paths[".tokens"].read_text(encoding="utf-8").splitlines()
        check(len(kept) == len(trees) == len(tokens) == expected,
              f"{stem}: expected {expected} aligned trees/token lines/CoNLL-U sentences; "
              f"found {len(trees)}/{len(tokens)}/{len(kept)}")
        for line, (tree, token_line) in enumerate(zip(trees, tokens), 1):
            try:
                check(tree_terminals(tree) == token_line.split(), "tree terminals differ from token line")
            except ValueError as error:
                raise ValueError(f"{stem}.txt line {line}: {error}") from error

        with paths[".skipped.tsv"].open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, delimiter="\t")
            check({"sentence_index", "sent_id", "error_type", "error_message"}
                  <= set(reader.fieldnames or []), f"{stem}: invalid skipped-report header")
            skipped = list(reader)
        skipped_ids = [row["sent_id"] for row in skipped]
        check(len(skipped_ids) == len(set(skipped_ids)), f"{stem}: duplicate skipped ID")
        original = ud[stem]
        original_ids = [comments["sent_id"] for comments, _ in original]
        for row in skipped:
            index = int(row["sentence_index"])
            check(1 <= index <= len(original_ids) and original_ids[index - 1] == row["sent_id"],
                  f"{stem}: skipped ID/index does not match source UD sentence")
            check(row["error_type"] and row["error_message"], f"{stem}: missing skip reason")
            error_types[row["error_type"]] = error_types.get(row["error_type"], 0) + 1
        skipped_id_set = set(skipped_ids)
        expected_kept = [sentence for sentence in original
                         if sentence[0]["sent_id"] not in skipped_id_set]
        check([comments["sent_id"] for comments, _ in kept]
              == [comments["sent_id"] for comments, _ in expected_kept],
              f"{stem}: retained IDs or order differ from UD minus skipped IDs")
        for (original_comments, original_forms), (kept_comments, kept_forms) in zip(expected_kept, kept):
            check({key: value for key, value in original_comments.items() if key != "text"}
                  == {key: value for key, value in kept_comments.items() if key != "text"},
                  f"{stem}: provenance metadata differs for {original_comments['sent_id']}")
            if original_forms != kept_forms or original_comments.get("text") != kept_comments.get("text"):
                surface_changes.append({
                    "document": stem, "sent_id": original_comments["sent_id"],
                    "ud_text": original_comments.get("text"),
                    "ps_source_text": kept_comments.get("text"),
                    "ud_forms": original_forms, "ps_source_forms": kept_forms,
                })
        ps_summary[stem] = {"source_sentences": len(original), "trees": len(trees),
                            "morpheme_tokens": sum(len(line.split()) for line in tokens),
                            "skipped_sentences": len(skipped)}
        files.extend(paths.values())

    expected_surface_ids = {"UTT_007480", "UTT_002040", "UTT_030272",
                            "UTT_030266", "UTT_030268"}
    check({item["sent_id"] for item in surface_changes} == expected_surface_ids,
          "retained-source surface differences differ from the documented five sentences")
    for item in surface_changes:
        check([word.replace("ю", "йу") for word in item["ud_forms"]]
              == item["ps_source_forms"],
              f"unexpected retained-source spelling difference: {item['sent_id']}")

    return {
        "validation": "passed",
        "scope": "release counts, IDs, metadata, exclusions, bracketed trees and token alignment",
        "ud_sentences": len(all_ud_ids),
        "metadata_rows": len(metadata_rows),
        "metadata_only_ids": sorted(METADATA_ONLY_IDS),
        "ps_trees": sum(item["trees"] for item in ps_summary.values()),
        "ps_skipped_sentences": sum(item["skipped_sentences"] for item in ps_summary.values()),
        "ps_skipped_error_types": error_types,
        "ps_source_surface_changes": surface_changes,
        "ps_documents": ps_summary,
        "files": {display_path(path): {"bytes": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path in sorted(files)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ud-dir", type=Path, default=ROOT / "UD-CHILDES-BG_cs_and_cds")
    parser.add_argument("--ps-dir", type=Path, default=ROOT / "PS-CHILDES-BG")
    parser.add_argument("--metadata", type=Path,
                        default=ROOT / "dfs/LabLing_stratified_with_manual_with_ids.csv")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--manifest", type=Path, help="write the JSON report to this path on success")
    args = parser.parse_args()
    try:
        report = validate(args.ud_dir, args.ps_dir, args.metadata)
        serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.manifest:
            inputs = {Path(path).resolve() if Path(path).is_absolute() else (ROOT / path).resolve()
                      for path in report["files"]}
            check(args.manifest.resolve() not in inputs, "manifest path would overwrite an input file")
            args.manifest.write_text(serialized, encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(serialized, end="")
    else:
        print(f"PASS: {report['ud_sentences']} UD sentences; {report['ps_trees']} PS trees; "
              f"{report['ps_skipped_sentences']} documented PS exclusions.")
        print(f"Metadata: {report['metadata_rows']} rows; two documented metadata-only IDs.")
        if report["ps_source_surface_changes"]:
            print(f"NOTE: {len(report['ps_source_surface_changes'])} retained PS source sentences "
                  "have surface-text differences from UD; recorded in the JSON report.")
        if args.manifest:
            print(f"Manifest written to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
