#!/usr/bin/env python3
"""Validate and package the two core corpora; exclude experimental/book data."""

import hashlib
import json
from pathlib import Path
import re
import zipfile

from validate_corpus_release import ROOT, validate


PUBLIC_ROOT = "https://github.com/milamarcheva/UD-CHILDES-BG/blob/thesis-2026-11-29/"


def archive_readme(source):
    """Keep documentation links usable when a corpus is downloaded on its own."""
    text = source.read_text(encoding="utf-8")

    def absolute_link(match):
        label, target = match.groups()
        if re.match(r"[a-z]+://|#", target):
            return match.group(0)
        destination = (source.parent / target.split("?", 1)[0]).resolve()
        relative = destination.relative_to(ROOT).as_posix()
        prefix = PUBLIC_ROOT.replace("/blob/", "/tree/") if destination.is_dir() else PUBLIC_ROOT
        return f"[{label}]({prefix}{relative})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", absolute_link, text).encode("utf-8")


def main():
    report = validate(ROOT / "UD-CHILDES-BG_cs_and_cds", ROOT / "PS-CHILDES-BG",
                      ROOT / "dfs/LabLing_stratified_with_manual_with_ids.csv")
    output = ROOT / "downloads"
    output.mkdir(exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = [ROOT / name for name in
              ("LICENSE", "LICENSE-CODE", "LICENSE-DATA", "NOTICE.md", "docs/citations.md")]
    checksums = []
    for name, directory in (("UD-CHILDES-BG", "UD-CHILDES-BG_cs_and_cds"),
                            ("PS-CHILDES-BG", "PS-CHILDES-BG")):
        files = common + sorted((ROOT / directory).iterdir())
        if name == "UD-CHILDES-BG":
            files.append(ROOT / "dfs/LabLing_stratified_with_manual_with_ids.csv")
        allowed = {".md", ".txt", ".tokens", ".conllu", ".tsv", ".csv", ""}
        archive = output / (name + ".zip")
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9) as bundle:
            for source in sorted(files):
                if not source.is_file() or source.suffix not in allowed:
                    raise ValueError(f"Unexpected corpus archive input: {source}")
                relative = source.relative_to(ROOT).as_posix()
                entry = zipfile.ZipInfo(relative, date_time=(2026, 11, 29, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = 0o100644 << 16
                data = archive_readme(source) if source.suffix == ".md" else source.read_bytes()
                bundle.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        checksums.append(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}")
        print(f"Wrote {archive.relative_to(ROOT)} ({archive.stat().st_size:,} bytes)")
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"Validated {report['ud_sentences']} UD sentences and {report['ps_trees']} PS trees.")


if __name__ == "__main__":
    main()
