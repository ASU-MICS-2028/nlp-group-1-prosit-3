"""Regenerate every folder index (README.md) from the frontmatter of the files in that folder.

Run (plain python3, no project dependencies):

    python3 scripts/build_indexes.py           # rewrite the indexes
    python3 scripts/build_indexes.py --check   # exit 1 if any index is stale (pre-commit hook and CI)

Reads: the README.md of each folder in FOLDERS, and the `---` frontmatter block at the top of every
note, decision, change, plan and eval/results/<run>/run.md.
Writes: the part of each README.md below the `<!-- index -->` line (a markdown table of the folder's files).

Everything above the marker line is kept; everything below is replaced. Nobody edits below that line by
hand, so two pull requests that each add a note never conflict over the index: each just reruns this.
"""

import argparse
import re
import sys
from pathlib import Path

MARKER = "<!-- index -->"
# folder, which files, extra columns after the linked title
FOLDERS = [
    ("knowledge", "*.md", ["tags", "author"]),
    ("knowledge/sources", "*.md", ["source"]),
    ("learnings", "*.md", ["tags", "author"]),
    ("docs/decisions", "[0-9]*.md", ["status", "date"]),
    ("docs/changes", "*.md", ["owner", "issue", "ai-use"]),
    ("docs/plans", "*.md", ["owner", "issue", "status"]),
    ("eval/results", "*/run.md", ["model", "owner", "wer"]),
]


def read_frontmatter(path: Path) -> dict[str, str]:
    """Read the `key: value` lines between the opening and closing `---` lines at the top of a file.

    This is a deliberately tiny parser, not a YAML library, so the script needs nothing installed.
    Each value is stripped of spaces and surrounding double quotes; lists like `[asr, rnn]` stay plain text.

    Returns:
        Dict of frontmatter keys to values.

    Raises:
        ValueError: when the file has no frontmatter block or no title (every indexed file needs one).
    """
    lines = path.read_text().splitlines()
    stripped = [line.strip() for line in lines[1:]]
    if not lines or lines[0].strip() != "---" or "---" not in stripped:
        raise ValueError(f"{path}: no frontmatter (the file must start with a --- block)")
    end = stripped.index("---") + 1
    meta = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    if not meta.get("title"):
        raise ValueError(f"{path}: frontmatter has no title")
    return meta


def table(folder: Path, pattern: str, columns: list[str]) -> str:
    """Build the markdown index table for one folder.

    Lists the files matching pattern (sorted by path, skipping README.md and TEMPLATE files), one row
    each: the title linked to the file, then the requested frontmatter columns ("" when missing).
    A "|" inside a value is escaped so it does not break the table.
    """
    files = []
    for p in folder.glob(pattern):
        if p.name != "README.md" and not p.name.startswith("TEMPLATE"):  # skip the index itself and templates
            files.append(p)
    files.sort()

    def cell(s):
        """Escape every "|" in s, so a value cannot break the table's columns."""
        return s.replace("|", "\\|")

    header = "| Title | " + " | ".join(columns) + " |"
    divider = "|---" * (len(columns) + 1) + "|"  # one "|---" per column, e.g. "|---|---|" for two columns
    rows = [header, divider]
    for p in files:
        meta = read_frontmatter(p)
        link = f"[{cell(meta['title'])}]({p.relative_to(folder).as_posix()})"
        cells = [link]
        for c in columns:
            cells.append(cell(meta.get(c, "")))  # "" when the file has no such frontmatter key
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def check_decision_numbers(folder: Path) -> None:
    """Raise ValueError if two decision records share a number (e.g. two people both made 0012-*.md)."""
    seen = {}
    for p in sorted(folder.glob("[0-9]*.md")):
        number = re.match(r"\d+", p.name).group()
        if number in seen:
            raise ValueError(f"decision number {number} used twice: {seen[number].name} and {p.name}; renumber the newer one")
        seen[number] = p


def build(root: Path) -> dict[Path, str]:
    """Compute the new text of every index under root, without writing anything.

    For each folder in FOLDERS that has a README.md: check decision numbers (decisions folder only),
    keep the README's text up to the marker, and append a fresh table.

    Returns:
        Dict from README path to its new full text.

    Raises:
        ValueError: when a README lacks the marker line, or a file's frontmatter is invalid.
    """
    out = {}
    for name, pattern, columns in FOLDERS:
        readme = root / name / "README.md"
        if not readme.exists():
            continue
        if name == "docs/decisions":
            check_decision_numbers(root / name)
        text = readme.read_text()
        if MARKER not in text:
            raise ValueError(f"{readme}: missing the {MARKER} line")
        out[readme] = text.split(MARKER)[0] + MARKER + "\n\n" + table(root / name, pattern, columns)
    return out


def main(argv=None) -> int:
    """Command-line entry: rewrite stale indexes, or with --check only report them.

    --root picks the repo folder (tests point it at a temporary folder). Only files whose text changed
    are written. Returns the exit code: 0 when all is well, 1 on an error or (with --check) a stale index.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    try:
        new = build(args.root)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    stale = []  # the indexes whose text would change
    for p, text in new.items():
        if p.read_text() != text:
            stale.append(p)
    if args.check:
        for p in stale:
            print(f"stale index: {p} (run python3 scripts/build_indexes.py)", file=sys.stderr)
        return 1 if stale else 0
    for p in stale:
        p.write_text(new[p])
    return 0


if __name__ == "__main__":
    sys.exit(main())
