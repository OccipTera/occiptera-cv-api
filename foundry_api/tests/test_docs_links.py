"""Every file the documentation points at exists (plan 12 §6).

Stale docs were the first thing people hit in this project. This checks the cheap part
mechanically: relative links in the Markdown files, and repository paths written in
`backticks` (for example `backend/foundry_api/catalog.yaml`).
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DOCS = [
    REPO / "README.md",
    REPO / "backend" / "README.md",
    REPO / "web" / "README.md",
    REPO / "infra" / "README.md",
    *sorted((REPO / "docs").rglob("*.md")),
]
LINK = re.compile(r"\]\(([^)\s]+)\)")
TICKED = re.compile(r"`((?:backend|web|docs|infra)/[A-Za-z0-9_./{}-]+)`")
# Paths mentioned as things that do not exist (yet), or that are generated on demand.
ALLOWED_MISSING: set[str] = set()


def _problems() -> list[str]:
    problems = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        name = doc.relative_to(REPO).as_posix()
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = (doc.parent / target.split("#")[0]).resolve()
            if not path.exists():
                problems.append(f"{name}: link to {target} does not exist")
        # Design documents describe files that are still to be written; their links must work, their paths need not exist yet.
        if name.startswith("docs/design/"):
            continue
        for ref in TICKED.findall(text):
            if "{" in ref or ref in ALLOWED_MISSING:
                continue
            if not (REPO / ref.rstrip("/.")).exists():
                problems.append(f"{name}: `{ref}` does not exist")
    return problems


def test_documentation_points_only_at_files_that_exist():
    problems = _problems()
    assert not problems, "\n".join(problems)


def test_the_check_reads_the_documents_it_should():
    names = {d.relative_to(REPO).as_posix() for d in DOCS}
    assert {"README.md", "docs/architecture.md", "docs/adr/README.md"} <= names
