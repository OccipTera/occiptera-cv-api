"""Environment variables are read in the API's settings module only (plan 09 §8).

Everything else asks that module. A direct ``os.environ`` read elsewhere hides a setting from the docs, skips validation and
drifts from the deployment templates.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {
    "foundry_api/config/__init__.py",   # the API's settings
    "foundry_api/export_openapi.py",    # tooling: placeholder values so the app can be imported
}
PATTERN = re.compile(r"\bos\.environ\b|\bos\.getenv\b|\benviron\.get\(")


def test_only_the_settings_modules_read_the_environment():
    offenders = []
    for path in (ROOT / "foundry_api").rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        if "tests" in path.parts or "__pycache__" in path.parts or relative in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if PATTERN.search(line) and not line.lstrip().startswith("#"):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "Read settings through the settings modules instead:\n" + "\n".join(offenders)
