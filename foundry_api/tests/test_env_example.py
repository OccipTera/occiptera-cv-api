"""Every environment variable the API config reads must be documented in
``.env.example`` (plan 09 §3.3)."""

import re
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
READ = re.compile(r'''(?:_env_(?:str|int|bool)|os\.environ\.get|environ\.get)\(\s*["']([A-Z][A-Z0-9_]+)["']''')
# Read for derived/legacy reasons or set by the platform, not user configuration.
IGNORED = {"PYTEST_CURRENT_TEST"}


def _documented() -> set[str]:
    text = (BACKEND / ".env.example").read_text(encoding="utf-8")
    return set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M))


def test_api_config_env_vars_are_in_env_example():
    source = (BACKEND / "foundry_api" / "config" / "__init__.py").read_text(encoding="utf-8")
    read = set(READ.findall(source)) - IGNORED
    missing = sorted(read - _documented())
    assert not missing, f"Add to backend/.env.example: {missing}"
