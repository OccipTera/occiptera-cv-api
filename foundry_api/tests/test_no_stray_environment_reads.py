"""Environment variables are read in a few settings modules only (plan 09 §8).

Everything else asks those modules. A direct ``os.environ`` read elsewhere hides a
setting from the docs, skips validation and drifts from the deployment templates.
"""

import re
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
ALLOWED = {
    "foundry_api/config/__init__.py",   # the API's settings
    "foundry_api/config/tunables.py",   # validated tunables
    "workers/envconfig.py",             # the workers' settings
    "foundry_api/export_openapi.py",    # tooling: placeholder values so the app can be imported
}
PATTERN = re.compile(r"\bos\.environ\b|\bos\.getenv\b|\benviron\.get\(")


def test_only_the_settings_modules_read_the_environment():
    offenders = []
    for path in BACKEND.rglob("*.py"):
        relative = path.relative_to(BACKEND).as_posix()
        if "tests" in path.parts or "__pycache__" in path.parts or relative in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if PATTERN.search(line) and not line.lstrip().startswith("#"):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "Read settings through the settings modules instead:\n" + "\n".join(offenders)


def test_worker_environment_variables_are_documented():
    source = (BACKEND / "workers" / "envconfig.py").read_text(encoding="utf-8")
    text = (BACKEND / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, flags=re.M))
    used = set()
    for path in (BACKEND / "workers").rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        used |= set(re.findall(r'env_(?:str|int|float|list|flag)\(\s*"([A-Z][A-Z0-9_]+)"', path.read_text(encoding="utf-8")))
    used |= {"WORKER_MODE", "TRACKING_JOBS_DIR"}
    assert source and not (used - documented), f"Add to backend/.env.example: {sorted(used - documented)}"
