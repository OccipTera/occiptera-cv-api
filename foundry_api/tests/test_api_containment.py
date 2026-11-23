"""The API process never decodes media (plan 07): OpenCV and ffmpeg belong to the workers.

If this fails, a module on the API side started importing a video library at the
top level; move that work into a worker, or import it lazily inside the one code
path that still needs it for the deprecated shared-volume mode.
"""

import re
import subprocess
import sys
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("cv2", "decord", "av", "moviepy", "imageio_ffmpeg")


def test_no_api_module_imports_a_video_library_at_the_top_level():
    offenders = []
    for path in API_ROOT.rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if re.match(rf"^(import|from)\s+({'|'.join(FORBIDDEN)})\b", line):
                offenders.append(f"{path.relative_to(API_ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_the_app_starts_without_opencv_installed():
    code = (
        "import sys\n"
        "for name in ('cv2', 'decord'):\n"
        "    sys.modules[name] = None  # importing them now raises ImportError\n"
        "import foundry_api.main\n"
        "import foundry_api.export_openapi\n"
        "print('ok')\n"
    )
    env = {"AZURE_STORAGE_CONNECTION_STRING": "UseDevelopmentStorage=true",
           "AZURE_BLOB_CONNECTION_STRING": "UseDevelopmentStorage=true", "PATH": ""}
    import os

    env = {**os.environ, **env}
    # cvf_core is a sibling package in the monorepo; once it is installed from its own repository this goes away.
    env["PYTHONPATH"] = os.pathsep.join([str(API_ROOT.parent / "packages" / "cvf_core"), env.get("PYTHONPATH", "")])
    result = subprocess.run([sys.executable, "-c", code], cwd=API_ROOT.parent, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]
