"""Prepare Transformers for PIP training."""
import os
import sys
import shutil
from pathlib import Path
from importlib.util import find_spec

source = os.getenv("PIP_TRANSFORMERS_SRC")
if source:
    package = Path(source) / "transformers"
else:
    package = Path(find_spec("transformers").origin).parent
if not (package / "__init__.py").is_file():
    raise SystemExit("Set PIP_TRANSFORMERS_SRC to the src directory of Transformers 4.35.0.dev0")
if '4.35.' not in (package / "__init__.py").read_text(encoding="utf8"):
    raise SystemExit("Expected a Transformers 4.35.x training environment")
out = Path(sys.argv[1]) / "transformers"
shutil.copytree(package, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
patch = Path(__file__).resolve().parents[1] / "code/open-instruct/open_instruct/transformers/src/transformers"
for name in ("llama", "bloom"):
    rel = Path("models") / name / f"modeling_{name}.py"
    shutil.copyfile(patch / rel, out / rel)
print("PIP training package", out)
