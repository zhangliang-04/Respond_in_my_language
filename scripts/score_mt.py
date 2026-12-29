"""Compute spBLEU for translation outputs."""
import sys
from pathlib import Path
from statistics import mean
from compute_metrics import ROOT, LANGS

sys.path.insert(0, str(ROOT / "code/LMFlow"))
from examples.eval_mt import eval_machine_translate
from examples.language_utils import FLORES101_CONVERT

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/predictions/mt"
refs = ROOT / "artifacts/data/mt/ref"
scores = []
for lang in LANGS:
    result = eval_machine_translate(folder / (lang + ".json"), refs / (FLORES101_CONVERT[lang] + ".devtest"))
    scores.append(result["bleu"])
    print(lang, scores[-1])
print("Macro spBLEU", mean(scores))
