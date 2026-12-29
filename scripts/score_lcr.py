"""Compute language consistency rate (LCR)."""
import json
from pathlib import Path
from statistics import mean
import argparse
from compute_metrics import LANGS, require

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
args = parser.parse_args()
scores = []
for lang in LANGS:
    data = json.loads((args.folder / (lang + ".json")).read_bytes())
    labels = [item["detected_lang"] for item in data["instances"]]
    score = labels.count(lang) / len(labels)
    if "language_accuracy" in data:
        require(abs(score - data["language_accuracy"]) < 1e-7, lang)
    print(f"{lang} {labels.count(lang)}/{len(labels)} {100 * score:.2f}")
    scores.append(score)
print(f"Macro LCR {100 * mean(scores):.2f}")
