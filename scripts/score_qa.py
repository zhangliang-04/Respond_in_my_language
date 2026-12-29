"""Aggregate per-language MMLU output CSVs or normalized ARC accuracy JSONs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from compute_metrics import QA, require

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["mmlu", "arc"])
parser.add_argument("folder", type=Path)
args = parser.parse_args()
scores = []
for lang in QA:
    if args.task == "mmlu":
        files = sorted((args.folder / lang).glob("*.csv"))
        require(len(files) == 57, lang)
        values = []
        for path in files:
            with path.open(encoding="utf8", newline="") as f:
                for row in csv.DictReader(f):
                    require(row["correct"] in ("True", "False"), path)
                    values.append(row["correct"] == "True")
        score = mean(values)
    else:
        result = json.loads((args.folder / (lang + ".json")).read_bytes())
        score = result["results"]["arc_" + lang]["acc_norm"]
    print(f"{lang} {score * 100:.3f}")
    scores.append(score)
print(f"Macro accuracy {100 * mean(scores):.2f}")
