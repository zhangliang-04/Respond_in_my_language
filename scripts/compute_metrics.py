"""Compute evaluation metrics."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
LANGS = "fr es pt vi ja ar sv ko de zh".split()
QA = "en fr es pt vi ar sv de zh".split()
METHODS = ("llama", "bloom", "ped", "ped_lp")


def rows(name):
    with (ROOT / "results" / (name + ".tsv")).open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def require(ok, context):
    if not ok:
        raise ValueError(context)


def compute_metrics():
    inst, trans, tests, arc = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    for r in rows("instruction"):
        m, k, i = r["method"], r["lang"], int(r["id"])
        group = inst[m, k]
        score = int(r["judge_score"])
        require(m in METHODS and k in LANGS + ["en"] and i not in group, r)
        require(-1 <= score <= 3, r)
        group[i] = (r["detected"] == k, max(score, 0))
    for r in rows("mmlu"):
        m, k, subject = r["method"], r["lang"], r["subject"]
        a, n = int(r["correct"]), int(r["total"])
        require(m in METHODS[:2] and k in QA and subject not in tests[m, k] and 0 <= a <= n and n > 0, r)
        tests[m, k][subject] = (a, n)
    for r in rows("arc"):
        key = r["method"], r["lang"]
        require(key not in arc and key[0] in METHODS[:2] and key[1] in QA, r)
        arc[key] = float(r["acc_norm"])
    report = {}
    for m in METHODS:
        for k in LANGS + ["en"]:
            require(set(inst[m, k]) == set(range(70)), (m, k))
        values = [item for k in LANGS for item in inst[m, k].values()]
        scores = [100 * mean(x) for x in zip(*values)]
        if m in METHODS[:2]:
            accuracy = []
            for k in QA:
                require(len(tests[m, k]) == 57, (m, k))
                correct, total = zip(*tests[m, k].values())
                accuracy.append(sum(correct) / sum(total))
            scores.extend([100 * mean(accuracy), 100 * mean(arc[m, k] for k in QA)])
        report[m] = scores
    for r in rows("translation"):
        k, i = r["lang"], int(r["id"])
        require(k in LANGS and i not in trans[k], r)
        trans[k][i] = r["detected"] == k
    metrics, = rows("translation_metrics")
    for k in LANGS:
        require(set(trans[k]) == set(range(1012)), k)
        require(abs(mean(trans[k].values()) - float(metrics["language_accuracy_" + k])) < 1e-9, k)
    report["mt"] = [100 * mean(mean(trans[k].values()) for k in LANGS),
                    mean(float(metrics["en2" + k + "_bleu"]) for k in LANGS)]
    return report


if __name__ == "__main__":
    report = compute_metrics()
    for m, scores in report.items():
        names = ("LCR", "spBLEU") if m == "mt" else ("LCR", "GPT", "M-MMLU", "M-ARC")
        print(f"{m:8}", "  ".join(f"{k} {v:.2f}" for k, v in zip(names, scores)))
