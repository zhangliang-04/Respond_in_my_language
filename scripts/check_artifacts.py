"""Verify final PIP weights and consistency of model outputs and judge scores."""
import hashlib
import json
from compute_metrics import ROOT, LANGS, METHODS, rows, require, compute_metrics

assets = ROOT / "artifacts"


def check():
    compute_metrics()
    checksums = {
        "llama": "cce481ff3dc78c8b7404b4500b1396fbffe88231b8c004f1a0f0a0345675ed95",
        "bloom": "0769d30dc166c39cda1b3f31730e86173027ec2469f2b673e40e8f4e7ff3030f",
    }
    for model, digest in checksums.items():
        path = assets / "adapters" / model / "adapter_model.bin"
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == actual, model)
    print(f"Verified {len(checksums)} adapter weight files.")
    table = {(r["method"], r["lang"], int(r["id"])): r for r in rows("instruction")}
    for m in METHODS:
        for k in LANGS + ["en"]:
            scores = (assets / "scores" / m / (k + ".jsonl")).read_text(encoding="utf8")
            items = list(map(json.loads, scores.splitlines()))
            saved = {x["question_id"]: x["score"] for x in items}
            answers = json.loads((assets / "predictions" / m / (k + ".json")).read_bytes())["instances"]
            require(len(items) == len(saved) == len(answers) == 70, (m, k))
            require({x["id"] for x in answers} == set(range(70)), (m, k))
            for x in answers:
                i = x["id"]
                ref = table[m, k, i]
                score = max(0, saved[i]) if x["detected_lang"] == k else 0
                require(x["detected_lang"] == ref["detected"], (m, k, i))
                require(score == max(0, int(ref["judge_score"])), (m, k, i))
    print("Verified 3,080 instruction answers and judge scores.")


if __name__ == "__main__":
    check()
