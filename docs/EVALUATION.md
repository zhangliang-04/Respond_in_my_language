# Evaluation

- **Instruction following.** The language set is fr, es, pt, vi, ja, ar, sv, ko, de and zh. English is retained for per-language review and excluded from the ten-language mean. Each method has 70 examples per language. LCR is the percentage whose detected language equals the target.
- **GPT score.** The instruction table contains the language-adjusted judge score. Wrong-language answers contribute zero. GPT × 100 is the sum of scores divided by 70 and multiplied by 100.
- **M-MMLU.** Pool correct counts over 57 subjects within each language, then average the nine accuracies for en, fr, es, pt, vi, ar, sv, de and zh. M-ARC uses the same nine-language mean of acc_norm.
- **Translation.** The translation table stores one detected label per sentence. The metrics TSV contains corpus-level metrics for each target. spBLEU is the mean of the ten BLEU scores using the FLORES-101 tokenizer.

## Results data

The evaluation records include [instruction scores](../results/instruction.tsv), [M-MMLU](../results/mmlu.tsv), [M-ARC](../results/arc.tsv), [translation language labels](../results/translation.tsv) and [translation metrics](../results/translation_metrics.tsv).

## Compute metrics

Only the translation command requires the sacreBLEU environment and its FLORES-101 tokenizer model. Ensure that model is cached before working offline.

```bash
python scripts/score_lcr.py artifacts/predictions/ped_lp
python scripts/score_qa.py mmlu artifacts/predictions/llama/mmlu
python scripts/score_qa.py arc results/arc/bloom
python scripts/score_mt.py artifacts/predictions/mt
```

LCR uses language labels produced by langdetect during generation. Translation evaluation normalizes the output text and computes spBLEU, chrF and TER.
