# Models and data

The repository includes the datasets, predictions and scores under `artifacts/`. Run `python scripts/compute_metrics.py` to compute evaluation metrics. To verify the [PIP adapters](../README.md#pip-adapters), run `python scripts/check_artifacts.py`.

## Final PIP adapters

| Directory under artifacts | Base model | Bytes in adapter_model.bin |
|---|---|---:|
| adapters/llama | Llama-2-7b-hf | 319,970,957 |
| adapters/bloom | bloom-7b1 | 251,743,053 |

Each folder includes the PEFT adapter configuration and tokenizer files. Both adapters were trained for five epochs. The training recipe uses rank 64, alpha 16, dropout 0.1, learning rate 1e-4 and effective batch size 128.

The downloadable ZIP checksums (SHA-256) are:

```text
pip-llama2-7b.zip  e7a92f5f2d7664c0c50db0d171921f459cad5c4c5e9ff983bbea127bd875d488
pip-bloom-7b1.zip  5818d87a667c585550df8e283dcdad7ed99af5af46b4f2795708061e4980a07c
```

Supply compatible, authorized Hugging Face model directories under `artifacts/base/`. Use the two names above for PIP. For PED, supply both `Llama-2-7b-chat-hf` and `Llama-2-7b-hf`. PED uses the base model during decoding and needs no separately trained adapter.

## Files under artifacts

| Path | Contents |
|---|---|
| data/stanford_alpaca_data.jsonl | 52,002 preprocessed English instruction records with messages |
| data/vicuna_test_no_code_math/{lang}/test.json | M-Vicuna, 70 instructions in each of 11 languages |
| data/vocabs/{lang}.json | Token frequency tables used by PED |
| data/flores101/devtest/eng/test.json | 1,012 English source sentences |
| data/mt/ref/*.devtest | FLORES-101 reference translations for ten targets |
| data/okapi_mmlu/{lang}/{dev,test}/ | Nine languages and 57 subjects per split |
| data/m_arc/ | Multilingual ARC train, validation and test files |
| predictions/{llama,bloom,ped,ped_lp,mt}/ | Model outputs and language labels |
| predictions/{llama,bloom}/mmlu/ | Subject-level CSVs containing predictions and correctness |
| scores/{llama,bloom,ped,ped_lp}/ | Judge scores with deployment metadata and timestamps |

The four instruction folders use the same 0–69 question IDs within each language. [Base models](../README.md#base-models) are downloaded separately.
