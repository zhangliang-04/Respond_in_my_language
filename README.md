# Respond in my Language

This repository provides training, inference and evaluation code for **PIP** (Pseudo-Inconsistent Penalization) and **PED** (Prior Enhanced Decoding).

## Training, inference and evaluation

| Task | Entry point | Key source |
|---|---|---|
| Train PIP | [Llama](scripts/train_llama.sh) · [BLOOM](scripts/train_bloom.sh) | [Training loop](code/open-instruct/open_instruct/finetune.py) · [Llama loss](code/open-instruct/open_instruct/transformers/src/transformers/models/llama/modeling_llama.py) · [BLOOM loss](code/open-instruct/open_instruct/transformers/src/transformers/models/bloom/modeling_bloom.py) |
| Evaluate PIP adapters | [Llama](scripts/generate_llama.sh) · [BLOOM](scripts/generate_bloom.sh) | [Multilingual generation](code/LMFlow/examples/inference_multi.py) |
| Decode with PED | [PED](scripts/generate_ped.sh) · [PED + LP](scripts/generate_ped_lp.sh) · [Translation](scripts/generate_mt.sh) | [Decoding loop](code/LMFlow/src/lmflow/pipeline/inferencer.py) |
| Evaluate understanding | [M-MMLU](scripts/eval_mmlu.sh) · [M-ARC](scripts/eval_arc.sh) | [Five-shot evaluation](code/open-instruct/eval/mmlu/run_eval.py) · [Multilingual ARC](code/mlmm-evaluation/lm_eval/tasks/multilingual_arc.py) |

For PIP, `pseudo_inconsistent_penalization` enables the training objective and `pip_alpha` controls the penalty weight. For PED, `inference_ped` implements decoding with `top_lm_tokens` and `ped_ratio`.

## Models and data

The repository includes [datasets](artifacts/data/), [predictions](artifacts/predictions/), [judge scores](artifacts/scores/) and [evaluation records](results/). You can [compute metrics](#reproducing-evaluation-results) without downloading any weights.

### Base models

For training or generation, download the Hugging Face model and tokenizer files into the directories below. Sign in to Hugging Face and request access on the Meta model pages before downloading Llama 2. The launchers load models from disk in offline mode.

| Official model | Used by | Local directory |
|---|---|---|
| [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf) | Llama PIP, PED and PED + LP | `artifacts/base/Llama-2-7b-hf/` |
| [Llama 2 Chat 7B](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) | PED and PED + LP | `artifacts/base/Llama-2-7b-chat-hf/` |
| [BLOOM 7B1](https://huggingface.co/bigscience/bloom-7b1) | BLOOM PIP | `artifacts/base/bloom-7b1/` |

Place each model's `config.json`, weight files, weight index and tokenizer files directly in its local directory. PED and PED + LP use both Llama 2 models and require no adapter.

### PIP adapters

For PIP inference, download the final LoRA adapter for your base model from [GitHub Releases](https://github.com/zhangliang-04/Respond_in_my_language/releases/tag/v1.0). Extract the ZIP **at the repository root**. Each archive includes the weights, PEFT configuration and tokenizer files.

| Base model | Adapter download | Directory after extraction |
|---|---|---|
| Llama 2 7B | [pip-llama2-7b.zip](https://github.com/zhangliang-04/Respond_in_my_language/releases/download/v1.0/pip-llama2-7b.zip) | `artifacts/adapters/llama/` |
| BLOOM 7B1 | [pip-bloom-7b1.zip](https://github.com/zhangliang-04/Respond_in_my_language/releases/download/v1.0/pip-bloom-7b1.zip) | `artifacts/adapters/bloom/` |

Verify the adapters with `python scripts/check_artifacts.py`.

- [Artifact layout and model checksums](docs/ARTIFACTS.md)
- [Training, inference and evaluation commands](docs/RUN.md)
- [Code origins and notices](NOTICE.md)

## Reproducing evaluation results

Run the following command from the repository root with Python 3.11 or later.

```bash
python scripts/compute_metrics.py
```

## Results

See [Evaluation](docs/EVALUATION.md) for metric definitions and aggregation procedures.

| Method | Model | Instruction LCR (%) | GPT × 100 | M-MMLU (%) | M-ARC (%) |
|---|---|---:|---:|---:|---:|
| PIP | Llama 2 7B | 96.43 | 155.29 | 37.92 | 38.98 |
| PIP | BLOOM 7B1 | 89.57 | 126.71 | 26.32 | 35.84 |
| PED | Llama 2 Chat 7B | 72.57 | 147.14 | — | — |
| PED + LP | Llama 2 Chat 7B | 89.00 | 181.43 | — | — |

For translation from English into ten target languages, PED + LP achieves **93.73% LCR** and **22.28 spBLEU**.

## License

Code is licensed under [Apache 2.0](LICENSE). Datasets and model weights are subject to their respective licenses (see [NOTICE](NOTICE.md)).

## Citation

```bibtex
@inproceedings{zhang-etal-2024-respond,
  title = {Respond in my Language: Mitigating Language Inconsistency in Response Generation based on Large Language Models},
  author = {Zhang, Liang and Jin, Qin and Huang, Haoyang and Zhang, Dongdong and Wei, Furu},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2024},
  pages = {4177--4192},
  doi = {10.18653/v1/2024.acl-long.229}
}
```
