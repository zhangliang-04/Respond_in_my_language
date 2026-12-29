# Source and artifact notices

The code includes modifications to the upstream projects listed below. The references identify the upstream versions.

| Component | Checkout reference | Included notices |
|---|---|---|
| open-instruct | 3f6b4c382bcf664a8c2236993cbe99d90b4e7b4b | [License](code/open-instruct/LICENSE) |
| Transformers model implementations | 4.35.0.dev0 | [License](code/open-instruct/open_instruct/transformers/LICENSE) |
| LMFlow | 55cef3d4b4fe5cca2b2b13be201acb9c168e6fe6 | [License](code/LMFlow/LICENSE) |
| mlmm-evaluation | 0590a08356140243523b2befbb8817361aed2487 | [License](code/mlmm-evaluation/LICENSE) · [Data notice](code/mlmm-evaluation/DATA_LICENSE) |

The main contributions are the PIP training objective, multilingual prompt formats, PED decoding and evaluation code. The repository includes scripts for training, inference, metric computation and adapter verification. Original source notices are retained.

The Apache 2.0 license applies to code. Third-party data and model assets retain their applicable terms:

- [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca/blob/main/DATA_LICENSE) and [Okapi MMLU/ARC](https://github.com/nlp-uoregon/Okapi): CC BY-NC 4.0; see also the [MLMM data notice](code/mlmm-evaluation/DATA_LICENSE).
- [FLORES-101](https://github.com/facebookresearch/flores/tree/main/previous_releases/flores101): CC BY-SA 4.0. M-Vicuna uses translated Vicuna evaluation questions.
- PIP adapters use [Stanford Alpaca data](https://github.com/tatsu-lab/stanford_alpaca#usage-and-license-notices) for research; the respective model terms are [Llama 2 Community License](https://github.com/meta-llama/llama/blob/main/LICENSE) and [BigScience BLOOM RAIL 1.0](https://huggingface.co/bigscience/bloom-7b1/blob/30e23bd98b419c5ef1c093cdc9ca2fefff9df371/LICENSE).
