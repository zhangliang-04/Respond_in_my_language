# Running experiments

Run commands from the repository root under Linux with Bash. Start with [the artifact layout](ARTIFACTS.md). Use a working path without spaces.

## Environments

Use separate environments for the following stages. Install a CUDA-compatible PyTorch 2.0.1 build before building FlashAttention. The generation and training environments use different versions of Transformers and PEFT.

| Stage | Dependencies | Transformers |
|---|---|---|
| PIP training, merging and M-MMLU | [open-instruct](../code/open-instruct/requirements.txt) | 4.35.0.dev0 |
| PIP and PED generation | [LMFlow](../code/LMFlow/requirements.txt) | 4.33.2 |
| M-ARC | [mlmm-evaluation](../code/mlmm-evaluation/requirements.txt) | Suggested compatible environment |

The training environment needs a Transformers installation in addition to the listed dependencies. Prefer Transformers 4.35.0.dev0 if available; a 4.35.x installation can also be tried. The training launcher creates a local copy of the package, then replaces the Llama and BLOOM model files with the included PIP implementations. To select a local source tree, export `PIP_TRANSFORMERS_SRC=/absolute/path/to/transformers/src`. This step does not modify site-packages.

## Train PIP

Pass a comma-separated list of visible GPU IDs. The examples preserve a global batch size of 128. Choose a GPU count that divides 128 divided by the per-GPU batch size (2 for Llama, 1 for BLOOM).

```bash
bash scripts/train_llama.sh 0,1,2,3
bash scripts/train_bloom.sh 0,1,2,3
```

The launchers use Accelerate, DeepSpeed ZeRO-3 and bf16. Outputs go to `runs/training/{llama,bloom}`. The training root holds the final adapter and each `epoch_N` holds one training epoch. Use an absolute `ADAPTER_DIR` to evaluate a newly trained adapter in place of the released adapter. W&B is disabled by the launchers.

## Generate responses

Run each example in the LMFlow environment. The examples use GPU 0.

```bash
bash scripts/generate_llama.sh 0
bash scripts/generate_bloom.sh 0
bash scripts/generate_ped.sh 0
bash scripts/generate_ped_lp.sh 0
bash scripts/generate_mt.sh 0
python scripts/score_lcr.py runs/generation/ped_lp
python scripts/score_mt.py runs/generation/mt
```

Language detection runs as part of generation. PED uses the chat model and the base LM, with a candidate threshold of 0.01 for instructions and 1e-100 for translation. The PED + LP script selects all eleven instruction languages. The translation script needs the FLORES-101 SentencePiece tokenizer cached for sacreBLEU. GPT judge scores are provided separately.

## Evaluate understanding

Use the open-instruct environment for merging and M-MMLU. Replace `llama` with `bloom` for the second model. Merging requires additional storage for full weights. ARC loads adapters directly and uses the mlmm-evaluation environment.

```bash
bash scripts/merge.sh llama 0
bash scripts/eval_mmlu.sh llama 0
python scripts/score_qa.py mmlu runs/mmlu/llama

bash scripts/eval_arc.sh llama 0
python scripts/score_qa.py arc runs/arc/llama
```

`MASTER_PORT` defaults to 29500. Training, generation and merge scripts create fresh output directories and stop if they already exist. M-MMLU and ARC write to fixed evaluation paths under `runs/`. Preserve earlier evaluations before rerunning them.
