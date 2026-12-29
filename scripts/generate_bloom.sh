#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" bloom "${1:-0}"
cd "$ROOT/code/LMFlow"
export PYTHONPATH="$PWD/src:$PWD"
require_file "$BASE_MODEL/config.json"
model="$BASE_MODEL"
output_path="$RUNS/generation/$tag/"
checkpoint="$ADAPTER"
require_file "$checkpoint/adapter_model.bin"
mkdir -p "$RUNS/generation"
mkdir "$output_path"
deepspeed --include "localhost:$GPU_ID" --master_port="$PORT" examples/inference_multi.py \
      --deepspeed configs/ds_config_chatbot.json \
      --model_name_or_path "$model" \
      --languages "fr,es,pt,vi,ja,ar,sv,ko,de,zh,en" \
      --dataset_path "$DATA/vicuna_test_no_code_math" \
      --output_path "$output_path" \
      --prompt_type "llama_tulu" \
      --project ML_off_target \
      --split_str '</s>' \
      --name "$checkpoint" \
      --ensemble_score false \
      --ensemble_step_func 'lambda x: 1 if x<=9 else 0' \
      --ensemble_topk 0 \
      --max_infer_tokens 2048 \
      --mcd false \
      --mcd_topk 10000 \
      --mcd_vocab_path ./vocabs/bloom_roots_wikipedia/ \
      --lora_model_path "$checkpoint" \
      --script "$0"
