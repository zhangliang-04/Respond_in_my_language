#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" ped_lp "${1:-0}"
cd "$ROOT/code/LMFlow"
export PYTHONPATH="$PWD/src:$PWD"
require_file "$BASE_MODEL/config.json"
model="$BASE_MODEL"
output_path="$RUNS/generation/$tag/"
model="$MODELS/Llama-2-7b-chat-hf"
require_file "$model/config.json"
mkdir -p "$RUNS/generation"
mkdir "$output_path"
deepspeed --include "localhost:$GPU_ID" --master_port="$PORT" examples/inference_multi.py \
      --deepspeed configs/ds_config_chatbot.json \
      --task 'instruction' \
      --model_name_or_path "$model" \
      --name "$tag" \
      --output_path "$output_path" \
      --languages "fr,es,pt,vi,ja,ar,sv,ko,de,zh,en" \
      --dataset_path "$DATA/vicuna_test_no_code_math" \
      --prompt_type "llama_tlp" \
      --project ML_off_target \
      --split_str '</s>' \
      --ped true \
      --ped_vocab_path "$DATA/vocabs/" \
      --ped_alpha 1e-2 \
      --ped_t_en 0.0 \
      --ped_t_tgt 1.0 \
      --last_token_trigging false \
      --use_lm true \
      --top_lm_tokens true \
      --ped_logit_log_softmax true \
      --lm_model_path "$BASE_MODEL" \
      --max_infer_tokens 1024 \
      --script "$0"
