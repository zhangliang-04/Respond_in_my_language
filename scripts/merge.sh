#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$@"
require_pip
require_file "$BASE_MODEL/config.json"
require_file "$ADAPTER/adapter_model.bin"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
mkdir -p "$RUNS/merged"
mkdir "$RUNS/merged/$tag"
cd "$ROOT/code/open-instruct"
python -m open_instruct.merge_lora --lora_model_name_or_path "$ADAPTER" \
    --base_model_name_or_path "$BASE_MODEL" --output_dir "$RUNS/merged/$tag" --save_tokenizer
