#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$@"
require_pip
export CUDA_VISIBLE_DEVICES="$GPU_ID"
cd "$ROOT/code/open-instruct"
model="$RUNS/merged/$tag"
require_file "$model/config.json"
options=()
if [[ $tag == llama ]]; then
    options=(--use_slow_tokenizer --use_chat_format --chat_formatting_function eval.templates.create_prompt_with_tulu_chat_format)
fi
for lang in en fr es pt vi ar sv de zh; do
    python -m eval.mmlu.run_eval --ntrain 5 --data_dir "$DATA/okapi_mmlu/$lang" \
      --save_dir "$RUNS/mmlu/$tag/$lang" --model_name_or_path "$model" \
      --tokenizer_name_or_path "$model" --eval_batch_size 1 "${options[@]}"
done
