#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" "$@"
require_pip
export CUDA_VISIBLE_DEVICES="$GPU_ID"
cd "$ROOT/code/mlmm-evaluation"
require_file "$BASE_MODEL/config.json"
require_file "$ADAPTER/adapter_model.bin"
for lang in en fr es pt vi ar sv de zh; do
    python main.py --model hf-auto --tasks "arc_$lang" \
      --model_args "pretrained=$BASE_MODEL,peft=$ADAPTER" \
      --model_alias "$tag" --task_alias "arc_$lang" --output_path "$RUNS/arc/$tag/$lang.json" \
      --batch_size 1 --device cuda
done
