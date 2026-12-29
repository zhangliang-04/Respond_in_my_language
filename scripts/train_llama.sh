#!/usr/bin/env bash
source "$(dirname "$0")/env.sh" llama "${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
IFS=, read -ra devices <<< "$GPU_ID"
NUM_GPUS=${#devices[@]}
require_file "$BASE_MODEL/config.json"
require_file "$DATA/stanford_alpaca_data.jsonl"
cd "$ROOT/code/open-instruct"
mkdir -p "$RUNS/training"
OUTPUT_DIR="$RUNS/training/$tag"
mkdir "$OUTPUT_DIR"
python "$ROOT/scripts/prepare_transformers.py" "$OUTPUT_DIR/package"
export PYTHONPATH="$OUTPUT_DIR/package:$PWD"
BATCH_SIZE_PER_GPU=2
TOTAL_BATCH_SIZE=128
(( TOTAL_BATCH_SIZE % (NUM_GPUS * BATCH_SIZE_PER_GPU) == 0 )) || exit 2
GRADIENT_ACC_STEPS=$(($TOTAL_BATCH_SIZE/$NUM_GPUS/$BATCH_SIZE_PER_GPU))
echo "Training model $BASE_MODEL using $NUM_GPUS GPUs, $BATCH_SIZE_PER_GPU batch size per GPU, $GRADIENT_ACC_STEPS gradient accumulation steps"


# Lora training

accelerate launch \
    --main_process_port $PORT \
    --mixed_precision bf16 \
    --num_machines 1 \
    --num_processes $NUM_GPUS \
    --use_deepspeed \
    --deepspeed_config_file ds_configs/stage3_no_offloading_accelerate.conf \
    open_instruct/finetune.py \
    --model_name_or_path "$BASE_MODEL" \
    --pseudo_inconsistent_penalization true \
    --pip_langs 'fr,zh,es,ar,ko,ja,de,sv,vi,pt' \
    --use_flash_attn \
    --use_lora \
    --lora_rank 64 \
    --lora_alpha 16 \
    --lora_dropout 0.1 \
    --tokenizer_name "$BASE_MODEL" \
    --use_slow_tokenizer \
    --train_file "$DATA/stanford_alpaca_data.jsonl" \
    --max_seq_length 512 \
    --preprocessing_num_workers 16 \
    --checkpointing_steps epoch \
    --per_device_train_batch_size $BATCH_SIZE_PER_GPU \
    --gradient_accumulation_steps $GRADIENT_ACC_STEPS \
    --learning_rate 1e-4 \
    --lr_scheduler_type linear \
    --warmup_ratio 0.03 \
    --weight_decay 0. \
    --num_train_epochs 5 \
    --output_dir "$OUTPUT_DIR" \
    --with_tracking \
    --report_to wandb \
    --logging_steps 1 \
    --script "$0" 2>&1 | tee "$OUTPUT_DIR/train.log"
