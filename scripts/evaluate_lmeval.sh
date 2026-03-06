#!/bin/bash
MODEL=$1
GPU_ID=$2
OUTPUT_PATH=$3
USE_WANDB=${4:-false}  # pass "true" as 4th arg to enable wandb

echo "Model: $MODEL"
echo "GPU: $GPU_ID"
echo "Output: $OUTPUT_PATH"
echo "WandB: $USE_WANDB"

export CUDA_VISIBLE_DEVICES=$GPU_ID
mkdir -p $OUTPUT_PATH

WANDB_ARGS=""
if [ "$USE_WANDB" = "true" ]; then
    WANDB_ARGS="--wandb_args project=mergebench-eval,name=$(basename $MODEL)"
fi

# Math (GSM8K)
lm-eval run --model hf \
    --model_args pretrained=$MODEL \
    --tasks gsm8k_cot \
    --device cuda:0 \
    --batch_size 16 \
    --output_path $OUTPUT_PATH \
    $WANDB_ARGS

# Multilingual (FR, ES, DE, RU)
lm-eval run --model hf \
    --model_args pretrained=$MODEL \
    --tasks m_mmlu_fr,arc_fr,hellaswag_fr,m_mmlu_es,arc_es,hellaswag_es,m_mmlu_de,arc_de,hellaswag_de,m_mmlu_ru,arc_ru,hellaswag_ru \
    --device cuda:0 \
    --batch_size 8 \
    --output_path $OUTPUT_PATH \
    $WANDB_ARGS

# Instruction following (IFEval)
lm-eval run --model hf \
    --model_args pretrained=$MODEL \
    --tasks ifeval \
    --device cuda:0 \
    --batch_size 8 \
    --output_path $OUTPUT_PATH \
    $WANDB_ARGS
