#!/bin/bash

# train on 5703
accelerate launch --num_processes 1 finetune.py \
  --model_name "mistralai/Mixtral-8x7B-Instruct-v0.1" \
  --batch_size 1 \
  --load_in_4bit True \
  --use_peft True \
  --save_total_limit 2 \
  --log_with "wandb" \
  --num_train_epochs 10 \
  --learning_rate 1.41e-3 \
  --seq_length 450 \
  --dataset_name 5703 \
  --output_dir output/trained_on_5703 \
  --save_steps 5


# 1072
accelerate launch --num_processes 1 finetune.py \
  --model_name "mistralai/Mixtral-8x7B-Instruct-v0.1" \
  --batch_size 1 \
  --load_in_4bit True \
  --use_peft True \
  --save_total_limit 2 \
  --log_with "wandb" \
  --num_train_epochs 5 \
  --learning_rate 1.41e-4 \
  --seq_length 450 \
  --dataset_name 1072 \
  --output_dir output/trained_on_1072 \
  --save_steps 5

  # 1073
  accelerate launch --num_processes 1 finetune.py \
  --model_name "mistralai/Mixtral-8x7B-Instruct-v0.1" \
  --batch_size 1 \
  --load_in_4bit True \
  --use_peft True \
  --save_total_limit 2 \
  --log_with "wandb" \
  --num_train_epochs 5 \
  --learning_rate 1.41e-4 \
  --seq_length 450 \
  --dataset_name 1073 \
  --output_dir output/trained_on_1073 \
  --save_steps 5

  #all
  accelerate launch --num_processes 1 finetune.py \
  --model_name "mistralai/Mixtral-8x7B-Instruct-v0.1" \
  --batch_size 1 \
  --load_in_4bit True \
  --use_peft True \
  --save_total_limit 2 \
  --log_with "wandb" \
  --num_train_epochs 5 \
  --learning_rate 1.41e-4 \
  --seq_length 450 \
  --dataset_name all \
  --output_dir output/trained_on_all \
  --save_steps 5