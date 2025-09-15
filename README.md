# jee70032-sup-shortanswer-analysis-usingAI

This is the code base for the paper "Analysis of student understanding in short-answer explanations to concept questions using a human-centered AI approach" 
Link:  https://onlinelibrary.wiley.com/doi/abs/10.1002/jee.70032 


We support training and inference of LLM on the datasets used in the paper.

Models supported:

* Mistral
* Llama
* Phi
* GPT 3, 4


The training and inference scripts are in `src/` 

To train a model on a dataset use

    accelerate launch --num_processes 1 finetune.py \
        --model_name [MODELNAME] \
        --batch_size 1 \
        --load_in_4bit True \
        --use_peft True \
        --save_total_limit 2 \
        --log_with "wandb" \
        --num_train_epochs 10 \
        --learning_rate 1.41e-3 \
        --seq_length 450 \
        --dataset_name [TRAINING_DATASET_NAME] \
        --output_dir [OUTPUT_DIR_PATH] \
        --save_steps 5

e.g. 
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