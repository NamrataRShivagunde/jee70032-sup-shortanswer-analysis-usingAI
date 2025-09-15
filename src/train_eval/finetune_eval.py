# Code has been taken from https://github.com/huggingface/trl/blob/main/examples/research_projects/stack_llama/scripts/supervised_finetuning.py

# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from tqdm import tqdm

from dataclasses import dataclass, field
from typing import Optional

import torch
from accelerate import Accelerator
from peft import (
    LoraConfig, prepare_model_for_kbit_training, get_peft_model
)
from transformers import (
    set_seed, AutoModelForCausalLM, BitsAndBytesConfig,
    HfArgumentParser, TrainingArguments, AutoTokenizer,
)
from utils import generate_predictions, prepare_dataloader, save_predictions_eval_metric
from trl import SFTTrainer
from trl.import_utils import is_xpu_available

from get_data import get_data

import wandb

tqdm.pandas()

# Define and parse arguments.
@dataclass
class ScriptArguments:
    """
    The name of the Casual LM model we wish to fine with SFTTrainer
    """

    model_name: Optional[str] = field(default="facebook/opt-350m", metadata={"help": "the model name"})
    dataset_name: Optional[str] = field(
        default="timdettmers/openassistant-guanaco", metadata={"help": "the dataset name"}
    )
    eval_dataset_name: Optional[str] = field(
        default="6141", metadata={"help": "the dataset name"}
    )
    dataset_text_field: Optional[str] = field(default="text", metadata={"help": "the text field of the dataset"})
    log_with: Optional[str] = field(default="none", metadata={"help": "use 'wandb' to log with wandb"})
    learning_rate: Optional[float] = field(default=1.41e-5, metadata={"help": "the learning rate"})
    batch_size: Optional[int] = field(default=64, metadata={"help": "the batch size"})
    eval_batch_size: Optional[int] = field(default=32, metadata={"help": "the batch size"})
    seq_length: Optional[int] = field(default=2048, metadata={"help": "Input sequence length"})
    gradient_accumulation_steps: Optional[int] = field(
        default=16, metadata={"help": "the number of gradient accumulation steps"}
    )
    load_in_8bit: Optional[bool] = field(default=False, metadata={"help": "load the model in 8 bits precision"})
    load_in_4bit: Optional[bool] = field(default=False, metadata={"help": "load the model in 4 bits precision"})
    use_peft: Optional[bool] = field(default=False, metadata={"help": "Wether to use PEFT or not to train adapters"})
    trust_remote_code: Optional[bool] = field(default=False, metadata={"help": "Enable `trust_remote_code`"})
    output_dir: Optional[str] = field(default="output", metadata={"help": "the output directory"})
    peft_lora_r: Optional[int] = field(default=64, metadata={"help": "the r parameter of the LoRA adapters"})
    peft_lora_alpha: Optional[int] = field(default=16, metadata={"help": "the alpha parameter of the LoRA adapters"})
    logging_steps: Optional[int] = field(default=1, metadata={"help": "the number of logging steps"})
    use_auth_token: Optional[bool] = field(default=True, metadata={"help": "Use HF auth token to access the model"})
    num_train_epochs: Optional[int] = field(default=3, metadata={"help": "the number of training epochs"})
    max_steps: Optional[int] = field(default=-1, metadata={"help": "the number of training steps"})
    save_steps: Optional[int] = field(
        default=100, metadata={"help": "Number of updates steps before two checkpoint saves"}
    )
    eval_steps: Optional[int] = field(
        default=5, metadata={"help": "Evaluate on validation set after these steps"}
    )
    save_total_limit: Optional[int] = field(default=1, metadata={"help": "Limits total number of checkpoints."})
    push_to_hub: Optional[bool] = field(default=False, metadata={"help": "Push the model to HF Hub"})
    gradient_checkpointing: Optional[bool] = field(
        default=False, metadata={"help": "Whether to use gradient checkpointing or no"}
    )
    gradient_checkpointing_kwargs: Optional[dict] = field(
        default=None,
        metadata={
            "help": "key word arguments to be passed along `torch.utils.checkpoint.checkpoint` method - e.g. `use_reentrant=False`"
        },
    )
    hub_model_id: Optional[str] = field(default=None, metadata={"help": "The name of the model on HF Hub"})
    instruction: Optional[str] = field(default="manually-created", metadata={"help": "the model name"})
    add_special_tokens: Optional[bool] = field(default=False, metadata={"help": "add special tokens around target labels"})
    percent: Optional[float] = field(default=0.95, metadata={"help": "percent of data used as training"})
    eval_percent: Optional[float] = field(default=1, metadata={"help": "percent of data used as test set"})
    temperature: Optional[float] = field(default=0.9, metadata={"help": "temperature"})
    max_length: Optional[int] = field(default=2048, metadata={"help": "max length for tokenizer"})
    max_new_tokens: Optional[int] = field(default=256, metadata={"help": "new tokens for eval"})
    early_stopping: Optional[bool] = field(default=False, metadata={"help": "early stopping for generation"})

    # data path
    path_read_data: Optional[str] = field(default="data/processed_datasets", metadata={"help": "path to read data"})
    path_write_pred: Optional[str] = field(default="predictions", metadata={"help": "path to write predictions"})


def print_trainable_parameters(model):
    """
   Prints the number of trainable parameters in the model.
   """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

def main():
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]

    os.environ["WANDB_PROJECT"] = "concept-warehouse-2024"

    # Step 1: Load the model
    if script_args.load_in_8bit and script_args.load_in_4bit:
        raise ValueError("You can't load the model in 8 bits and 4 bits at the same time")
    elif script_args.load_in_8bit or script_args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=script_args.load_in_8bit, load_in_4bit=script_args.load_in_4bit
        )
        # Copy the model to each device
        device_map = (
            {"": f"xpu:{Accelerator().local_process_index}"}
            if is_xpu_available()
            else {"": Accelerator().local_process_index}
        )
        torch_dtype = torch.bfloat16
    else:
        device_map = None
        quantization_config = None
        torch_dtype = None

    from transformers import AutoTokenizer

    # Determine the model class based on script_args.model_name
    # model_class = MixtralForCausalLM  # Default model
    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name,
        quantization_config=quantization_config,
        device_map=device_map,
        trust_remote_code=script_args.trust_remote_code,
        torch_dtype=torch_dtype,
        use_auth_token=script_args.use_auth_token,
        attn_implementation="flash_attention_2",
    )

    model = prepare_model_for_kbit_training(model)

    # Load the initial tokenizer
    tokenizer = AutoTokenizer.from_pretrained(script_args.model_name)
    # Save the modified tokenizer
    tokenizer.save_pretrained(script_args.output_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"

    # Step 2: Load the dataset
    # dataset = load_dataset(script_args.dataset_name, split="train")
    train_data, valid_data =  get_data(tokenizer, script_args.path_read_data, script_args.dataset_name, percent=script_args.percent) # percent=1 means 100% data samples in training set

    # Step 3: Define the training arguments
    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        per_device_train_batch_size=script_args.batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        learning_rate=script_args.learning_rate,
        warmup_ratio=0.1,
        logging_steps=script_args.logging_steps,
        num_train_epochs=script_args.num_train_epochs,
        max_steps=script_args.max_steps,
        report_to=script_args.log_with,
        save_steps=script_args.save_steps,
        save_total_limit=script_args.save_total_limit,
        push_to_hub=script_args.push_to_hub,
        hub_model_id=script_args.hub_model_id,
        gradient_checkpointing=script_args.gradient_checkpointing,
        bf16=True,
        bf16_full_eval=True,
        evaluation_strategy="steps",
        eval_steps=script_args.eval_steps,
        load_best_model_at_end=True,
        ddp_find_unused_parameters=False,
    )

    print(model)
    target_modules = ["qkv_proj"] if "phi" in script_args.model_name.lower() else ["q_proj","v_proj"]

    if script_args.use_peft:
        peft_config = LoraConfig(
            target_modules=target_modules,
            r=script_args.peft_lora_r,
            lora_alpha=script_args.peft_lora_alpha,
            bias="none",
            task_type="CAUSAL_LM",
        )
    else:
        peft_config = None

    model = get_peft_model(model, peft_config)
    print_trainable_parameters(model)

    print("###################   PRINTING DATA SAMPLE  #######################")
    print(train_data['text'][0])
    print("###################  END OF DATA SAMPLE  #######################")

    # initialize wandb
    wandb.init(project="concept-warehouse-2024", config=training_args, tags=["final-runs-v0"])

    # Step 5: Define the Trainer
    trainer = SFTTrainer( # https://github.com/huggingface/trl/blob/v0.8.6/trl/trainer/sft_trainer.py
        model=model,
        args=training_args,
        max_seq_length=script_args.seq_length,
        train_dataset=train_data,
        eval_dataset=valid_data,
        dataset_text_field=script_args.dataset_text_field,
        tokenizer=tokenizer,
    )
    trainer.train()

    # Step 6: Save the model
    # Save the best model based on validation loss
    trainer.save_model(script_args.output_dir)

    # TODO add evaluation here and log eval metric to wandb
    # Load test dataset
    if script_args.dataset_name == "1287_val_fix":
        _, test_data = get_data(tokenizer, script_args.path_read_data, script_args.eval_dataset_name, percent=0.9) # picks 10% as test_data
    else:
        test_data, _ = get_data(tokenizer, script_args.path_read_data, script_args.eval_dataset_name, script_args.eval_percent)
    dataloader = prepare_dataloader(test_data, tokenizer, script_args.eval_batch_size, script_args.max_length)
    for temp in [0.9]:
        predictions = generate_predictions(
            model, tokenizer, dataloader, script_args.max_new_tokens, temp, script_args.early_stopping
        )
        save_predictions_eval_metric(script_args.path_write_pred, predictions, test_data, script_args.model_name, script_args.eval_dataset_name, script_args.dataset_name, script_args.percent, epoch=script_args.num_train_epochs, temperature=temp)


    # Free memory for merging weights
    del model
    if is_xpu_available():
        torch.xpu.empty_cache()
    else:
        torch.cuda.empty_cache()

if __name__ == '__main__':
    set_seed(42)
    main()