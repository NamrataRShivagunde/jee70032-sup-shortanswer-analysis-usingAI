import os
import re
import torch
from tqdm import tqdm
import argparse
from torch.utils.data import DataLoader
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
    BitsAndBytesConfig,
)
from accelerate import Accelerator
from peft import AutoPeftModelForCausalLM
from get_data import get_data  # Assuming get_data is a custom function

from trl import SFTTrainer
from trl.import_utils import is_xpu_available

def parse_arguments():
    parser = argparse.ArgumentParser(description="Load a pre-trained model for text generation.")
    parser.add_argument("--model_name", type=str, required=True, help="Name or path of the pre-trained model.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for text generation (default: 4)")
    parser.add_argument("--max_length", type=int, default=10, help="Maximum length for tokenization (default: 10)")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Maximum length for token generation (default: 100)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for sequence generation (default: 1.0)")
    parser.add_argument("--early_stopping", action="store_true", help="Enable early stopping during sequence generation")
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset")
    parser.add_argument("--percent", type=int, default=1, help="Percent of data to use for testing (default: 1)")
    return parser.parse_args()

def load_model_and_tokenizer(model_name):
    """Load the pre-trained model and tokenizer."""
      # Step 1: Load the model

    quantization_config = BitsAndBytesConfig(
        load_in_8bit=False, load_in_4bit=True
    )
    # Copy the model to each device
    device_map = (
        {"": f"xpu:{Accelerator().local_process_index}"}
        if is_xpu_available()
        else {"": Accelerator().local_process_index}
    )
    torch_dtype = torch.bfloat16

    if any(x in model_name.lower() for x in ["mistralai", "llama", "phi"]):
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            use_auth_token=True,
            attn_implementation="flash_attention_2",
        )
    else:
        # Load checkpoint adapter and merge with base model
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            use_auth_token=True,
            attn_implementation="flash_attention_2",
        )
        model = model.merge_and_unload()
    print("Model loaded successfully.")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer

def prepare_dataloader(dataset, tokenizer, batch_size, max_length):
    """Prepare a DataLoader for batching the input data."""
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding=True, truncation=True, max_length=max_length)

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    
    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=False)
    return dataloader

def generate_predictions(model, tokenizer, dataloader, max_new_tokens, temperature, early_stopping):
    """Generate predictions using the model and return the generated sequences."""
    model.eval()
    generated_sequences = []

    for batch in tqdm(dataloader, desc="Generating predictions"):
        input_ids = batch['input_ids'].to('cuda')
        attention_mask = batch['attention_mask'].to('cuda')

        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                early_stopping=early_stopping,
            )
        
        batch_generated = tokenizer.batch_decode(output[:, input_ids.shape[1]:], skip_special_tokens=True)
        generated_sequences.extend(batch_generated)

    return generated_sequences

def save_predictions(predictions, dataset, model_name, dataset_name):
    """Save the predictions along with the input data to a CSV file."""
    # Extract model name for directory and file naming
    model_name_to_save = model_name.split('/')[-1]
    csv_directory = f"predictions/{model_name_to_save}"
    os.makedirs(csv_directory, exist_ok=True)
    csv_path = os.path.join(csv_directory, f"{dataset_name}_preds.csv")

    # Create dataset with predictions
    result_dataset = Dataset.from_dict({
        "keys": dataset["key"],
        "input": dataset["input"],
        "target": dataset["target"],
        "predictions": predictions,
    })

    # Save to CSV
    result_dataset.to_csv(csv_path, index=False)
    print(f"Predictions saved to {csv_path}")

def main():
    args = parse_arguments()
    set_seed(42)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_name)

    # Load test dataset
    test_data = get_data(args.dataset_name, args.percent)

    # Prepare DataLoader
    dataloader = prepare_dataloader(test_data, tokenizer, args.batch_size, args.max_length)

    # Generate predictions
    predictions = generate_predictions(
        model, tokenizer, dataloader, args.max_new_tokens, args.temperature, args.early_stopping
    )

    # Save predictions
    save_predictions(predictions, test_data, args.model_name, args.dataset_name)

if __name__ == "__main__":
    main()
