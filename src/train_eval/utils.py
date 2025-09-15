import os
import ipdb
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
    StoppingCriteriaList,
    DataCollatorWithPadding,
)
import wandb
from accelerate import Accelerator
from peft import AutoPeftModelForCausalLM
from get_data import get_data  # Assuming get_data is a custom function

from trl import SFTTrainer
from trl.import_utils import is_xpu_available



class EosListStoppingCriteria(StoppingCriteriaList):
    def __init__(self, eos_sequence: list):
        self.eos_sequence = eos_sequence

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        last_ids = input_ids[:,-len(self.eos_sequence):].tolist()
        return self.eos_sequence in last_ids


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
        return tokenizer(examples['eval_text'], padding=True, truncation=True, max_length=max_length) # take eval text

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])

    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))
    return dataloader

def generate_predictions(model, tokenizer, dataloader, max_new_tokens, temperature, early_stopping):
    """Generate predictions using the model and return the generated sequences."""
    model.eval()

    # define stopping criteria
    stopping_criteria = None#EosListStoppingCriteria(eos_sequence=[tokenizer.eos_token_id])
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id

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
                stopping_criteria=stopping_criteria,
            )

        batch_generated = tokenizer.batch_decode(output[:, input_ids.shape[1]:], skip_special_tokens=True)
        generated_sequences.extend(batch_generated)

    return generated_sequences

def save_predictions_eval_metric(path_write_pred, predictions, dataset, model_name, dataset_name, train_dataset_name, percent, epoch, temperature):
    """Save the predictions along with the input data to a CSV file."""
    # Extract model name for directory and file naming
    model_name_to_save = model_name.split('/')[-1]
    csv_directory = os.path.join(path_write_pred, model_name_to_save) #f"/home/public/nshiva/code/education/predictions/{model_name_to_save}"

    os.makedirs(csv_directory, exist_ok=True)
    csv_path = os.path.join(csv_directory, f"{dataset_name}_trainedon_{train_dataset_name}_{percent}_temp{temperature}_epoch{epoch}_preds.csv")

    cleaned_predictions = [pred.replace('\n', '\\n') for pred in predictions] # to keep predictions in a single line

    # Create dataset with predictions
    result_dataset = Dataset.from_dict({
        "keys": dataset["key"],
        "input": dataset["input"],
        "target": dataset["target"],
        "predictions": cleaned_predictions,
    })

    # Save to CSV
    result_dataset.to_csv(csv_path, index=False)
    print(f"Predictions saved to {csv_path}")

    ################ get  exact match #######################
    list1 = result_dataset['target']
    list2 = result_dataset['predictions']


    # to remove extra text from prediction
    adjusted_list2 = []
    for target, prediction in zip(list1, list2):
        if target and prediction:  # Checks if target and prediction are both not None and not empty
            target_words = target.split()
            prediction_words = prediction.split()
            max_words = int(1.25 * len(target_words))
            adjusted_prediction = " ".join(prediction_words[:max_words])
            adjusted_list2.append(adjusted_prediction)
        else:
            adjusted_list2.append(prediction)  # Append as-is if target or prediction is None or empty
    list2 = adjusted_list2

    assert len(list1) == len(list2), "Lengths of reference and generated are not the same"

    # Define a regular expression pattern to match words within angle brackets
    pattern = r'<(.*?)>'

    total_codes_in_ref = 0
    total_code_in_pred = 0
    count_exact_match = 0

    # Iterate through both lists and find matching words
    for string1, string2 in zip(list1, list2):
        if type(string1) == str and type(string2) == str:

            # Check if the strings are not empty
            words1 = re.findall(pattern, string1)
            words2 = re.findall(pattern, string2)

            # Convert all strings in words1 and words2 to lowercase
            words1 = [string.lower() for string in words1]
            words2 = [string.lower() for string in words2]

            # Initialize a dictionary to keep track of string counts in list1
            count_dict = {}
            # Count the strings in list1
            for string in words1:
                total_codes_in_ref += 1
                if string in count_dict:
                    count_dict[string] += 1
                else:
                    count_dict[string] = 1

            # Iterate through list2 and count overlapping strings
            overlapping_strings = []
            for string in words2:
                total_code_in_pred += 1
                if string in count_dict and count_dict[string] > 0:
                    overlapping_strings.append(string)
                    count_dict[string] -= 1
                    count_exact_match += 1


    # Print the overlapping strings and the count
    recall = 0
    precision = 0
    F1 = 0
    print(dataset_name)
    print("Correct codes ,total number of codes in ref = ", total_codes_in_ref)
    print("total number of codes in pred = ", total_code_in_pred)
    print("exact match = ", count_exact_match)
    if total_code_in_pred != 0 and count_exact_match !=0:
        precision = round(count_exact_match/total_code_in_pred, 2)
        recall = round(count_exact_match/total_codes_in_ref,2)
        print("precision = ", precision)
        print("recall = ", recall)
        print("F1 = ", round(2/((1/precision) + (1/recall)), 2) )
    else:
        print("precision = ", 0)
        print("recall = ", 0)
        print("F1 = ", 0 )

    output_file_path = os.path.join(csv_directory, f"{dataset_name}_trainedon_{train_dataset_name}_{percent}_temp{temperature}_epoch{epoch}_preds_exact_match.txt")

    # Open the file in write mode
    with open(output_file_path, "w") as f:
        # Write the output to the file
        f.write("Correct codes, total number of codes in ref = {}\n".format(total_codes_in_ref))
        f.write("Total number of codes in pred = {}\n".format(total_code_in_pred))
        f.write("Exact match = {}\n".format(count_exact_match))
        if total_code_in_pred != 0 and count_exact_match != 0:
            precision = round(count_exact_match / total_code_in_pred, 2)
            recall = round(count_exact_match / total_codes_in_ref, 2)
            F1 = round(2 / ((1 / precision) + (1 / recall)), 2)
            f.write("Precision = {}\n".format(precision))
            f.write("Recall = {}\n".format(recall))
            f.write("F1 = {}\n".format(round(2 / ((1 / precision) + (1 / recall)), 2)))
        else:
            recall = 0
            precision = 0
            F1 = 0
            f.write("precision, recall, F1 = 0")

    metrics = {
            "total_codes_in_ref" : total_codes_in_ref,
            "total_code_in_pred" : total_code_in_pred,
            "count_exact_match" : count_exact_match,
            "precision": precision,   # Uncomment if you calculate precision
            "recall": recall,         # Uncomment if you calculate recall
            "f1_score": F1      # Uncomment if you calculate F1
        }

    try:wandb.log(metrics)
    except:pass

    # Print a message indicating that the output has been written to the file
    print("Output written to {}".format(output_file_path))


