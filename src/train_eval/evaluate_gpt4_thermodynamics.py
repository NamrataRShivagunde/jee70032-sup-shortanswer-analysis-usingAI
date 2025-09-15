
# !pip install transformers
# !pip install sentencepiece

from numpy.core.numeric import full
import pandas as pd
import csv
import random
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import re
from transformers import get_scheduler
from transformers import DataCollatorWithPadding
import argparse
import openai
import os

from transformers import (
    AdamW,
    T5ForConditionalGeneration,
    T5Tokenizer,
    get_linear_schedule_with_warmup
)

from evaluation.prompt import (four_shots_5703, 
                    four_shots_1072, 
                    four_shots_1073, 
                    four_shots_5703_test_on_1072, 
                    four_shots_5703_test_on_1073,
                    four_shots_1072_tested_on_5073,
                    four_shots_1072_tested_on_1073,
                    four_shots_1073_tested_on_5703,
                    four_shots_1073_tested_on_1072,
                    four_shots_5703_1072_tested_on_1073,
                    four_shots_5703_1073_tested_on_1072,
                    four_shots_1072_1073_tested_on_5703,
                    four_shots_1072_1073_tested_on_5703_no_annotation
)

def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)

set_seed(42)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def get_arguments():
    """
    Get arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", default="data/5703.csv",  help="input the csv file")

    parser.add_argument(
        "--epochs",
        default=10,
        type=int,
    )

    parser.add_argument(
        "--batch_size",
        default=8,
        type=int,
    )

    parser.add_argument(
        "--num_training_samples",
        default=10,
        type=int,
    )

    parser.add_argument(
        "--lr",
        default=0.0004,
        type=float,
    )

    parser.add_argument(
        "--add_question",
        default=1,
        type=int,  # check why True/False doesnot work
    )

    parser.add_argument(
       "--max_tokens",
       default=200,
       type=int,
    )

    args = parser.parse_args()
    return args



def create_input_target_tuples(dataframe):
    """Create input_target_tuples
    
    Arguments:
       dataframe (Pandas dataframe):  Columns ['key', 'input', 'target']
     
    Returns:
      input_target_tuples (List)
    """
    input_target_tuples = list(zip(dataframe['key'], dataframe['input'], dataframe['target']))
    return input_target_tuples

# Create DataClass 
class Education(Dataset):
    def __init__(self, data, tokenizer):
        tokenized_input = tokenizer(list(data["input"]), truncation=True, padding=True, return_tensors="pt")
        tokenized_target = tokenizer(list(data["target"]), truncation=True, padding=True, return_tensors="pt")
        self.id = data['id']
        self.input = tokenized_input
        self.input_ids = tokenized_input["input_ids"]
        self.attention_mask = tokenized_input["attention_mask"]
        
        self.target = tokenized_input
        self.target_input_ids = tokenized_target["input_ids"]
        self.target_attention_mask = tokenized_target["attention_mask"]
        
    def __len__(self):
        return len(self.id)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "target_input_ids": self.target_input_ids[i],
            "target_attention_mask": self.target_attention_mask[i],
            "id": self.id[i],
        }

def pad_collate(batch):
    """
    pending
    """
    (input_ids, attention_mask, target_input_ids, target_attention_mask, id) = zip(*batch)
    lens = [len(input_ids) for item in input_ids]
    max_len = max(lens)

def get_answer_from_gpt4(prompt, max_tokens):
    openai.api_key = os.environ.get('OPENAI_KEY')

    if openai.api_key is None:
        raise ValueError("OpenAI API key is not set. Please set the OPENAI_KEY environment variable.")
    
    response =  openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": f"{prompt}"}],
        max_tokens=max_tokens,
        stop=["\n"]
    )
    return response['choices'][0]['message']['content'].strip()


def main():

    args = get_arguments()

    start = 0
    end = 100 # decide start and end as someitme it causes issues with openai api limit
    proc_data = pd.read_csv(args.input_file)
    proc_data = proc_data[start: ]
    print(proc_data)
    print(len(proc_data))
                
    results = pd.DataFrame(columns=['id', 'zero_shot_gpt4'])

    #uncomment when generating responses from gpt-4
    for i in range(start, end):
        print(i)
        # create the full prompt
        input_prompt = four_shots_1072_1073_tested_on_5703_no_annotation + "Answer: " +  proc_data["input"][i].strip('"') + "\n" + "Annotated Answer: "
        if i == 0:
            print(input_prompt)
        model_response = get_answer_from_gpt4(input_prompt, 100)
        # dump the result in excel sheet
        results = results.append({'id' : proc_data["key"][i], 'zero_shot_gpt4' : model_response}, ignore_index=True)
      
    results.to_excel("results/mix_prompt_results/dummy.xlsx")


if __name__ == "__main__":
    main()