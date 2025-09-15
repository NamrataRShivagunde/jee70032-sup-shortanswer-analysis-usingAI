# cases
# 1. train on all mechanics, evaluate on all therodynamics
# --train_data mechanics --test_data thermodynamics

# 2. train on one speciifc data test on another
# --train_data 5703 --test_data 4975

import os
from datasets import Dataset
from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm
tqdm.pandas()


# The instruction can be changed at this place
INSTRUCTION = """
Text annotation task: Your task is to annotate student written responses to conceptually challenging thermodynamics or mechanics questions with a focus on identifying different aspects of student thinking.
For each of the student responses, we need two levels of annotations. The first level involves categorizing text spans into “Identification”, “Comparison”, or “Inference”, while the second level of annotation involves providing more fine-grained insights into the answers. The second level of annotation is not pre-defined and you need to annotate based on the question and the responses such as Newton’s law or Static friction.
Annotation rules are given below:
1.      Each student's response can be divided into multiple text spans.
2.      Each span of text must have two annotations, one from the first level of annotation i.e. “Identification”, “Comparison”, or “Inference” followed by the second level annotation which is more fine-grained for the given question and response and not pre-defined.
3.      Each annotation should be enclosed in <> brackets.
4.      Here is an example of the expected output format: First span of student response <annotation level1><annotation level2> next span of response <annotation level1><annotation level2>.
Given a question and the student's written response i.e. answer to the question, follow the rules and generate the annotated answer.
"""

def get_question(dataset_name):
    # fix for "1287_val_fix"
    if "_" in dataset_name:
        dataset_name = dataset_name.split("_")[0]

    if dataset_name=='5703':
        question = 'Force P = 10 N is applied to the block of mass m = 5 kg on a horizontal rough surface with μs = 0.3 and μk = 0.25. If g = 9.81 m/s2, what is the force of friction on the block? A. 10N, B. 12.26 N, C. 14.7N, D. 45.1N'
    elif dataset_name=='1072':
        question = "Consider 0.3 mol of gas A and 0.5 mol of gas B, that behave as ideal gases. When these two gases are mixed at constant T and P, the enthalpy change of mixing is: A. delta_h_mix > 0, B.delta_h_mix < 0, C. delta_h_mix = 0, D. You cannot tell unless you know C_p."
    elif dataset_name=='1073':
        question = "Consider 0.3 mol of gas A and 0.5 mol of gas B, that behave as ideal gases. When these two gases are mixed at constant T and P, the entropy change of mixing is: A. delta_s_mix > 0, B. delta_s_mix < 0, C. delta_s_mix = 0, D. You cannot tell unless you know C_p."
    elif dataset_name=='1287':
        question = 'The enthalpy of mixing for a mixture of cyclohexane and toluene is shown below. Consider the adiabatic mixing of 1 mole of cyclohexane and 1 mole of toluene initially at 25oC. The final temperature will be:  A. Less than 25 oC, B. Equal to 25 oC, C.Greater than 25 oC, D.Need more information.'
    elif dataset_name=='6141':
        question = 'Each of the objects - the pipe and the solid cylinder - is rolling uphill along a rough surface with the same velocity vo and the same angular velocity. The cylinders have the same mass and radius but different cross-sectional areas. Compare the distance d that each object will travel before stopping. A. The pipe travels farther up the hill, B. The solid cylinder travels farther up the hill, C. The pipe and cylinder travel the same distance up the hill.'
    elif dataset_name=='4975':
        question = 'The object is connected to a pin mounted to a wall in the xy plane, the force F points towards point D in the yz plane. Consider the moment M_A about the pin at A due to the force F. Which answer correctly describes how the magnitude of M_A changes as point D moves toward the z-axis? Assume the magnitude of F remains constant. A. M_A due to F will increase, B. M_A due to F will decrease, C. M_A due to F will not change, D. M_A may increase or decrease depending on the values of the other dimensions.'
    elif dataset_name=='4976':
        question = 'The force F = 20i+ 40j - 100k kNis applied at point B on the end of the lamp post. Suppose the post is shortened so the new height is a/2. Which statement best describes how the moment about point A due to F will change as a result? A. MAxdecreases,MAydecreases,MAzdecreases, B. MAxdecreases,MAyunchanged,MAzdecreases, C. MAxunchanged,MAydecreases,MAzdecreases, D. MAxdecreases,MAydecreases,MAzunchanged, E.MAxdecreases,MAyunchanged,MAzunchanged, F. MAxunchanged,MAyunchanged,MAzdecreases.'
    return question


# adding two functions to pre-process the data in chat template format
def get_converted_data_new(data, questions, tokenizer, num_demo=0, demonstrations=None, inference=False):

    """
    In this function, first we use the get_data_messages to get the data conversation format.
    Then we convert this data into text format with the chat template.
    """

    # convert data into conversation format and apply chat template
    messages_train = get_data_messages(data, questions, num_demo, demonstrations, inference)
    prompts_train = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_train]
    messages_test = get_data_messages(data, questions, num_demo, demonstrations, True)
    prompts_test = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_test]

    # keeping the output format same as before
    converted_data = {
        "text": prompts_train,
        # to match the other features in the data
        'eval_text': prompts_test,
        'key': data['train']['key'],
        'input': data['train']['input'],
        'target': data['train']['target'],
        'question': [questions] * len(data['train']['key']),
    }

    return converted_data


def get_data_messages(data, questions, num_demo=0, demonstrations=None, inference=False):

    """
    In this function, we will convert one data instance into one list of dictionaries, as follows,
    example = [
        {role: "system", content: INSTRUCTION},
        {role: "system", content: "Demonstrations are as follows:"},
        {role: "user", content: DEMO_1_INPUT},
        {role: "assistant", content: DEMO_1_OUTPUT},
        {role: "user", content: DEMO_2_INPUT},
        .
        .
        .
        {role: "assistant", content: DEMO_N_OUTPUT},
        {role: "system", content: "Respond to the following question based on instruction and demonstrations,"},
        {role: "user", content: QUESTION}
    ]
    """
    messages_out = []
    for example_idx, example in enumerate(data["train"]):
        question = questions#[example_idx]
        answer, ann_anwer = example["input"], example["target"]
        # add instruction
        messages = [{"role": "system", "content": f"Task Description: {INSTRUCTION}"}]

        # add demonstrations
        if num_demo > 0 and demonstrations is not None:
            messages.append({"role": "system", "content": "Here are some demonstrations of how to answer the question: "})
            for i in range(num_demo):
                messages.append({"role": "user", "content": "Question: " + demonstrations[i]["question"]})
                messages.append({"role": "user", "content": "Answer: " + demonstrations[i]["input"]})
                messages.append({"role": "assistant", "content": "Annotated answer: " + demonstrations[i]["target"]})

        # @NOTE: Mixtral tokenizer compulsory needs alternating user-assistant after the optional system message
        # to preserve uniformity across all models, simplified following code,
        if True:
            messages.append({"role": "user", "content": f"Question: {question} \nAnswer: {answer}"})
        else:
            messages.append({"role": "system", "content": f"Generate the `Annotated Answer` for the following query,"})
            messages.append({"role": "user", "content": f"Question: {question}"})
            messages.append({"role": "user", "content": f"Answer: {answer}"})

        # add answer only when we are training
        if not inference:
            messages.append({"role": "assistant", "content": f"\nAnnotated answer: {ann_anwer}"})

        # append to the list
        messages_out.append(messages)
        del messages

    return messages_out


def get_converted_data(data, question, tokenizer):
    # Vijeta
    converted_data = {
        'text': [
            f'### Instruction: {INSTRUCTION} ### Question: {question} ### Answer: {entry["input"]} ### Annotated Answer: {entry["target"]}'
            for entry in data['train']
        ],
        'eval_text': [
            f'### Instruction: {INSTRUCTION} ### Question: {question} ### Answer: {entry["input"]} ### Annotated Answer: '
            for entry in data['train']
        ],
        'key': data['train']['key'],
        'input': data['train']['input'],
        'target': data['train']['target'],
    }
    return converted_data

def get_data_5703(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '5703/5703_all_samples_rulesbased_processed_shuffled.csv')
    print("DATA_PATH", data_path)
    data = load_dataset("csv", data_files=data_path)
    question = get_question("5703")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_1072(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '1072/1072_all_samples_rulesbased_processed_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("1072")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a val set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_1073(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '1073/1073_all_samples_rulesbased_processed_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("1073")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_4975(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '4975/data_cleaned_4975_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("4975")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_4976(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '4976/data_cleaned_4976_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("4976")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_6141(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '6141/data_cleaned_6141_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("6141")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_1287(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '1287/data_cleaned_1287_v3_shuffled.csv') # new and shuffled
    data = load_dataset("csv", data_files=data_path)
    question = get_question("1287")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set
        test_data = Dataset.from_dict(dataset[num_rows_train:])
        return train_data, test_data
    return train_data, 0

def get_data_1287_val_fix(tokenizer, path_read_data, percent=1):
    data_path = os.path.join(path_read_data, '1287/data_cleaned_1287_v3_shuffled.csv')
    data = load_dataset("csv", data_files=data_path)
    question = get_question("1287")

    #converted_data = get_converted_data(data, question)
    converted_data = get_converted_data_new(data, question, tokenizer)
    dataset = Dataset.from_dict(converted_data)

    # Define the number of rows for each set
    num_rows_train = int(percent * len(dataset))
    train_data = Dataset.from_dict(dataset[:num_rows_train])

    if 1-percent != 0: # means there is a test set # fix the val set, take 10% as test set and 5% as val set
        # Define the number of rows for each set
        num_rows_85per = int(0.85 * len(dataset))
        num_rows_5per = int(0.05 * len(dataset))

        # Keeps a fixed val set from 85% to 90% data split.
        val_data = Dataset.from_dict(dataset[num_rows_85per:num_rows_85per + num_rows_5per])
        return train_data, val_data # train_data is decided by percent, val_data is fixed from 85% to 90%, val se do not depend on train set percent
    return train_data, 0

def convert_to_str(lst):
    return [str(item) for item in lst]

def get_data_mechanics(tokenizer, path_read_data, percent=1):
    # get individual data
    # concatinate
    # shuffle
    # return train set as percent=1 for all datasets
    data_5703, val_data_5703 = get_data_5703(tokenizer, path_read_data, percent)
    data_4975, val_data_4975 = get_data_4975(tokenizer, path_read_data, percent)
    data_4976, val_data_4976 = get_data_4976(tokenizer, path_read_data, percent)
    data_6141, val_data_6141 = get_data_6141(tokenizer, path_read_data, percent)

    mechanics_train_data = {
        "text": convert_to_str(data_5703['text'] + data_4975['text'] + data_4976['text'] + data_6141['text']),
        "eval_text": convert_to_str(data_5703['eval_text'] + data_4975['eval_text'] + data_4976['eval_text'] + data_6141['eval_text']),
        "key": convert_to_str(data_5703['key'] + data_4975['key'] + data_4976['key'] + data_6141['key']),
        "input": convert_to_str(data_5703['input'] + data_4975['input'] + data_4976['input'] + data_6141['input']),
        "target": convert_to_str(data_5703['target'] + data_4975['target'] + data_4976['target'] + data_6141['target']),
        "question": convert_to_str(data_5703['question'] + data_4975['question'] + data_4976['question'] + data_6141['question']),
    }

    mechanics_train_data = Dataset.from_dict(mechanics_train_data)

    # mechanics_data = concatenate_datasets([data_5703, data_4975, data_4976, data_6141])
    mechanics_train_data = mechanics_train_data.shuffle(seed=42)

    if percent != 1: # there is val data
        mechanics_val_data = Dataset.from_dict({
                    "text": convert_to_str(val_data_5703['text'] + val_data_4975['text'] + val_data_4976['text'] + val_data_6141['text']),
                    "eval_text": convert_to_str(val_data_5703['eval_text'] + val_data_4975['eval_text'] + val_data_4976['eval_text'] + val_data_6141['eval_text']),
                    "key": convert_to_str(val_data_5703['key'] + val_data_4975['key'] + val_data_4976['key'] + val_data_6141['key']),
                    "input": convert_to_str(val_data_5703['input'] + val_data_4975['input'] + val_data_4976['input'] + val_data_6141['input']),
                    "target":convert_to_str(val_data_5703['target'] + val_data_4975['target'] + val_data_4976['target'] + val_data_6141['target']),
                    "question": convert_to_str(val_data_5703['question'] + val_data_4975['question'] + val_data_4976['question'] + val_data_6141['question']),
                })

        # val_mechanics_data = concatenate_datasets([val_data_5703, val_data_4975, val_data_4976, val_data_4976])
        return mechanics_train_data, mechanics_val_data
    return mechanics_train_data, 0

def get_data_thermodynamics(tokenizer, path_read_data, percent):
    data_1072, val_data_1072 = get_data_1072(tokenizer, path_read_data, percent)
    data_1073, val_data_1073 = get_data_1073(tokenizer, path_read_data, percent)
    data_1287, val_data_1287 = get_data_1287(tokenizer, path_read_data, percent)


    # Concatenate the train datasets
    thermodynamics_train_data = concatenate_datasets([
        Dataset.from_dict({
            "text": convert_to_str(data_1072['text'] + data_1073['text'] + data_1287['text']),
            "eval_text":convert_to_str(data_1072['eval_text'] + data_1073['eval_text'] + data_1287['eval_text']),
            "key": convert_to_str(data_1072['key'] + data_1073['key'] + data_1287['key']),
            "input": convert_to_str(data_1072['input'] + data_1073['input'] + data_1287['input']),
            "target": convert_to_str(data_1072['target'] + data_1073['target'] + data_1287['target']),
            "question": convert_to_str(data_1072['question'] + data_1073['question'] + data_1287['question']),
        })
    ])

    # thermodynamics_data = concatenate_datasets([data_1072, data_1073, data_1287])
    thermodynamics_train_data = thermodynamics_train_data.shuffle(seed=42)

    if percent != 1: # there is val data
        # val_thermodynamics_data = concatenate_datasets([val_data_1072, val_data_1073, val_data_1287])
        thermodynamics_val_data = concatenate_datasets([
            Dataset.from_dict({
                "text": convert_to_str(val_data_1072['text'] + val_data_1073['text'] + val_data_1287['text']),
                "eval_text": convert_to_str(val_data_1072['eval_text'] + val_data_1073['eval_text'] + val_data_1287['eval_text']),
                "key": convert_to_str(val_data_1072['key'] + val_data_1073['key'] + val_data_1287['key']),
                "input": convert_to_str(val_data_1072['input'] + val_data_1073['input'] + val_data_1287['input']),
                "target": convert_to_str(val_data_1072['target'] + val_data_1073['target'] + val_data_1287['target']),
                "question": convert_to_str(val_data_1072['question'] + val_data_1073['question'] + val_data_1287['question']),
            })
        ])
        return thermodynamics_train_data, thermodynamics_val_data
    return thermodynamics_train_data, 0


def get_data(tokenizer, path_read_data, train_data_name, percent=1): # for percent = 1, val_data = 0
    if train_data_name=="mechanics":
        train_data, val_data = get_data_mechanics(tokenizer, path_read_data, percent)
    if train_data_name=="thermodynamics":
        train_data, val_data = get_data_thermodynamics(tokenizer, path_read_data, percent)
    if train_data_name=="5703":
        train_data, val_data = get_data_5703(tokenizer, path_read_data, percent)
    if train_data_name=="4975":
        train_data, val_data = get_data_4975(tokenizer, path_read_data, percent)
    if train_data_name=="4976":
        train_data, val_data = get_data_4976(tokenizer, path_read_data, percent)
    if train_data_name=="6141":
        train_data, val_data = get_data_6141(tokenizer, path_read_data, percent)
    if train_data_name=="1072":
        train_data, val_data = get_data_1072(tokenizer, path_read_data, percent)
    if train_data_name=="1073":
        train_data, val_data = get_data_1073(tokenizer, path_read_data, percent)
    if train_data_name=="1287":
        train_data, val_data = get_data_1287(tokenizer, path_read_data, percent)
    if train_data_name=="1287_val_fix": # this is for number of samples experiments, we keep val data same and only change #train samples
        train_data, val_data = get_data_1287_val_fix(tokenizer, path_read_data, percent)


    return train_data, val_data