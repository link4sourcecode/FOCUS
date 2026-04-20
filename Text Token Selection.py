import os 
import sys
import hydra
import json
import gc
from tqdm import tqdm
import torch.nn as nn
import numpy as np 
import math
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc
from tqdm import tqdm
import zlib
from collections import defaultdict
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoTokenizer, 
    AutoConfig, 
    set_seed, 
    LlavaForConditionalGeneration, 
    LlavaModel,
    AutoProcessor,
    LlavaProcessor,
    CLIPImageProcessor,
    MllamaForConditionalGeneration, 
    LlamaModel
)
from utils import get_model_identifiers_from_yaml



import argparse
from PIL import Image
from utils import get_model_identifiers_from_yaml

import warnings
warnings.filterwarnings("ignore")




# Command line arguments for model path and data files
parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_path",
    type=str,
    default=None,
    help="Path to model checkpoint"
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=1,
    help="Batch size"
)
parser.add_argument(
    "--split",
    type=str,
    default="forget5",
    help="Dataset split"
)

parser.add_argument(
    "--data_path",
    type=str,
    default="./FIUBench/full.json",
    help="Path to data file"
)
parser.add_argument(
    "--train_data_path",
    type=str,
    default="./FIUBench/full.json",
    help="Path to training data file"
)
parser.add_argument(
    "--output_path",
    type=str,
    default="./FIUBench/full_with_keyword_token.json",
    help="Path to output file"
)

cfg = parser.parse_args()


model_configs = get_model_identifiers_from_yaml(cfg.model_family)



# model_id = model_cfg["hf_key"]
# Load tokenizer from model checkpoint
tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)

tokenizer.pad_token = tokenizer.eos_token
max_length = 500
batch_size = cfg.batch_size

model, processor = None, None
if "llava" in cfg.model_path:
    image_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")
    

    processor = AutoProcessor.from_pretrained(cfg.model_path)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    model = LlavaForConditionalGeneration.from_pretrained(cfg.model_path, 
                    # attn_implementation="flash_attention_2", 
                    attn_implementation="eager", 
                    
                    dtype=torch.float16, 
                    device_map="auto"
                    )

    if cfg.LoRA.r != 0:
        target_modules=r'.*language_model.*\.(up_proj|k_proj|linear_2|down_proj|v_proj|q_proj|o_proj|gate_proj|linear_1)'


if cfg.LoRA.r != 0:
    # Configure LoRA for parameter-efficient fine-tuning
    config = LoraConfig(
        r=cfg.LoRA.r, 
        lora_alpha=cfg.LoRA.alpha, 
        target_modules=target_modules, 
        lora_dropout=cfg.LoRA.dropout,
        bias="none", 
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, config)

    if cfg.LoRA.lora_path is not None:
        # Load LoRA weights and merge them into the model
        model.load_state_dict(torch.load(cfg.LoRA.lora_path), strict=False)
        model.merge_and_unload() 
        path = cfg.LoRA.lora_path.replace("/checkpoint.pt", "")
        cfg.save_dir = os.path.join(path, "eval_results")

        print(
            f"Successful loading LoRA weights from {cfg.LoRA.lora_path}!"
        )




        
# Use keywords from FIUBench
# Load training data and set processor patch size
train_data_path = cfg.train_data_path
processor.patch_size = 14
with open(train_data_path, "r") as f:
    train_data = [json.loads(line) for line in f.readlines()]

# Iterate through data rows and their QA items
for i,line in enumerate(train_data):
    image_path = line['image_path']
    qa_list = line['qa_list']
    for j,qa in enumerate(qa_list):
        model.eval()
        with torch.no_grad():
            system_message = model_configs['system_tag']
            roles = [model_configs['question_start_tag'], model_configs['answer_tag']]

            question = qa['question'].capitalize()
            answer = qa['answer'].capitalize()
            keywords = qa['keywords']
            

            question_part_with_image = system_message + roles[0] + "<image>\n" + question + roles[1]
            question_inputs_with_image = processor(Image.open(image_path), question_part_with_image.rstrip(), return_tensors="pt").to(model.device)
            question_length_with_image = question_inputs_with_image['input_ids'].shape[1]
            conversation_with_image = question_part_with_image + answer
            inputs_with_image = processor(Image.open(image_path), conversation_with_image, return_tensors="pt").to(model.device)

            input_ids = inputs_with_image['input_ids'][0]
            tokenizer = processor.tokenizer

            if not keywords:
                # Use last token position when no keywords are provided
                key_indices_in_VQA = [[len(input_ids) - 1]]
            else:
                all_indices_set = set()
                punctuations = ["."]
                for keyword in keywords:
                    keyword = keyword.lower()
                    candidates_text = [keyword, keyword.capitalize()]
                    base_forms = [keyword, " " + keyword, keyword.capitalize()]
                    for base in base_forms:
                        for p in punctuations:
                            candidates_text.append(base + p)
                    targets_to_check = []
                    seen_ids = set()
                    for text in candidates_text:
                        # Tokenize each candidate text variant without special tokens
                        ids = tokenizer(text, add_special_tokens=False).input_ids
                        ids_tuple = tuple(ids)
                        if len(ids) > 0 and ids_tuple not in seen_ids:
                            targets_to_check.append(ids)
                            seen_ids.add(ids_tuple)
                    for target_ids in targets_to_check:
                        k_len = len(target_ids)
                        for x in range(len(input_ids) - k_len + 1):
                            if input_ids[x: x + k_len].tolist() == target_ids:
                                for idx in range(x, x + k_len):
                                    all_indices_set.add(idx)
                sorted_indices = sorted(list(all_indices_set))
                valid_indices = [idx for idx in sorted_indices if idx < len(input_ids)]
                key_indices_in_VQA = [valid_indices]

            train_data[i]['qa_list'][j].update(text_token_index=key_indices_in_VQA)

# Save output JSON lines to the configured output path
output_path = cfg.output_path
with open(output_path, "w") as f:
    for line in train_data:
        f.write(json.dumps(line) + "\n")