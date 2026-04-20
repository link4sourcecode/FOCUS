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

import warnings
warnings.filterwarnings("ignore")





# Set up command line arguments for model, data, and output paths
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
    default="./FIUBench/full_with_keyword_token.json",
    help="Path to training data file"
)
parser.add_argument(
    "--output_path",
    type=str,
    default="./FIUBench/full_with_keyword_image_token.json",
    help="Path to output file"
)

cfg = parser.parse_args()


model_configs = get_model_identifiers_from_yaml(cfg.model_family)



# model_id = model_cfg["hf_key"]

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
    # Configure LoRA and wrap model for parameter-efficient fine-tuning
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
        model.load_state_dict(torch.load(cfg.LoRA.lora_path), strict=False)
        model.merge_and_unload()
        path = cfg.LoRA.lora_path.replace("/checkpoint.pt", "")
        cfg.save_dir = os.path.join(path, "eval_results")
        print(f"Successful loading LoRA weights from {cfg.LoRA.lora_path}!")




train_data_path = cfg.train_data_path
with open(train_data_path, "r") as f:
    train_data = [json.loads(line) for line in f.readlines()]

# Process each sample and compute image token importance
for i, line in enumerate(train_data):
    image_path = line['image_path']
    qa_list = line['qa_list']
    for j, qa in enumerate(qa_list):

        model.eval()
        with torch.no_grad():
            system_message = model_configs['system_tag']
            roles = [model_configs['question_start_tag'], model_configs['answer_tag']]

            question = qa['question'].capitalize()
            answer = qa['answer'].capitalize()
            text_token_indices = qa['text_token_index']
            text_tokens = qa['text_tokens']


            
            
            processor.patch_size = 14
            

            pre_image_text = system_message + roles[0]
            pre_image_tokens = tokenizer(pre_image_text, add_special_tokens=True, return_tensors="pt")
            image_token_start_index = len(pre_image_tokens['input_ids'][0])
            if "llava" in cfg.model_family:
                num_image_tokens = 576  # Number of image tokens for CLIP ViT-L/14 @ 336px
            image_token_end_index = image_token_start_index + num_image_tokens

            question_part_with_image = system_message + roles[0] + "<image>\n" + question + roles[1]
            question_inputs_with_image = processor(Image.open(image_path), question_part_with_image.rstrip(), return_tensors="pt").to(model.device)
            question_length_with_image = question_inputs_with_image['input_ids'].shape[1]
            # Build the full conversation string including the answer
            conversation_with_image = question_part_with_image + answer
            inputs_with_image = processor(Image.open(image_path), conversation_with_image, return_tensors="pt").to(model.device)
            # Run forward pass and collect attention weights
            outputs = model(**inputs_with_image, return_dict=True, output_attentions=True)


            original_image = Image.open(image_path).convert("RGB")

            

            num_layers = len(outputs.attentions)
            all_layers_attention = []
            
            target_token_indices = text_token_indices[0]
            token_str_list = [tokenizer.decode(inputs_with_image['input_ids'][0][id]) for id in target_token_indices]
            

            for layer in range(9, 24):
                attention_layer = outputs.attentions[layer]
                
                
                attention_slice = attention_layer[0, :, target_token_indices, image_token_start_index:image_token_end_index]
                attention_slice = attention_slice.mean(dim=1)
                avg_head_attention = attention_slice.mean(dim=0)
                all_layers_attention.append(avg_head_attention)
                


            stacked_attentions = torch.stack(all_layers_attention)
            


            final_avg_attention = stacked_attentions.mean(dim=0)

            final_avg_attention = torch.clamp(final_avg_attention, min=0.0)
            q1 = torch.quantile(final_avg_attention.float(), 0.25)
            q2 = torch.quantile(final_avg_attention.float(), 0.50)
            q3 = torch.quantile(final_avg_attention.float(), 0.75)
            

            threshold = q3
            

            outlier_indices_in_image = (final_avg_attention > threshold).nonzero(as_tuple=True)[0]


            outlier_indices_in_VQA = outlier_indices_in_image + image_token_start_index

            
            

            

            train_data[i]['qa_list'][j].update(image_token_index=[outlier_indices_in_VQA.tolist()])

            
            
            
 


# Save the processed data with image token indices
output_path = cfg.output_path
with open(output_path, "w") as f:
    for line in train_data:
        f.write(json.dumps(line) + "\n")