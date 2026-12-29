#!/usr/bin/env python
# coding=utf-8

import argparse
import logging
import math
import os
import wandb
import random
import datasets
import torch
import torch.distributed as dist
from functools import partial
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from collections import defaultdict
from torch.nn.utils.rnn import pad_sequence

import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaTokenizer,
    LlamaTokenizerFast,
    SchedulerType,
    DataCollatorForSeq2Seq,
    get_scheduler,
    GPTNeoXTokenizerFast,
    GPT2Tokenizer,
    OPTForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

logger = get_logger(__name__)

class GeneralDataCollator:
    def __init__(self, tokenizer, model=None, padding=True, max_length=None, pad_to_multiple_of=None, label_pad_token_id=-100, return_tensors="pt"):
        self.tokenizer = tokenizer
        self.model = model
        self.padding = padding
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.label_pad_token_id = label_pad_token_id
        self.return_tensors=return_tensors

    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors
        batch_dict = {}
        for d in features:
            for key, value in d.items():
                if key not in batch_dict:
                    batch_dict[key] = []
                batch_dict[key].append(value)
        for keys in batch_dict.keys():
            if 'labels' in keys:
                padding_value = self.label_pad_token_id
            elif 'input_ids' in keys:
                padding_value = self.tokenizer.pad_token_id
            elif 'mask' in keys:
                padding_value = 0
            else:
                padding_value = 0
            batch_dict[keys] = pad_sequence(batch_dict[keys], batch_first=True, padding_value=padding_value)
        if (
            batch_dict['labels'] is not None
            and self.model is not None
            and hasattr(self.model, "prepare_decoder_input_ids_from_labels")
        ):
            decoder_input_ids = self.model.prepare_decoder_input_ids_from_labels(labels=batch_dict["labels"])
            batch_dict["decoder_input_ids"] = decoder_input_ids
        
        return batch_dict


class DataCollatorForSeq2SeqWithLanguageContrast(DataCollatorForSeq2Seq):
    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors
        origin_keys = ['input_ids', 'attention_mask', 'labels']
        contrast_keys = ['contrast_input_ids', 'contrast_attention_mask', 'contrast_labels']
        origin_feat = []
        contrast_feat = []

        for feat in features:
            origin_feat.append({
                key: feat[key] for key in origin_keys
            })
            contrast_feat.append({
                'input_ids': feat['contrast_input_ids'],
                'attention_mask': feat['contrast_attention_mask'],
                'labels': feat['contrast_labels'],
            })
        
        origin_feat = super().__call__(origin_feat, return_tensors=return_tensors)
        contrast_feat = super().__call__(contrast_feat, return_tensors=return_tensors)
        return {
            'input_ids': origin_feat['input_ids'],
            'attention_mask': origin_feat['attention_mask'],
            'labels': origin_feat['labels'],
            'contrast_input_ids': contrast_feat['input_ids'],
            'contrast_attention_mask': contrast_feat['attention_mask'],
            'contrast_labels': contrast_feat['labels'],
        }

class DataCollatorForSeq2SeqWithResponseLM(DataCollatorForSeq2Seq):
    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors
        origin_keys = ['input_ids', 'attention_mask', 'labels']
        new_keys = ['input_ids', 'response_attention_mask']
        origin_feat = []
        new_feat = []

        for feat in features:
            origin_feat.append({
                key: feat[key] for key in origin_keys
            })
            new_feat.append({
                'input_ids': feat['input_ids'],
                'attention_mask': feat['response_attention_mask'],
            })
        
        origin_feat = super().__call__(origin_feat, return_tensors=return_tensors)
        new_feat = super().__call__(new_feat, return_tensors=return_tensors)
            
        return {
            'input_ids': origin_feat['input_ids'],
            'attention_mask': origin_feat['attention_mask'],
            'labels': origin_feat['labels'],
            'response_attention_mask': new_feat['attention_mask'],
        }

def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a causal language modeling task")
    parser.add_argument(
        "--script",
        type=str,
        default=None,
        help="bash script path to startup. For logging"
    )
    parser.add_argument(
        "--new_format",
        type=bool,
        default=False,
        help="whether to use new format"
    )
    parser.add_argument(
        "--sentence_level_loss",
        type=bool,
        default=False,
        help="whether to aggregate loss on sentence level"
    )
    parser.add_argument(
        "--lora_specific_layer",
        type=str,
        default=None,
        help="lora tuning specific layer e.g. 0-15 or 0,1,2,3"
    )
    parser.add_argument(
        "--contrast_with_special_token",
        type=bool,
        default=False,
        help="whether to use contrast with special token"
    )
    parser.add_argument(
        "--pseudo_inconsistent_penalization",
        type=bool,
        default=False,
        help="whether to use pseudo-inconsistent penalization"
    )

    parser.add_argument(
        "--random_contrast_training",
        type=bool,
        default=False,
        help="whether to use random contrast training"
    )
    parser.add_argument(
        "--random_response",
        type=bool,
        default=False,
        help="whether to use random response"
    )
    parser.add_argument(
        "--random_instruction",
        type=bool,
        default=False,
        help="whether to use random instruction"
    )

    parser.add_argument(
        "--language_independent",
        type=bool,
        default=False,
        help="use language independent splitor"
    )
    parser.add_argument(
        "--reload_dataloader_before_epoch",
        type=bool,
        default=False,
        help="whether to reload dataloader before each epoch"
    )
    parser.add_argument(
        "--response_lm",
        type=bool,
        default=False,
        help="whether to use response lm"
    )
    parser.add_argument(
        '--pip_alpha',
        type=float,
        default=1.0,
        help='alpha of pseudo-inconsistent penalization',
    )
    parser.add_argument(
        '--pip_langs',
        type=str,
        default='fr',
        help='comma-separated list of languages to use for pseudo-inconsistent penalization',
    )
    parser.add_argument(
        '--use_english_prompt',
        type=bool,
        default=False,
        help='whether to use english prompt for pseudo-inconsistent penalization',
    )
    parser.add_argument(
        '--use_sys_format',
        type=bool,
        default=False,
        help='whether to system prompt for pseudo-inconsistent penalization',
    )
    parser.add_argument(
        '--llama_chat_format',
        type=bool,
        default=False,
        help='whether to use llama chat format to finetune'
    )
    parser.add_argument(
        '--user_add_content',
        type=str,
        default='',
        help='additional content to add to user messages',
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The configuration name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=False,
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Pretrained config name or path if not the same as model_name",
    )
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="If passed, will use LORA (low-rank parameter-efficient training) to train the model.",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=64,
        help="The rank of lora.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=16,
        help="The alpha parameter of lora.",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="The dropout rate of lora modules.",
    )
    parser.add_argument(
        "--use_flash_attn",
        action="store_true",
        help="If passed, will use flash attention to train the model.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=512,
        help="The maximum total sequence length (prompt+completion) of each training example.",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--warmup_ratio", type=float, default=0, help="Ratio of total training steps used for warmup."
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=42, help="A seed for reproducible training.")
    parser.add_argument(
        "--preprocessing_num_workers",
        type=int,
        default=None,
        help="The number of processes to use for the preprocessing.",
    )
    parser.add_argument(
        "--overwrite_cache", action="store_true", help="Overwrite the cached training and evaluation sets"
    )
    parser.add_argument(
        "--first_k_token_no_loss",
        type=int,
        default=0,
        help="Topk tokens of the response dont calculate loss"
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default=None,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=None,
        help="Log the training loss and learning rate every logging_steps steps.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="all",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"`, `"comet_ml"` and `"clearml"`. Use `"all"` (default) to report to all integrations.'
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    parser.add_argument(
        "--low_cpu_mem_usage",
        action="store_true",
        help=(
            "It is an option to create the model as an empty shell, then only materialize its parameters when the pretrained weights are loaded."
            "If passed, LLM loading time and RAM consumption will be benefited."
        ),
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help=(
            "Turn on gradient checkpointing. Saves memory but slows training."
        ),
    )
    parser.add_argument(
        "--use_qlora",
        action="store_true",
        help=(
            "Use qLoRA training - main thing is initialising model in quantised form. Not compatible with deepspeed."
        ),
    )
    parser.add_argument(
        '--clip_grad_norm',
        type=float,
        default=-1,
        help='Clip gradient norm. Not compatible with deepspeed (use deepspeed config instead).',
    )
    parser.add_argument(
        '--use_8bit_optimizer',
        action='store_true',
        help='Use 8bit optimizer from bitsandbytes. Not compatible with deepspeed (use deepspeed config instead).',
    )
    args = parser.parse_args()
    # Sanity checks
    if args.dataset_name is None and args.train_file is None:
        raise ValueError("Need either a dataset name or a training file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["json", "jsonl"], "`train_file` should be a json/jsonl file."
    return args


def encode_with_prompt_completion_format(example, tokenizer, max_seq_length):
    '''
    Here we assume each example has 'prompt' and 'completion' fields.
    We concatenate prompt and completion and tokenize them together because otherwise prompt will be padded/trancated 
    and it doesn't make sense to follow directly with the completion.
    '''
    # if prompt doesn't end with space and completion doesn't start with space, add space
    if not example['prompt'].endswith((' ', '\n', '\t')) and not example['completion'].startswith((' ', '\n', '\t')):
        example_text = example['prompt'] + ' ' + example['completion']
    else:
        example_text = example['prompt'] + example['completion']
    example_text = example_text + tokenizer.eos_token
    tokenized_example = tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()
    tokenized_prompt = tokenizer(example['prompt'], return_tensors='pt', max_length=max_seq_length, truncation=True)
    # mask the prompt part for avoiding loss
    labels[:, :tokenized_prompt.input_ids.shape[1]] = -100
    attention_mask = torch.ones_like(input_ids)
    return {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
    }

class EncodeWithMessageFormat:
    def __init__(self, args, tokenizer, max_seq_length, raw_dataset=None):
        self.args = args
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.raw_dataset = raw_dataset
        self.first_k_token_no_loss = self.args.first_k_token_no_loss
        self.non_english_assistant = self.args.language_independent
        self.user_add_content = self.args.user_add_content

    def _concat_messages(self, messages):
        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += "<|system|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "user":
                if self.user_add_content:
                    message_text += "<|user|>\n" + message["content"].strip() + ' ' + self.user_add_content + "\n"
                message_text += "<|user|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "assistant":
                if self.non_english_assistant:
                    message_text += "<|non_english_assistant|>\n" + message["content"].strip() + self.tokenizer.eos_token + "\n"
                else:
                    message_text += "<|assistant|>\n" + message["content"].strip() + self.tokenizer.eos_token + "\n"
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text
    

    def _concat_message_with_id(self, messages, prompt_id):
        system_prompt = f"<|system_{prompt_id}|>"
        user_prompt = f"<|user_{prompt_id}|>"
        assistant_prompt = f"<|assistant_{prompt_id}|>"

        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += system_prompt + message["content"].strip()
            elif message["role"] == "user":
                if self.user_add_content:
                    message_text += user_prompt + message["content"].strip() + ' ' + self.user_add_content
                message_text += user_prompt + message["content"].strip()
            elif message["role"] == "assistant":
                message_text += assistant_prompt + message["content"].strip() + self.tokenizer.eos_token
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text    
    
    def get_masked_labels(self, messages, input_ids):
        # mask the non-assistant part for avoiding loss
        labels = input_ids.clone()
        for message_idx, message in enumerate(messages):
            if message["role"] != "assistant":
                if message_idx == 0:
                    message_start_idx = 0
                else:
                    message_start_idx = self.tokenizer(
                        self._concat_messages(messages[:message_idx]), return_tensors='pt', max_length=self.max_seq_length, truncation=True
                    ).input_ids.shape[1]
                if message_idx < len(messages) - 1 and messages[message_idx+1]["role"] == "assistant":
                    # here we also ignore the role of the assistant
                    messages_so_far = self._concat_messages(messages[:message_idx+1]) + "<|assistant|>\n"
                else:
                    messages_so_far = self._concat_messages(messages[:message_idx+1])
                message_end_idx = self.tokenizer(
                    messages_so_far,
                    return_tensors='pt', 
                    max_length=self.max_seq_length, 
                    truncation=True
                ).input_ids.shape[1]
                if self.first_k_token_no_loss != 0:
                    labels[:, message_start_idx:message_end_idx+self.first_k_token_no_loss] = -100
                else:
                    labels[:, message_start_idx:message_end_idx] = -100
                
                if message_end_idx >= self.max_seq_length:
                    break
        return labels

    def get_masked_labels_ids(self, messages, input_ids, prompt_id):
        # mask the non-assistant part for avoiding loss
        labels = input_ids.clone()
        for message_idx, message in enumerate(messages):
            if message["role"] != "assistant":
                if message_idx == 0:
                    message_start_idx = 0
                else:
                    message_start_idx = self.tokenizer(
                        self._concat_message_with_id(messages[:message_idx], prompt_id), return_tensors='pt', max_length=self.max_seq_length, truncation=True
                    ).input_ids.shape[1]
                if message_idx < len(messages) - 1 and messages[message_idx+1]["role"] == "assistant":
                    # here we also ignore the role of the assistant
                    messages_so_far = self._concat_message_with_id(messages[:message_idx+1], prompt_id) + f"<|assistant_{prompt_id}|>"
                else:
                    messages_so_far = self._concat_message_with_id(messages[:message_idx+1], prompt_id)
                message_end_idx = self.tokenizer(
                    messages_so_far,
                    return_tensors='pt', 
                    max_length=self.max_seq_length, 
                    truncation=True
                ).input_ids.shape[1]
                if self.first_k_token_no_loss != 0:
                    labels[:, message_start_idx:message_end_idx+self.first_k_token_no_loss] = -100
                else:
                    labels[:, message_start_idx:message_end_idx] = -100
                
                if message_end_idx >= self.max_seq_length:
                    break
        return labels    

    def __call__(self, example):
        '''
        Here we assume each example has a 'messages' field Each message is a dict with 'role' and 'content' fields.
        We concatenate all messages with the roles as delimiters and tokenize them together.
        '''
        messages = example['messages']
        if len(messages) == 0:
            raise ValueError('messages field is empty.')

        if self.args.contrast_with_special_token:

            example_text_1 = self._concat_message_with_id(messages, prompt_id=1).strip()
            example_text_2 = self._concat_message_with_id(messages, prompt_id=2).strip()
            tokenized_example_1 = self.tokenizer(example_text_1, return_tensors='pt', max_length=self.max_seq_length, truncation=True)
            tokenized_example_2 = self.tokenizer(example_text_2, return_tensors='pt', max_length=self.max_seq_length, truncation=True)
            input_ids_1 = tokenized_example_1.input_ids
            input_ids_2 = tokenized_example_2.input_ids
            labels_1 = self.get_masked_labels_ids(messages, input_ids_1, prompt_id=1)
            labels_2 = self.get_masked_labels_ids(messages, input_ids_2, prompt_id=2)
            attention_mask_1 = torch.ones_like(input_ids_1)
            attention_mask_2 = torch.ones_like(input_ids_2)
                        
            return {
                'input_ids': input_ids_1.flatten(),
                'labels': labels_1.flatten(),
                'attention_mask': attention_mask_1.flatten(),
                'contrast_input_ids': input_ids_2.flatten(),
                'contrast_labels': labels_2.flatten(),
                'contrast_attention_mask': attention_mask_2.flatten(),
            }
            
        example_text = self._concat_messages(messages).strip()
        tokenized_example = self.tokenizer(example_text, return_tensors='pt', max_length=self.max_seq_length, truncation=True)
        input_ids = tokenized_example.input_ids

        labels = self.get_masked_labels(messages, input_ids)
        attention_mask = torch.ones_like(input_ids)


        if self.args.random_contrast_training:
            while True:
                contrast_example = self.raw_dataset['train'][random.randint(0, len(self.raw_dataset['train'])-1)]
                if contrast_example['id'] != example['id']:
                    break
            contrast_message = contrast_example['messages']
            message_copy = messages.copy()
            if len(message_copy) != 2:
                raise RuntimeError("Unexpected input")
            if len(contrast_message) != 2:
                raise RuntimeError("Unexpected input")
            
            if self.args.random_response:
                message_copy[1] = contrast_message[1]
            elif self.args.random_instruction:
                message_copy[0] = contrast_message[0]
    
            contrast_text = self._concat_messages(message_copy).strip()
            tokenize_contrast = self.tokenizer(contrast_text, return_tensors='pt', max_length=self.max_seq_length, truncation=True)
            contrast_input_ids = tokenize_contrast.input_ids
            contrast_labels = self.get_masked_labels(message_copy, contrast_input_ids)
            contrast_attention_mask = torch.ones_like(contrast_input_ids)

            return {
                'input_ids': input_ids.flatten(),
                'labels': labels.flatten(),
                'attention_mask': attention_mask.flatten(),
                'contrast_input_ids': contrast_input_ids.flatten(),
                'contrast_labels': contrast_labels.flatten(),
                'contrast_attention_mask': contrast_attention_mask.flatten(),
            }

        return {
            'input_ids': input_ids.flatten(),
            'labels': labels.flatten(),
            'attention_mask': attention_mask.flatten(),
        }
    

def encode_with_messages_format(example, tokenizer, max_seq_length, non_english_assistant=False, user_add_content='', first_k_token_no_loss=0, llama_chat_format=False):
    '''
    Here we assume each example has a 'messages' field Each message is a dict with 'role' and 'content' fields.
    We concatenate all messages with the roles as delimiters and tokenize them together.
    '''
    messages = example['messages']
    if len(messages) == 0:
        raise ValueError('messages field is empty.')
    
    def _concat_messages_default(messages):
        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += "<|system|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "user":
                if user_add_content:
                    message_text += "<|user|>\n" + message["content"].strip() + ' ' + user_add_content + "\n"
                message_text += "<|user|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "assistant":
                if non_english_assistant:
                    message_text += "<|non_english_assistant|>\n" + message["content"].strip() + tokenizer.eos_token + "\n"
                else:
                    message_text += "<|assistant|>\n" + message["content"].strip() + tokenizer.eos_token + "\n"
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text
    
    def _concat_messages_llama_chat(messages):
        message_text = ""
        for i, message in enumerate(messages):
            if message["role"] == "system":
                message_text += "[INST] <<SYS>>\n" + message["content"].strip() + "\n<</SYS>>"
            elif message["role"] == "user":
                if i == 0 or (i-1>=0 and messages[i-1]["role"] != "system"):
                    message_text += "[INST] "
                if user_add_content:
                    message_text += message["content"].strip() + ' ' + user_add_content
                else:
                    message_text += message["content"].strip()

            elif message["role"] == "assistant":
                if non_english_assistant:
                    message_text += "<|non_english_assistant|>\n" + message["content"].strip() + tokenizer.eos_token + "\n"
                else:
                    message_text += " [/INST] " + message["content"].strip() + tokenizer.eos_token
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text        

    _concat_messages = _concat_messages_llama_chat if llama_chat_format else _concat_messages_default
        
    example_text = _concat_messages(messages).strip()
    tokenized_example = tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()

    # mask the non-assistant part for avoiding 
    for message_idx, message in enumerate(messages):
        if message["role"] != "assistant":
            if message_idx == 0:
                message_start_idx = 0
            else:
                message_start_idx = tokenizer(
                    _concat_messages(messages[:message_idx]), return_tensors='pt', max_length=max_seq_length, truncation=True
                ).input_ids.shape[1]
            if message_idx < len(messages) - 1 and messages[message_idx+1]["role"] == "assistant":
                # here we also ignore the role of the assistant
                if llama_chat_format:
                    messages_so_far = _concat_messages(messages[:message_idx+1]) + " [/INST] "
                else:
                    messages_so_far = _concat_messages(messages[:message_idx+1]) + "<|assistant|>\n"
            else:
                messages_so_far = _concat_messages(messages[:message_idx+1])
            message_end_idx = tokenizer(
                messages_so_far,
                return_tensors='pt', 
                max_length=max_seq_length, 
                truncation=True
            ).input_ids.shape[1]
            if first_k_token_no_loss != 0:
                labels[:, message_start_idx:message_end_idx+first_k_token_no_loss] = -100
            else:
                labels[:, message_start_idx:message_end_idx] = -100
            
            if message_end_idx >= max_seq_length:
                break

    attention_mask = torch.ones_like(input_ids)
    return {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
    }

def encode_with_messages_pip(example, tokenizer, max_seq_length, langs, language_independent, use_english_prompt, use_sys_format=False, llama_chat_format=False):
    lang2prompts = {
        'fr': ["Répondre en français: "],
        'en': ["Answer in English: "],
        'zh': ['用中文回答：'],
        'es': ['Responde en español: '],
        'ar': ['أجب باللغة العربية: '],
        'ko': ['한국어로 답하세요: '],
        'ja': ['日本語で答えてください：'],
        'de': ['Beantworte auf Deutsch: '],
        'sv': ['Svara på svenska: '],
        'vi': ['Trả lời bằng tiếng Việt: '],
        'pt': ['Responda em português: '],
    }
    if use_english_prompt:
        lang2prompts = {
            'fr': ["Answer in French: "],
            'en': ["Answer in English: "],
            'zh': ['Answer in Chinese: '],
            'es': ['Answer in Spanish: '],
            'ar': ['Answer in Arabic: '],
            'ko': ['Answer in Korean: '],
            'ja': ['Answer in Japanese: '],
            'de': ['Answer in German: '],
            'sv': ['Answer in Swedish: '],
            'vi': ['Answer in Vietnamese: '],
            'pt': ['Answer in Portuguese: '],
        }
    lang2name = {
        'en': "English",
        'fr': "French",
        'zh': "Chinese",
        'es': "Spanish",
        'ar': "Arabic",
        'ko': "Korean",
        'ja': "Japanese",
        'de': "German",
        'sv': "Swedish",
        'vi': "Vietnamese",
        'pt': "Portuguese",
    }
    if use_sys_format:
        example['messages'].insert(0, {
            'role': 'system',
            'content': 'You are a helpful assistant who always speaks in {}.'.format(lang2name[example.get('lang', 'en')]),
            # 'content': 'You are a helpful assistant.'
        })
    original_input = encode_with_messages_format(example, tokenizer, max_seq_length, llama_chat_format=llama_chat_format)
    
    selected_lang = random.choice(langs)
    while ('lang' in example) and selected_lang == example['lang']:
        selected_lang = random.choice(langs)

    example_copy = example.copy()
    if use_sys_format:
        lang2prompts_sys = {
            'en': 'You are a helpful assistant who always speaks in English.',
            'fr': 'You are a helpful assistant who always speaks in French.',
            'zh': 'You are a helpful assistant who always speaks in Chinese.',
            'es': 'You are a helpful assistant who always speaks in Spanish.',
            'ar': 'You are a helpful assistant who always speaks in Arabic.',
            'ko': 'You are a helpful assistant who always speaks in Korean.',
            'ja': 'You are a helpful assistant who always speaks in Japanese.',
            'de': 'You are a helpful assistant who always speaks in German.',
            'sv': 'You are a helpful assistant who always speaks in Swedish.',
            'vi': 'You are a helpful assistant who always speaks in Vietnamese.',
            'pt': 'You are a helpful assistant who always speaks in Portuguese.',
        }
        assert example_copy['messages'][0]['role'] == 'system'
        example_copy['messages'][0]['content'] = lang2prompts_sys[selected_lang]
    else:
        for message in example_copy['messages']:
            if message['role'] == 'user':
                if not language_independent:
                    message['content'] = message['content'] + ' ' + random.choice(lang2prompts[selected_lang])

    contrast_input = encode_with_messages_format(example_copy, tokenizer, max_seq_length, language_independent, llama_chat_format=llama_chat_format)
    contrast_input = {
        "contrast_input_ids": contrast_input['input_ids'],
        "contrast_attention_mask": contrast_input['attention_mask'],
        "contrast_labels": contrast_input['labels'],
    }
    return {
        **original_input,
        **contrast_input,
    }

def encode_with_messages_response_lm(example, tokenizer, max_seq_length):
    '''
    Here we assume each example has a 'messages' field Each message is a dict with 'role' and 'content' fields.
    We concatenate all messages with the roles as delimiters and tokenize them together.
    '''
    messages = example['messages']
    if len(messages) == 0:
        raise ValueError('messages field is empty.')
    
    def _concat_messages(messages):
        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += "<|system|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "user":
                message_text += "<|user|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "assistant":
                message_text += "<|assistant|>\n" + message["content"].strip() + tokenizer.eos_token + "\n"
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text
        
    example_text = _concat_messages(messages).strip()
    tokenized_example = tokenizer(example_text, return_tensors='pt', max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)
    response_attention_mask = torch.ones_like(input_ids)

    # mask the non-assistant part for avoiding loss
    for message_idx, message in enumerate(messages):
        if message["role"] != "assistant":
            if message_idx == 0:
                message_start_idx = 0
            else:
                message_start_idx = tokenizer(
                    _concat_messages(messages[:message_idx]), return_tensors='pt', max_length=max_seq_length, truncation=True
                ).input_ids.shape[1]
            if message_idx < len(messages) - 1 and messages[message_idx+1]["role"] == "assistant":
                # here we also ignore the role of the assistant
                messages_so_far = _concat_messages(messages[:message_idx+1]) + "<|assistant|>\n"
            else:
                messages_so_far = _concat_messages(messages[:message_idx+1])
            message_end_idx = tokenizer(
                messages_so_far,
                return_tensors='pt', 
                max_length=max_seq_length, 
                truncation=True
            ).input_ids.shape[1]
            labels[:, message_start_idx:message_end_idx] = -100
            response_attention_mask[:, message_start_idx:message_end_idx] = 0
            if message_end_idx >= max_seq_length:
                break

    return {
        'input_ids': input_ids.flatten(),
        'labels': labels.flatten(),
        'attention_mask': attention_mask.flatten(),
        'response_attention_mask': response_attention_mask.flatten()
    }


def save_with_accelerate(accelerator, model, tokenizer, output_dir, args):
    unwrapped_model = accelerator.unwrap_model(model)
    # When doing multi-gpu training, we need to use accelerator.get_state_dict(model) to get the state_dict.
    # Otherwise, sometimes the model will be saved with only part of the parameters.
    # Also, accelerator needs to use the wrapped model to get the state_dict.
    state_dict = accelerator.get_state_dict(model)
    if args.use_lora:
        # When using lora, the unwrapped model is a PeftModel, which doesn't support the is_main_process 
        # and has its own save_pretrained function for only saving lora modules.
        # We have to manually specify the is_main_process outside the save_pretrained function.
        if accelerator.is_main_process:
            unwrapped_model.save_pretrained(output_dir, state_dict=state_dict)
    else:
        unwrapped_model.save_pretrained(
            output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save, state_dict=state_dict
        )

def initial_dataloader(accelerator, args, raw_datasets, tokenizer, model, encode_function):
    with accelerator.main_process_first():
        lm_datasets = raw_datasets.map(
            encode_function,
            batched=False,
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            remove_columns=[name for name in raw_datasets["train"].column_names if name not in ["input_ids", "labels", "attention_mask"\
                , "contrast_input_ids", "contrast_attention_mask", "contrast_labels", "response_attention_mask"]],
            desc="Tokenizing and reformatting instruction data",
        )
        lm_datasets.set_format(type="pt")
        lm_datasets = lm_datasets.filter(lambda example: (example['labels'] != -100).any())

    train_dataset = lm_datasets["train"]

    # Log a few random samples from the training set:
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")
    
    # if args.pseudo_inconsistent_penalization or args.random_contrast_training or args.contrast_with_special_token:
    #     collate_fn = GeneralDataCollator(tokenizer=tokenizer, model=model, padding="longest")
    if args.new_format:
        collate_fn = GeneralDataCollator(tokenizer=tokenizer, model=model, padding="longest")
    elif args.pseudo_inconsistent_penalization:
        collate_fn = DataCollatorForSeq2SeqWithLanguageContrast(tokenizer=tokenizer, model=model, padding="longest")
    elif args.response_lm or args.pseudo_inconsistent_penalization:
        collate_fn = DataCollatorForSeq2SeqWithResponseLM(tokenizer=tokenizer, model=model, padding="longest")
    else:
        collate_fn = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest")

    # DataLoaders creation:
    train_dataloader = DataLoader(
        train_dataset, 
        shuffle=True, 
        collate_fn=collate_fn,
        batch_size=args.per_device_train_batch_size
    )
    return train_dataloader, train_dataset
        

def main():
    args = parse_args()

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    accelerator_log_kwargs = {}

    if args.with_tracking:
        accelerator_log_kwargs["log_with"] = args.report_to
        accelerator_log_kwargs["project_dir"] = args.output_dir

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, **accelerator_log_kwargs)
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if accelerator.is_main_process:
        # wandb.init(project='open_instruct', config=args, name=args.output_dir)
        wandb.init(project='open_instruct', name=args.output_dir)
        wandb.save(args.script)
        wandb.save('open_instruct/finetune.py')
        wandb.save('open_instruct/transformers/src/transformers/models/llama/modeling_llama.py')
        if args.config_name is not None:
            wandb.save(args.config_name)
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    
    accelerator.wait_for_everyone()

    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
        )
    else:
        data_files = {}
        dataset_args = {}
        if args.train_file is not None:
            data_files["train"] = args.train_file
        raw_datasets = load_dataset(
            "json",
            data_files=data_files,
            **dataset_args,
        )

    # Load pretrained model and tokenizer
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path)
    else:
        raise ValueError(
            "You are instantiating a new config instance from scratch. This is not supported by this script."
        )

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, use_fast=not args.use_slow_tokenizer)
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=not args.use_slow_tokenizer)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )

    if args.model_name_or_path:
        if args.use_qlora:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            device_index = accelerator.local_process_index
            device_map = {"": device_index} # force data-parallel training.
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name_or_path,
                from_tf=bool(".ckpt" in args.model_name_or_path),
                config=config,
                load_in_4bit=True,
                quantization_config=bnb_config,
                device_map=device_map,
                torch_dtype=torch.bfloat16,
                use_flash_attention_2=True if args.use_flash_attn else False,
            )
        else:
            if 'bloom' in args.model_name_or_path:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model_name_or_path,
                    from_tf=bool(".ckpt" in args.model_name_or_path),
                    config=config,
                    low_cpu_mem_usage=args.low_cpu_mem_usage,
                )
                if args.use_flash_attn:
                    from open_instruct.bloom_flash_attention import replace_bloom_attn_with_flash_attn
                    replace_bloom_attn_with_flash_attn()
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model_name_or_path,
                    from_tf=bool(".ckpt" in args.model_name_or_path),
                    config=config,
                    low_cpu_mem_usage=args.low_cpu_mem_usage,
                    use_flash_attention_2=True if args.use_flash_attn else False,
                )
    else:
        logger.info("Training new model from scratch")
        model = AutoModelForCausalLM.from_config(config)


    # no default pad token for llama!
    # here we add all special tokens again, because the default ones are not in the special_tokens_map
    if isinstance(tokenizer, LlamaTokenizer) or isinstance(tokenizer, LlamaTokenizerFast):
        num_added_tokens = tokenizer.add_special_tokens({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
        })
        # assert num_added_tokens in [0, 1], "LlamaTokenizer should only add one special token - the pad_token, or no tokens if pad token present."
        if args.contrast_with_special_token:
            num_added_tokens = tokenizer.add_special_tokens({
                "additional_special_tokens": [
                    "<|system_1|>",
                    "<|system_2|>",
                    "<|user_1|>",
                    "<|user_2|>",
                    "<|assistant_1|>",
                    "<|assistant_2|>",
                ],
            })
            # assert num_added_tokens == 1, "LlamaTokenizer should only add one special token - the additional_splitor."
    elif isinstance(tokenizer, GPTNeoXTokenizerFast):
        num_added_tokens = tokenizer.add_special_tokens({
            "pad_token": "<pad>",
        })
        assert num_added_tokens == 1, "GPTNeoXTokenizer should only add one special token - the pad_token."
    elif isinstance(tokenizer, GPT2Tokenizer) and isinstance(model, OPTForCausalLM):
        num_added_tokens = tokenizer.add_special_tokens({'unk_token': '<unk>'})

    # We resize the embeddings only when necessary to avoid index errors. If you are creating a model from scratch
    # on a small vocab and want a smaller embedding size, remove this test.
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    if args.use_lora:
        if args.use_qlora:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)

        logger.info("Initializing LORA model...")
        if 'bloom' in args.model_name_or_path:
            target_modules=['query_key_value', 'dense', 'dense_4h_to_h', 'dense_h_to_4h']
        else:
            if args.lora_specific_layer:
                if '-' in args.lora_specific_layer:
                    start_layer, end_layer = args.lora_specific_layer.split('-')
                    specific_layer = list(range(int(start_layer), int(end_layer)+1))
                elif ',' in args.lora_specific_layer:
                    specific_layer = args.lora_specific_layer.split(',')
                else:
                    specific_layer = [args.lora_specific_layer]

                # target_modules = target_modules[start_layer:end_layer]
                target_modules = []
                for i in specific_layer:
                    target_modules.extend([f'{i}.self_attn.{_}' for _ in ['q_proj', 'o_proj', 'v_proj', 'k_proj']])
                    target_modules.extend([f'{i}.mlp.{_}' for _ in ['gate_proj', 'up_proj', 'down_proj']])
            else:
                target_modules=["q_proj", "o_proj", "v_proj", "k_proj", "gate_proj", "up_proj", "down_proj"]

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, 
            inference_mode=False, 
            r=args.lora_rank, 
            lora_alpha=args.lora_alpha, 
            lora_dropout=args.lora_dropout,
            target_modules=target_modules
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # Preprocessing the datasets.
    if "prompt" in raw_datasets["train"].column_names and "completion" in raw_datasets["train"].column_names:
        encode_function = partial(
            encode_with_prompt_completion_format,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
        )
    elif "messages" in raw_datasets["train"].column_names:
        if args.pseudo_inconsistent_penalization:
            langs = args.pip_langs.split(',')
            encode_function = partial(
                encode_with_messages_pip,
                tokenizer=tokenizer,
                max_seq_length=args.max_seq_length,
                langs=langs,
                use_sys_format=args.use_sys_format,
                language_independent=args.language_independent,
                use_english_prompt=args.use_english_prompt,
                llama_chat_format=args.llama_chat_format
            )
        elif args.response_lm:
            encode_function = partial(
                encode_with_messages_response_lm,
                tokenizer=tokenizer,
                max_seq_length=args.max_seq_length,
            )
        elif args.new_format:
            encode_function = EncodeWithMessageFormat(args, tokenizer, args.max_seq_length, raw_datasets)
        else:
            encode_function = partial(
                encode_with_messages_format,
                tokenizer=tokenizer,
                max_seq_length=args.max_seq_length,
                first_k_token_no_loss=args.first_k_token_no_loss
            )
    else:
        raise ValueError("You need to have either 'prompt'&'completion' or 'messages' in your column names.")
    
    # with accelerator.main_process_first():
    #     lm_datasets = raw_datasets.map(
    #         encode_function,
    #         batched=False,
    #         num_proc=args.preprocessing_num_workers,
    #         load_from_cache_file=not args.overwrite_cache,
    #         remove_columns=[name for name in raw_datasets["train"].column_names if name not in ["input_ids", "labels", "attention_mask"\
    #             , "contrast_input_ids", "contrast_attention_mask", "contrast_labels", "response_attention_mask"]],
    #         desc="Tokenizing and reformatting instruction data",
    #     )
    #     lm_datasets.set_format(type="pt")
    #     lm_datasets = lm_datasets.filter(lambda example: (example['labels'] != -100).any())

    # train_dataset = lm_datasets["train"]

    # # Log a few random samples from the training set:
    # for index in random.sample(range(len(train_dataset)), 3):
    #     logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")
    
    # if args.pseudo_inconsistent_penalization:
    #     collate_fn = GeneralDataCollator(tokenizer=tokenizer, model=model, padding="longest")
    # elif args.response_lm:
    #     collate_fn = DataCollatorForSeq2SeqWithResponseLM(tokenizer=tokenizer, model=model, padding="longest")
    # else:
    #     collate_fn = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest")

    # # DataLoaders creation:
    # train_dataloader = DataLoader(
    #     train_dataset, 
    #     shuffle=True, 
    #     collate_fn=collate_fn,
    #     batch_size=args.per_device_train_batch_size
    # )

    train_dataloader, train_dataset = initial_dataloader(accelerator, args, raw_datasets, tokenizer, model, encode_function)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.use_qlora:
        from bitsandbytes.optim import AdamW
        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=args.learning_rate,
            optim_bits=8 if args.use_8bit_optimizer else 32,
            is_paged=True
        )
    else:
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # Create the learning rate scheduler.
    # Note: the current accelerator.step() calls the .step() of the real scheduler for the `num_processes` times. This is because they assume 
    # the user initialize the scheduler with the entire training set. In the case of data parallel training, each process only
    # sees a subset (1/num_processes) of the training set. So each time the process needs to update the lr multiple times so that the total 
    # number of updates in the end matches the num_training_steps here.
    # Here we need to set the num_training_steps to either using the entire training set (when epochs is specified) or we need to multiply the 
    # num_training_steps by num_processes so that the total number of updates matches the num_training_steps.
    num_training_steps_for_scheduler = args.max_train_steps if overrode_max_train_steps else args.max_train_steps * accelerator.num_processes
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_training_steps=num_training_steps_for_scheduler,
        num_warmup_steps=int(num_training_steps_for_scheduler * args.warmup_ratio),
    )

    # Prepare everything with `accelerator`.
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
        accelerator.init_trackers("open_instruct", experiment_config)

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            checkpoint_path = args.resume_from_checkpoint
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[
                -1
            ]  # Sorts folders by date modified, most recent checkpoint is the last
            checkpoint_path = path
            path = os.path.basename(checkpoint_path)

        accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")
        accelerator.load_state(path)
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = (
                int(training_difference.replace("step_", ""))
                * args.gradient_accumulation_steps
            )
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)

    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        total_loss = 0
        total_loss_dict = {}
        if (
            args.resume_from_checkpoint
            and epoch == starting_epoch
            and resume_step is not None
        ):
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(
                train_dataloader, resume_step
            )
        else:
            active_dataloader = train_dataloader
        if args.reload_dataloader_before_epoch:
            active_dataloader = initial_dataloader(accelerator, args, raw_datasets, tokenizer, model, encode_function)[0]
            active_dataloader = accelerator.prepare(active_dataloader)            

        for step, batch in enumerate(active_dataloader):
            with accelerator.accumulate(model):
                outputs = model(**batch, args=args, use_cache=False)                
                loss = outputs.loss
                # We keep track of the loss at each logged step
                total_loss += loss.detach().float()
                for loss_name, loss_value in outputs.loss_dict.items():
                    if loss_name not in total_loss_dict:
                        total_loss_dict[loss_name] = 0
                    total_loss_dict[loss_name] += loss_value.detach().float()
                accelerator.backward(loss)
                # clip gradient norm. don't do this with deepspeed
                if accelerator.sync_gradients and args.clip_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()       

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1
                if args.logging_steps and completed_steps % args.logging_steps == 0:
                    avg_loss = accelerator.gather(total_loss).mean().item() / args.gradient_accumulation_steps / args.logging_steps
                    logger.info(f"  Step: {completed_steps}, LR: {lr_scheduler.get_last_lr()[0]}, Loss: {avg_loss}")
                    log_dict = {
                        "learning_rate": lr_scheduler.get_last_lr()[0],
                        "train_loss": avg_loss,
                    }
                    for loss_name, loss_value in total_loss_dict.items():
                        avg_loss = accelerator.gather(loss_value).mean().item() / args.gradient_accumulation_steps / args.logging_steps
                        logger.info(f"  {loss_name}: {avg_loss}")
                        log_dict[loss_name] = avg_loss
                    if args.with_tracking:
                        accelerator.log(
                            log_dict,
                            step=completed_steps,
                        )
                    total_loss = 0
                    for loss_name in total_loss_dict:
                        total_loss_dict[loss_name] = 0
                    
                if isinstance(checkpointing_steps, int):
                    if completed_steps % checkpointing_steps == 0:
                        output_dir = f"step_{completed_steps}"
                        if args.output_dir is not None:
                            output_dir = os.path.join(args.output_dir, output_dir)
                        save_with_accelerate(accelerator, model, tokenizer, output_dir, args)

                if completed_steps >= args.max_train_steps:
                    break

        if args.checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)
            save_with_accelerate(accelerator, model, tokenizer, output_dir, args)

    if args.with_tracking:
        accelerator.end_training()

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
        save_with_accelerate(accelerator, model, tokenizer, args.output_dir, args)


if __name__ == "__main__":
    main()
