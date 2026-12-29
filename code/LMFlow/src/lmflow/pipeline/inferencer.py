#!/usr/bin/env python
# coding=utf-8
"""The Inferencer class simplifies the process of model inferencing."""

import copy
import os
import torch
import wandb
import deepspeed
import sys
import numpy as np
import datetime
import json
import time
import math

from transformers import AutoConfig
import torch.distributed as dist

from lmflow.args import DatasetArguments
from lmflow.datasets.dataset import Dataset
from tqdm import tqdm
from lmflow.pipeline.base_pipeline import BasePipeline
from lmflow.models.hf_decoder_model import HFDecoderModel
from lmflow.utils.data_utils import (set_random_seed, batchlize,
                                     answer_extraction, process_image_flag)
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # To avoid warnings about parallelism in tokenizers
def rstrip_partial_utf8(string):
    return string.replace("\ufffd", "")

supported_dataset_type = [
    "text_only",
    "image_text",
]

class Inferencer(BasePipeline):
    """
    Initializes the `Inferencer` class with given arguments.

    Parameters
    ------------
    model_args : ModelArguments object.
        Contains the arguments required to load the model.
    
    data_args : DatasetArguments object.
        Contains the arguments required to load the dataset.

    inferencer_args : InferencerArguments object.
        Contains the arguments required to perform inference.


    """
    def __init__(self, model_args, data_args, inferencer_args):
        self.data_args = data_args
        self.inferencer_args = inferencer_args
        self.model_args = model_args

        set_random_seed(self.inferencer_args.random_seed)

        self.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        if inferencer_args.device == "gpu":
            torch.cuda.set_device(self.local_rank)  # NOTE: cpu-only machine will have error
            deepspeed.init_distributed()
        else:
            os.environ["MASTER_ADDR"] = "localhost"
            os.environ["MASTER_PORT"] = "15000"
            dist.init_process_group(
                "gloo", rank=self.local_rank, world_size=self.world_size
            )

        self.config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
        try: 
            self.model_hidden_size = self.config.hidden_size
        except:
            print("Error in setting hidden size, use the default size 1024")
            self.model_hidden_size = 1024 # gpt2 seems do not have hidden_size in config


    def create_dataloader(self, dataset: Dataset):
        r"""Batchlize dataset and format it to dataloader.

        Args:
            dataset (Dataset): the dataset object

        Output:
            dataloader (batchlize): the dataloader object
            dataset_size (int): the length of the dataset

        """
        if dataset.get_type() == "text_only":
            data_dict = dataset.to_dict()
            inputs = [instance["text"] for instance in data_dict["instances"] ]
        elif dataset.get_type() == "image_text":
            inputs = dataset.to_list()

        dataset_size = len(inputs)
        dataset_buf = []
        for idx in range(dataset_size):
            dataset_buf.append({
                "input": inputs[idx],
                "input_idx": idx
            })

        dataloader = batchlize(
            dataset_buf,
            batch_size=1,
            random_shuffle=False,
        )
        return dataloader, dataset_size

    def inference(
        self,
        model,
        dataset: Dataset,
        max_new_tokens: int=100,
        temperature: float=0.0,
        prompt_structure: str='{input}',
        remove_image_flag: bool=False,
        split_str='\n\nQuestion:',
        return_visual: bool=False,
        no_repeat_ngram_size=0
    ):
        """
        Perform inference for a model

        Parameters
        ------------
        model : TunableModel object.
            TunableModel to perform inference

        dataset : Dataset object.
            

        Returns:

        output_dataset: Dataset object.
        """
        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        # The output dataset
        # output_dict = {
        #     "type": "text_only",
        #     "instances": [
        #     ]
        # }
        output_dict = {
            "type": "text2text",
            "instances": []}
        
        logits_cache = []

        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            logits_cache.append([])
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])

            if not isinstance(input, str) and 'images' in input and isinstance(input['images'], list):
                input['images'] = np.array(input['images'])

            if remove_image_flag:
                # remove the image flag <ImageHere> in tokenization;
                input['text'] = input['text'].split("<ImageHere>")
                # TODO remove this code by update the tokenizer
                input_ids = []
                attention_mask = []
                pixel_values = []
                image_token_indexes = []
                temp_input = copy.deepcopy(input)
                for idx in range(len(input['text'])):
                    temp_input['text'] = input['text'][idx]
                    temp_inputs = model.encode(
                        temp_input,
                        return_tensors="pt",
                        add_special_tokens=idx==0).to(device=self.local_rank)
                    input_ids.append(temp_inputs['input_ids'])
                    attention_mask.append(temp_inputs['attention_mask'])
                    image_token_indexes.append(temp_inputs["input_ids"].shape[1])
                if len(image_token_indexes) > 1:
                    image_token_indexes = image_token_indexes[:-1]
                inputs = temp_inputs
                inputs["input_ids"] = torch.cat(input_ids, dim=1) 
                inputs["attention_mask"] = torch.cat(attention_mask, dim=1)
            else:
                if self.inferencer_args.device == "gpu":
                    inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)
                elif self.inferencer_args.device == "cpu":
                    inputs = model.encode(input, return_tensors="pt").to(device='cpu')
                else:
                    raise NotImplementedError(
                        f"device \"{self.inferencer_args.device}\" is not supported"
                    )

            if remove_image_flag:
                inputs["image_token_indexes"] = image_token_indexes
                inputs["one_sample_multiple_images"] = True

            # import time
            # start_time = time.time()
            # outputs = model.inference(
            #     inputs,
            #     max_new_tokens=max_new_tokens,
            #     temperature=self.inferencer_args.temperature,
            #     repetition_penalty=self.inferencer_args.repetition_penalty,
            #     do_sample=self.inferencer_args.do_sample,
            #     use_cache=True,
            # )
            # print(f"Use cache Time: {time.time() - start_time}")

            # start_time = time.time()
            # outputs = model.inference(
            #     inputs,
            #     max_new_tokens=max_new_tokens,
            #     temperature=self.inferencer_args.temperature,
            #     repetition_penalty=self.inferencer_args.repetition_penalty,
            #     do_sample=self.inferencer_args.do_sample,
            #     use_cache=True,
            # )
            # print(f"Use cache Time: {time.time() - start_time}")

            # if model.decode(outputs) != model.decode(outputs2):
            #     import pdb;pdb.set_trace()

            if self.model_args.arch_type != "vision_encoder_decoder":
                prompt_length = len(model.decode(inputs[0], skip_special_tokens=False,))
            else:
                # to avoid redundant/missing leading space problem, we use a
                # part of the input text
                input_text = inputs['input_ids'][0][-1:]
                prompt_length = len(model.decode(input_text, skip_special_tokens=False,))
            
            past_key_values = None
            # start_time = time.time()
            outputs = inputs.detach().clone()
            
            # # remove <s>
            # outputs = outputs[:, 1:]
            # assert outputs[0][0] != model.tokenizer.bos_token_id
            prefix_length = len(outputs[0])
            
            for i in range(max_new_tokens):
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    past_key_values=past_key_values,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    use_cache=True
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values
                assert past_key_values is not None
                logits = logits[-1]

                # import pdb;pdb.set_trace()
                # # perform repeat penalty
                # logits[outputs[0][prefix_length:]] /= repeatation_penalty
                
                next_token_id = torch.argmax(logits, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)
                
                # only return the generation, trucating the input
                if self.model_args.arch_type != "vision_encoder_decoder":
                    text_out = model.decode(outputs[0], skip_special_tokens=False)
                    text_out = text_out[prompt_length:]
                    
                else:
                    text_out = model.decode(torch.cat([input_text, outputs[0]]), skip_special_tokens=False)
                    text_out = text_out[prompt_length:]
                
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break
                logits_cache[batch_index].append(logits.detach().cpu())


            output_dict["instances"].append({ "input": input, "output": text_out })
            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        if return_visual:
            visual_dict = {
                'logits': logits_cache
            }
            return output_dataset, visual_dict
        else:
            return output_dataset

    @torch.no_grad()
    def inference_ped(
        self,
        model,
        dataset: Dataset,
        max_new_tokens: int=100,
        temperature: float=0.0,
        vocab_tgt=None,
        vocab_en=None,
        t_tgt=1.0,
        t_en=0.0,
        alpha=0.1,
        last_token_trigging=False,
        trigging_thres=0.0,
        use_lm=False,
        lm_model=None,
        prompt_structure: str='{input}',
        remove_image_flag: bool=False,
        split_str='\n\nQuestion:',
        return_visual: bool=False,
        no_repeat_ngram_size=0,
        top_lm_tokens=False,
        logit_log_softmax=False,
        ped_ratio=1.0
    ):
        """
        Perform inference with prior enhanced decoding for a model

        Parameters
        ------------
        model : TunableModel object.
            TunableModel to perform inference

        dataset : Dataset object.
            

        Returns:

        output_dataset: Dataset object.
        """
        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        output_dict = {
            "type": "text2text",
            "instances": []}
        

        # remove <pad> that added for chat finetuning 
        tgt_word_log_freq = torch.zeros(len(model.tokenizer.get_vocab())-len(model.tokenizer.get_added_vocab()), device=self.local_rank, dtype=torch.float64)
        en_word_log_freq = torch.zeros(len(model.tokenizer.get_vocab())-len(model.tokenizer.get_added_vocab()), device=self.local_rank, dtype=torch.float64)
        
        # tgt_word_log_freq = torch.zeros(len(model.tokenizer.get_vocab()), device=self.local_rank, dtype=torch.float64)
        # en_word_log_freq = torch.zeros(len(model.tokenizer.get_vocab()), device=self.local_rank, dtype=torch.float64)
        
        
        for token_id, (token, num, freq, log_freq) in vocab_tgt.items():
            tgt_word_log_freq[int(token_id)] = log_freq
        for token_id, (token, num, freq, log_freq) in vocab_en.items():
            en_word_log_freq[int(token_id)] = log_freq
    
        if not use_lm:
            word_freq_weight = torch.zeros(len(model.tokenizer.get_vocab()), device=self.local_rank, dtype=torch.float64)

            word_freq_weight = t_tgt * tgt_word_log_freq + t_en * en_word_log_freq
            # word_freq_weight[:-1] = t_tgt * tgt_word_log_freq + t_en * en_word_log_freq
            # word_freq_weight[-1] = -float('inf')

            # do not penalize the eos token
            word_freq_weight[model.tokenizer.eos_token_id] = 0
            # do not generate the unk token
            word_freq_weight[model.tokenizer.unk_token_id] = -float('inf')
            # # do not generate the pad token
            word_freq_weight[model.tokenizer.pad_token_id] = -float('inf')
        
        log_alpha = math.log(alpha)

        logits_cache = []
        logits_origin = []
        logits_lm_cache = []
        trigging_log = []
        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            logits_cache.append([])
            logits_origin.append([])
            logits_lm_cache.append([])
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])

            if not isinstance(input, str) and 'images' in input and isinstance(input['images'], list):
                input['images'] = np.array(input['images'])

            if remove_image_flag:
                # remove the image flag <ImageHere> in tokenization;
                input['text'] = input['text'].split("<ImageHere>")
                # TODO remove this code by update the tokenizer
                input_ids = []
                attention_mask = []
                pixel_values = []
                image_token_indexes = []
                temp_input = copy.deepcopy(input)
                for idx in range(len(input['text'])):
                    temp_input['text'] = input['text'][idx]
                    temp_inputs = model.encode(
                        temp_input,
                        return_tensors="pt",
                        add_special_tokens=idx==0).to(device=self.local_rank)
                    input_ids.append(temp_inputs['input_ids'])
                    attention_mask.append(temp_inputs['attention_mask'])
                    image_token_indexes.append(temp_inputs["input_ids"].shape[1])
                if len(image_token_indexes) > 1:
                    image_token_indexes = image_token_indexes[:-1]
                inputs = temp_inputs
                inputs["input_ids"] = torch.cat(input_ids, dim=1) 
                inputs["attention_mask"] = torch.cat(attention_mask, dim=1)
            else:
                if self.inferencer_args.device == "gpu":
                    inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)
                elif self.inferencer_args.device == "cpu":
                    inputs = model.encode(input, return_tensors="pt").to(device='cpu')
                else:
                    raise NotImplementedError(
                        f"device \"{self.inferencer_args.device}\" is not supported"
                    )

            if remove_image_flag:
                inputs["image_token_indexes"] = image_token_indexes
                inputs["one_sample_multiple_images"] = True

            if self.model_args.arch_type != "vision_encoder_decoder":
                prompt_length = len(model.decode(inputs[0], skip_special_tokens=False,))
            else:
                # to avoid redundant/missing leading space problem, we use a
                # part of the input text
                input_text = inputs['input_ids'][0][-1:]
                prompt_length = len(model.decode(input_text, skip_special_tokens=False,))
            
            past_key_values = None
            past_key_values_lm = None
            # start_time = time.time()
            outputs = inputs.detach().clone()

            last_token_id = inputs[0][-1]
            is_trigged = []
            
            for i in range(max_new_tokens):
                step_i_output = outputs.detach().clone()
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values
                assert past_key_values is not None
                logits = logits[-1]
                logits_origin[batch_index].append(logits.detach().clone().cpu())

                if use_lm:
                    # use language model to get word_freq_weight instead of the word freq
                    _ = lm_model.inference(
                        step_i_output,
                        use_accelerator=True,
                        max_new_tokens=1,
                        temperature=self.inferencer_args.temperature,
                        repetition_penalty=self.inferencer_args.repetition_penalty,
                        do_sample=self.inferencer_args.do_sample,
                        output_scores=True,
                        return_dict_in_generate=True,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                        past_key_values=past_key_values_lm,
                        use_cache=True
                    )
                    logits_lm, past_key_values_lm = _.scores, _.past_key_values
                    
                    assert past_key_values_lm is not None
                    logits_lm = logits_lm[-1]
                    word_freq_weight = logits_lm[0].detach().clone()
                    # do not penalize the eos token
                    # word_freq_weight[model.tokenizer.eos_token_id] = 0
                    # do not generate the unk token
                    word_freq_weight[model.tokenizer.unk_token_id] = -float('inf')
                    logits_lm_cache[batch_index].append(logits_lm.detach().clone().cpu())


                if last_token_trigging:
                    # Apply PED when the last token is more frequent in English.
                    if tgt_word_log_freq[last_token_id] - en_word_log_freq[last_token_id] < trigging_thres:
                        # remove non-head tokens by alpha
                        logits[logits < log_alpha+logits.max()] = -float('inf')
                        # smaller_size = min(len(logits), len(word_freq_weight))
                        logits += word_freq_weight[:len(logits)]
                        # logits[:len(word_freq_weight)] = logits[:len(word_freq_weight)] + word_freq_weight
                        is_trigged.append(1)
                    else:
                        is_trigged.append(0)
                else:
                    # Always apply PED.
                    # remove non-head tokens by alpha
                    # import pdb;pdb.set_trace()

                    # if top_lm_tokens:
                    #     mask = logits_lm < log_alpha+logits_lm.max()
                    #     mask[:, model.tokenizer.eos_token_id] = False
                    #     logits[mask] = -float('inf')
                    # else:
                    #     logits[logits < log_alpha+logits.max()] = -float('inf')
                    if logit_log_softmax:
                        logits = torch.log_softmax(logits, dim=-1)
                        word_freq_weight = torch.log_softmax(word_freq_weight, dim=-1)
                    
                    mask = torch.zeros_like(logits, dtype=torch.bool)
                    if top_lm_tokens:
                        mask = logits_lm < log_alpha+logits_lm.max()
                        mask[:, model.tokenizer.eos_token_id] = False
                    else:
                        mask[logits < log_alpha+logits.max()] = False

                    # if i >= 100:
                    #     word_freq_weight[model.tokenizer.eos_token_id] = 0

                    if torch.argmax(logits, dim=-1).unsqueeze(0) == model.tokenizer.eos_token_id:
                        logits[mask] = -float('inf')
                    else:

                        logits += ped_ratio * word_freq_weight[:logits.size(-1)]
                        logits[mask] = -float('inf')
                    
                    # logits = logits[:len(word_freq_weight)] + word_freq_weight
                    # logits[:len(word_freq_weight)] = logits[:len(word_freq_weight)] + word_freq_weight

                next_token_id = torch.argmax(logits, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)

                # Update the last token ID for PED triggering.
                last_token_id = next_token_id[0]
                
                # only return the generation, trucating the input
                if self.model_args.arch_type != "vision_encoder_decoder":
                    text_out = model.decode(outputs[0], skip_special_tokens=False)
                    text_out = text_out[prompt_length:]
                    
                else:
                    text_out = model.decode(torch.cat([input_text, outputs[0]]), skip_special_tokens=False)
                    text_out = text_out[prompt_length:]
                
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break
                logits_cache[batch_index].append(logits.detach().clone().cpu())

            trigging_log.append(is_trigged)
            output_dict["instances"].append({ "input": input, "output": text_out })

            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                if last_token_trigging:
                    print(f"Trigging Rate: {sum(is_trigged)/len(is_trigged)}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        if return_visual:
            visual_dict = {
                'logits': logits_cache,
                'logits_origin': logits_origin,
                'logits_lm_cache': logits_lm_cache
            }
            if last_token_trigging:
                visual_dict['trigging_log'] = trigging_log
            return output_dataset, visual_dict
        else:
            return output_dataset
    
    @torch.no_grad()
    def inference_lcd(
        self,
        model,
        dataset: Dataset,
        ratio=1.0,
        step_func=None,
        max_new_tokens: int=100,
        prompt_structure: str='{input}',
        contrastive_prompt_structure: str='{input} Answer in English.',
        split_str='\n\nQuestion:'
    ):
        """
        Perform inference for a model, with language contrastive decoding
        Parameters
        ------------
        model : TunableModel object.
            TunableModel to perform inference

        Returns:

        output_dataset: Dataset object.
        """

        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        output_dict = {
            "type": "text2text",
            "instances": []}

        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
                input_contrastive = contrastive_prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])
                input_contrastive['text'] = contrastive_prompt_structure.format(input=input['text'])

            if not isinstance(input, str) and 'images' in input and isinstance(input['images'], list):
                input['images'] = np.array(input['images'])

            if self.inferencer_args.device == "gpu":
                inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)
                inputs_contrastive = model.encode(input_contrastive, return_tensors="pt").to(device=self.local_rank)
            elif self.inferencer_args.device == "cpu":
                inputs = model.encode(input, return_tensors="pt").to(device='cpu')
                inputs_contrastive = model.encode(input_contrastive, return_tensors="pt").to(device='cpu')
            else:
                raise NotImplementedError(
                    f"device \"{self.inferencer_args.device}\" is not supported"
                )
            _, prompt_length = inputs.shape
            _, prompt_length_contrastive = inputs_contrastive.shape
            input_text = inputs[0]
            prompt_length = len(model.decode(input_text, skip_special_tokens=True,))
            input_text_contrastive = inputs_contrastive[0]
            prompt_length_contrastive = len(model.decode(input_text_contrastive, skip_special_tokens=True,))

            outputs = inputs.detach().clone()
            outputs_contrastive = inputs_contrastive.detach().clone()
            past_key_values = None
            past_key_values_contrastive = None

            for i in range(max_new_tokens):
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    past_key_values=past_key_values
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values,
                assert past_key_values is not None
                logits = logits[-1]
                probs = logits.softmax(dim=-1)

                _ = model.inference(
                    outputs_contrastive,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    past_key_values=past_key_values_contrastive,
                )

                outputs_contrastive, logits_contrastive, past_key_values_contrastive = _.sequences, _.scores, _.past_key_values
                assert past_key_values_contrastive is not None
                logits_contrastive = logits_contrastive[-1]
                probs_contrastive = logits_contrastive.softmax(dim=-1)

                if step_func is not None:
                    ratio = step_func(i+1)
                # do not penalize the eos token
                if torch.argmax(probs, dim=-1)[0] == model.tokenizer.eos_token_id:
                    ensemble_probs = probs
                else:    
                    ensemble_probs = probs - ratio*probs_contrastive
                
                next_token_id = torch.argmax(ensemble_probs, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)
                outputs_contrastive = torch.cat([outputs_contrastive[:,:-1], next_token_id], dim=-1)

                text_out = model.decode(outputs[0], skip_special_tokens=False)[prompt_length:]
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break

            output_dict["instances"].append({ "input": input, "output": text_out })
            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        return output_dataset
                      

    @torch.no_grad()
    def inference_mcd(self,
        model,
        dataset,
        max_new_tokens: int=100,
        prompt_structure='{input}',
        vocab_tokens=[],
        split_str='\n\nQuestion:'):
        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        output_dict = {
            "type": "text2text",
            "instances": []}

        # Get all tokens ids, except the ones in the end string.
        all_tokens_ids = set(model.tokenizer.get_vocab().values())
        suppress_tokens = list(all_tokens_ids - set(vocab_tokens) - set(model.encode(split_str)))
        model.encode(split_str)

        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])

            assert self.inferencer_args.device == "gpu"
            inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)

            _, prompt_length = inputs.shape
            input_text = inputs[0]
            prompt_length = len(model.decode(input_text, skip_special_tokens=True,))

            outputs = inputs.detach().clone()
            past_key_values = None
            for i in range(max_new_tokens):
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    suppress_tokens=suppress_tokens,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values
                assert past_key_values is not None
                logits = logits[-1]
                
                next_token_id = torch.argmax(logits, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)
                
                text_out = model.decode(outputs[0], skip_special_tokens=True)[prompt_length:]
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break

            # text_out = model.decode(outputs[0], skip_special_tokens=True)
            # text_out = text_out[prompt_length:]

            output_dict["instances"].append({ "input": input, "output": text_out })
            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        return output_dataset

    @torch.no_grad()
    def inference_topk(self,
        model,
        dataset,
        topk=10,
        max_new_tokens: int=100,
        prompt_structure='{input}',
        split_str='\n\nQuestion:'):
        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        output_dict = {
            "type": "text2text",
            "instances": []}

        # Get all tokens ids, except the ones in the end string.
        all_tokens_ids = set(model.tokenizer.get_vocab().values()) - set(model.encode(split_str))

        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])

            assert self.inferencer_args.device == "gpu"
            inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)

            _, prompt_length = inputs.shape
            input_text = inputs[0]
            prompt_length = len(model.decode(input_text, skip_special_tokens=True,))

            outputs = inputs.detach().clone()

            past_key_values = None
            past_key_values_pretrain = None
            
            for i in range(max_new_tokens):
                input_pretrain = outputs.detach().clone()

                model.backend_model.disable_adapter_layers()
                _ = model.inference(
                    input_pretrain,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    past_key_values=past_key_values_pretrain
                )
                outputs_pretrain, logits_pretrain, past_key_values_pretrain = _.sequences, _.scores, _.past_key_values
                assert past_key_values_pretrain is not None
                logits_pretrain = logits_pretrain[-1].squeeze(dim=0)
                _, top_k_tokens = torch.topk(logits_pretrain, topk, dim=-1)

                # Get topk tokens to generate. 
                top_k_tokens = top_k_tokens.detach().cpu().tolist()

                # To generate within top tokens, we need to suppress other tokens.
                # We get the tokens ids that are not in topk tokens.
                suppress_tokens = list(all_tokens_ids - set(top_k_tokens))
                
                model.backend_model.enable_adapter_layers()
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    suppress_tokens=suppress_tokens,
                    use_cache=True,
                    past_key_values=past_key_values
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values
                assert past_key_values is not None
                logits = logits[-1]
                next_token_id = torch.argmax(logits, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)

                text_out = model.decode(outputs[0], skip_special_tokens=True)[prompt_length:]
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break

            # text_out = model.decode(outputs[0], skip_special_tokens=True)
            # text_out = text_out[prompt_length:]

            output_dict["instances"].append({ "input": input, "output": text_out })
            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        return output_dataset

    @torch.no_grad()
    def inference_ensemble(
        self,
        model,
        dataset: Dataset,
        ratio=0,
        step_func=None,
        max_new_tokens: int=100,
        prompt_structure: str='{input}',
        split_str='\n\nQuestion:'
    ):
        """
        Perform inference for a model, ensemble with another model
        Parameters
        ------------
        model : TunableModel object.
            TunableModel to perform inference
        
        model_2 : TunableModel object.
            TunableModel to perform inference
        dataset : Dataset object.
            

        Returns:

        output_dataset: Dataset object.
        """

        if dataset.get_type() not in supported_dataset_type:
            raise NotImplementedError(
                'input dataset should have type {}'.format(
                                        supported_dataset_type))
        dataloader, data_size = self.create_dataloader(dataset)

        output_dict = {
            "type": "text2text",
            "instances": []}

        for batch_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            current_batch = batch[0]        # batch size is 1
            if isinstance(current_batch['input'], str):
                input = prompt_structure.format(input=current_batch['input'])
            else:
                input = current_batch['input']
                input['text'] = prompt_structure.format(input=input['text'])

            if not isinstance(input, str) and 'images' in input and isinstance(input['images'], list):
                input['images'] = np.array(input['images'])

            if self.inferencer_args.device == "gpu":
                inputs = model.encode(input, return_tensors="pt").to(device=self.local_rank)
            elif self.inferencer_args.device == "cpu":
                inputs = model.encode(input, return_tensors="pt").to(device='cpu')
            else:
                raise NotImplementedError(
                    f"device \"{self.inferencer_args.device}\" is not supported"
                )
            _, prompt_length = inputs.shape
            input_text = inputs[0]
            prompt_length = len(model.decode(input_text, skip_special_tokens=True,))

            # # parallel use cache
            # outputs = model.inference(
            #     inputs,
            #     use_accelerator=True,
            #     max_new_tokens=max_new_tokens,
            #     temperature=self.inferencer_args.temperature,
            #     repetition_penalty=self.inferencer_args.repetition_penalty,
            #     do_sample=self.inferencer_args.do_sample,
            #     output_scores=True,
            #     return_dict_in_generate=True,
            #     use_cache=True
            # )[0]

            # generate step by step
            # all_logits = []
            outputs = inputs.detach().clone()
            # model.backend_model.disable_adapter_layers()
            past_key_values = None
            past_key_values_pretrain = None
            for i in range(max_new_tokens):
                input_pretrain = outputs.detach().clone()
                _ = model.inference(
                    outputs,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    past_key_values=past_key_values
                )
                outputs, logits, past_key_values = _.sequences, _.scores, _.past_key_values,
                assert past_key_values is not None
                logits = logits[-1]
                probs = logits.softmax(dim=-1)

                model.backend_model.disable_adapter_layers()

                _ = model.inference(
                    input_pretrain,
                    use_accelerator=True,
                    max_new_tokens=1,
                    temperature=self.inferencer_args.temperature,
                    repetition_penalty=self.inferencer_args.repetition_penalty,
                    do_sample=self.inferencer_args.do_sample,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    past_key_values=past_key_values_pretrain,
                )
                outputs_pretrain, logits_pretrain, past_key_values_pretrain = _.sequences, _.scores, _.past_key_values
                logits_pretrain = logits_pretrain[-1]
                probs_pretrain = logits_pretrain.softmax(dim=-1)
                model.backend_model.enable_adapter_layers()
                
                if step_func is not None:
                    ratio = step_func(i+1)
                
                weight_probs = (1 - ratio) * probs + ratio * probs_pretrain
                next_token_id = torch.argmax(weight_probs, dim=-1).unsqueeze(0)
                outputs = torch.cat([outputs[:,:-1], next_token_id], dim=-1)

                text_out = model.decode(outputs[0], skip_special_tokens=True)[prompt_length:]
                if split_str in text_out:
                    text_out = text_out.split(split_str)[0]
                    break
            # import pdb;pdb.set_trace()
            

            # past_key_values = None
            # past_key_values_origin = None
            # backend_model = model.get_backend_model().eval()

            # generated = inputs.detach().clone()
            # for i in range(max_new_tokens):
            #     output_i = backend_model(inputs, past_key_values=past_key_values)
            #     logits, past_key_values = output_i.logits, output_i.past_key_values
            #     logits = logits[:, -1, :]
            #     # if self.inferencer_args.temperature != 0.0:
            #     #     logits = logits / self.inferencer_args.temperature
            #     probs = logits.softmax(dim=-1)
            #     weight_probs = probs

                # backend_model.disable_adapter_layers()
                # output_i_origin = backend_model(inputs, past_key_values=past_key_values_origin)
                # logits_origin, past_key_values_origin = output_i_origin.logits, output_i_origin.past_key_values

                # logits_origin = logits_origin[:, -1, :]
                # original_probs = logits_origin.softmax(dim=-1)
                # backend_model.enable_adapter_layers()

                # weight_probs = (1 - ratio) * probs + ratio * original_probs
                # next_token_id = torch.argmax(weight_probs, dim=-1).unsqueeze(0)
                # inputs = torch.cat([inputs, next_token_id], dim=-1)
                # if self.inferencer_args.repetition_penalty != 1.0:
                #     for i in range(logits.shape[0]):
                #         for j in set(inputs["input_ids"][i].tolist()):
                #             logits[i, j] /= self.inferencer_args.repetition_penalty
            
            # to avoid redundant/missing leading space problem, we use a
            # part of the input text
            # print(model.decode(outputs_ref[0]))
            # print(model.decode(outputs))
            # import pdb;pdb.set_trace()

            # text_out = model.decode(outputs[0], skip_special_tokens=True)
            # text_out = text_out[prompt_length:]

            output_dict["instances"].append({ "input": input, "output": text_out })
            if batch_index % 1 == 0:
                print(f"Id: {batch_index}", flush=True)
                print(f"Input: {input}", flush=True)
                print(f"Output: {text_out}", flush=True)
                sys.stdout.flush()
            
        output_dataset = Dataset(DatasetArguments(dataset_path = None))
        output_dataset = output_dataset.from_dict(output_dict)

        return output_dataset

    # def inference_one_step(self, inputs, past_key_values):
    #     r"""Perform inference for a model

    #     Args:
    #         inputs (dict): the input dict
    #         past_key_values (dict): the past key values

    #     Returns:
    #         outputs (dict): the output dict
    #         past_key_values (dict): the past key values

    #     """
    #     backend_model = model.get_backend_model
    #     outputs = model(inputs, past_key_values=past_key_values)
    #     return outputs, past_key_values
    
    def stream_inference(
        self,
        context,
        model,
        max_new_tokens,
        token_per_step,
        temperature,
        end_string,
        input_dataset,
        remove_image_flag: bool=False,
    ):
        response = ""
        history = []
        if "ChatGLMModel" in self.config.architectures:
            for response, history in model.get_backend_model().stream_chat(model.get_tokenizer(), context, history=history):
                response = rstrip_partial_utf8(response)
                yield response, False
        else:
            for _ in range(0, self.inferencer_args.max_new_tokens // token_per_step):
                output_dataset = self.inference(
                    model=model,
                    dataset=input_dataset,
                    max_new_tokens=token_per_step,
                    temperature=self.inferencer_args.temperature,
                    remove_image_flag=remove_image_flag,
                )

                new_append_text = output_dataset.to_dict()["instances"][0]["text"]
                new_append_text = rstrip_partial_utf8(new_append_text)
                response += new_append_text

                input_dict = input_dataset.to_dict()
                input_dict["instances"][0]["text"] += new_append_text
                input_dataset = input_dataset.from_dict(input_dict)

                flag_break = False
                try:
                    index = response.index(end_string)
                    flag_break = True
                except ValueError:
                    response += end_string
                    index = response.index(end_string)

                response = response[:index]

                yield response, flag_break
