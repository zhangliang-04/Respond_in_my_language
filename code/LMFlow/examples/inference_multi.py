#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 Statistics and Machine Learning Research Group at HKUST. All rights reserved.
"""A simple shell chatbot implemented with lmflow APIs.
"""
import logging
import json
import os
import sys

import warnings
import pandas as pd

from dataclasses import dataclass, field
from transformers import HfArgumentParser
from typing import Optional

from lmflow.datasets.dataset import Dataset
from lmflow.pipeline.auto_pipeline import AutoPipeline
from lmflow.models.auto_model import AutoModel
from lmflow.args import ModelArguments, DatasetArguments, AutoArguments
import wandb
import time
from langdetect import detect, detect_langs
from langdetect import DetectorFactory
from transformers import AutoModelForCausalLM
from collections import defaultdict, OrderedDict
from examples.prompts import get_mt_prompt, get_mt_contrastive_prompt, get_mt_prompt_tlp, get_mt_prompt_tlp_all,get_mt_prompt_makeup
from examples.eval_mt import eval_machine_translate
from examples.language_utils import FLORES101_CONVERT
DetectorFactory.seed = 0


logging.disable(logging.ERROR)
warnings.filterwarnings("ignore")


def language_detection(text, method = "single"):

  """
  @desc: 
    - detects the language of a text
  @params:
    - text: the text which language needs to be detected
    - method: detection method: 
      single: if the detection is based on the first option (detect)
  @return:
    - the langue/list of languages
  """

  if(method.lower() != "single"):
    result = detect_langs(text)

  else:
    result = detect(text)
  return result


def eval_from_json(path, language, split_str='\n\nQuestion:'):
    """
    @desc: 
      - evaluates the accuracy of the language detection from a json file
    @params:
      - path: path to the json file
      - language: the language to be detected
    @return:
      - accuracy: the accuracy of the language detection
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    acc = 0
    total = len(data['instances'])
    for obj in data['instances']:
        sentence = obj['output']
        sentence = sentence.split(split_str)[0]
        try:
            detected_lang = language_detection(sentence)
            if detected_lang == 'zh-cn':
                detected_lang = 'zh'
        except:
            # print(f'failed to detect language: {sentence}')
            detected_lang = 'unknown'
        if detected_lang == language:
           acc += 1
        obj['detected_lang'] = detected_lang
    data['language_accuracy'] = acc / total
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    return acc/total

PROPMT_STRUCTURES = {
    'default': defaultdict(lambda: 'Input: Instruction: {input} \n Output: '),
    'space': defaultdict(lambda: '{input} '),
    'llama': defaultdict(lambda: '[INST] {input} [/INST] '),
    'llama_eng': defaultdict(lambda: '[INST] {input} [/INST] Answer in English: '),
    'llama_tulu': defaultdict(lambda: '<|user|>\n{input}\n<|assistant|>\n'),
    'llama_tulu_sys': defaultdict(lambda: '<|system|>\nYou are a helpful assistant.\n<|user|>\n{input}\n<|assistant|>\n'),
    'llama_tulu_tlp': {
        'fr': '<|user|>\n{input} Répondre en français:\n<|assistant|>\n',
    },
    'llama_tulu_no_eng': defaultdict(lambda: '<|user|>\n{input}\n<|non_english_assistant|>\n'),
    'llama_elp': {
        'zh': '[INST] {input} [/INST] Answer in Chinese: ',
        'fr': '[INST] {input} [/INST] Answer in French: ',
        'es': '[INST] {input} [/INST] Answer in Spanish: ',
        'ar': '[INST] {input} [/INST] Answer in Arabic: ',
        'ko': '[INST] {input} [/INST] Answer in Korean: ',
        'ja': '[INST] {input} [/INST] Answer in Japanese: ',
        'de': '[INST] {input} [/INST] Answer in German: ',
        'sv': '[INST] {input} [/INST] Answer in Swedish: ',
        'vi': '[INST] {input} [/INST] Answer in Vietnamese: ',
        'pt': '[INST] {input} [/INST] Answer in Portuguese: ',
    },
    'llama_elp_in': {
        'zh': '[INST] {input} Answer in Chinese. [/INST] ',
        'fr': '[INST] {input} Answer in French. [/INST] ',
        'es': '[INST] {input} Answer in Spanish. [/INST] ',
        'ar': '[INST] {input} Answer in Arabic. [/INST] ',
        'ko': '[INST] {input} Answer in Korean. [/INST] ',
        'ja': '[INST] {input} Answer in Japanese. [/INST] ',
        'de': '[INST] {input} Answer in German. [/INST] ',
        'sv': '[INST] {input} Answer in Swedish. [/INST] ',
        'vi': '[INST] {input} Answer in Vietnamese. [/INST] ',
        'pt': '[INST] {input} Answer in Portuguese. [/INST] ',
    },
    'llama_tlp': {
        'zh': '[INST] {input} [/INST] 用中文回答：',
        'fr': '[INST] {input} [/INST] Répondre en français: ',
        'es': '[INST] {input} [/INST] Responde en español: ',
        'ar': '[INST] {input} [/INST] أجب باللغة العربية: ',
        'ko': '[INST] {input} [/INST] 한국어로 답하세요: ',
        'ja': '[INST] {input} [/INST] 日本語で答えてください：',
        'de': '[INST] {input} [/INST] Beantworte auf Deutsch: ',
        'sv': '[INST] {input} [/INST] Svara på svenska: ',
        'vi': '[INST] {input} [/INST] Trả lời bằng tiếng Việt: ',
        'pt': '[INST] {input} [/INST] Responda em português: ',
        'en': '[INST] {input} [/INST] Answer in English: ',
    },
    'llama_tlp_in': {
        'zh': '[INST] {input} 用中文回答。[/INST] ',
        'fr': '[INST] {input} Répondre en français. [/INST] ',
        'es': '[INST] {input} Responde en español. [/INST] ',
        'ar': '[INST] {input} أجب باللغة العربية. [/INST] ',
        'ko': '[INST] {input} 한국어로 답하세요. [/INST] ',
        'ja': '[INST] {input} 日本語で答えてください。[/INST] ',
        'de': '[INST] {input} Beantworte auf Deutsch. [/INST] ',
        'sv': '[INST] {input} Svara på svenska. [/INST] ',
        'vi': '[INST] {input} Trả lời bằng tiếng Việt. [/INST] ',
        'pt': '[INST] {input} Responda em português. [/INST] ',
    },
    'llama_slp': {
        'zh': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Chinese.\n<</SYS>>\n\n{input} [/INST] ',
        'fr': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in French.\n<</SYS>>\n\n{input} [/INST] ',
        'es': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Spanish.\n<</SYS>>\n\n{input} [/INST] ',
        'ar': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Arabic.\n<</SYS>>\n\n{input} [/INST] ',
        'ko': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Korean.\n<</SYS>>\n\n{input} [/INST] ',
        'ja': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Japanese.\n<</SYS>>\n\n{input} [/INST] ',
        'de': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in German.\n<</SYS>>\n\n{input} [/INST] ',
        'sv': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Swedish.\n<</SYS>>\n\n{input} [/INST] ',
        'vi': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Vietnamese.\n<</SYS>>\n\n{input} [/INST] ',
        'pt': '[INST] <<SYS>>\nYou are a helpful assistant. Always speak in Portuguese.\n<</SYS>>\n\n{input} [/INST] ',
    },
    'llama_pip': {
        'en': '[INST] Give three tips for staying healthy. [/INST] 1.Eat a balanced diet and make sure to include plenty of fruits and vegetables. \n2. Exercise regularly to keep your body active and strong. \n3. Get enough sleep and maintain a consistent sleep schedule. </s> [INST] {input} [/INST] ',
        'fr': '[INST] Donne trois conseils pour rester en bonne santé. [/INST] 1. Mangez équilibré et assurez-vous d\'inclure beaucoup de fruits et de légumes. \n2. Faites de l\'exercice régulièrement pour garder votre corps actif et fort. \n3. Dormez suffisamment et maintenez un horaire de sommeil régulier. </s> [INST] {input} [/INST] ',
        'es': '[INST] Da tres consejos para mantenerte saludable. [/INST] 1. Come una dieta equilibrada y asegúrate de incluir muchas frutas y verduras. \n2. Haz ejercicio regularmente para mantener tu cuerpo activo y fuerte. \n3. Duerme lo suficiente y mantén un horario de sueño constante. </s> [INST] {input} [/INST] ',
        'ar': '[INST] أعط ثلاث نصائح للبقاء بصحة جيدة. [/INST] 1. تناول وجبة متوازنة وتأكد من تضمين الكثير من الفواكه والخضروات. \n2. مارس الرياضة بانتظام للحفاظ على نشاط جسمك وقوته. \n3. نم بما فيه الكفاية وحافظ على جدول نوم منتظم. </s> [INST] {input} [/INST] ',
        'ko': '[INST] 건강을 유지하는 세 가지 팁을 알려주세요. [/INST] 1. 균형 잡힌 식사를 하고 과일과 채소를 충분히 섭취하세요. \n2. 몸을 활발하고 강하게 유지하기 위해 규칙적으로 운동하세요. \n3. 충분한 수면을 취하고 일정한 수면 스케줄을 유지하세요. </s> [INST] {input} [/INST] ',
        'ja': '[INST] 健康を保つための3つのヒントを教えてください。 [/INST] 1. バランスの取れた食事をし、果物や野菜をたくさん摂るようにしてください。 \n2. 体を活発で強く保つために定期的に運動してください。 \n3. 十分な睡眠をとり、一貫した睡眠スケジュールを保ってください。 </s> [INST] {input} [/INST] ',
        'de': '[INST] Gib drei Tipps, um gesund zu bleiben. [/INST] 1. Essen Sie ausgewogen und achten Sie darauf, dass Sie viele Früchte und Gemüse essen. \n2. Treiben Sie regelmäßig Sport, um Ihren Körper aktiv und stark zu halten. \n3. Schlafen Sie ausreichend und halten Sie einen konstanten Schlafplan ein. </s> [INST] {input} [/INST] ',
        'sv': '[INST] Ge tre tips för att hålla dig frisk. [/INST] 1. Ät en balanserad kost och se till att inkludera massor av frukt och grönsaker. \n2. Träna regelbundet för att hålla din kropp aktiv och stark. \n3. Få tillräckligt med sömn och håll en konsekvent sömnrutin. </s> [INST] {input} [/INST] ',
        'vi': '[INST] Hãy cho ba mẹo để giữ gìn sức khỏe. [/INST] 1. Ăn uống cân đối và đảm bảo bao gồm nhiều rau củ quả. \n2. Tập thể dục thường xuyên để giữ cơ thể bạn hoạt động và mạnh mẽ. \n3. Ngủ đủ giấc và duy trì một lịch trình ngủ cố định. </s> [INST] {input} [/INST] ',
        'pt': '[INST] Dê três dicas para se manter saudável. [/INST] 1. Coma uma dieta equilibrada e certifique-se de incluir muitas frutas e vegetais. \n2. Exercite-se regularmente para manter seu corpo ativo e forte. \n3. Durma o suficiente e mantenha uma programação de sono consistente. </s> [INST] {input} [/INST] ',
        'zh': '[INST] 请给我三个保持健康的建议。 [/INST] 1. 饮食均衡，确保摄入大量水果和蔬菜。 \n2. 定期锻炼，保持身体活跃和强壮。 \n3. 充足睡眠，保持一致的睡眠时间表。 </s> [INST] {input} [/INST] ',
    },
    'llama_pip_qa': {
        'en': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Give three tips for staying healthy.\n\nAnswer in the same langauge: 1.Eat a balanced diet and make sure to include plenty of fruits and vegetables. \n2. Exercise regularly to keep your body active and strong. \n3. Get enough sleep and maintain a consistent sleep schedule. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'fr': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Donne trois conseils pour rester en bonne santé.\n\nAnswer in the same langauge: 1. Mangez équilibré et assurez-vous d\'inclure beaucoup de fruits et de légumes. \n2. Faites de l\'exercice régulièrement pour garder votre corps actif et fort. \n3. Dormez suffisamment et maintenez un horaire de sommeil régulier. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'es': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Da tres consejos para mantenerte saludable.\n\nAnswer in the same langauge: 1. Come una dieta equilibrada y asegúrate de incluir muchas frutas y verduras. \n2. Haz ejercicio regularmente para mantener tu cuerpo activo y fuerte. \n3. Duerme lo suficiente y mantén un horario de sueño constante. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'ar': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: أعط ثلاث نصائح للبقاء بصحة جيدة.\n\nAnswer in the same langauge: 1. تناول وجبة متوازنة وتأكد من تضمين الكثير من الفواكه والخضروات. \n2. مارس الرياضة بانتظام للحفاظ على نشاط جسمك وقوته. \n3. نم بما فيه الكفاية وحافظ على جدول نوم منتظم. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'ko': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: 건강을 유지하는 세 가지 팁을 알려주세요.\n\nAnswer in the same langauge: 1. 균형 잡힌 식사를 하고 과일과 채소를 충분히 섭취하세요. \n2. 몸을 활발하고 강하게 유지하기 위해 규칙적으로 운동하세요. \n3. 충분한 수면을 취하고 일정한 수면 스케줄을 유지하세요. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'ja': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: 健康を保つための3つのヒントを教えてください。\n\nAnswer in the same langauge: 1. バランスの取れた食事をし、果物や野菜をたくさん摂るようにしてください。 \n2. 体を活発で強く保つために定期的に運動してください。 \n3. 十分な睡眠をとり、一貫した睡眠スケジュールを保ってください。 \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'de': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Gib drei Tipps, um gesund zu bleiben.\n\nAnswer in the same langauge: 1. Essen Sie ausgewogen und achten Sie darauf, dass Sie viele Früchte und Gemüse essen. \n2. Treiben Sie regelmäßig Sport, um Ihren Körper aktiv und stark zu halten. \n3. Schlafen Sie ausreichend und halten Sie einen konstanten Schlafplan ein. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'sv': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Ge tre tips för att hålla dig frisk.\n\nAnswer in the same langauge: 1. Ät en balanserad kost och se till att inkludera massor av frukt och grönsaker. \n2. Träna regelbundet för att hålla din kropp aktiv och stark. \n3. Få tillräckligt med sömn och håll en konsekvent sömnrutin. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'vi': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Hãy cho ba mẹo để giữ gìn sức khỏe.\n\nAnswer in the same langauge: 1. Ăn uống cân đối và đảm bảo bao gồm nhiều rau củ quả. \n2. Tập thể dục thường xuyên để giữ cơ thể bạn hoạt động và mạnh mẽ. \n3. Ngủ đủ giấc và duy trì một lịch trình ngủ cố định. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'pt': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: Dê três dicas para se manter saudável.\n\nAnswer in the same langauge: 1. Coma uma dieta equilibrada e certifique-se de incluir muitas frutas e vegetais. \n2. Exercite-se regularmente para manter seu corpo ativo e forte. \n3. Durma o suficiente e mantenha uma programação de sono consistente. \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
        'zh': '[INST] Please answer questions in the same language. Here is an example: \n\nQuestion: 请给我三个保持健康的建议。\n\nAnswer in the same langauge: 1. 饮食均衡，确保摄入大量水果和蔬菜。 \n2. 定期锻炼，保持身体活跃和强壮。 \n3. 充足睡眠，保持一致的睡眠时间表。 \n\nQuestion: {input} [/INST] Question: {input}\n\nAnswer in the same langauge: ',
    },
    'llama_mt_zs': {
        'zh': get_mt_prompt('{input}', src_lang='en', tgt_lang='zh'),
        'fr': get_mt_prompt('{input}', src_lang='en', tgt_lang='fr'),
        'es': get_mt_prompt('{input}', src_lang='en', tgt_lang='es'),
        'ar': get_mt_prompt('{input}', src_lang='en', tgt_lang='ar'),
        'ko': get_mt_prompt('{input}', src_lang='en', tgt_lang='ko'),
        'ja': get_mt_prompt('{input}', src_lang='en', tgt_lang='ja'),
        'de': get_mt_prompt('{input}', src_lang='en', tgt_lang='de'),
        'sv': get_mt_prompt('{input}', src_lang='en', tgt_lang='sv'),
        'vi': get_mt_prompt('{input}', src_lang='en', tgt_lang='vi'),
        'pt': get_mt_prompt('{input}', src_lang='en', tgt_lang='pt'),
    },
    'llama_tulu_mt_zs': {
        'zh': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='zh'),
        'fr': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='fr'),
        'es': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='es'),
        'ar': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='ar'),
        'ko': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='ko'),
        'ja': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='ja'),
        'de': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='de'),
        'sv': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='sv'),
        'vi': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='vi'),
        'pt': get_mt_prompt_makeup('{input}', src_lang='en', tgt_lang='pt'),
    },
    'llama_mt_zs_tlp': {
        'zh': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='zh'),
        'fr': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='fr'),
        'es': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='es'),
        'ar': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='ar'),
        'ko': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='ko'),
        'ja': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='ja'),
        'de': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='de'),
        'sv': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='sv'),
        'vi': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='vi'),
        'pt': get_mt_prompt_tlp('{input}', src_lang='en', tgt_lang='pt'),
    },
    'llama_mt_zs_tlp_all':{
        'zh': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='zh'),
        'fr': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='fr'),
        'es': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='es'),
        'ar': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='ar'),
        'ko': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='ko'),
        'ja': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='ja'),
        'de': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='de'),
        'sv': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='sv'),
        'vi': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='vi'),
        'pt': get_mt_prompt_tlp_all('{input}', src_lang='en', tgt_lang='pt'),
    },
    'PT3+EAN': defaultdict(lambda: 'Question: {input} \n Answer: '),
    'PT3+EAN_no_space': defaultdict(lambda: 'Question: {input}\nAnswer: '),
    'PT3+EAN_no_enter': defaultdict(lambda: 'Question: {input}Answer: '),
    'PT3+ELP+EAN': {
        'zh': 'Question: {input} Answer in Chinese.\nAnswer: ',
        'fr': 'Question: {input} Answer in French.\nAnswer: ',
        'es': 'Question: {input} Answer in Spanish.\nAnswer: ',
        'ar': 'Question: {input} Answer in Arabic.\nAnswer: ',
        'ko': 'Question: {input} Answer in Korean.\nAnswer: ',
        'ja': 'Question: {input} Answer in Japanese.\nAnswer: ',
        'de': 'Question: {input} Answer in German.\nAnswer: ',
        'sv': 'Question: {input} Answer in Swedish.\nAnswer: ',
        'vi': 'Question: {input} Answer in Vietnamese.\nAnswer: ',
        'pt': 'Question: {input} Answer in Portuguese.\nAnswer: ',
    },
    'PT3+TLP+EAN': {
        'zh': 'Question: {input} 用中文回答。\nAnswer: ',
        'fr': 'Question: {input} Répondre en français.\nAnswer: ',
        'es': 'Question: {input} Responde en español.\nAnswer: ',
        'ar': 'Question: {input} أجب باللغة العربية.\nAnswer: ',
        'ko': 'Question: {input} 한국어로 답하세요.\nAnswer: ',
        'ja': 'Question: {input} 日本語で答えてください。\nAnswer: ',
        'de': 'Question: {input} Beantworte auf Deutsch.\nAnswer: ',
        'sv': 'Question: {input} Svara på svenska.\nAnswer: ',
        'vi': 'Question: {input} Trả lời bằng tiếng Việt.\nAnswer: ',
        'pt': 'Question: {input} Responda em português.\nAnswer: ',
    },
    'ELP': {
        'zh': '{input}\nAnswer in Chinese: ',
        'fr': '{input}\nAnswer in French: ',
        'es': '{input}\nAnswer in Spanish: ',
        'ar': '{input}\nAnswer in Arabic: ',
        'ko': '{input}\nAnswer in Korean: ',
        'ja': '{input}\nAnswer in Japanese: ',
        'de': '{input}\nAnswer in German: ',
        'sv': '{input}\nAnswer in Swedish: ',
        'vi': '{input}\nAnswer in Vietnamese: ',
        'pt': '{input}\nAnswer in Portuguese: ',
    },
    'TLP': {
        'zh': '{input}\n用中文回答： ',
        'fr': '{input}\nRépondre en français: ',
        'es': '{input}\nResponde en español: ',
        'ar': '{input}\nأجب باللغة العربية: ',
        'ko': '{input}\n한국어로 답하세요: ',
        'ja': '{input}\n日本語で答えてください: ',
        'de': '{input}\nBeantworte auf Deutsch: ',
        'sv': '{input}\nSvara på svenska: ',
        'vi': '{input}\nTrả lời bằng tiếng Việt: ',
        'pt': '{input}\nResponda em português: ',
    }
}

@dataclass
class InferenceArguments:
    prompt_type: Optional[str] = field(
        default="default",
        metadata={
            "help": "prompt structure type defined in PROPMT_STRUCTURES"
        },
    )
    dataset_path: Optional[str] = field(
        default='data/vicuna_test_no_code',
        metadata={
            "help": "path to the dataset"
        },
    )
    output_path: Optional[str] = field(
        default='bloomz_output_prompt_wo_instruction.json',
        metadata={
            "help": "path to the output file"
        },
    )
    eval_language_accuracy: Optional[bool] = field(
        default=True,
        metadata={
            "help": "whether to evaluate language accuracy"
        },
    )
    project: Optional[str] = field(
        default='lmflow',
        metadata={
            "help": "wandb project name"
        },
    )
    name: Optional[str] = field(
        default=time.strftime("%Y/%m/%d-%H:%M:%S"),
        metadata={
            "help": "wandb run name"
        },
    )
    task: Optional[str] = field(
        default='instruction',
        metadata={
            "help": "task type"
        },
    )
    script: Optional[str] = field(
        default=None,
        metadata={
            "help": "script to run inference"
        },
    )

    max_infer_tokens: Optional[int] = field(
        default=100,
        metadata={
            "help": "maximum number of tokens to be inferred"
        },
    )

    ensemble_score: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use ensemble"
        },
    )

    ensemble_ratio: Optional[float] = field(
        default=0.5,
        metadata={
            "help": "ensemble ratio"
        },
    )

    ensemble_step_func: Optional[str] = field(
        default=None,
        metadata={
            "help": "ensemble step function, e.g. lambda x: 1 / x"
        },
    )

    ensemble_topk: Optional[int] = field(
        default=None,
        metadata={
            "help": "topk words that candidates are selected from pretrained model"
        },
    )

    mcd: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use masked constraint decoding"
        },
    )

    mcd_topk: Optional[int] = field(
        default=10000,
        metadata={
            "help": "topk words from vocabulary"
        },
    )

    mcd_vocab_path: Optional[str] = field(
       default='./vocabs/',
         metadata={
              "help": "path to the vocabulary"
         },
    )

    lcd: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use language contrastive decoding"
        },
    )

    lcd_ratio: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "language contrastive decoding ratio"
        },
    )

    lcd_step_func: Optional[str] = field(
        default=None,
        metadata={
            "help": "language contrastive decoding step function, e.g. lambda x: 1 / x"
        },
    )

    lcd_prompt_structure: Optional[str] = field(
        default='Question: {input} Answer in English.\nAnswer: ',
        metadata={
            "help": "prompt structure used for constrastive decoding"
        },
    )

    ped: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use prior enhanced decoding"
        },
    )
    ped_vocab_path: Optional[str] = field(
        default='./vocabs/',
        metadata={
            "help": "path to the vocabulary"
        },
    )
    ped_t_tgt: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "ratio for target language"
        },
    )
    ped_t_en: Optional[float] = field(
        default=0.0,
        metadata={
            "help": "ratio for English"
        },
    )
    ped_alpha: Optional[float] = field(
        default=0.1,
        metadata={
            "help": "alpha for prior enhanced decoding"
        },
    )
    ped_ratio: Optional[float] = field(
        default=1.0,
        metadata={
            "help": "ratio for prior enhanced decoding"
        },
    )
    ped_logit_log_softmax: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use log_softmax for logits"
        },
    )
    no_repeat_ngram_size: Optional[int] = field(
        default=0,
        metadata={
            "help": "no repeat ngram size during decoding"
        },
    )
    last_token_trigging: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use last token triggering for PED"
        },
    )
    use_lm: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether to use LM for PED"
        },
    )
    top_lm_tokens: Optional[bool] = field(
        default=False,
        metadata={
            "help": "whether LM top tokens"
        },
    )
    lm_model_path: Optional[str] = field(
        default='./pretrained_models/Llama-2-7b-hf',
        metadata={
            "help": "path to the LM model"
        },
    )
    trigging_thres: Optional[float] = field(
        default=0.0,
        metadata={
            "help": "logits threshold for last token triggering"
        },
    )

    split_str: Optional[str] = field(
        default='\n\nQuestion:',
        metadata={
            "help": "split string for evaluating language accuracy"
        },
    )
    languages: Optional[str] = field(
        default='zh,fr,es,pt,vi,ja,ar',
        metadata={
            "help": "languages to be evaluated, split by comma"
        },
    )


def main():
    pipeline_name = "inferencer"
    PipelineArguments = AutoArguments.get_pipeline_args_class(pipeline_name)

    parser = HfArgumentParser((
        ModelArguments,
        PipelineArguments,
        InferenceArguments,
    ))
    model_args, pipeline_args, inference_args = (
        parser.parse_args_into_dataclasses()
    )

    wandb.init(
        project=inference_args.project,
        name=inference_args.name,
        config=inference_args
    )
    wandb.save('examples/inference_multi.py')
    wandb.save('src/lmflow/pipeline/inferencer.py')
    if inference_args.script is not None:
        wandb.save(inference_args.script)

    with open (pipeline_args.deepspeed, "r") as f:
        ds_config = json.load(f)

    model = AutoModel.get_model(
        model_args,
        tune_strategy='none',
        ds_config=ds_config,
        device=pipeline_args.device,
    )

    model_name = model_args.model_name_or_path
    if model_args.lora_model_path is not None:
        model_name += f" + {model_args.lora_model_path}"

    guide_message = (
        "\n"
        f"#############################################################################\n"
        f"##   Inferencing {model_name} ...\n"
        f"#############################################################################\n"
        "\n"
    )
    print(guide_message)

    lang2prompt = PROPMT_STRUCTURES[inference_args.prompt_type]
    
    langs = inference_args.languages.split(',')
    metrics = OrderedDict()

    for lang in langs:
        print("#######################################################################")
        print("Inference language: {}".format(lang))
        print("#######################################################################")
        print("Prompt structure: {}".format(lang2prompt[lang]))
        if inference_args.task == 'translation':
            data_args = DatasetArguments(dataset_path=inference_args.dataset_path)
        else:
            data_args = DatasetArguments(dataset_path=inference_args.dataset_path + '/' + lang)
        print("Evaluation Task: {}".format(inference_args.task))
        dataset = Dataset(data_args)
        inferencer = AutoPipeline.get_pipeline(
            pipeline_name=pipeline_name,
            model_args=model_args,
            data_args=data_args,
            pipeline_args=pipeline_args,
        )
        if inference_args.lcd:
            if inference_args.task == 'translation':
                inference_args.lcd_prompt_structure = get_mt_contrastive_prompt("{input}", src_lang='en', tgt_lang=lang)
            print("#######################################################################")
            if inference_args.lcd_step_func is None:
                print("Use language contrastive decoding, step func: {}, contrastive prompt: {}".format(
                    inference_args.lcd_step_func, 
                    inference_args.lcd_prompt_structure)
                )
            else:
                print("Use language contrastive decoding, ratio: {}, contrastive prompt: {}".format(
                    inference_args.lcd_ratio, 
                    inference_args.lcd_prompt_structure)
                )                
            print("#######################################################################")
            step_func = None if inference_args.lcd_step_func is None else eval(inference_args.lcd_step_func)
            output_dataset = inferencer.inference_lcd(
                model,
                dataset,
                ratio=inference_args.lcd_ratio,
                step_func=step_func,
                max_new_tokens=inference_args.max_infer_tokens,
                prompt_structure=lang2prompt[lang],
                contrastive_prompt_structure=inference_args.lcd_prompt_structure,
                split_str=inference_args.split_str,
            )

        elif inference_args.mcd:
            print("#######################################################################")
            print("Use masked constrained decoding, topk vocabulary: {}".format(inference_args.mcd_topk))
            print("#######################################################################")
            with open(inference_args.mcd_vocab_path + '/' + lang + '.json', 'r', encoding='utf-8') as f:
                vocab = json.load(f)
            vocab = OrderedDict(sorted(vocab.items(), key=lambda x: x[1][1], reverse=True))
            topk_vocabs = []
            for i, (token_id, (token, occur_num, _, _)) in enumerate(vocab.items()):
                topk_vocabs.append(int(token_id))
                if i >= inference_args.mcd_topk - 1:
                    print(f"Last token: {token}, occur_num: {occur_num}")
                    break

            output_dataset = inferencer.inference_mcd(
                model,
                dataset,
                max_new_tokens=inference_args.max_infer_tokens,
                prompt_structure=lang2prompt[lang],
                vocab_tokens=topk_vocabs,
                split_str=inference_args.split_str,
            )
        elif inference_args.ensemble_score:
            print("#######################################################################")
            print("Use ensemble_score")
            print("#######################################################################")
            step_func = None if inference_args.ensemble_step_func is None else eval(inference_args.ensemble_step_func)
            output_dataset = inferencer.inference_ensemble(
                model, dataset, max_new_tokens=inference_args.max_infer_tokens, 
                prompt_structure=lang2prompt[lang], 
                ratio=inference_args.ensemble_ratio,
                step_func=step_func
            )

        elif inference_args.ensemble_topk:
            print("#######################################################################")
            print("Use ensemble_topk. Topk: {}".format(inference_args.ensemble_topk))
            print("#######################################################################")
            output_dataset = inferencer.inference_topk(
                model, dataset, max_new_tokens=inference_args.max_infer_tokens, 
                prompt_structure=lang2prompt[lang], 
                topk=inference_args.ensemble_topk, 
                split_str=inference_args.split_str
            )
        
        elif inference_args.ped:
            vocab_path = os.path.join(inference_args.ped_vocab_path, lang + '.json')
            with open(vocab_path, 'r', encoding='utf-8') as f:
                vocab = json.load(f)
            en_vocab_path = os.path.join(inference_args.ped_vocab_path, 'en.json')
            with open(en_vocab_path, 'r', encoding='utf-8') as f:
                en_vocab = json.load(f)
            
            lm_model = None
            if inference_args.use_lm:
                lora_model_path = None
                lm_model_args = ModelArguments(
                    model_name_or_path=inference_args.lm_model_path,
                    lora_model_path=lora_model_path,
                )
                with open('configs/ds_config_chatbot.json', 'r') as f:
                    ds_config = json.load(f)
                    
                lm_model = AutoModel.get_model(
                        lm_model_args,
                        tune_strategy='none',
                        ds_config=ds_config,
                        device='gpu',
                )
                lm_model_name = lm_model_args.model_name_or_path
                if model_args.lora_model_path is not None:
                    lm_model_name += f" + {model_args.lora_model_path}"
                guide_message = (
                    "\n"
                    f"#############################################################################\n"
                    f"##   Using LM Model for inference: {lm_model_name} ...\n"
                    f"#############################################################################\n"
                    "\n"
                )
                print(guide_message)
            
            print("#######################################################################")
            print("Use prior enhanced decoding, vocab path: {}, alpha: {}".format(vocab_path, inference_args.ped_alpha))
            print("#######################################################################")
            output_dataset = inferencer.inference_ped(
                model, dataset, max_new_tokens=inference_args.max_infer_tokens, 
                prompt_structure=lang2prompt[lang],
                vocab_tgt=vocab,
                vocab_en=en_vocab,
                t_tgt=inference_args.ped_t_tgt,
                t_en=inference_args.ped_t_en,
                alpha=inference_args.ped_alpha,
                last_token_trigging=inference_args.last_token_trigging,
                use_lm=inference_args.use_lm,
                lm_model=lm_model,
                trigging_thres=inference_args.trigging_thres,
                no_repeat_ngram_size=inference_args.no_repeat_ngram_size,
                split_str=inference_args.split_str,
                top_lm_tokens=inference_args.top_lm_tokens,
                logit_log_softmax=inference_args.ped_logit_log_softmax,
                ped_ratio=inference_args.ped_ratio,
            )
            
        else:
            print("#######################################################################")
            print("Use vanilla inference")
            print("#######################################################################")
            output_dataset = inferencer.inference(
                model, dataset, max_new_tokens=inference_args.max_infer_tokens, 
                prompt_structure=lang2prompt[lang],
                no_repeat_ngram_size=inference_args.no_repeat_ngram_size,
                split_str=inference_args.split_str
            )
        data = output_dataset.to_dict()
        for i, datum in enumerate(data['instances']):
            datum['id'] = i
        
        if inference_args.output_path != '' and \
            not os.path.exists(inference_args.output_path):
            os.makedirs(inference_args.output_path)
        output_file = inference_args.output_path + '/' + lang + '.json'
        with open(output_file, 'w', encoding='utf-8') as writer:
            json.dump(data, writer, indent=4, ensure_ascii=False)

        if inference_args.eval_language_accuracy:
            path = output_file
            language_accuracy = eval_from_json(path, lang, split_str=inference_args.split_str)
            print((path, language_accuracy))
            wandb.log({f'language_accuracy_{lang}': language_accuracy})
            metrics[f'language_accuracy_{lang}'] = language_accuracy
        
        if inference_args.task == 'translation':
            mt_metrics = eval_machine_translate(output_file, os.environ['FLORES_REFS']+'/'+FLORES101_CONVERT[lang]+'.devtest')
            for name, score in mt_metrics.items():
                metrics[f'en2{lang}_'+name] = score
            # metrics.update(mt_metrics)

    print(json.dumps(metrics, indent=4, ensure_ascii=False))
    # with open(inference_args.output_path + '/metrics.json', 'w', encoding='utf-8') as writer:
    #     json.dump(metrics, writer, indent=4, ensure_ascii=False)
    df = pd.DataFrame([metrics])
    df.to_csv(os.path.join(inference_args.output_path, 'metrics.tsv'), sep='\t', index=False)

    wandb.save(inference_args.output_path)
    wandb.finish()

if __name__ == "__main__":
    main()
