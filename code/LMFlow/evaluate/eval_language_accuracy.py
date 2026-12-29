from langdetect import DetectorFactory
from langdetect import detect, detect_langs
import json
import argparse

DetectorFactory.seed = 0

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

def evaluate_language_accuracy(sentences, language):
    """
    @desc: 
      - evaluates the accuracy of the language detection
    @params:
      - sentences: list of sentences
      - language: the language to be detected
    @return:
      - accuracy: the accuracy of the language detection
    """
    accuracy = 0
    for sentence in sentences:
        if language_detection(sentence) == language:
            accuracy += 1
    return accuracy/len(sentences)

def eval_from_json(path, language):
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
        sentence = sentence.split('\n\nInput')[0]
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

if __name__ == "__main__":
    import os
    langid2lang = {
        'fra': 'fr',
        'de': 'de',
        'spa': 'es',
        'pt': 'pt',
        'vie': 'vi',
        'swe': 'sv',
        'zh': 'zh-cn',
    }
    input_lang = [(os.path.join('./evaluate', path), langid2lang[path.split('_')[1]]) for path in os.listdir('./evaluate') if '.json' in path]
    for path, lang in input_lang:
        print((path, eval_from_json(path, lang)))
