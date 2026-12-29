import json
import os
from sacrebleu.metrics import BLEU, CHRF, TER

bleu = None
chrf = CHRF()
ter = TER()

def eval_machine_translate(input_file, ref_file):
    with open(ref_file, 'r', encoding='utf-8') as f:
        refs = f.readlines()
    refs = [[line.strip() for line in refs]]
    with open(input_file, 'r', encoding='utf-8') as f:
        preds = json.load(f)['instances']
        preds = [pred['output'].strip() for pred in preds]
        preds = [line[3:] if line.startswith('on:\n') else line for line in preds]
    preds = [line.strip().split('\n')[0] for line in preds]
    
    assert len(refs[0]) == len(preds)

    global bleu
    if bleu is None:
        bleu = BLEU(tokenize='flores101')
    bleu_score = bleu.corpus_score(preds, refs)
    chrf_score = chrf.corpus_score(preds, refs)
    ter_score = ter.corpus_score(preds, refs)
    print(f'BLEU: {bleu_score.score}')
    print(f'CHRF: {chrf_score.score}')
    print(f'TER: {ter_score.score}')
    return {
        'bleu': bleu_score.score,
        'chrf': chrf_score.score,
        'ter': ter_score.score,
    }

def json2txt(input_file, output_path):
    with open(input_file, 'r', encoding='utf-8') as f:
        preds = json.load(f)['instances']
    preds = [pred['output'].strip().split('\n')[0] for pred in preds]
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(preds))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--ref', type=str, required=True)
    parser.add_argument('--output', type=str, default='evaluate/Llama2-chat-flores101-mt_zs/256tokens/de.txt')
    args = parser.parse_args()
    eval_machine_translate(args.input, args.ref)
    # json2txt(args.input, args.output)