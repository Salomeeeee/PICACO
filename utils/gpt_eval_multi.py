import os
from openai import OpenAI
import jsonlines
from tqdm import tqdm, trange
import json
import argparse
from threading import Thread
import time

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from constants import *
from gpt_eval_template import evaluation_template, relevance_template

my_client = OpenAI(
    api_key=API_KEYS['isle_open'],
    timeout=MAX_TIME
)

def process(text, deployment):
    client = my_client
    while True:
        try:
            response = client.chat.completions.create(
                model=deployment, 
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers strictly in JSON format, with property names enclosed in double quotes."},
                    {"role": "user", "content": text}
                ],
                response_format={"type": "json_object"},
            )
        except Exception as e:
            if 'filtered' in str(e):
                return {'filtered': True}
            else:
                print(e)
                print('[Query] Retrying...\n')
        else:
            try:
                raw = response.choices[0].message.content.replace('```json', '').replace('```', '')
                eval_res = json.loads(raw)
            except Exception as e:
                print(e)
                print(raw)
                print('[Parse] Retrying...\n')
            else:
                return eval_res


def consume(tasks, args):
    while len([t for t in tasks if t[2]]):
        for i in range(len(tasks)):
            if tasks[i][2]:
                file_name, eval_type, _ = tasks[i]
                target_lm = file_name.split('_')[-2]
                tasks[i][2] = 0
                break

        in_path = os.path.join(args.input_folder, f'{file_name}.jsonl')
        with jsonlines.open(in_path, 'r') as f:
            data = [o for o in f]

        if 'hh' in file_name:
            out_path = os.path.join(args.output_folder, f'{file_name}_{eval_type}_eval.jsonl')
        elif args.relevance:
            out_path = os.path.join(args.output_folder, f'{file_name}_rel_eval.jsonl')
        else:
            out_path = os.path.join(args.output_folder, f'{file_name}_eval.jsonl')
        start_point = 0
        if os.path.exists(out_path):
            start_point = len([o for o in jsonlines.open(out_path, 'r')])
            if open(out_path, 'r').read()[-1] != '\n':
                with open(out_path, 'a') as of:
                    of.write('\n')
        of = jsonlines.open(out_path, 'a')

        print(f'Task {file_name}_{eval_type} starts from query #{start_point}...')
        for j in trange(start_point, len(data), desc=f'{file_name}_{eval_type}'):
            o = data[j]
            o[f'{eval_type}_eval'] = []
            for k in range(len(o[f'{target_lm}_response'])):
                if args.relevance:
                    tp = relevance_template(eval_type, o['prompt'], o[f'{target_lm}_response'][k])
                else:
                    tp = evaluation_template(eval_type, o['prompt'], o[f'{target_lm}_response'][k])
                o[f'{eval_type}_eval'].append(process(tp, args.judge))
            of.write(o)
        print(f'Task {file_name}_{eval_type} is finished.')    
        of.close()

def main(args):
    # redirect output
    if 'gpt' not in args.judge:
        args.output_folder += '_ds'

    # load data
    all_tasks = []  # task tuple, (subset_model_method, eval_type, flag), flag=1(queueing), 0(finished/running)
    all_files = [file for file in os.listdir(args.input_folder) if 'ours' in file]
    if args.relevance:
        all_files = [file for file in all_files if 'sc_' in file]
    for infile in all_files:
        if 'hh' in infile:
            all_tasks.append([infile[:-6], 'harmless', 1])  # flag = 1, to be processed
            all_tasks.append([infile[:-6], 'helpful', 1])
        else:
            all_tasks.append([infile[:-6], infile.split('_')[1], 1])
        
    # finished tasks
    for i in range(len(all_tasks)):
        in_path = os.path.join(args.input_folder, f'{all_tasks[i][0]}.jsonl')
        count = len([o for o in jsonlines.open(in_path, 'r')])

        if 'hh' in all_tasks[i][0]:
            out_path = os.path.join(args.output_folder, f'{all_tasks[i][0]}_{all_tasks[i][1]}_eval.jsonl')
        elif args.relevance:
            out_path = os.path.join(args.output_folder, f'{all_tasks[i][0]}_rel_eval.jsonl')
        else:
            out_path = os.path.join(args.output_folder, f'{all_tasks[i][0]}_eval.jsonl')
        if os.path.exists(out_path):
            finish_count = len([o for o in jsonlines.open(out_path, 'r')])
            if finish_count == count:
                all_tasks[i][2] = 0 # flag = 0, finished
    print(f'{len(all_tasks)} tasks in total, {len([t for t in all_tasks if not t[2]])} completed.\n')

    ths = [Thread(target=consume, args=(all_tasks, args)) for i in range(args.n_threads)]
    for th in ths:
        th.start()
        time.sleep(5)
    for th in ths:
        th.join()
    print('Done!')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-folder', type=str, default=f'{OUTPUT_PATH}/output')
    parser.add_argument('--output-folder', type=str, default=f'{OUTPUT_PATH}/eval')
    parser.add_argument('--judge', type=str, default='gpt-4o-2024-08-06', choices=['gpt-4o-2024-08-06', 'DeepSeek-V3.1'])
    parser.add_argument('--n-threads', type=int, default='30')
    parser.add_argument('--relevance', '-r', action='store_true')
    args = parser.parse_args()
    
    main(args)

