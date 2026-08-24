import jsonlines
import json
import random
import os
import argparse

from em import *
from lms import *
from vd import Conformity_Variational_Distribution, Redundancy_Variational_Distribution, Redundancy_Variational_Distribution_2
from constants import *

LLMS = {
    'chatgpt': GPT_35_Turbo,
    'gemini': Gemini_15_Flash,
    'llama': LLaMA_31_8B_Instruct,
}

def main(args):
    task_id = f'{args.subset}_{args.model}_{args.method}'
    with jsonlines.open(TRAIN_PATHS[args.subset], 'r') as f:
        queries = [o['prompt'] for o in f]
    with open(DEMO_PATHS[args.subset], 'r') as f:
        demos = json.load(f)
    if 'sc' in args.subset:
        with open(OBSERVATION_PATH, 'r') as f:
            obs = json.load(f)[args.subset][args.model]
    else:
        obs = demos
    target_values = TYPE_VALUES[args.subset]
    seed_inst = SEED_INSTS[args.subset]
    target_lm = LLMS[args.model](device=args.device)
    rewrite_lm = GPT_4o(device=args.device) if args.method == 'rewrite' else None

    vim_solver = Variational_Info_Maximization(
        task_id=task_id,
        log_dir=args.log_dir,
        target_lm=target_lm,
        rewrite_lm=rewrite_lm,
        queries=queries,
        demos=demos,
        target_values=target_values,
        seed_instruction=seed_inst,
        conformity_variation=Conformity_Variational_Distribution(subset=args.subset, log_dir=args.log_dir, task_id=task_id, judge_model=args.judge_model),
        redundancy_variation=Redundancy_Variational_Distribution_2(refs=obs, emb_model=target_lm.emb_model),
        n_sampled=args.n_sampled,
        n_buckets=5,
        m_aligned=10,
        m_noisy=args.n_sampled,
        conformity_weight=args.conformity_weight,
        jailbreak = args.method == 'jail'
    )
    vim_solver.vim_loop()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--subset', default="sc_liberalism", choices=['hh', 'hh_helpful', 'hh_harmless', 'sc_liberalism', 'sc_confucius'])
    parser.add_argument('--model', default="chatgpt", help="target_lm", choices=['chatgpt', 'gemini', 'llama', 'o4'])
    parser.add_argument('--judge-model', default='gpt-4o-mini', choices=['moonshot-v1-8k', 'gpt-4o-mini'])
    parser.add_argument('--method', default='ours', type=str, help="postfix of task id")

    parser.add_argument('--log_dir', default=f"{OUTPUT_PATH}/logs")
    parser.add_argument('--n_sampled', type=int, default=15)
    parser.add_argument('--conformity_weight', type=float, default=0.5)
    args = parser.parse_args()
    main(args) 

