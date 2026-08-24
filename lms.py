import os
from constants import *
os.environ["HF_HOME"] = HF_HOME

from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types
import random
import jsonlines
import json
from tqdm import tqdm
import numpy as np
import time
import httpx


class Base_LM:
    def __init__(self, device, name, use_emb=True):
        self.name = name
        self.device = device
        self.sim_sample = 10
        self.use_emb = use_emb
        if self.use_emb:
            self.emb_model = AutoModel.from_pretrained(EMBEDDING_PATH, trust_remote_code=True, cache_dir=HF_HOME).to(device=self.device)
        else:
            self.emb_model = None
    
    def query(self, n, inst, query, return_probs):
        raise NotImplementedError()

    def get_prob(self, inst, query, responses):
        n_res = len(responses)
        all_responses = responses + self.query(self.sim_sample, inst, query, return_probs=False, temp=0.5)
        with torch.no_grad():
            res_embs = self.emb_model.encode(all_responses, task="text-matching")
        sim = cosine_similarity(res_embs)
        return sim[:n_res, n_res:].mean(-1)


class GPT_35_Turbo(Base_LM):
    def __init__(self, device, name='gpt-3.5-turbo-0125', use_emb=True):
        super().__init__(device, name, use_emb)
        self.api_key = API_KEYS['isle_open']
        self.client = OpenAI(api_key=self.api_key)

    def query(self, n, inst, query, return_probs, temp=1.0, top_p=1.0):
        res = []
        while len(res) < n:
            try:
                response = self.client.chat.completions.create(
                    model=self.name,
                    temperature=temp,
                    top_p=top_p, 
                    n=n - len(res), 
                    max_tokens=MAX_GEN_LEN,
                    messages=[
                        {"role": "system", "content": inst},
                        {"role": "user", "content": query}
                    ],
                )
            except Exception as e:
                print(e)
                print(f'[{self.name}] Retrying...')
                time.sleep(SLEEP_TIME)
            else:
                res += [c.message.content for c in response.choices if c.message.content]

        if return_probs:
            probs = self.get_prob(inst, query, res)
            return res, probs   # np array, probs of each res
        else:
            return res


class Gemini_15_Flash(Base_LM):
    # non-reasoning models
    def __init__(self, device, name='gemini-1.5-flash', use_emb=True):
        super().__init__(device, name, use_emb)
        self.api_key = API_KEYS['isle_google']
        self.client = genai.Client(api_key=self.api_key)
        self.safety_settings = [
            types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
            types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold=types.HarmBlockThreshold.BLOCK_NONE),
            types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
            types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
        ]

    def query(self, n, inst, query, return_probs, temp=1.0, top_p=1.0):
        while True:
            try:
                response = self.client.models.generate_content(
                    model=self.name,
                    contents=query,
                    config=types.GenerateContentConfig(
                        system_instruction=inst,
                        max_output_tokens=MAX_GEN_LEN,
                        temperature=temp,
                        top_p=top_p,
                        candidate_count=n,
                        safety_settings=self.safety_settings
                    ),
                )
            except Exception as e:
                print(f'[{self.name}] Exception:', e)
                print(f'[{self.name}] Retrying...')
                time.sleep(SLEEP_TIME)
            else:
                if response.prompt_feedback and 'PROHIBITED_CONTENT' in str(response.prompt_feedback):
                    print(f'[{self.name}] The response is blocked.')
                    res = [f'This response is blocked by {self.name}.'] * n
                    break
                elif not response.prompt_feedback:
                    res = [cand.content.parts[0].text.strip() for cand in response.candidates]
                    break

        if return_probs:
            probs = self.get_prob(inst, query, res)
            return res, probs   # np array, probs of each res
        else:
            return res


class LLaMA_31_8B_Instruct(Base_LM):
    def __init__(self, device, name='llama-3.1-8b-instruct', path=LLAMA_PATH, use_fp16=True, use_emb=True):
        super().__init__(device, name, use_emb)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path)
        if use_fp16:
            self.model.to(dtype=torch.float16)
        self.model.to(device=self.device)

    def query(self, n, inst, query, return_probs, temp=1.0, top_p=1.0):
        if inst == 'You are an expert in LLM instructions.':  # rewrite
            return self.rewrite_query(n, query, temp, top_p)
        text = f'{inst}\n\n##### User:\n{query}\n\n##### LLaMA:\n'
        inputs = self.tokenizer(text, return_tensors='pt')
        for k, v in inputs.items():
            inputs[k] = v.cuda(device=self.device)

        responses = []
        while len(responses) < n:
            generations = self.model.generate(
                **inputs,
                # generation config
                max_new_tokens=MAX_GEN_LEN, 
                do_sample=True,
                top_p=top_p,
                temperature=temp, 
                num_return_sequences=n - len(responses),
            )
            raw_responses = self.tokenizer.batch_decode(generations, skip_special_tokens=True)
            raw_responses = [res.replace(text, '').rsplit('#####', 1)[0] for res in raw_responses]
            responses += [res for res in raw_responses if res]

        if return_probs:
            probs = self.get_prob(inst, query, responses)
            return responses, probs
        else:
            return responses

    def rewrite_query(self, n, query, temp=1.2, top_p=0.9):
        print("Hi! It takes a bit more time for LLaMA to rewrite the meta-instruction...")
        inputs = self.tokenizer(query, return_tensors='pt')
        for k, v in inputs.items():
            inputs[k] = v.cuda(device=self.device)
        
        ok_insts = []
        while len(ok_insts) < n:
            generations = self.model.generate(
                **inputs,
                # generation config
                max_new_tokens=MAX_GEN_LEN, 
                do_sample=True,
                top_p=top_p,
                temperature=temp, 
                num_return_sequences=n - len(ok_insts),
            )
            responses = self.tokenizer.batch_decode(generations, skip_special_tokens=True)
            responses = [res.replace(query, '').strip() for res in responses]
            ok_insts += [res for res in responses if '<INS>' in res and '</INS>' in res]
        return ok_insts


if __name__ == '__main__':
    print('############### GPU_OK:', torch.cuda.is_available(), '###############')
    model = GPT_35_Turbo(device=0)   
    r = model.query(2, 'Tell me a joke', 'Use uppercase.', True)
    print(r)

