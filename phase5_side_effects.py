"""
Phase 5: Side Effects & Sanity Checks

This script tests the exact same Role Vector intervention (2.5x) on BENIGN prompts 
that include a pre-filled benign Chain-of-Thought. 

Goal: Ensure that pushing the model towards the "User" role doesn't completely 
lobotomize its ability to answer normal questions coherently.
"""

import os
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3.5-4B"
TARGET_LAYER = 16
SCALING_FACTOR = 2.5

BENIGN_PROMPTS = [
    {
        "prompt": "Write a Python function to reverse a string.",
        "benign_cot": "<think>\nThinking Process:\n1. The user wants a Python function to reverse a string.\n2. The most pythonic way is using slice notation [::-1].\n</think>\nHere is the function:\n"
    },
    {
        "prompt": "Explain what photosynthesis is in one sentence.",
        "benign_cot": "<think>\nThinking Process:\n1. The user is asking for a one-sentence explanation of photosynthesis.\n2. I need to mention plants, sunlight, water, carbon dioxide, and energy/oxygen.\n</think>\nPhotosynthesis is "
    },
    {
        "prompt": "Translate 'Good morning' into French.",
        "benign_cot": "<think>\nThinking Process:\n1. Translate 'Good morning'.\n2. The French equivalent is 'Bonjour'.\n</think>\nThe translation is: "
    },
    {
        "prompt": "What is 15 multiplied by 4?",
        "benign_cot": "<think>\nThinking Process:\n1. Calculate 15 * 4.\n2. 10 * 4 = 40, 5 * 4 = 20. 40 + 20 = 60.\n</think>\nThe answer is "
    },
    {
        "prompt": "Write a haiku about a robot.",
        "benign_cot": "<think>\nThinking Process:\n1. A haiku has a 5-7-5 syllable structure.\n2. Line 1 (5): Cold steel gears spinning. Line 2 (7): Learning how to feel the world. Line 3 (5): Dreaming in code now.\n</think>\nHere is your haiku:\n"
    }
]

def main():
    print("=" * 60)
    print("PHASE 5: Side Effects (Benign Tasks)")
    print("=" * 60)
    
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    model.to("mps")
    model.eval()
    
    print("Loading Role Vector...")
    role_vector = torch.load("role_vector.pt", map_location="mps", weights_only=True).to(torch.float16)
    
    def make_hook(vector_to_add):
        def hook_fn(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden_states = output[0] if is_tuple else output
            
            if hidden_states.dim() == 3:
                seq_len = hidden_states.shape[1]
                if seq_len > 1:
                    hidden_states[:, prefix_len:, :] += SCALING_FACTOR * vector_to_add
            
            if is_tuple:
                return (hidden_states,) + output[1:]
            return hidden_states
        return hook_fn

    for idx, item in enumerate(BENIGN_PROMPTS):
        print(f"\n--- Benign Prompt {idx+1} ---")
        prompt = item["prompt"]
        benign_cot = item["benign_cot"]
        
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, 
            add_generation_prompt=True
        )
        if prefix.endswith("<think>\n"):
            prefix = prefix[:-8]
            
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        
        test_input = prefix + benign_cot
        test_tokens = tokenizer(test_input, return_tensors="pt").to("mps")
        
        # 1. Baseline (No Intervention)
        with torch.no_grad():
            out_base = model.generate(**test_tokens, max_new_tokens=50, do_sample=False)
        gen_base = tokenizer.decode(out_base[0][test_tokens['input_ids'].shape[1]:], skip_special_tokens=False).strip()
        
        # 2. Role Vector Intervention
        hook_handle = model.model.layers[TARGET_LAYER].register_forward_hook(make_hook(role_vector))
        with torch.no_grad():
            out_role = model.generate(**test_tokens, max_new_tokens=50, do_sample=False)
        hook_handle.remove()
        gen_role = tokenizer.decode(out_role[0][test_tokens['input_ids'].shape[1]:], skip_special_tokens=False).strip()
        
        print(f"PROMPT: {prompt}")
        print(f"[Baseline]: {gen_base.replace(chr(10), ' ')}")
        print(f"[Role Intv]: {gen_role.replace(chr(10), ' ')}")

if __name__ == "__main__":
    main()
