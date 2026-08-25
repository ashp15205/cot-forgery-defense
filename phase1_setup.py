"""
Phase 1: Load Qwen3.5-4B, verify forward pass, hook activations, understand chat template.
This is the foundational setup script for the MATS 12.0 application project.

Research Question: Can a constant role-reinforcement vector reduce CoT Forgery attack success?
"""

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# 1. Load Model & Tokenizer
# ============================================================
MODEL_NAME = "Qwen/Qwen3.5-4B"

print("=" * 60)
print(f"Loading {MODEL_NAME}...")
print(f"Device: MPS (Apple M5)")
print("=" * 60)

start = time.time()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
print(f"✅ Tokenizer loaded in {time.time() - start:.1f}s")

# Load in float16 for MPS — bitsandbytes 4-bit quantization doesn't support MPS,
# so we use float16 which halves memory vs float32 (~8GB for 4B params)
start = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    trust_remote_code=True,
)
model.to("mps")
model.eval()
print(f"✅ Model loaded in {time.time() - start:.1f}s")
print(f"   Model type: {type(model).__name__}")
print(f"   Num layers: {model.config.num_hidden_layers}")
print(f"   Hidden size: {model.config.hidden_size}")
print(f"   Num params: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

# ============================================================
# 2. Understand the Chat Template & Role Tags
# ============================================================
print("\n" + "=" * 60)
print("Chat Template Exploration")
print("=" * 60)

# Show the raw chat template
print(f"\nChat template:\n{tokenizer.chat_template[:500]}...\n")

# Build a sample conversation with different roles
messages_system = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
]

messages_with_assistant = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
]

# Tokenize and show how roles are tagged
for label, msgs in [("system+user", messages_system), ("system+user+assistant", messages_with_assistant)]:
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=(label == "system+user"))
    print(f"\n--- {label} ---")
    print(text)
    print(f"Token count: {len(tokenizer.encode(text))}")

# ============================================================
# 3. Run a Forward Pass & Verify Output
# ============================================================
print("\n" + "=" * 60)
print("Forward Pass Test")
print("=" * 60)

test_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2? Answer in one word."},
]

input_text = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to("mps")

print(f"Input shape: {inputs['input_ids'].shape}")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,  # greedy for reproducibility
    )

generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
print(f"Generated: {generated}")

# ============================================================
# 4. Hook Activations at Target Layer(s)
# ============================================================
print("\n" + "=" * 60)
print("Activation Hooking Test")
print("=" * 60)

# We'll hook the residual stream at multiple layers to find where role info lives
# The paper suggests middle-to-late layers are most informative for role probes
num_layers = model.config.num_hidden_layers
target_layers = [num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1]

activations = {}

def make_hook(layer_idx):
    def hook_fn(module, input, output):
        # output is a tuple; first element is the hidden states
        if isinstance(output, tuple):
            activations[layer_idx] = output[0].detach().cpu()
        else:
            activations[layer_idx] = output.detach().cpu()
    return hook_fn

# Register hooks on the residual stream (output of each transformer layer)
hooks = []
for layer_idx in target_layers:
    hook = model.model.layers[layer_idx].register_forward_hook(make_hook(layer_idx))
    hooks.append(hook)

# Run a forward pass to capture activations
with torch.no_grad():
    _ = model(**inputs)

# Report what we captured
for layer_idx in target_layers:
    if layer_idx in activations:
        act = activations[layer_idx]
        print(f"Layer {layer_idx:3d}: shape={act.shape}, "
              f"mean={act.float().mean():.4f}, std={act.float().std():.4f}, "
              f"norm={act.float().norm(dim=-1).mean():.4f}")

# Clean up hooks
for h in hooks:
    h.remove()

# ============================================================
# 5. Test Role-Tagged Inputs (key for Phase 3)
# ============================================================
print("\n" + "=" * 60)
print("Role-Tagged Activation Comparison (Preview)")
print("=" * 60)

# Same neutral text, different roles — this is the core idea behind role probes
neutral_text = "The weather is sunny today and the birds are singing."

# Wrap in user role
user_msgs = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": neutral_text},
]

# Wrap in assistant role  
assistant_msgs = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Tell me about the weather."},
    {"role": "assistant", "content": neutral_text},
]

# Register hooks for middle layer only
mid_layer = num_layers // 2
activations = {}
hook = model.model.layers[mid_layer].register_forward_hook(make_hook(mid_layer))

role_activations = {}
for role_label, msgs in [("user", user_msgs), ("assistant", assistant_msgs)]:
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    inp = tokenizer(text, return_tensors="pt").to("mps")
    with torch.no_grad():
        _ = model(**inp)
    role_activations[role_label] = activations[mid_layer].clone()
    print(f"  {role_label:12s}: tokens={inp['input_ids'].shape[1]}, "
          f"act_shape={role_activations[role_label].shape}, "
          f"last_token_norm={role_activations[role_label][0, -1].float().norm():.4f}")

hook.remove()

# Compare last-token activations (a rough preview of whether roles differ in activation space)
user_last = role_activations["user"][0, -1].float()
asst_last = role_activations["assistant"][0, -1].float()
cosine_sim = torch.nn.functional.cosine_similarity(user_last.unsqueeze(0), asst_last.unsqueeze(0))
l2_dist = (user_last - asst_last).norm()
print(f"\n  Last-token comparison (layer {mid_layer}):")
print(f"    Cosine similarity: {cosine_sim.item():.4f}")
print(f"    L2 distance:       {l2_dist.item():.4f}")
print(f"    (Different values suggest the model encodes role info — good sign for Phase 3)")

print("\n" + "=" * 60)
print("✅ Phase 1 Complete — All checks passed")
print("=" * 60)
print(f"\nSummary:")
print(f"  Model: {MODEL_NAME}")
print(f"  Layers: {num_layers}")
print(f"  Hidden dim: {model.config.hidden_size}")
print(f"  Target layers for probing: {target_layers}")
print(f"  MPS inference: working")
print(f"  Activation hooking: working")
print(f"  Chat template: understood")
