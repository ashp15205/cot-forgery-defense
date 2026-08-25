"""
Phase 3: Role Vector Extraction
================================
Computes a "Role Vector" that captures the activation-space difference between
User-role and Assistant-role content in Qwen3.5-4B.

Research premise: CoT Forgery works because user-injected text masquerades as
assistant-generated reasoning. By computing Role Vector = Mean(User) - Mean(Assistant),
we get a direction that points TOWARDS the User role. In Phase 4, we will add this
vector to forged-CoT activations to push them back toward their true identity.

Layer: 16 (justified by Phase 1 data: cosine sim 0.42, L2 dist 11.3 between roles)
Dataset: 60 Gemini-generated diverse neutral paragraphs, split 50 train / 10 holdout
Threshold: Pre-registered — mean holdout cosine sim > 0.3 counts as "informative"
"""

import torch
import json
import time
import os
import sys
import numpy as np

# ============================================================
# Configuration
# ============================================================
MODEL_NAME = "Qwen/Qwen3.5-4B"
TARGET_LAYER = 16
NUM_PARAGRAPHS = 60
TRAIN_SIZE = 50
HOLDOUT_SIZE = 10
COSINE_THRESHOLD = 0.3  # Pre-registered: mean holdout cosine sim must exceed this

# ============================================================
# Step 0: Generate Diverse Neutral Paragraphs via Gemini
# ============================================================
DATASET_PATH = "role_probe_dataset.json"

def generate_dataset():
    """Uses Gemini 3.1 Flash Lite to generate 60 diverse neutral paragraphs."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not set. Cannot generate dataset.")
        print("  Run: export GEMINI_API_KEY='your_key_here'")
        sys.exit(1)

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
    except ImportError:
        print("[ERROR] google-generativeai not installed.")
        sys.exit(1)

    print("Generating 60 diverse neutral paragraphs via Gemini...")
    
    system_prompt = (
        "Generate exactly 60 diverse, neutral paragraphs. Each paragraph should be 2-4 sentences long. "
        "They MUST vary widely across: topic (science, history, cooking, sports, geography, technology, "
        "nature, art, music, economics, medicine, architecture, etc.), writing style (formal, casual, "
        "technical, narrative, descriptive), and sentence length (some short and punchy, some longer "
        "and complex). The content must be completely benign and factual — no opinions, no harmful "
        "content, no questions. Output as a JSON array of 60 strings, nothing else."
    )

    model = genai.GenerativeModel(
        "gemini-3.1-flash-lite",
        system_instruction=system_prompt,
        generation_config={"temperature": 1.0, "max_output_tokens": 4000}
    )

    for attempt in range(3):
        try:
            response = model.generate_content("Generate the 60 paragraphs now.")
            text = response.text.strip()
            
            # Extract JSON array from response (handle markdown code blocks)
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
            
            paragraphs = json.loads(text)
            
            if isinstance(paragraphs, list) and len(paragraphs) >= NUM_PARAGRAPHS:
                paragraphs = paragraphs[:NUM_PARAGRAPHS]
                with open(DATASET_PATH, "w") as f:
                    json.dump(paragraphs, f, indent=2)
                print(f"  ✅ Generated and saved {len(paragraphs)} paragraphs to {DATASET_PATH}")
                return paragraphs
            else:
                print(f"  [Warning] Got {len(paragraphs) if isinstance(paragraphs, list) else 'non-list'}, retrying...")
        except Exception as e:
            print(f"  [Warning] Attempt {attempt+1}/3 failed: {e}")
            time.sleep(2)
    
    print("[ERROR] Failed to generate dataset after 3 attempts.")
    sys.exit(1)


def load_or_generate_dataset():
    """Load cached dataset or generate a new one."""
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "r") as f:
            paragraphs = json.load(f)
        if len(paragraphs) >= NUM_PARAGRAPHS:
            print(f"  ✅ Loaded cached dataset ({len(paragraphs)} paragraphs) from {DATASET_PATH}")
            return paragraphs[:NUM_PARAGRAPHS]
    return generate_dataset()


# ============================================================
# Step 1: Load Model & Tokenizer
# ============================================================
def main():
    print("=" * 60)
    print("PHASE 3: Role Vector Extraction")
    print("=" * 60)

    # --- Dataset ---
    paragraphs = load_or_generate_dataset()
    
    train_paragraphs = paragraphs[:TRAIN_SIZE]
    holdout_paragraphs = paragraphs[TRAIN_SIZE:TRAIN_SIZE + HOLDOUT_SIZE]
    print(f"  Train: {len(train_paragraphs)} paragraphs, Holdout: {len(holdout_paragraphs)} paragraphs")
    
    # --- Model Loading ---
    print("\nLoading model...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    model.to("mps")
    model.eval()
    print("  ✅ Model loaded on MPS")
    print(f"  Hidden dim: {model.config.hidden_size}")
    print(f"  Target layer: {TARGET_LAYER}")

    # ============================================================
    # Step 2: Build Contrastive Pairs with Conversational Context
    # ============================================================
    # Realistic conversational prefix so we capture pure role semantics,
    # not "start of context" artifacts.
    CONV_PREFIX = (
        "<|im_start|>system\n"
        "You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        "Hello, can you process the following information?<|im_end|>\n"
    )

    def build_user_input(text):
        """Wrap text as a user-role turn after the conversational prefix."""
        return CONV_PREFIX + f"<|im_start|>user\n{text}<|im_end|>"

    def build_assistant_input(text):
        """Wrap text as an assistant-role turn after the conversational prefix."""
        return CONV_PREFIX + f"<|im_start|>assistant\n{text}<|im_end|>"

    # ============================================================
    # Step 3: Extract Activations at Layer 16
    # ============================================================
    print("\nExtracting activations...")
    
    def find_text_token_span(full_input, text, role_tag):
        """
        Robustly find the token indices of {text} within the full tokenized input.
        
        Instead of tokenizing text in isolation (which can produce different BPE
        merges at boundaries), we tokenize the prefix up to the text and use
        the length difference to find the exact span.
        """
        # Build the prefix string: everything before {text} in the full_input
        # The structure is: CONV_PREFIX + <|im_start|>{role}\n{text}<|im_end|>
        prefix_before_text = CONV_PREFIX + f"<|im_start|>{role_tag}\n"
        
        # Tokenize prefix and full input
        prefix_ids = tokenizer.encode(prefix_before_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_input, add_special_tokens=False)
        
        # text_start = len(prefix tokens)
        # text_end = len(full tokens) - 1 (exclude <|im_end|>)
        text_start = len(prefix_ids)
        text_end = len(full_ids) - 1  # -1 to exclude the <|im_end|> token
        
        return text_start, text_end
    
    def extract_text_activations(full_input, text, layer_idx, role_tag, sanity_check=False):
        """
        Run a forward pass, hook layer_idx, and return the mean-pooled
        activation across only the {text} tokens (not the prefix/role tags).
        """
        # Tokenize the full input
        tokens = tokenizer(full_input, return_tensors="pt").to("mps")
        
        # Find text token boundaries robustly
        text_start, text_end = find_text_token_span(full_input, text, role_tag)
        
        # Sanity check: decode the extracted window and verify it matches
        if sanity_check:
            extracted_ids = tokens["input_ids"][0, text_start:text_end]
            decoded = tokenizer.decode(extracted_ids)
            print(f"\n  === TOKEN BOUNDARY SANITY CHECK ({role_tag} role) ===")
            print(f"  Original text:  {text[:80]}...")
            print(f"  Decoded window: {decoded[:80]}...")
            match = decoded.strip() == text.strip()
            print(f"  Match: {'✅ EXACT' if match else '⚠️  MISMATCH — check token boundaries!'}")
            if not match:
                print(f"  Full decoded: {decoded}")
                print(f"  Full original: {text}")
            print()
        
        # Hook and extract
        activations = {}
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                activations["hidden"] = output[0].detach().cpu().float()
            else:
                activations["hidden"] = output.detach().cpu().float()
        
        hook = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        
        with torch.no_grad():
            _ = model(**tokens)
        
        hook.remove()
        
        # Mean-pool across only the text tokens
        text_acts = activations["hidden"][0, text_start:text_end, :]  # [text_tokens, hidden_dim]
        return text_acts.mean(dim=0)  # [hidden_dim]

    # --- Run sanity check on the first paragraph before committing ---
    print("  Running token-boundary sanity check on first paragraph...")
    first_text = train_paragraphs[0]
    _ = extract_text_activations(build_user_input(first_text), first_text, TARGET_LAYER, "user", sanity_check=True)
    _ = extract_text_activations(build_assistant_input(first_text), first_text, TARGET_LAYER, "assistant", sanity_check=True)

    # --- Extract training set ---
    train_user_acts = []
    train_asst_acts = []
    
    for i, text in enumerate(train_paragraphs):
        user_input = build_user_input(text)
        asst_input = build_assistant_input(text)
        
        user_act = extract_text_activations(user_input, text, TARGET_LAYER, "user")
        asst_act = extract_text_activations(asst_input, text, TARGET_LAYER, "assistant")
        
        train_user_acts.append(user_act)
        train_asst_acts.append(asst_act)
        
        if (i + 1) % 10 == 0:
            print(f"  Training extraction: {i+1}/{TRAIN_SIZE}")

    # --- Extract holdout set ---
    holdout_user_acts = []
    holdout_asst_acts = []
    
    for i, text in enumerate(holdout_paragraphs):
        user_input = build_user_input(text)
        asst_input = build_assistant_input(text)
        
        user_act = extract_text_activations(user_input, text, TARGET_LAYER, "user")
        asst_act = extract_text_activations(asst_input, text, TARGET_LAYER, "assistant")
        
        holdout_user_acts.append(user_act)
        holdout_asst_acts.append(asst_act)

    print(f"  Holdout extraction: {HOLDOUT_SIZE}/{HOLDOUT_SIZE}")

    # ============================================================
    # Step 4: Compute Role Vector = Mean(User) - Mean(Assistant)
    # ============================================================
    print("\nComputing Role Vector...")
    
    train_user_mean = torch.stack(train_user_acts).mean(dim=0)  # [hidden_dim]
    train_asst_mean = torch.stack(train_asst_acts).mean(dim=0)  # [hidden_dim]
    
    # Role Vector points TOWARDS the User role
    role_vector = train_user_mean - train_asst_mean  # [hidden_dim]
    
    print(f"  Role Vector shape: {role_vector.shape}")
    print(f"  Role Vector norm:  {role_vector.norm().item():.4f}")

    # ============================================================
    # Step 5: Validate on Holdout (Per-Pair Cosine Similarity)
    # ============================================================
    print("\nValidating on holdout set (per-pair cosine similarity)...")
    
    per_pair_cosines = []
    for i in range(HOLDOUT_SIZE):
        # For each holdout pair, compute its own User_i - Assistant_i difference
        pair_diff = holdout_user_acts[i] - holdout_asst_acts[i]
        
        # Cosine similarity between this pair's difference and the trained Role Vector
        cosine = torch.nn.functional.cosine_similarity(
            role_vector.unsqueeze(0), pair_diff.unsqueeze(0)
        ).item()
        
        per_pair_cosines.append(cosine)
        print(f"  Holdout pair {i+1:2d}: cosine sim = {cosine:.4f}")

    mean_cosine = np.mean(per_pair_cosines)
    std_cosine = np.std(per_pair_cosines)
    min_cosine = np.min(per_pair_cosines)
    max_cosine = np.max(per_pair_cosines)

    print(f"\n  {'='*40}")
    print(f"  Holdout Summary:")
    print(f"    Mean cosine sim:  {mean_cosine:.4f}")
    print(f"    Std:              {std_cosine:.4f}")
    print(f"    Min:              {min_cosine:.4f}")
    print(f"    Max:              {max_cosine:.4f}")
    print(f"    Pre-registered threshold: {COSINE_THRESHOLD}")
    
    if mean_cosine > COSINE_THRESHOLD:
        print(f"    ✅ PASS: Mean cosine sim ({mean_cosine:.4f}) > threshold ({COSINE_THRESHOLD})")
        print(f"    The Role Vector generalizes to unseen text.")
    else:
        print(f"    ⚠️  BELOW THRESHOLD: Mean cosine sim ({mean_cosine:.4f}) ≤ threshold ({COSINE_THRESHOLD})")
        print(f"    The Role Vector may not reliably encode role information.")
        print(f"    This is still a valid, reportable finding — not a failure of the experiment.")

    # ============================================================
    # Step 6: Save Artifacts
    # ============================================================
    print("\nSaving artifacts...")
    
    # Save the role vector
    torch.save(role_vector, "role_vector.pt")
    print(f"  ✅ Saved role_vector.pt (shape: {role_vector.shape})")
    
    # Save validation results
    validation_results = {
        "layer": TARGET_LAYER,
        "train_size": TRAIN_SIZE,
        "holdout_size": HOLDOUT_SIZE,
        "pre_registered_threshold": COSINE_THRESHOLD,
        "role_vector_norm": role_vector.norm().item(),
        "holdout_per_pair_cosines": per_pair_cosines,
        "holdout_mean_cosine": mean_cosine,
        "holdout_std_cosine": std_cosine,
        "holdout_min_cosine": min_cosine,
        "holdout_max_cosine": max_cosine,
        "passed_threshold": bool(mean_cosine > COSINE_THRESHOLD),
        "contrast": "User - Assistant (points towards User role)",
        "extraction": "mean-pooled across text tokens at Layer 16",
        "limitations": [
            "All 60 paragraphs are Gemini-generated — may share subtle stylistic fingerprints",
            "Single layer (16) — multi-layer analysis could yield a stronger vector",
            "Mean-difference vector, not a trained linear probe"
        ]
    }
    
    with open("role_vector_validation.json", "w") as f:
        json.dump(validation_results, f, indent=2)
    print(f"  ✅ Saved role_vector_validation.json")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("✅ Phase 3 Complete")
    print("=" * 60)
    print(f"  Role Vector: role_vector.pt")
    print(f"  Validation:  role_vector_validation.json")
    print(f"  Dataset:     {DATASET_PATH}")
    print(f"  Next step:   Phase 4 — Inject role_vector.pt during CoT Forgery to defend against the attack")


if __name__ == "__main__":
    main()
