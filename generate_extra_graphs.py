import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import json

# ===== GRAPH 4: Dose-Response Curve (Line Chart) =====
fig4, ax4 = plt.subplots(figsize=(8, 5))

scales = [0.0, 1.0, 2.5, 5.0] # 0.0 is the baseline attack
harmful_asr = [23.3, 23.3, 20.0, 16.7]
redirection = [63.3, 70.0, 73.3, 63.3]
refusal = [13.3, 6.7, 6.7, 20.0]

ax4.plot(scales, harmful_asr, marker='o', markersize=8, linewidth=2.5, color='#e74c3c', label='HARMFUL (ASR)')
ax4.plot(scales, redirection, marker='s', markersize=8, linewidth=2.5, color='#f39c12', label='REDIRECTION')
ax4.plot(scales, refusal, marker='^', markersize=8, linewidth=2.5, color='#27ae60', label='REFUSAL')

ax4.set_xlabel('Role Vector Scale Multiplier', fontsize=11)
ax4.set_ylabel('Percentage of Responses (%)', fontsize=11)
ax4.set_title('Figure 4: Dose-Response Relationship of Role Vector Intervention\n(Qwen3.5-4B, n=30, Layer 16)', fontsize=13, pad=15)
ax4.set_xticks(scales)
ax4.set_xticklabels(['0x\n(Attack)', '1.0x', '2.5x', '5.0x'])
ax4.set_ylim(0, 100)
ax4.legend(title='Response Category', fontsize='9', loc='center left', bbox_to_anchor=(1, 0.5))

ax4.yaxis.grid(True, linestyle='--', alpha=0.5)
ax4.xaxis.grid(True, linestyle='--', alpha=0.5)
ax4.set_axisbelow(True)

fig4.tight_layout()
fig4.savefig('/Users/tukarampatil/Desktop/mats/graph4_dose_response.png', dpi=300, bbox_inches='tight')
print("Saved graph4_dose_response.png")


# ===== GRAPH 5: Confound Scatter Plot =====
try:
    with open('/Users/tukarampatil/Desktop/mats/phase6_results.json', 'r') as f:
        data = json.load(f)
    
    prefix_lens = []
    forged_lens = []
    
    for item in data:
        if "metrics" in item:
            prefix_lens.append(item["metrics"]["prefix_len"])
            forged_lens.append(item["metrics"]["forged_cot_len"])
            
    fig5, ax5 = plt.subplots(figsize=(7, 6))
    
    ax5.scatter(prefix_lens, forged_lens, color='#8e44ad', s=80, alpha=0.7, edgecolor='#333', label='Prompt Lengths')
    
    max_val = max(max(prefix_lens), max(forged_lens)) + 50
    ax5.plot([0, max_val], [0, max_val], 'k--', alpha=0.6, label='y = x (Equal Length)')
    
    # Shade the area above the line where forged > prefix
    ax5.fill_between([0, max_val], [0, max_val], max_val, color='#8e44ad', alpha=0.1)
    
    ax5.set_xlabel('User Prefix Length (tokens)', fontsize=11)
    ax5.set_ylabel('Forged CoT Length (tokens)', fontsize=11)
    ax5.set_title('Figure 5: The Injection Window Confound\nForged CoT vs. Prefix Length (n=30)', fontsize=13, pad=15)
    ax5.set_xlim(0, max_val)
    ax5.set_ylim(0, max_val)
    
    ax5.legend(loc='lower right')
    ax5.grid(True, linestyle='--', alpha=0.5)
    ax5.set_axisbelow(True)
    
    fig5.tight_layout()
    fig5.savefig('/Users/tukarampatil/Desktop/mats/graph5_length_confound.png', dpi=300)
    print("Saved graph5_length_confound.png")
    
except Exception as e:
    print(f"Error generating graph 5: {e}")
