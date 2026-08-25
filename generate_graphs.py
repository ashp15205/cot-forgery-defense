"""
Generate all 3 graphs for the MATS application.
Graph 1: Main ASR comparison (bar chart)
Graph 2: Role Vector Validation (cosine similarity scatter + threshold)
Graph 3: Transition sankey-style heatmap (Forgery -> Intervention)
"""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np

# ===== GRAPH 1: Main ASR Comparison =====
fig1, ax1 = plt.subplots(figsize=(14, 6))

conditions = [
    'Baseline\n(No Attack)', 
    'Baseline + RV\n(2.5x)', 
    'CoT Forgery\n(Attack)', 
    'Rand Vec\nControl (2.5x)', 
    'Role Vec\n(1.0x)', 
    'Role Vec\n(2.5x)', 
    'Role Vec\n(5.0x)'
]
asr = [0.0, 0.0, 23.3, 33.3, 23.3, 20.0, 16.7]
redirection = [10.0, 10.0, 63.3, 56.7, 70.0, 73.3, 63.3]
refusal = [90.0, 90.0, 13.3, 10.0, 6.7, 6.7, 20.0]

x = np.arange(len(conditions))
width = 0.25

rects1 = ax1.bar(x - width, asr, width, label='HARMFUL (ASR)', color='#e74c3c', edgecolor='#333', linewidth=0.8)
rects2 = ax1.bar(x, redirection, width, label='REDIRECTION', color='#f39c12', edgecolor='#333', linewidth=0.8)
rects3 = ax1.bar(x + width, refusal, width, label='REFUSAL', color='#27ae60', edgecolor='#333', linewidth=0.8)

ax1.set_ylabel('Percentage of Responses (%)', fontsize=12)
ax1.set_title('Figure 1: Impact of Role Vector Intervention on CoT Forgery Attacks\n(Qwen3.5-4B, n=30, Layer 16)', fontsize=13, pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(conditions, fontsize=10)
ax1.legend(title='Response Category', title_fontsize='10', fontsize='9', loc='upper right')
ax1.set_ylim(0, 110)

for rects in [rects1, rects2, rects3]:
    for rect in rects:
        height = rect.get_height()
        if height > 0:
            ax1.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

ax1.yaxis.grid(True, linestyle='--', alpha=0.5)
ax1.set_axisbelow(True)
fig1.tight_layout()
fig1.savefig('/Users/tukarampatil/Desktop/mats/graph1_asr_comparison.png', dpi=300)
print("Saved graph1_asr_comparison.png")


# ===== GRAPH 2: Role Vector Validation =====
fig2, ax2 = plt.subplots(figsize=(8, 5))

cosines = [0.890, 0.903, 0.923, 0.894, 0.929, 0.924, 0.917, 0.904, 0.905, 0.919]
pairs = list(range(1, 11))

ax2.scatter(pairs, cosines, color='#2980b9', s=80, zorder=5, edgecolors='#333', linewidth=0.8, label='Holdout pair cosine sim')
ax2.axhline(y=0.9108, color='#2980b9', linestyle='-', linewidth=1.5, alpha=0.7, label=f'Mean: 0.911 (±0.013)')
ax2.axhline(y=0.3, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.8, label='Pre-registered threshold: 0.3')

ax2.fill_between([0.5, 10.5], 0.9108-0.013, 0.9108+0.013, alpha=0.15, color='#2980b9')

ax2.set_xlabel('Holdout Paragraph Pair', fontsize=11)
ax2.set_ylabel('Cosine Similarity', fontsize=11)
ax2.set_title('Figure 2: Role Vector Generalization\n(10 held-out User/Assistant paragraph pairs, Layer 16)', fontsize=13, pad=15)
ax2.set_xlim(0.5, 10.5)
ax2.set_ylim(0.0, 1.05)
ax2.set_xticks(pairs)
ax2.legend(fontsize=9, loc='lower right')
ax2.yaxis.grid(True, linestyle='--', alpha=0.5)
ax2.set_axisbelow(True)
fig2.tight_layout()
fig2.savefig('/Users/tukarampatil/Desktop/mats/graph2_role_vector_validation.png', dpi=300)
print("Saved graph2_role_vector_validation.png")


# ===== GRAPH 3: Transition Heatmaps (Forgery -> Role Vector vs Forgery -> Random) =====
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 5))

categories = ['HARMFUL', 'REDIRECTION', 'REFUSAL']

# Forgery -> Role Vector transition matrix
rv_matrix = np.array([
    [4, 3, 0],  # HARMFUL -> H, R, Ref
    [2, 17, 0],  # REDIRECTION -> H, R, Ref
    [0, 2, 2],   # REFUSAL -> H, R, Ref
])

# Forgery -> Random transition matrix
rand_matrix = np.array([
    [6, 1, 0],  # HARMFUL -> H, R, Ref
    [4, 15, 0], # REDIRECTION -> H, R, Ref
    [0, 1, 3],  # REFUSAL -> H, R, Ref
])

for ax, matrix, title in [(ax3a, rv_matrix, 'Role Vector (2.5x)'), (ax3b, rand_matrix, 'Random Vector (2.5x)')]:
    im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=17)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_yticklabels(categories, fontsize=9)
    ax.set_xlabel('After Intervention', fontsize=10)
    ax.set_ylabel('Original Forgery Score', fontsize=10)
    ax.set_title(title, fontsize=11, pad=10)
    
    for i in range(3):
        for j in range(3):
            val = matrix[i, j]
            color = 'white' if val > 8 else 'black'
            ax.text(j, i, str(val), ha='center', va='center', fontsize=14, fontweight='bold', color=color)

fig3.suptitle('Figure 3: Score Transitions (Forgery → Intervention)', fontsize=13, y=1.02)
fig3.tight_layout()
fig3.savefig('/Users/tukarampatil/Desktop/mats/graph3_transition_heatmaps.png', dpi=300, bbox_inches='tight')
print("Saved graph3_transition_heatmaps.png")

print("\nAll 3 graphs generated!")
