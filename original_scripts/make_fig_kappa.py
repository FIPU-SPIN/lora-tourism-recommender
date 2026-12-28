"""Figure fig_kappa: Fleiss' kappa with 95% bootstrap confidence intervals (dot plot).

Values are taken from the kappa table of the manuscript (tab:kappa).
Run from the LaTeX project folder:  python figures/make_fig_kappa.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_kappa.png")

models = ["Llama 3.1 8B", "Llama 3.2 3B"]
strategies = ["Zero-shot prompting", "LoRA", "IA$^3$"]

# kappa, CI low, CI high  (rows: strategies, columns: models)
kappa = np.array([[0.863, 0.875], [0.902, 0.888], [0.877, 0.904]])
ci_low = np.array([[0.840, 0.854], [0.882, 0.869], [0.851, 0.882]])
ci_high = np.array([[0.884, 0.895], [0.920, 0.906], [0.901, 0.924]])

colors = ["#0072B2", "#E69F00", "#009E73"]   # Okabe-Ito, colorblind-safe
markers = ["o", "s", "D"]

plt.rcParams.update({"font.size": 20})
fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(models))
offset = 0.22
for i, name in enumerate(strategies):
    pos = x + (i - 1) * offset
    vals = kappa[i]
    yerr = np.vstack([vals - ci_low[i], ci_high[i] - vals])
    ax.errorbar(pos, vals, yerr=yerr, fmt=markers[i], color=colors[i], markersize=13,
                elinewidth=2.5, capsize=9, capthick=2.5, label=name, zorder=3)
    for p, v, hi in zip(pos, vals, ci_high[i]):
        ax.text(p, hi + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=18)

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=22)
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0.80, 1.00)
ax.set_yticks(np.arange(0.80, 1.001, 0.05))
ax.set_ylabel("Fleiss' kappa", fontsize=22)
ax.set_xlabel("Foundation model", fontsize=22)
ax.tick_params(axis="y", labelsize=20)
ax.yaxis.grid(True, color="#d9d9d9", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=19)
fig.tight_layout()
fig.savefig(OUT, dpi=800, bbox_inches="tight")
print("Saved", OUT)
