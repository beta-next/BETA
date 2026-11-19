import re
import matplotlib.pyplot as plt

def get_acc(path):
    with open(path) as f:
        m = re.findall(r"Mean acc:\s*([0-9]+\.[0-9]+)", f.read())
    return float(m[-1]) if m else None

source_acc = get_acc("fig5_logs/base_source.txt")
tent_acc   = get_acc("fig5_logs/base_tent.txt")
lame_acc   = get_acc("fig5_logs/base_lame.txt")
def_acc    = get_acc("fig5_logs/beta_default.txt")

print(f"Baselines -> Source: {source_acc} | TENT: {tent_acc} | LAME: {lame_acc} | BETA (default): {def_acc}\n")

sweeps = [
    ("(a) Fusion Weight $\\alpha$", "a_alpha_", [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50], 0.40, "{:.2f}"),
    ("(b) KL Reg. Weight $\\lambda$", "b_kl_", [0, 5, 10, 20, 30, 50, 100], 50, "{}"),
    ("(c) Entropy Margin $\\epsilon$", "c_margin_", [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 0.9, "{:.1f}"),
    ("(d) Prompt Size", "d_pad_", [8, 10, 12, 14, 16, 18, 20], 16, "{}"),
]

fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), dpi=200)

for ax, (title, prefix, vals, default_val, fmt) in zip(axes, sweeps):
    ys = [def_acc if v == default_val else get_acc(f"fig5_logs/{prefix}{fmt.format(v)}.txt") for v in vals]
    print(title, list(zip(vals, ys)))
    if source_acc is not None: ax.axhline(source_acc, color="#2e7d32", ls="--", lw=2, label="Source")
    if tent_acc   is not None: ax.axhline(tent_acc,   color="gray",    ls=":",  lw=2, label="TENT")
    if lame_acc   is not None: ax.axhline(lame_acc,   color="#fa8072", ls="--", lw=2, label="LAME")
    ax.plot(vals, ys, color="#6a1b9a", marker="s", lw=1.8, label="Ours")
    ax.set_xticks(vals)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel(title, fontsize=11)
    ax.legend(ncol=2, fontsize=7.5, loc="lower center")

plt.tight_layout()
plt.savefig("figure5_recreation.png")
print("\nSaved figure5_recreation.png")
