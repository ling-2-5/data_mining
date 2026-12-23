import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import RESULTS, TRAIN_CSV
from features import load_train, CAT_COLS, NUM_COLS

out = RESULTS / "eda"
out.mkdir(exist_ok=True, parents=True)
X, y = load_train()
df = X.copy()
df["y"] = y

lines = [f"rows={len(df)}  positive_rate={y.mean():.4f}"]
fig, axes = plt.subplots(2, 5, figsize=(22, 8))
for ax, c in zip(axes.ravel(), CAT_COLS):
    g = df.groupby(c)["y"].agg(["mean", "size"]).sort_values("mean")
    lines.append(f"\n[{c}]\n{g.round(4).to_string()}")
    ax.bar(g.index, g["mean"])
    ax.axhline(y.mean(), color="r", ls="--", lw=1)
    ax.set_title(f"{c}: subscription rate")
    ax.tick_params(axis="x", rotation=60)
fig.tight_layout()
fig.savefig(out / "categorical_rates.png", dpi=110)

fig, axes = plt.subplots(2, 5, figsize=(22, 8))
for ax, c in zip(axes.ravel(), NUM_COLS):
    for lab, col in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.hist(df.loc[df.y == lab, c].dropna(), bins=30, alpha=0.5, density=True, color=col, label=f"y={lab}")
    ax.set_title(c)
    ax.legend()
fig.tight_layout()
fig.savefig(out / "numeric_distributions.png", dpi=110)

corr = df[NUM_COLS + ["y"]].corr().round(3)
lines.append("\n[numeric correlation]\n" + corr.to_string())
(out / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:1]))
print(corr["y"].sort_values().to_string())
