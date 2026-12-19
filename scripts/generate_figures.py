"""All empirical chart values load recorded experiment outputs only."""

from pathlib import Path
import sys, json, ast, os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, require

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "svg.fonttype": "none",
    }
)
D = ROOT / "results/figures"
D.mkdir(parents=True, exist_ok=True)
blue = "#1665a8"
cyan = "#008b9a"
red = "#b44a4a"
navy = "#10283f"


def finish(fig, name):
    fig.savefig(D / (name + ".png"), bbox_inches="tight", dpi=300)
    fig.savefig(D / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def flow(name, nodes, cols=3):
    rows = int(np.ceil(len(nodes) / cols))
    fig, ax = plt.subplots(figsize=(11, rows * 1.0))
    ax.set(xlim=(0, cols * 3.5), ylim=(-0.5, rows * 1.4))
    ax.axis("off")
    loc = []
    for i, t in enumerate(nodes):
        rr = i // cols
        cc = i % cols if rr % 2 == 0 else cols - 1 - i % cols
        x = cc * 3.5 + 0.12
        y = (rows - rr - 1) * 1.4
        loc.append((x, y))
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.0,
                0.8,
                boxstyle="round,pad=.10",
                facecolor="#edf5fb",
                edgecolor=blue,
                linewidth=1.4,
            )
        )
        ax.text(x + 1.5, y + 0.4, t, ha="center", va="center", color=navy, fontsize=11)
    for i in range(len(loc) - 1):
        x, y = loc[i]
        xx, yy = loc[i + 1]
        if y == yy:
            start = (x + 3.1, y + 0.4) if xx > x else (x - 0.1, y + 0.4)
            end = (xx - 0.1, yy + 0.4) if xx > x else (xx + 3.1, yy + 0.4)
        else:
            start = (x + 1.5, y - 0.1)
            end = (xx + 1.5, yy + 0.9)
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=13,
                color=cyan,
                linewidth=1.4,
            )
        )
    finish(fig, name)


flow(
    "figure01_architecture",
    [
        "ISOT / WELFake / LIAR\nsource files + hashes",
        "Schema + polarity audit\nclean + group duplicates",
        "Training / validation / test\nofficial LIAR splits",
        "TF-IDF word / character\nstyle / mean GloVe 25d",
        "NB / LR / Linear SVM / RF\ncompatible branches only",
        "Validation macro-F1 selection\nfrozen candidates",
        "Held-out + transfer evaluation\noverlap filters + timings",
        "Exact linear explanations\nfeature contributions",
        "Recorded metrics + models\narticle + editable slides",
    ],
)
flow(
    "figure02_workflow",
    [
        "NFKC normalization for audit\nbody >= 5 tokens",
        "Remove label conflicts\nexact body duplicates",
        "Conservative title / prefix\nconnected components",
        "Seed 173 article subsample\n4,000 each, balanced",
        "70 / 15 / 15 article splits\nofficial LIAR split retained",
        "Fit feature vocabulary\non training records only",
    ],
)
if "--architecture-only" in sys.argv:
    raise SystemExit(0)
require(ROOT / "results/metrics/experiments.csv")
e = pd.read_csv(ROOT / "results/metrics/experiments.csv")
d = pd.read_pickle(ROOT / "data/processed/records.pkl")
sel = e[e.selected]
cross = pd.read_csv(ROOT / "results/metrics/cross_dataset.csv")
ex = json.loads((ROOT / "results/metrics/explanations.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3))
counts = (
    d.groupby(["dataset", "label"])
    .size()
    .unstack()
    .reindex(["ISOT", "WELFake", "LIAR"])
)
counts.plot.bar(ax=ax, color=[blue, red], rot=0)
ax.set(ylabel="Retained records", xlabel="")
ax.legend(["Real-associated (0)", "Fake-associated (1)"], frameon=False)
finish(fig, "figure03_class_distribution")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, name in zip(axs, ["ISOT", "WELFake", "LIAR"]):
    z = e[(e.dataset == name) & e.representation.eq("word")].head(4)
    ax.bar(z.model, z.macro_f1, color=blue)
    ax.set(title=name, ylim=(0, 1), ylabel="Test macro-F1" if name == "ISOT" else "")
finish(fig, "figure04_model_comparison")
fig, axs = plt.subplots(1, 3, figsize=(10, 3))
for ax, (_, r) in zip(axs, sel.iterrows()):
    cm = np.array(ast.literal_eval(r.confusion_matrix))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(
        title=f"{r.dataset}: {r.model}/{r.representation}",
        xlabel="Predicted",
        ylabel="True",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            color="white" if v > cm.max() * 0.75 else navy,
        )
finish(fig, "figure05_confusion_matrix")
fig, ax = plt.subplots(figsize=(6, 3.7))
order = ["ISOT", "WELFake", "LIAR"]
pivot = cross.pivot(index="source", columns="target", values="macro_f1").loc[
    order, order
]
im = ax.imshow(pivot, vmin=0, vmax=1, cmap="Blues")
ax.set(
    xticks=range(3),
    yticks=range(3),
    xticklabels=order,
    yticklabels=order,
    xlabel="Target test dataset",
    ylabel="Training dataset",
)
for (i, j), v in np.ndenumerate(pivot.to_numpy()):
    ax.text(
        j,
        i,
        f"{v:.3f}" + (" *" if "LIAR" in [order[i], order[j]] and i != j else ""),
        ha="center",
        va="center",
        color="white" if v > 0.65 else navy,
    )
fig.colorbar(im, ax=ax, label="Macro-F1")
fig.subplots_adjust(bottom=0.28)
fig.text(
    0.05,
    0.015,
    "* Article/statement stress test: tasks differ.\nShared article provenance remains after filtering.",
    fontsize=8,
)
finish(fig, "figure06_cross_dataset")
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, col in zip(order, [blue, cyan, red]):
    z = e[e.dataset == name]
    ax.scatter(z.single_ms_median, z.accuracy, label=name, c=col, s=25, alpha=0.7)
ax.set(
    xscale="log",
    xlabel="Median single-record latency (ms, preprocessing included)",
    ylabel="Test accuracy",
    ylim=(0.3, 1.02),
)
ax.legend(frameon=False)
finish(fig, "figure07_accuracy_latency")
z = ex["ISOT"]
features = z["global_real"][:8][::-1] + z["global_fake"][:8]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(
    [repr(q["feature"]) for q in features],
    [q["weight"] for q in features],
    color=[blue] * 8 + [red] * 8,
)
ax.axvline(0, color=navy, lw=0.8)
ax.set(
    xlabel="Linear coefficient (positive = fake-associated)", title=z["explained_run"]
)
finish(fig, "figure08_global_features")
case = next((q for q in z["cases"] if q["kind"] == "false_positive"), z["cases"][0])
q = case["features"][::-1]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(
    [repr(v["feature"]) for v in q],
    [v["contribution"] for v in q],
    color=[red if v["contribution"] > 0 else blue for v in q],
)
ax.axvline(0, color=navy, lw=0.8)
ax.set(
    xlabel="Feature contribution to decision score",
    title=f"ISOT {case['kind'].replace('_',' ')}: true={case['true']}, predicted={case['pred']}",
)
finish(fig, "figure09b_linear_contributions")
actual = z["selected_pipeline"]
case = actual["cases"][0]
q = case["effects"][:8][::-1]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(
    [v["token"] for v in q],
    [v["score_delta"] for v in q],
    color=[red if v["score_delta"] > 0 else blue for v in q],
)
ax.axvline(0, color=navy, lw=0.8)
ax.set(
    xlabel="Original fake-class score minus score after word deletion",
    title=f"{actual['run']}: {case['kind']}, true={case['true']}, predicted={case['pred']}",
)
finish(fig, "figure09_local_explanation")
q = actual["global_importance"][:15][::-1]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([repr(v["feature"]) for v in q], [v["importance"] for v in q], color=blue)
ax.set(xlabel=actual["global_importance_method"].split(" (")[0], title=actual["run"])
finish(fig, "figure08b_selected_importance")
fig, ax = plt.subplots(figsize=(8, 3.6))
reps = ["word", "char", "word_char", "hybrid", "style", "glove"]
x = np.arange(len(reps))
w = 0.25
for i, (name, col) in enumerate(zip(order, [blue, cyan, red])):
    z = (
        e[(e.dataset == name) & e.model.eq("LR")]
        .drop_duplicates("representation")
        .set_index("representation")
        .macro_f1
    )
    ax.bar(x + (i - 1) * w, [z.get(t, np.nan) for t in reps], w, label=name, color=col)
ax.set(
    xticks=x,
    xticklabels=["Word", "Character", "Word+char", "+style", "Style only", "GloVe 25d"],
    ylabel="Test macro-F1",
    ylim=(0, 1),
)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))
finish(fig, "figure10_ablation")
print("Saved 10 figures as PNG and SVG")
