import matplotlib.pyplot as plt
import numpy as np
from make_charts import BLUE, GRAY, GRID, INK, INK_2, ORANGE, SURFACE, load, new_axes, save

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_facecolor(SURFACE)


def titled_figure(title: str, subtitle: str, ncols: int, size=(11, 4.4)):
    fig, axes = plt.subplots(1, ncols, figsize=size, facecolor=SURFACE)
    fig.text(0.02, 0.96, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.895, subtitle, fontsize=10, color=INK_2, va="top")
    fig.subplots_adjust(top=0.74, bottom=0.16, wspace=0.35)
    return fig, np.atleast_1d(axes)


def confusion_chart(numbers: dict) -> None:
    data = numbers["verifier_confusion_seed44"]
    labels = data["labels"]
    names = ["claim only", "retrieved top-5", "gold evidence"]
    fig, axes = titled_figure(
        "Where the verifier goes wrong",
        "Confusion matrices on 462 dev claims (seed 44). Cell = count (row %). Rows = gold label.",
        3,
        size=(13, 4.8),
    )
    for ax, name in zip(axes, names, strict=True):
        matrix = np.array(data[name])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                color = SURFACE if share[i, j] > 0.55 else INK
                text = f"{matrix[i, j]}\n({share[i, j]:.0%})"
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)
        ax.set_xticks(range(3), [x[:3] for x in labels])
        ax.set_yticks(range(3), [x[:3] for x in labels])
        ax.set_xlabel("predicted", color=INK_2, fontsize=9)
        ax.set_title(name, color=INK, fontsize=11)
        ax.tick_params(colors=INK_2, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, "verifier_confusion")


def retrieval_chart(numbers: dict) -> None:
    data = numbers["retrieval_dev"]
    ks = data["k"]
    fig, ax = new_axes(
        "Dense and hybrid retrieval find more evidence than BM25",
        "Recall@K on 500 dev claims, closed pool of 9,453 passages (easier than open web).",
    )
    fig.subplots_adjust(left=0.08, right=0.97)
    systems = [name for name in data if name != "k"]
    for color, name in zip(SERIES, systems, strict=True):
        recall = data[name]["recall"]
        label = f"{name} (MRR {data[name]['mrr'] + 1e-9:.3f})"
        ax.plot(
            range(len(ks)), recall, color=color, linewidth=2, marker="o", markersize=6, label=label
        )
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    ax.set_xticks(range(len(ks)), [f"@{k}" for k in ks])
    ax.set_ylabel("recall", color=INK_2)
    ax.set_ylim(0.25, 0.95)
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "retrieval_recall")


def risk_coverage_chart(numbers: dict) -> None:
    data = numbers["risk_coverage_seed42"]
    fig, ax = new_axes(
        "Confident answers are more often right",
        "Dev accuracy when only the most confident share of claims is answered (seed 42).",
    )
    fig.subplots_adjust(left=0.10)
    ax.plot(data["coverage"], data["accuracy"], color=BLUE, linewidth=2, marker="o", markersize=7)
    for x, y in zip(data["coverage"], data["accuracy"], strict=True):
        ax.annotate(
            f"{y:.3f}",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlabel("coverage (share of claims answered)", color=INK_2)
    ax.set_ylabel("accuracy on answered claims", color=INK_2)
    ax.invert_xaxis()
    ax.set_ylim(0.65, 0.90)
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "risk_coverage")


def calibration_chart(numbers: dict) -> None:
    data = numbers["calibration_seed42"]
    fig, axes = titled_figure(
        "Temperature scaling makes confidence trustworthy",
        "Dev set, seed 42, T = 1.80 fitted on validation. Lower is better; accuracy unchanged.",
        2,
        size=(9, 4.4),
    )
    for ax, metric in zip(axes, ["ECE", "NLL"], strict=True):
        values = data[metric]
        ax.bar(["before", "after"], values, color=[GRAY, BLUE], width=0.55)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_title(metric, color=INK, fontsize=11)
        ax.set_ylim(0, max(values) * 1.25)
        style(ax)
    save(fig, "calibration")


def error_chart() -> None:
    errors = load("analysis_summary")["errors"]
    labels = {
        "correct": "correct",
        "low_confidence_flip": "wrong, low confidence",
        "insufficient_vs_verdict": "UNKNOWN vs verdict",
        "overconfident_flip": "wrong, high confidence",
        "retrieval_failure": "retrieval failure",
    }
    total = sum(errors.values())
    fig, ax = new_axes(
        "Most errors come from the verifier, not retrieval",
        f"Automatic error categories on {total} dev claims (seed 42).",
    )
    y = np.arange(len(labels))[::-1]
    for yi, (key, label) in zip(y, labels.items(), strict=True):
        value = errors[key]
        ax.barh(yi, value, height=0.5, color=BLUE if key == "correct" else ORANGE)
        ax.text(
            value + 3, yi, f"{value} ({value / total:.1%})", va="center", fontsize=10, color=INK
        )
    ax.set_yticks(y, list(labels.values()))
    ax.set_xlim(0, 380)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "error_breakdown")


def faithfulness_chart() -> None:
    data = load("faithfulness_seed44")
    groups = [("all claims", data["all_dev_claims"]), ("answered only", data["answered_only"])]
    fig, ax = new_axes(
        "The model relies only weakly on the gold passage",
        "How often the most influential passage is a gold passage, vs chance (seed 44).",
    )
    fig.subplots_adjust(left=0.10)
    x = np.arange(len(groups))
    observed = [g["top_influential_is_gold"] for _, g in groups]
    chance = [g["chance_top_is_gold"] for _, g in groups]
    ax.bar(x - 0.18, observed, width=0.34, color=BLUE, label="observed")
    ax.bar(x + 0.18, chance, width=0.34, color=GRAY, label="chance")
    for xi, o, c in zip(x, observed, chance, strict=True):
        ax.text(xi - 0.18, o, f"{o:.1%}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.text(xi + 0.18, c, f"{c:.1%}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, [name for name, _ in groups])
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, labelcolor=INK_2)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "faithfulness")


def baselines_chart(numbers: dict) -> None:
    data = numbers["baselines_test"]
    fig, axes = titled_figure(
        "Transformers help on claim detection, not on LIAR",
        "Test sets, evaluated once. DistilRoBERTa = mean +- std over 3 seeds.",
        2,
        size=(10, 4.4),
    )
    for ax, (task, systems) in zip(axes, data.items(), strict=True):
        names = list(systems)
        means = [systems[n][0] for n in names]
        stds = [systems[n][1] for n in names]
        ax.bar(
            names,
            means,
            yerr=stds,
            color=[GRAY, BLUE],
            width=0.55,
            capsize=4,
            error_kw={"ecolor": INK_2},
        )
        for i, v in enumerate(means):
            ax.text(i, v + stds[i] + 0.01, f"{v:.3f}", ha="center", fontsize=10, color=INK)
        ax.set_title(task, color=INK, fontsize=11)
        ax.set_ylim(0, 1)
        style(ax)
    save(fig, "baselines")


def main() -> None:
    numbers = load("report_numbers")
    confusion_chart(numbers)
    retrieval_chart(numbers)
    risk_coverage_chart(numbers)
    calibration_chart(numbers)
    error_chart()
    faithfulness_chart()
    baselines_chart(numbers)
    print("saved report charts")


if __name__ == "__main__":
    main()
