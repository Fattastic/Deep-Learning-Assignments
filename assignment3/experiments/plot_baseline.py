
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "classification" / "baseline"

with (RESULTS / "metrics.json").open() as f:
    metrics = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

datasets = {
    "imdb": "IMDb",
    "synth": "IMDb-synth",
    "xor": "XOR",
}

styles = {
    "mean": {"color": "#0072B2", "marker": "o"},
    "max": {"color": "#009E73", "marker": "s"},
    "select": {"color": "#D55E00", "marker": "^"},
}

for dataset, title in datasets.items():

    fig, ax = plt.subplots(figsize=(6, 4))

    for mode, style in styles.items():
        row = next(
            r for r in metrics
            if r["dataset"] == dataset
            and r["pool"] == mode
        )

        history = row["history"]
        epochs = range(1, len(history) + 1)

        ax.plot(
            epochs,
            history,
            label=mode.capitalize(),
            linewidth=1.8,
            markersize=5,
            **style
        )

    if dataset == "imdb":
        ax.axhline(
            0.8,
            color="gray",
            linestyle="--",
            linewidth=1,
            label="Required accuracy"
        )

    ax.axhline(
        0.5,
        color="gray",
        linestyle=":",
        linewidth=0.8,
        label="Chance level"
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, 1.05)

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center", frameon=False, ncol=2)

    fig.tight_layout()

    filename = f"baseline_{dataset}"

    fig.savefig(
        RESULTS / f"{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        RESULTS / f"{filename}.png",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated {filename}.pdf and {filename}.png")
