import os

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "results_loss_2x3_summary")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "loss_summary_2x3.png")


def find_results_dir(target_keyword, exclude_keyword=None):
    for name in os.listdir(BASE_DIR):
        if not name.startswith("results"):
            continue
        if target_keyword not in name:
            continue
        if exclude_keyword and exclude_keyword in name:
            continue
        candidate = os.path.join(BASE_DIR, name)
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "loss_history.npz")):
            return candidate
    raise FileNotFoundError(f"Cannot find results directory for keyword: {target_keyword}")


def load_history(npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def style_axis(ax, title):
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Iteration", fontsize=13, fontweight="bold")
    ax.set_ylabel("Loss", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.35, linestyle="--")


def plot_row(axes, history, row_label):
    axes[0].semilogy(history["total"], label="Total Loss", linewidth=2.0)
    style_axis(axes[0], f"{row_label} Total Loss")
    axes[0].legend(fontsize=11)

    axes[1].semilogy(history["pde_0"], label="PDE Real", linewidth=2.0)
    axes[1].semilogy(history["pde_1"], label="PDE Imag", linewidth=2.0)
    style_axis(axes[1], f"{row_label} PDE Losses")
    axes[1].legend(fontsize=11)

    axes[2].semilogy(history["data_loss"], label="Data Loss", linewidth=2.0)
    style_axis(axes[2], f"{row_label} Data Losses")
    axes[2].legend(fontsize=11)


def main():
    results_010_dir = os.path.join(BASE_DIR, "results")
    if not os.path.exists(os.path.join(results_010_dir, "loss_history.npz")):
        raise FileNotFoundError(f"Missing 0-10 loss data: {results_010_dir}")

    results_030_dir = find_results_dir("0-30new")

    history_010 = load_history(os.path.join(results_010_dir, "loss_history.npz"))
    history_030 = load_history(os.path.join(results_030_dir, "loss_history.npz"))

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    plot_row(axes[0], history_010, "0-10 Case")
    plot_row(axes[1], history_030, "0-30 Case")

    fig.suptitle("Training Loss Summary for 0-10 and 0-30 Cases", fontsize=20, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.02,
        "Top row: training on 0-10 case. Bottom row: training on 0-30 case. All curves are drawn from saved raw loss arrays.",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0.02, 0.05, 1, 0.95])
    fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary figure to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
