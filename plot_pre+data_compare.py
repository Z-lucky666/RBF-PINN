import ast
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "comparison_multi_aoa")


def load_prediction_data(filename):
    """Load predicted scattered-field data from saved txt."""
    data = np.loadtxt(filename, comments="#")
    x = data[:, 0]
    y = data[:, 1]
    real_scattered = data[:, 2]
    imag_scattered = data[:, 3]
    return x, y, real_scattered, imag_scattered


def load_numerical_data(filename):
    """Load COMSOL total-field data."""
    data = np.loadtxt(filename, skiprows=9)
    x = data[:, 0]
    y = data[:, 1]
    real_total = data[:, 2]
    imag_total = data[:, 3]
    return x, y, real_total, imag_total


def extract_polygon_vertices(filename):
    """Extract polygon vertices from prediction txt header."""
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#   vertices="):
                continue
            vertices_str = line.split("vertices=", 1)[1].strip()
            return np.array(ast.literal_eval(vertices_str), dtype=float)
    raise ValueError(f"Cannot find polygon vertices in {filename}")


def incident_field(x, y, k0=5):
    """Compute incident plane wave used by the current solver."""
    del y
    phase = k0 * x
    real_inc = np.cos(phase)
    imag_inc = np.sin(phase)
    return real_inc, imag_inc


def build_cases(results_dir, numerical_data_dir, numerical_filename_builder):
    """Discover current prediction cases from results and match COMSOL files."""
    pred_paths = sorted(glob.glob(os.path.join(results_dir, "prediction_data_pitch*deg.txt")))
    cases = []
    for pred_path in pred_paths:
        basename = os.path.basename(pred_path)
        match = re.search(r"pitch(\d{2})deg", basename)
        if not match:
            continue
        deg_str = match.group(1)
        aoa_deg = float(int(deg_str))
        num_path = os.path.join(numerical_data_dir, numerical_filename_builder(deg_str))
        if not os.path.exists(num_path):
            print(f"Skip AoA {aoa_deg:.0f} deg: numerical file not found: {num_path}")
            continue
        cases.append(
            {
                "tag": f"pitch{deg_str}deg",
                "title": f"AoA {aoa_deg:.0f} deg",
                "aoa_deg": aoa_deg,
                "pred": pred_path,
                "num": num_path,
            }
        )
    return cases


def run_comparison(pred_file, num_file, output_file, case_title, aoa_deg):
    print(f"\n[{case_title}] Loading prediction data...")
    x_pred, y_pred, real_sca_pred, imag_sca_pred = load_prediction_data(pred_file)

    print(f"[{case_title}] Loading numerical data...")
    x_num, y_num, real_total_num, imag_total_num = load_numerical_data(num_file)

    real_inc_pred, imag_inc_pred = incident_field(x_pred, y_pred, k0=5)
    real_total_pred = real_sca_pred + real_inc_pred
    imag_total_pred = imag_sca_pred + imag_inc_pred

    e_pred = np.sqrt(real_total_pred ** 2 + imag_total_pred ** 2)
    e_num = np.sqrt(real_total_num ** 2 + imag_total_num ** 2)

    x_min = max(x_pred.min(), x_num.min())
    x_max = min(x_pred.max(), x_num.max())
    y_min = max(y_pred.min(), y_num.min())
    y_max = min(y_pred.max(), y_num.max())

    nx, ny = 200, 100
    xi = np.linspace(x_min, x_max, nx)
    yi = np.linspace(y_min, y_max, ny)
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    print(f"[{case_title}] Interpolating prediction data...")
    e_pred_interp = griddata((x_pred, y_pred), e_pred, (xi_grid, yi_grid), method="cubic")

    print(f"[{case_title}] Interpolating numerical data...")
    e_num_interp = griddata((x_num, y_num), e_num, (xi_grid, yi_grid), method="cubic")

    polygon_vertices = extract_polygon_vertices(pred_file)
    polygon_path = Path(polygon_vertices)
    points = np.column_stack((xi_grid.flatten(), yi_grid.flatten()))
    inside_mask = polygon_path.contains_points(points).reshape(xi_grid.shape)
    e_pred_interp[inside_mask] = np.nan
    e_num_interp[inside_mask] = np.nan

    e_error = np.abs(e_pred_interp - e_num_interp)
    valid_mask = ~(np.isnan(e_pred_interp) | np.isnan(e_num_interp))
    l2_error = np.sqrt(np.sum(e_error[valid_mask] ** 2)) / np.sqrt(np.sum(e_num_interp[valid_mask] ** 2))
    l2_error_percent = l2_error * 100
    print(f"[{case_title}] Relative L2 error: {l2_error_percent:.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    im1 = axes[0].contourf(xi_grid, yi_grid, e_pred_interp, levels=50, cmap="jet")
    axes[0].set_xlabel("x", fontsize=12)
    axes[0].set_ylabel("y", fontsize=12)
    axes[0].set_aspect("equal")
    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.1)
    cbar1 = plt.colorbar(im1, cax=cax1)
    cbar1.set_label("|E|", fontsize=11)
    axes[0].text(
        0.5,
        -0.35,
        "(a) Predicted Solution (PINN)",
        transform=axes[0].transAxes,
        ha="center",
        fontsize=13,
        fontweight="bold",
    )

    im2 = axes[1].contourf(xi_grid, yi_grid, e_num_interp, levels=50, cmap="jet")
    axes[1].set_xlabel("x", fontsize=12)
    axes[1].set_ylabel("y", fontsize=12)
    axes[1].set_aspect("equal")
    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.1)
    cbar2 = plt.colorbar(im2, cax=cax2)
    cbar2.set_label("|E|", fontsize=11)
    axes[1].text(
        0.5,
        -0.35,
        "(b) Numerical Solution (COMSOL)",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=13,
        fontweight="bold",
    )

    im3 = axes[2].contourf(xi_grid, yi_grid, e_error, levels=50, cmap="hot")
    axes[2].set_xlabel("x", fontsize=12)
    axes[2].set_ylabel("y", fontsize=12)
    axes[2].set_aspect("equal")
    divider3 = make_axes_locatable(axes[2])
    cax3 = divider3.append_axes("right", size="5%", pad=0.1)
    cbar3 = plt.colorbar(im3, cax=cax3)
    cbar3.set_label("|E| Error", fontsize=11)
    axes[2].text(
        0.5,
        -0.35,
        "(c) Absolute Error",
        transform=axes[2].transAxes,
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    axes[2].text(
        0.05,
        0.95,
        f"Relative L2 Error: {l2_error_percent:.2f}%",
        transform=axes[2].transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    axes[2].text(
        0.05,
        0.84,
        f"AoA: {aoa_deg:.1f} deg",
        transform=axes[2].transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y_top = max(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y1 for ax in axes)
    fig.suptitle(
        f"Electric Field Comparison (AoA={aoa_deg:.1f} deg)",
        fontsize=16,
        fontweight="bold",
        y=min(0.98, y_top + 0.05),
    )
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[{case_title}] Saved figure to {output_file}")


def generate_all_comparisons(
    results_dir=RESULTS_DIR,
    numerical_data_dir=None,
    numerical_filename_builder=None,
    output_dir=None,
):
    """Generate comparison figures for all discovered prediction cases."""
    if numerical_data_dir is None:
        numerical_data_dir = os.path.join(BASE_DIR, "0-10机翼comsol")
    if numerical_filename_builder is None:
        numerical_filename_builder = lambda deg_str: f"n0009sm-{deg_str}_transformed_code.txt"
    if output_dir is None:
        output_dir = os.path.join(results_dir, "comparison_multi_aoa")

    os.makedirs(output_dir, exist_ok=True)
    cases = build_cases(results_dir, numerical_data_dir, numerical_filename_builder)
    print("Discovered cases:", [case["tag"] for case in cases])

    for case in cases:
        output_path = os.path.join(output_dir, f"electric_field_comparison_{case['tag']}.png")
        run_comparison(case["pred"], case["num"], output_path, case["title"], case["aoa_deg"])


if __name__ == "__main__":
    generate_all_comparisons()
