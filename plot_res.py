from pathlib import Path
from typing import Sequence, Union

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

PathLike = Union[str, Path]


def plot_single_sample(
    ax: plt.Axes,
    orig: np.ndarray,
    pred: np.ndarray,
    title: str,
    warmup_len: int = 0,
    step: float = 1.0,
) -> None:
    total_len = len(orig)
    stride = max(1, int(round(1 / step)))

    if warmup_len > 0:
        y_warmup = orig[:warmup_len:stride]
        x_warmup = np.arange(len(y_warmup)) * stride
        ax.plot(x_warmup, y_warmup, color='gray', linestyle='-',
                linewidth=1, label='True (Warmup)')

    if warmup_len < total_len:
        y_orig = orig[warmup_len:total_len:stride]
        y_pred = pred[warmup_len:total_len:stride]
        x = warmup_len + np.arange(len(y_orig)) * stride

        ax.plot(x, y_orig, color='red', linewidth=1.5, label='True (Pred)')
        ax.plot(x, y_pred, color='blue', linewidth=1.5, label='Pred')

    ax.axvline(warmup_len, color='green', linestyle='dashed',
               linewidth=1.5, label='Warmup End')

    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)


def save_plot_experiment(
    prediction_series: Sequence[np.ndarray],
    original_series: Sequence[np.ndarray],
    metric: Sequence[float],
    id_experiment: Union[int, str],
    plot_dir: PathLike,
    number_samples_best: int,
    number_samples_worst: int,
    warmup_len: int = 0,
    step: float = 1.0,
) -> None:
    num_plots = number_samples_best + number_samples_worst
    if num_plots == 0:
        return

    fig, axes = plt.subplots(num_plots, 1,
                             figsize=(10, num_plots * 3),
                             constrained_layout=True)
    if num_plots == 1:
        axes = [axes]

    for m in range(num_plots):
        if m < number_samples_best:
            title = f'Best sample {m} (Metric = {metric[m]:.4f})'
        else:
            title = f'Worst sample {m - number_samples_best} (Metric = {metric[m]:.4f})'

        plot_single_sample(
            axes[m],
            orig=original_series[m],
            pred=prediction_series[m],
            title=title,
            warmup_len=warmup_len,
            step=step,
        )

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / f'exp_{id_experiment}.png', dpi=150)
    plt.close(fig)


def plot_new_best(
    plot_best: dict,
    best_plot_dir: PathLike,
    id_exp: Union[int, str],
    warmup_len: int = 0,
    step: float = 1.0,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 14), constrained_layout=True)
    ax_ts, ax_pdf, ax_psd = axes

    x_pred = plot_best["pred_print"]
    x_true = plot_best["true_print"]
    metric_print = plot_best["metric_print"]
    p_true, p_pred = plot_best["p_res"]
    w1 = plot_best["W1"]
    psd_err = plot_best["PSD_log"]

    plot_single_sample(
        ax_ts,
        orig=x_true,
        pred=x_pred,
        title=f'Best Experiment: Prediction vs True. Metric = {metric_print:.4f}',
        warmup_len=warmup_len,
        step=step,
    )

    v_min = min(np.min(x_true), np.min(x_pred))
    v_max = max(np.max(x_true), np.max(x_pred))
    x_grid = np.linspace(v_min, v_max, 400)

    ax_pdf.hist(x_true, bins=60, density=True, alpha=0.3,
                color='gray', label='True Hist')
    ax_pdf.hist(x_pred, bins=60, density=True, alpha=0.3,
                color='tab:orange', label='Pred Hist')

    if np.std(x_true) > 1e-6:
        ax_pdf.plot(x_grid, gaussian_kde(x_true)(x_grid),
                    'k-', lw=2, label='True KDE')
    if np.std(x_pred) > 1e-6:
        ax_pdf.plot(x_grid, gaussian_kde(x_pred)(x_grid),
                    'r--', lw=2, label='Pred KDE')

    ax_pdf.set_title(f'Probability Density Function (W1 = {w1:.4f})')
    ax_pdf.set_xlabel('x')
    ax_pdf.set_ylabel('Density')
    ax_pdf.legend(loc='upper right')
    ax_pdf.grid(alpha=0.3)

    eps = 1e-12
    freqs = np.linspace(0, 5.0, len(p_true))

    ax_psd.semilogy(freqs, p_true + eps, 'k-', lw=2, label='True PSD')
    ax_psd.semilogy(freqs, p_pred + eps, 'r--', lw=2, label='Pred PSD')
    ax_psd.set_title(f'Power Spectral Density (Log-PSD Error = {psd_err:.4f})')
    ax_psd.set_xlabel('Frequency (Hz)')
    ax_psd.set_ylabel('PSD (log scale)')
    ax_psd.legend(loc='upper right')
    ax_psd.grid(True, which='both', alpha=0.3)

    best_plot_dir = Path(best_plot_dir)
    best_plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(best_plot_dir / f'best_exp_{id_exp}.png', dpi=150)
    plt.close(fig)