#!/usr/bin/env python3
"""Training-curve, gradient-step, and GPU-compute audit from saved stdout logs.

Parses NetworkInterface training logs (saved via `| tee logs/<run>.log` with
`/usr/bin/time -f "ELAPSED=%E"`) to extract:
  - Per-epoch validation loss & Macro-F1 trajectories
  - Exact cumulative gradient steps & epochs trained per fold/run
  - Best checkpoint epoch, step, val_loss, and Macro-F1
  - Total wall-clock GPU hours (for Table 2 compute transparency & Ethics Statement)
  - Optional colorblind-safe publication plot comparing Control vs. Extended Control vs. Fine-Tuned
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VAL_RE = re.compile(
    r"\[(?P<lr>[0-9.eE+-]+),\s*(?P<pct>[0-9.]+)%\s*\((?P<step>\d+)/(?P<total>\d+)\)\]\s+"
    r"val_loss:\s*(?P<val_loss>[0-9.]+)\s+best_val_loss:\s*(?P<best_val_loss>[0-9.inf]+)"
    r"(?:.*?\(Macro-F1:\s*(?P<macro_f1>[0-9.]+)%\))?"
)
ELAPSED_RE = re.compile(r"ELAPSED=(?:(?P<h>\d+):)?(?P<m>\d+):(?P<s>[0-9.]+)")


def _parse_elapsed_seconds(text: str) -> float | None:
    matches = list(ELAPSED_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    h = float(m.group("h") or 0.0)
    mins = float(m.group("m"))
    secs = float(m.group("s"))
    return h * 3600.0 + mins * 60.0 + secs


def parse_training_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    points: list[dict[str, Any]] = []
    cum_steps_offset = 0
    prev_lr: str | None = None
    prev_step = 0

    for line in text.splitlines():
        m = VAL_RE.search(line)
        if not m:
            continue
        lr_str = m.group("lr")
        step = int(m.group("step"))
        if prev_lr is not None and (lr_str != prev_lr or step < prev_step):
            cum_steps_offset += prev_step
        cum_step = cum_steps_offset + step
        prev_lr = lr_str
        prev_step = step

        pt = {
            "epoch_idx": len(points) + 1,
            "lr": float(lr_str),
            "phase_step": step,
            "cum_step": cum_step,
            "val_loss": float(m.group("val_loss")),
            "macro_f1": float(m.group("macro_f1")) if m.group("macro_f1") is not None else None,
        }
        points.append(pt)

    elapsed_s = _parse_elapsed_seconds(text)
    best_pt = min(points, key=lambda p: p["val_loss"]) if points else None
    total_steps = points[-1]["cum_step"] if points else 0

    return {
        "log_path": str(path),
        "epochs_logged": len(points),
        "total_steps": total_steps,
        "elapsed_seconds": elapsed_s,
        "elapsed_hours": (elapsed_s / 3600.0) if elapsed_s is not None else None,
        "best_epoch": best_pt["epoch_idx"] if best_pt else None,
        "best_cum_step": best_pt["cum_step"] if best_pt else None,
        "best_val_loss": best_pt["val_loss"] if best_pt else None,
        "best_macro_f1": best_pt["macro_f1"] if best_pt else None,
        "points": points,
    }


def _summarize_group(label: str, paths: list[Path]) -> dict[str, Any]:
    runs = [parse_training_log(p) for p in paths]
    tot_steps = sum(r["total_steps"] for r in runs)
    tot_epochs = sum(r["epochs_logged"] for r in runs)
    secs = [r["elapsed_seconds"] for r in runs if r["elapsed_seconds"] is not None]
    tot_hours = (sum(secs) / 3600.0) if secs else None
    best_losses = [r["best_val_loss"] for r in runs if r["best_val_loss"] is not None]
    best_f1s = [r["best_macro_f1"] for r in runs if r["best_macro_f1"] is not None]
    return {
        "label": label,
        "n_runs": len(runs),
        "total_epochs": tot_epochs,
        "total_steps": tot_steps,
        "total_gpu_hours": tot_hours,
        "mean_best_val_loss": float(np.mean(best_losses)) if best_losses else None,
        "mean_best_macro_f1": float(np.mean(best_f1s)) if best_f1s else None,
        "runs": runs,
    }


def _plot_curves(groups: dict[str, dict[str, Any]], out_plot: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for style in ("petroff10", "tableau-colorblind10"):
        if style in plt.style.available:
            plt.style.use(style)
            break

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for gname, g in groups.items():
        if not g["runs"]:
            continue
        # Plot Fold 0 (or first run) trajectory on cumulative gradient steps
        pts = g["runs"][0]["points"]
        if not pts:
            continue
        xs = [p["cum_step"] for p in pts]
        vl = [p["val_loss"] for p in pts]
        ax1.plot(xs, vl, marker="o", markersize=3, linewidth=1.8, label=gname)
        f1s = [p["macro_f1"] for p in pts]
        if any(v is not None for v in f1s):
            ax2.plot(xs, [v if v is not None else np.nan for v in f1s], marker="o", markersize=3, linewidth=1.8, label=gname)

    ax1.set_title("Validation Loss vs. Gradient Steps (Fold 0)")
    ax1.set_xlabel("Cumulative Real-Domain Gradient Steps")
    ax1.set_ylabel("Validation NLL Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Validation Macro-F1 vs. Gradient Steps (Fold 0)")
    ax2.set_xlabel("Cumulative Real-Domain Gradient Steps")
    ax2.set_ylabel("Validation Macro-F1 (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=200)
    plt.close(fig)


def run_curve_audit(
    *,
    pretrain_logs: list[Path] | None = None,
    ctrl_logs: list[Path] | None = None,
    extended_ctrl_logs: list[Path] | None = None,
    ft_logs: list[Path] | None = None,
    out_report: Path | None = None,
    out_json: Path | None = None,
    out_plot: Path | None = None,
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for label, plist in [
        ("Stage 1 Pretrain", pretrain_logs or []),
        ("Real Control (0.5,10)", ctrl_logs or []),
        ("Real Control Extended (F0)", extended_ctrl_logs or []),
        ("Stage 2 Fine-Tuned (0.5,10)", ft_logs or []),
    ]:
        if plist:
            groups[label] = _summarize_group(label, plist)

    lines = [
        "=== Training Curve & Compute Transparency Audit ===",
        f"{'Group':<30} {'Runs':>4} {'Epochs':>7} {'Grad Steps':>11} {'GPU Hrs':>9} {'Best ValLoss':>13} {'Best Macro-F1':>14}",
        "-" * 94,
    ]
    for label, g in groups.items():
        hrs = f"{g['total_gpu_hours']:.2f}h" if g["total_gpu_hours"] is not None else "n/a"
        vl = f"{g['mean_best_val_loss']:.4f}" if g["mean_best_val_loss"] is not None else "n/a"
        f1 = f"{g['mean_best_macro_f1']:.2f}%" if g["mean_best_macro_f1"] is not None else "n/a"
        lines.append(
            f"{label:<30} {g['n_runs']:>4} {g['total_epochs']:>7} {g['total_steps']:>11,} {hrs:>9} {vl:>13} {f1:>14}"
        )

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(report_text, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    if out_plot is not None and groups:
        _plot_curves(groups, out_plot)
        print(f"Saved training curve plot -> {out_plot}")

    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain_logs", nargs="*", default=[], help="Stage 1 pretraining log file(s)")
    parser.add_argument("--ctrl_logs", nargs="*", default=[], help="5-fold Real Control log file(s)")
    parser.add_argument("--extended_ctrl_logs", nargs="*", default=[], help="Extended-epoch Fold-0 Control log file(s)")
    parser.add_argument("--ft_logs", nargs="*", default=[], help="5-fold Stage 2 Fine-Tuning log file(s)")
    parser.add_argument("--out_report", default=None, help="Output text report path")
    parser.add_argument("--out_json", default=None, help="Output JSON path")
    parser.add_argument("--out_plot", default=None, help="Optional Matplotlib PDF/PNG training curve figure")
    args = parser.parse_args()

    run_curve_audit(
        pretrain_logs=[Path(p) for p in args.pretrain_logs],
        ctrl_logs=[Path(p) for p in args.ctrl_logs],
        extended_ctrl_logs=[Path(p) for p in args.extended_ctrl_logs],
        ft_logs=[Path(p) for p in args.ft_logs],
        out_report=Path(args.out_report) if args.out_report else None,
        out_json=Path(args.out_json) if args.out_json else None,
        out_plot=Path(args.out_plot) if args.out_plot else None,
    )


if __name__ == "__main__":
    main()
