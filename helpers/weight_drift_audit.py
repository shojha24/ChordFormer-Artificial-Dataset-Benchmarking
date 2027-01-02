#!/usr/bin/env python3
"""Representation retention & layer/head weight-drift audit (Stage 1 -> Stage 2).

Computes cosine similarity and relative L2 drift (||w_ft - w_pre||_2 / ||w_pre||_2)
between a Stage 1 synthetic pretrained checkpoint and Stage 2 fine-tuned fold
checkpoints across Conformer layers L0..L3 and all 6 structural output heads.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Exact 124-logit output_layer slices for triad_limit=8 (matches confor_head16.py)
HEAD_SLICES: list[tuple[str, slice]] = [
    ("Head 0 (R/T, 97)", slice(0, 97)),
    ("Head 1 (Bass, 13)", slice(97, 110)),
    ("Head 2 (7th, 4)", slice(110, 114)),
    ("Head 3 (9th, 4)", slice(114, 118)),
    ("Head 4 (11th, 3)", slice(118, 121)),
    ("Head 5 (13th, 3)", slice(121, 124)),
]


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    return {k: v.detach().float() for k, v in sd.items() if isinstance(v, torch.Tensor)}


def _drift_stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    va = a.reshape(-1)
    vb = b.reshape(-1)
    norm_a = float(torch.linalg.norm(va).item())
    norm_b = float(torch.linalg.norm(vb).item())
    diff_norm = float(torch.linalg.norm(vb - va).item())
    rel_l2 = diff_norm / max(1e-12, norm_a)
    cos = float(torch.dot(va, vb).item() / max(1e-12, norm_a * norm_b))
    return cos, rel_l2


def compute_fold_drift(pre_sd: dict[str, torch.Tensor], ft_sd: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[str]] = {
        "Conformer L0": [],
        "Conformer L1": [],
        "Conformer L2": [],
        "Conformer L3": [],
        "Output Layer (All)": [],
        "Full Backbone (L0-L3)": [],
    }
    for k in sorted(pre_sd.keys()):
        if k not in ft_sd or pre_sd[k].shape != ft_sd[k].shape:
            continue
        if k.startswith("chordfor.conformer_layers.0."):
            groups["Conformer L0"].append(k)
            groups["Full Backbone (L0-L3)"].append(k)
        elif k.startswith("chordfor.conformer_layers.1."):
            groups["Conformer L1"].append(k)
            groups["Full Backbone (L0-L3)"].append(k)
        elif k.startswith("chordfor.conformer_layers.2."):
            groups["Conformer L2"].append(k)
            groups["Full Backbone (L0-L3)"].append(k)
        elif k.startswith("chordfor.conformer_layers.3."):
            groups["Conformer L3"].append(k)
            groups["Full Backbone (L0-L3)"].append(k)
        elif k.startswith("chordfor.output_layer."):
            groups["Output Layer (All)"].append(k)

    results: dict[str, dict[str, float]] = {}
    for gname, keys in groups.items():
        if not keys:
            continue
        va = torch.cat([pre_sd[k].reshape(-1) for k in keys])
        vb = torch.cat([ft_sd[k].reshape(-1) for k in keys])
        cos, rel_l2 = _drift_stats(va, vb)
        results[gname] = {"cosine_sim": cos, "rel_l2_drift": rel_l2}

    w_key = "chordfor.output_layer.weight"
    b_key = "chordfor.output_layer.bias"
    if w_key in pre_sd and w_key in ft_sd:
        for hname, sl in HEAD_SLICES:
            parts_a = [pre_sd[w_key][sl].reshape(-1)]
            parts_b = [ft_sd[w_key][sl].reshape(-1)]
            if b_key in pre_sd and b_key in ft_sd:
                parts_a.append(pre_sd[b_key][sl].reshape(-1))
                parts_b.append(ft_sd[b_key][sl].reshape(-1))
            cos, rel_l2 = _drift_stats(torch.cat(parts_a), torch.cat(parts_b))
            results[hname] = {"cosine_sim": cos, "rel_l2_drift": rel_l2}

    return results


def run_weight_drift(
    pretrained_path: Path,
    ft_pattern: str,
    *,
    folds: list[int] | None = None,
    out_report: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    if not pretrained_path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_path}")
    pre_sd = _load_state_dict(pretrained_path)

    if "%d" in ft_pattern:
        fold_ids = folds if folds is not None else [0, 1, 2, 3, 4]
        ft_paths = [Path(ft_pattern % f) for f in fold_ids]
    else:
        ft_paths = [Path(ft_pattern)]

    per_fold = []
    for p in ft_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Fine-tuned checkpoint not found: {p}")
        per_fold.append({"path": str(p), "drift": compute_fold_drift(pre_sd, _load_state_dict(p))})

    keys = list(per_fold[0]["drift"].keys())
    agg: dict[str, dict[str, float]] = {}
    lines = [
        f"=== Stage 1 -> Stage 2 Weight-Drift Audit ({len(per_fold)} checkpoint(s)) ===",
        f"Pretrained : {pretrained_path}",
        f"Fine-Tuned : {ft_pattern}",
        "",
        f"{'Module / Head':<26} {'Cosine Sim (mean +/- std)':>26} {'Rel L2 Drift (mean +/- std)':>28}",
        "-" * 84,
    ]
    for k in keys:
        c_vals = np.array([pf["drift"][k]["cosine_sim"] for pf in per_fold], dtype=np.float64)
        l_vals = np.array([pf["drift"][k]["rel_l2_drift"] for pf in per_fold], dtype=np.float64)
        agg[k] = {
            "cosine_mean": float(c_vals.mean()),
            "cosine_std": float(c_vals.std()),
            "rel_l2_mean": float(l_vals.mean()),
            "rel_l2_std": float(l_vals.std()),
        }
        lines.append(
            f"{k:<26} {c_vals.mean():10.4f} +/- {c_vals.std():.4f}      "
            f"{100*l_vals.mean():8.2f}% +/- {100*l_vals.std():.2f}%"
        )

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    payload = {
        "pretrained_path": str(pretrained_path),
        "ft_pattern": ft_pattern,
        "aggregate": agg,
        "per_fold": per_fold,
    }
    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(report_text, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_path", required=True, help="Stage 1 pretrained .sdict path")
    parser.add_argument("--ft_pattern", required=True, help="Stage 2 fine-tuned .sdict path or pattern with %%d")
    parser.add_argument("--out_report", default=None, help="Optional text report output path")
    parser.add_argument("--out_json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    run_weight_drift(
        Path(args.pretrained_path),
        args.ft_pattern,
        out_report=Path(args.out_report) if args.out_report else None,
        out_json=Path(args.out_json) if args.out_json else None,
    )


if __name__ == "__main__":
    main()
