#!/usr/bin/env python3
"""Build behavior-compatible tables, summaries, and figures from LLM results.

Raw inputs default to local file path removed for patient privacy. Derived outputs are
written to local file path removed for patient privacy, leaving prompts and raw model responses unchanged.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LLM_DIR = Path("local file path removed for patient privacy")
DEFAULT_INPUT_DIR = Path("local file path removed for patient privacy")
DEFAULT_OUTPUT_DIR = Path("local file path removed for patient privacy")
TRIAL_ORDER = ["trial1", "trial2"]
PREFERRED_CONDITION_ORDER = ["direct", "color"]
FIGURE_STATS: list[dict] = []


def _safe_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze local Ollama polyphonic-character experiment results."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def as_int(value: str) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def as_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_raw(input_dir: Path) -> list[dict[str, str]]:
    paths = sorted(input_dir.glob("polyphonic_trials_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No polyphonic_trials_*.csv files in {input_dir}")
    rows: list[dict[str, str]] = []
    required = {
        "model", "stimulus_index", "character", "condition", "run", "seed",
        "first_reading", "second_reading", "first_match", "second_match",
        "first_valid", "second_valid", "turn1_latency_s", "turn2_latency_s",
    }
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
            for row_number, row in enumerate(reader, start=2):
                row["source_file"] = path.name
                row["source_row"] = str(row_number)
                rows.append(row)
    return rows


def response_status(reading: str, valid: bool) -> str:
    if not reading.strip():
        return "no_response"
    return "valid" if valid else "invalid"


def build_tables(raw_rows: Iterable[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    trial_rows: list[dict] = []
    pair_rows: list[dict] = []
    for raw in raw_rows:
        pair_id = (
            f"{Path(raw['source_file']).stem}_{raw['model']}_"
            f"{raw['condition']}_{as_int(raw['stimulus_index']):03d}_"
            f"run{as_int(raw['run']):03d}"
        )
        readings = [raw.get("first_reading", ""), raw.get("second_reading", "")]
        matches = [as_int(raw.get("first_match", "")), as_int(raw.get("second_match", ""))]
        valid = [as_bool(raw.get("first_valid", "")), as_bool(raw.get("second_valid", ""))]
        latencies = [
            as_float(raw.get("turn1_latency_s", "")),
            as_float(raw.get("turn2_latency_s", "")),
        ]
        eval_counts = [
            as_int(raw.get("turn1_eval_count", "")),
            as_int(raw.get("turn2_eval_count", "")),
        ]

        for index in range(2):
            status = response_status(readings[index], valid[index])
            trial_rows.append(
                {
                    "model": raw["model"],
                    "pair_id": pair_id,
                    "source_file": raw["source_file"],
                    "stimulus_index": as_int(raw["stimulus_index"]),
                    "char": raw["character"],
                    "condition": raw["condition"],
                    "run": as_int(raw["run"]),
                    "seed": as_int(raw.get(f"turn{index + 1}_batch_seed", raw["seed"])),
                    "backend": raw.get("backend", "ollama"),
                    "representation_trial_id": raw.get("trial_id", ""),
                    "context_id": raw.get(f"turn{index + 1}_context_id", ""),
                    "arrays_file": raw.get(f"turn{index + 1}_arrays_file", ""),
                    "seed_unit": "batch" if raw.get("backend") == "transformers_bfloat16" else "trial",
                    "latency_semantics": "amortized_batch_generation" if raw.get("backend") == "transformers_bfloat16" else "request_wall_time",
                    "temperature": as_float(raw.get("temperature", "")),
                    "trial": f"trial{index + 1}",
                    "trial_num": index + 1,
                    "response_pinyin": readings[index],
                    "response_status": status,
                    "freq_rank_numeric": matches[index],
                    "is_valid_pronunciation": int(status == "valid"),
                    "is_invalid_pronunciation": int(status == "invalid"),
                    "is_no_response": int(status == "no_response"),
                    "is_dominant_pronunciation": int(matches[index] == 1),
                    "is_nondominant_pronunciation": int(matches[index] >= 2),
                    "production_success": int(bool(readings[index].strip())),
                    "trial_level_success": int(status == "valid"),
                    "response_latency": latencies[index],
                    "eval_count": eval_counts[index],
                }
            )

        both_valid = valid[0] and valid[1]
        repeated = bool(readings[0] and readings[0] == readings[1])
        pair_success = both_valid and not repeated
        trial2_status = response_status(readings[1], valid[1])
        if pair_success:
            pair_outcome = "switch_success"
        elif valid[1] and repeated:
            pair_outcome = "repetition_error"
        elif trial2_status == "invalid":
            pair_outcome = "trial2_invalid"
        elif trial2_status == "no_response":
            pair_outcome = "trial2_no_response"
        else:
            pair_outcome = "switch_failure_other"
        pair_rows.append(
            {
                "model": raw["model"],
                "pair_id": pair_id,
                "source_file": raw["source_file"],
                "stimulus_index": as_int(raw["stimulus_index"]),
                "char": raw["character"],
                "condition": raw["condition"],
                "run": as_int(raw["run"]),
                "seed": as_int(raw["seed"]),
                "accepted_readings": raw.get("accepted_readings", ""),
                "trial1_response_pinyin": readings[0],
                "trial2_response_pinyin": readings[1],
                "trial1_freq_rank": matches[0],
                "trial2_freq_rank": matches[1],
                "trial1_valid": int(valid[0]),
                "trial2_valid": int(valid[1]),
                "same_pinyin_repeat": int(repeated),
                "different_valid_response": int(pair_success),
                "pair_success": int(pair_success),
                "trial2_repetition_error": int(valid[1] and repeated),
                "trial2_switch_failure": int(not pair_success),
                "pair_outcome_type": pair_outcome,
                "rank_transition_type": (
                    f"rank{matches[0]}_to_rank{matches[1]}"
                    if matches[0] and matches[1] else "missing_rank"
                ),
                "trial1_latency": latencies[0],
                "trial2_latency": latencies[1],
                "latency_difference": (
                    latencies[1] - latencies[0]
                    if latencies[0] is not None and latencies[1] is not None else None
                ),
                "unordered_pair_correct": int(as_bool(raw.get("unordered_pair_correct", ""))),
            }
        )
    return trial_rows, pair_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_binary(rows: list[dict], groups: list[str], values: list[str]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row[group] for group in groups)].append(row)
    output: list[dict] = []
    for key, members in sorted(buckets.items(), key=lambda item: str(item[0])):
        result = dict(zip(groups, key))
        result["n_total"] = len(members)
        for value in values:
            count = sum(int(row[value]) for row in members)
            result[f"{value}_n"] = count
            result[f"{value}_rate"] = count / len(members)
        output.append(result)
    return output


def summarize_timing(trials: list[dict]) -> list[dict]:
    buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in trials:
        latency = row["response_latency"]
        if latency is not None:
            buckets[(row["model"], row["condition"], row["trial"])].append(latency)
    return [
        {
            "model": model,
            "condition": condition,
            "trial": trial,
            "n": len(values),
            "mean_latency_s": statistics.fmean(values),
            "median_latency_s": statistics.median(values),
        }
        for (model, condition, trial), values in sorted(buckets.items())
    ]


def summarize_condition_pairs(pairs: list[dict]) -> list[dict]:
    """Direct/color descriptives and paired differences for matched runs."""
    summary = summarize_binary(
        pairs, ["model", "condition"],
        ["pair_success", "trial2_repetition_error", "trial2_switch_failure"],
    )
    matched: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in pairs:
        key = (row["source_file"], row["model"], row["stimulus_index"], row["run"], row["seed"])
        matched[key][row["condition"]] = row
    differences = [
        values["color"]["pair_success"] - values["direct"]["pair_success"]
        for values in matched.values() if {"direct", "color"} <= values.keys()
    ]
    if differences:
        summary.append(
            {
                "model": "ALL_MATCHED",
                "condition": "color_minus_direct",
                "n_total": len(differences),
                "pair_success_n": "",
                "pair_success_rate": statistics.fmean(differences),
                "trial2_repetition_error_n": "",
                "trial2_repetition_error_rate": "",
                "trial2_switch_failure_n": "",
                "trial2_switch_failure_rate": "",
            }
        )
    return summary


def _condition_order(values: pd.Series) -> list[str]:
    present = [str(value) for value in values.dropna().unique()]
    preferred = [value for value in PREFERRED_CONDITION_ORDER if value in present]
    return preferred + sorted(set(present) - set(preferred))


def _save_fig(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _stars(p_value: float | None) -> str:
    if p_value is None or pd.isna(p_value):
        return "n.s."
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def _p_label(test_name: str, p_value: float | None, n: int | None = None) -> str:
    n_text = f", n={n}" if n is not None else ""
    if p_value is None or pd.isna(p_value):
        return f"{test_name}: p=NA{n_text}"
    return f"{test_name}: p={p_value:.3g} ({_stars(p_value)}){n_text}"


def _record_stat(
    figure: str,
    comparison: str,
    test_name: str,
    p_value: float | None,
    n: int | None,
) -> None:
    FIGURE_STATS.append(
        {
            "figure": figure,
            "comparison": comparison,
            "test": test_name,
            "n": n,
            "p_value": p_value,
            "significance": _stars(p_value),
        }
    )


def _wilcoxon_paired(x: pd.Series, y: pd.Series) -> tuple[float | None, int]:
    paired = pd.concat([x, y], axis=1).dropna()
    n = len(paired)
    if n < 2:
        return None, n
    if np.allclose(paired.iloc[:, 0], paired.iloc[:, 1]):
        return 1.0, n
    try:
        p_value = stats.wilcoxon(paired.iloc[:, 0], paired.iloc[:, 1]).pvalue
        return float(p_value), n
    except ValueError:
        return None, n


def _mannwhitney(x: pd.Series, y: pd.Series) -> tuple[float | None, int]:
    x = pd.Series(x).dropna()
    y = pd.Series(y).dropna()
    n = len(x) + len(y)
    if len(x) == 0 or len(y) == 0:
        return None, n
    try:
        p_value = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
        return float(p_value), n
    except ValueError:
        return None, n


def _kruskal(groups: list[pd.Series]) -> tuple[float | None, int]:
    clean = [pd.Series(group).dropna() for group in groups]
    clean = [group for group in clean if not group.empty]
    n = sum(len(group) for group in clean)
    if len(clean) < 2:
        return None, n
    try:
        return float(stats.kruskal(*clean).pvalue), n
    except ValueError:
        return None, n


def _annotate_p(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.5,
        0.98,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )


def _annotate_latency_cap(ax: plt.Axes) -> None:
    ax.text(
        0.99,
        0.02,
        "Display capped at 99.5th percentile",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="0.35",
    )


def _violin(
    ax: plt.Axes,
    data: list[pd.Series | np.ndarray | list],
    labels: list[str],
    positions: list[float] | None = None,
    widths: float = 0.7,
    color: str | list[str] = "0.78",
    max_scatter: int = 1200,
) -> None:
    positions = positions or list(range(1, len(data) + 1))
    clean = []
    for values in data:
        arr = np.asarray(pd.Series(values).dropna(), dtype=float)
        clean.append(arr[np.isfinite(arr)])
    # KDE is undefined for empty/singleton/constant groups. Show the observed
    # point/constant level without inventing a distribution or crashing.
    density_indices = [i for i, arr in enumerate(clean) if len(arr) > 1 and np.ptp(arr) > 0]
    if density_indices:
        parts = ax.violinplot(
            [clean[i] for i in density_indices],
            positions=[positions[i] for i in density_indices],
            widths=widths, showmeans=False, showmedians=True, showextrema=False,
        )
        body_colors = [color] * len(density_indices) if isinstance(color, str) else [color[i] for i in density_indices]
        for body, body_color in zip(parts["bodies"], body_colors):
            body.set_facecolor(body_color)
            body.set_edgecolor("0.25")
            body.set_alpha(0.8)
        if "cmedians" in parts:
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(1.4)
    for i, arr in enumerate(clean):
        if len(arr) and i not in density_indices:
            ax.hlines(arr[0], positions[i] - widths * 0.2, positions[i] + widths * 0.2, color="black")

    rng = np.random.default_rng(0)
    for pos, values in zip(positions, data):
        arr = np.asarray(pd.Series(values).dropna(), dtype=float)
        if len(arr) > max_scatter:
            arr = rng.choice(arr, size=max_scatter, replace=False)
        jitter = rng.normal(0, widths * 0.05, size=len(arr))
        ax.scatter(
            pos + jitter,
            arr,
            s=10,
            alpha=0.22,
            color="black",
            linewidths=0,
            rasterized=True,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)


def _condition_axes(conditions: list[str], width: float = 5.2) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(
        1,
        len(conditions),
        figsize=(width * len(conditions), 4.3),
        squeeze=False,
    )
    return fig, axes.ravel()


def _paired_run_trial_figure(
    trial_df: pd.DataFrame,
    output_dir: Path,
    value_col: str,
    filename: str,
    title: str,
    ylabel: str,
    filter_mask: pd.Series | None = None,
) -> None:
    data = trial_df.loc[filter_mask].copy() if filter_mask is not None else trial_df.copy()
    conditions = _condition_order(data["condition"])
    fig, axes = _condition_axes(conditions)
    for ax, condition in zip(axes, conditions):
        subset = data[data["condition"] == condition]
        pivot = (
            subset.groupby(["model", "run", "trial"])[value_col]
            .mean()
            .unstack("trial")
            .reindex(columns=TRIAL_ORDER)
        )
        p_value, n = _wilcoxon_paired(pivot["trial1"], pivot["trial2"])
        _record_stat(
            filename,
            f"{condition}: trial1 vs trial2 across runs",
            "Wilcoxon paired",
            p_value,
            n,
        )
        _violin(ax, [pivot["trial1"], pivot["trial2"]], ["Trial1", "Trial2"])
        for _, row in pivot.dropna().iterrows():
            ax.plot([1, 2], [row["trial1"], row["trial2"]], color="0.72", linewidth=0.5)
        ax.plot(
            [1, 2],
            [pivot["trial1"].mean(), pivot["trial2"].mean()],
            color="black",
            marker="o",
            linewidth=1.5,
        )
        ax.set_title(condition.capitalize())
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.08)
        _annotate_p(ax, _p_label("Wilcoxon", p_value, n))
    fig.suptitle(title, fontsize=12)
    _save_fig(fig, output_dir, filename)


def write_figures(trials: list[dict], pairs: list[dict], output_dir: Path) -> None:
    trial_df = pd.DataFrame(trials)
    pair_df = pd.DataFrame(pairs)
    conditions = _condition_order(trial_df["condition"])
    FIGURE_STATS.clear()

    # Fig 1A: response composition by trial, separated by prompt condition.
    statuses = [
        status
        for status in ["hesitation_only", "invalid", "noise", "no_response", "valid"]
        if status in set(trial_df["response_status"])
    ]
    status_colors = {
        "hesitation_only": "#1f77b4",
        "invalid": "#ff7f0e",
        "noise": "#2ca02c",
        "no_response": "#9467bd",
        "valid": "#d62728",
    }
    fig, axes = _condition_axes(conditions)
    for ax, condition in zip(axes, conditions):
        status = (
            pd.crosstab(
                trial_df.loc[trial_df["condition"] == condition, "trial"],
                trial_df.loc[trial_df["condition"] == condition, "response_status"],
                normalize="index",
            )
            .reindex(index=TRIAL_ORDER, columns=statuses, fill_value=0)
        )
        status.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[status_colors[value] for value in statuses],
        )
        ax.set_title(condition.capitalize())
        ax.set_xlabel("")
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1)
        ax.legend(title="Response status", fontsize=8)
    fig.suptitle("Response status by trial", fontsize=12)
    _save_fig(fig, output_dir, "fig1A_response_status_stacked_by_trial.png")

    # Fig 1B: run-level production success, the analogue of patient-level rates.
    _paired_run_trial_figure(
        trial_df,
        output_dir,
        "production_success",
        "fig1B_run_production_success_paired.png",
        "Run-level production success",
        "Production success rate",
    )

    # Fig 1C: latency uses matched trial1/trial2 pairs, as in the human analysis.
    fig, axes = _condition_axes(conditions)
    latency_max = float(trial_df["response_latency"].quantile(0.995))
    for ax, condition in zip(axes, conditions):
        subset = trial_df[
            (trial_df["condition"] == condition)
            & trial_df["response_latency"].notna()
            & trial_df["response_status"].isin(["valid", "invalid"])
        ]
        pivot = (
            subset.pivot_table(
                index="pair_id", columns="trial", values="response_latency", aggfunc="mean"
            )
            .reindex(columns=TRIAL_ORDER)
        )
        p_value, n = _wilcoxon_paired(pivot["trial1"], pivot["trial2"])
        _record_stat(
            "fig1C_response_latency_by_trial.png",
            f"{condition}: trial1 vs trial2 by pair_id",
            "Wilcoxon paired",
            p_value,
            n,
        )
        _violin(
            ax,
            [
                subset.loc[subset["trial"] == "trial1", "response_latency"],
                subset.loc[subset["trial"] == "trial2", "response_latency"],
            ],
            ["Trial1", "Trial2"],
        )
        ax.set_title(condition.capitalize())
        ax.set_ylabel("Latency (s)")
        ax.set_ylim(0, latency_max * 1.05)
        _annotate_p(ax, _p_label("Wilcoxon", p_value, n))
        _annotate_latency_cap(ax)
    fig.suptitle("Response latency by trial", fontsize=12)
    _save_fig(fig, output_dir, "fig1C_response_latency_by_trial.png")

    spoken_mask = trial_df["response_status"].isin(["valid", "invalid"])
    _paired_run_trial_figure(
        trial_df,
        output_dir,
        "is_valid_pronunciation",
        "fig2A_valid_pronunciation_rate_by_trial.png",
        "Valid pronunciation among produced responses",
        "Valid pronunciation rate",
        spoken_mask,
    )

    # Fig 2B: aggregate broad success rates.
    fig, axes = _condition_axes(conditions)
    for ax, condition in zip(axes, conditions):
        success = (
            trial_df[trial_df["condition"] == condition]
            .groupby("trial")["trial_level_success"]
            .mean()
            .reindex(TRIAL_ORDER)
        )
        success.plot(kind="bar", ax=ax, color="0.35")
        ax.set_title(condition.capitalize())
        ax.set_xlabel("")
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1.05)
    fig.suptitle("Broad trial-level success", fontsize=12)
    _save_fig(fig, output_dir, "fig2B_broad_trial_success_by_trial.png")

    _paired_run_trial_figure(
        trial_df,
        output_dir,
        "trial_level_success",
        "fig2C_run_trial_success_paired.png",
        "Run-level trial success",
        "Success rate",
    )

    # Fig 3A: pair outcome composition, shown as proportions for condition comparison.
    outcome_order = pair_df["pair_outcome_type"].value_counts().index.tolist()
    fig, axes = _condition_axes(conditions, width=6.0)
    for ax, condition in zip(axes, conditions):
        outcome_counts = (
            pair_df.loc[pair_df["condition"] == condition, "pair_outcome_type"]
            .value_counts()
            .reindex(outcome_order, fill_value=0)
        )
        outcome_counts.plot(kind="bar", ax=ax, color="0.35")
        ax.set_title(condition.capitalize())
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Pair outcome composition", fontsize=12)
    _save_fig(fig, output_dir, "fig3A_pair_outcome_composition.png")

    # Fig 3B: paired run-level pair success across prompt conditions.
    run_pair = (
        pair_df.groupby(["model", "run", "condition"])["pair_success"]
        .mean()
        .unstack("condition")
        .reindex(columns=conditions)
    )
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    _violin(
        ax,
        [run_pair[condition] for condition in conditions],
        [condition.capitalize() for condition in conditions],
        color="0.80",
    )
    if len(conditions) == 2:
        for _, row in run_pair.dropna().iterrows():
            ax.plot([1, 2], row.values, color="0.75", linewidth=0.5)
        p_value, n = _wilcoxon_paired(run_pair[conditions[0]], run_pair[conditions[1]])
        _record_stat(
            "fig3B_run_pair_success_rate.png",
            f"{conditions[0]} vs {conditions[1]} across runs",
            "Wilcoxon paired",
            p_value,
            n,
        )
        _annotate_p(ax, _p_label("Wilcoxon", p_value, n))
    ax.set_title("Run-level pair success rate")
    ax.set_ylabel("Pair success rate")
    ax.set_ylim(0, 1.08)
    _save_fig(fig, output_dir, "fig3B_run_pair_success_rate.png")

    # Fig 3C: trial2 latency by pair outcome.
    pair_timing = pair_df.dropna(subset=["trial2_latency"]).copy()
    fig, axes = _condition_axes(conditions, width=6.2)
    latency_max = float(pair_timing["trial2_latency"].quantile(0.995))
    for ax, condition in zip(axes, conditions):
        subset = pair_timing[pair_timing["condition"] == condition]
        categories = subset["pair_outcome_type"].value_counts().index.tolist()
        data = [
            subset.loc[subset["pair_outcome_type"] == category, "trial2_latency"]
            for category in categories
        ]
        kw_p, kw_n = _kruskal(data)
        mw_p, mw_n = _mannwhitney(
            subset.loc[subset["pair_success"] == 1, "trial2_latency"],
            subset.loc[subset["pair_success"] == 0, "trial2_latency"],
        )
        _record_stat(
            "fig3C_trial2_latency_by_pair_outcome.png",
            f"{condition}: all outcome groups",
            "Kruskal-Wallis",
            kw_p,
            kw_n,
        )
        _record_stat(
            "fig3C_trial2_latency_by_pair_outcome.png",
            f"{condition}: pair success vs failure",
            "Mann-Whitney U",
            mw_p,
            mw_n,
        )
        _violin(ax, data, categories, color="0.80")
        ax.set_title(condition.capitalize())
        ax.set_ylabel("Latency (s)")
        ax.set_ylim(0, latency_max * 1.05)
        ax.tick_params(axis="x", rotation=30)
        _annotate_p(
            ax,
            "\n".join(
                [
                    _p_label("Success vs failure, MWU", mw_p, mw_n),
                    _p_label("Outcome groups, Kruskal", kw_p, kw_n),
                ]
            ),
        )
        _annotate_latency_cap(ax)
    fig.suptitle("Trial2 latency by pair outcome", fontsize=12)
    _save_fig(fig, output_dir, "fig3C_trial2_latency_by_pair_outcome.png")

    # Fig 3D: success/failure counts by repeated run.
    fig, axes = _condition_axes(conditions, width=6.5)
    for ax, condition in zip(axes, conditions):
        counts = pd.crosstab(
            pair_df.loc[pair_df["condition"] == condition, "run"],
            pair_df.loc[pair_df["condition"] == condition, "pair_success"],
        ).rename(columns={0: "failure", 1: "success"})
        for column in ["failure", "success"]:
            if column not in counts:
                counts[column] = 0
        counts[["failure", "success"]].plot(
            kind="bar",
            stacked=True,
            ax=ax,
            width=0.9,
            color=["#1f77b4", "#ff7f0e"],
        )
        ax.set_title(condition.capitalize())
        ax.set_xlabel("Run")
        ax.set_ylabel("Pair count")
        tick_positions = np.arange(0, len(counts), 10)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(counts.index[index]) for index in tick_positions], rotation=0)
        ax.legend(title="")
    fig.suptitle("Switch success vs failure by run", fontsize=12)
    _save_fig(fig, output_dir, "fig3D_success_vs_failure_counts_by_run.png")

    valid_df = trial_df[trial_df["response_status"] == "valid"].copy()

    # Fig 4A: frequency-rank distribution by trial.
    all_ranks = sorted(
        int(rank) for rank in valid_df["freq_rank_numeric"].dropna().unique() if rank >= 1
    )
    rank_colors = [plt.get_cmap("tab10")(index) for index in range(len(all_ranks))]
    fig, axes = _condition_axes(conditions)
    for ax, condition in zip(axes, conditions):
        rank_dist = (
            pd.crosstab(
                valid_df.loc[valid_df["condition"] == condition, "trial"],
                valid_df.loc[valid_df["condition"] == condition, "freq_rank_numeric"],
                normalize="index",
            )
            .reindex(index=TRIAL_ORDER, columns=all_ranks, fill_value=0)
        )
        rank_dist.plot(kind="bar", stacked=True, ax=ax, color=rank_colors)
        ax.set_title(condition.capitalize())
        ax.set_xlabel("")
        ax.set_ylabel("Proportion of valid responses")
        ax.set_ylim(0, 1)
        ax.legend(title="Rank", fontsize=8)
    fig.suptitle("Frequency-rank distribution by trial", fontsize=12)
    _save_fig(fig, output_dir, "fig4A_frequency_rank_distribution_by_trial.png")

    _paired_run_trial_figure(
        valid_df,
        output_dir,
        "is_dominant_pronunciation",
        "fig4B_run_rank1_probability_paired.png",
        "Run-level rank1 response probability",
        "Rank1 probability",
    )

    # Fig 4C: rank transition heatmaps use one shared count scale.
    transitions = {}
    for condition in conditions:
        subset = pair_df[
            (pair_df["condition"] == condition)
            & pair_df["trial1_freq_rank"].isin([1, 2, 3, 4])
            & pair_df["trial2_freq_rank"].isin([1, 2, 3, 4])
        ]
        transitions[condition] = pd.crosstab(
            subset["trial1_freq_rank"], subset["trial2_freq_rank"]
        ).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)
    vmax = max(int(table.to_numpy().max()) for table in transitions.values())
    fig, axes = plt.subplots(
        1,
        len(conditions),
        figsize=(5.0 * len(conditions), 4.6),
        squeeze=False,
    )
    axes = axes.ravel()
    images = []
    for ax, condition in zip(axes, conditions):
        table = transitions[condition]
        image = ax.imshow(table.values, aspect="equal", cmap="viridis", vmin=0, vmax=vmax)
        images.append(image)
        ax.set_title(condition.capitalize())
        ax.set_xlabel("Trial2 rank")
        ax.set_ylabel("Trial1 rank")
        ax.set_xticks(range(4), ["1", "2", "3", "4"])
        ax.set_yticks(range(4), ["1", "2", "3", "4"])
        threshold = vmax / 2
        for y in range(4):
            for x in range(4):
                value = int(table.iloc[y, x])
                ax.text(
                    x,
                    y,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                    fontsize=8,
                )
    fig.suptitle("Rank transition matrix (ranks 1-4)", fontsize=12)
    fig.subplots_adjust(right=0.88, top=0.84, bottom=0.14, wspace=0.32)
    colorbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.58])
    fig.colorbar(images[-1], cax=colorbar_ax, label="Count")
    fig.savefig(
        output_dir / "fig4C_rank_transition_heatmap.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Fig 4D: latency by rank and trial, ranks 1-4.
    rank_timing = valid_df[
        valid_df["response_latency"].notna()
        & valid_df["freq_rank_numeric"].isin([1, 2, 3, 4])
    ]
    fig, axes = _condition_axes(conditions, width=6.2)
    latency_max = float(rank_timing["response_latency"].quantile(0.995))
    for ax, condition in zip(axes, conditions):
        subset = rank_timing[rank_timing["condition"] == condition]
        positions = []
        values = []
        for rank in [1, 2, 3, 4]:
            for trial, offset in [("trial1", -0.16), ("trial2", 0.16)]:
                positions.append(rank + offset)
                values.append(
                    subset.loc[
                        (subset["freq_rank_numeric"] == rank)
                        & (subset["trial"] == trial),
                        "response_latency",
                    ]
                )
        _violin(
            ax,
            values,
            [""] * len(values),
            positions=positions,
            widths=0.25,
            color="0.80",
        )
        for rank in [1, 2, 3, 4]:
            trial1 = subset.loc[
                (subset["freq_rank_numeric"] == rank) & (subset["trial"] == "trial1"),
                "response_latency",
            ]
            trial2 = subset.loc[
                (subset["freq_rank_numeric"] == rank) & (subset["trial"] == "trial2"),
                "response_latency",
            ]
            p_value, n = _mannwhitney(trial1, trial2)
            _record_stat(
                "fig4D_latency_by_rank_and_trial.png",
                f"{condition}: trial1 vs trial2 within rank {rank}",
                "Mann-Whitney U",
                p_value,
                n,
            )
            ax.text(rank, latency_max * 0.94, _stars(p_value), ha="center", fontsize=10)
        ax.set_title(condition.capitalize())
        ax.set_xticks([1, 2, 3, 4], ["Rank1", "Rank2", "Rank3", "Rank4"])
        ax.set_xlabel("Frequency rank")
        ax.set_ylabel("Latency (s)")
        ax.set_ylim(0, latency_max * 1.05)
        _annotate_latency_cap(ax)
        ax.plot([], [], color="0.45", label="Trial1: left violin")
        ax.plot([], [], color="black", label="Trial2: right violin")
        ax.legend(fontsize=8)
    fig.suptitle("Latency by frequency rank and trial", fontsize=12)
    _save_fig(fig, output_dir, "fig4D_latency_by_rank_and_trial.png")

    pd.DataFrame(FIGURE_STATS).to_csv(
        output_dir / "summary_figure_stats.csv", index=False
    )


def main() -> int:
    args = parse_args()
    try:
        raw = load_raw(args.input_dir)
        trials, pairs = build_tables(raw)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "llm_trial_level_clean.csv", trials)
        write_csv(args.output_dir / "llm_pair_level_clean.csv", pairs)
        write_csv(
            args.output_dir / "summary_production_validity_by_condition_trial.csv",
            summarize_binary(
                trials, ["model", "condition", "trial"],
                ["production_success", "is_valid_pronunciation", "is_invalid_pronunciation"],
            ),
        )
        write_csv(
            args.output_dir / "summary_pair_outcomes_by_condition.csv",
            summarize_condition_pairs(pairs),
        )
        write_csv(
            args.output_dir / "summary_pair_outcomes_by_character.csv",
            summarize_binary(
                pairs, ["model", "condition", "stimulus_index", "char"],
                ["pair_success", "trial2_repetition_error", "trial2_switch_failure"],
            ),
        )
        write_csv(args.output_dir / "summary_timing.csv", summarize_timing(trials))
        write_figures(trials, pairs, args.output_dir)

        model_output_root = args.output_dir / "models"
        models = sorted({row["model"] for row in pairs})
        for model in models:
            model_output = model_output_root / _safe_model_name(model)
            model_output.mkdir(parents=True, exist_ok=True)
            model_trials = [row for row in trials if row["model"] == model]
            model_pairs = [row for row in pairs if row["model"] == model]
            write_figures(model_trials, model_pairs, model_output)
        print(
            f"Analyzed {len(pairs)} pairs ({len(trials)} trials) from "
            f"{len({row['source_file'] for row in raw})} file(s)."
        )
        print(f"Models: {', '.join(models)}")
        print(f"Outputs: {args.output_dir.resolve()}")
        return 0
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
