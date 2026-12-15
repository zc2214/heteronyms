#!/usr/bin/env python3
"""Character-held-out read1/read2 probes; CPU only, no model loading.

Repeated generations share a state. Each character/condition/stage has total
weight one, and all states for a character stay together in every split.
See README_decoding.md for the scientific scope and interpretation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path("local file path removed for patient privacy")
MODELS = ("qwen3_8b", "qwen3_32b", "gemma3_12b", "gemma3_27b")
CONDITIONS = ("direct", "color")
ALPHAS = np.array([10., 1., .1, .01, .001, .0001])  # descending: prefer strongest on ties
SEED = 20261111


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing an empty result table")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def context_weights(index, trials):
    """Unique-context frequencies, with unit weight per character/stage."""
    by_id = {r["context_id"]: r for r in index}
    if len(by_id) != len(index):
        raise ValueError("Duplicate context")
    counts, cells, seen = Counter(), Counter(), set()
    for trial in trials:
        tid = (int(trial["stimulus_index"]), trial["condition"], int(trial["run"]))
        if tid in seen:
            raise ValueError("Duplicate trial")
        seen.add(tid)
        cells[tid[:2]] += 1
        for turn in (1, 2):
            cid = trial[f"turn{turn}_context_id"]
            if cid not in by_id:
                raise ValueError("Unknown linked context")
            row = by_id[cid]
            expected = (int(row["stimulus_index"]), row["condition"], row["character"], int(row["turn"]))
            if expected != (tid[0], tid[1], trial["character"], turn):
                raise ValueError("Context/trial identity mismatch")
            counts[cid] += 1
    if set(counts) != set(by_id):
        raise ValueError("Orphaned context")
    weights = np.array([counts[r["context_id"]] /
                        cells[(int(r["stimulus_index"]), r["condition"])] for r in index])
    for key in {(int(r["stimulus_index"]), r["condition"], int(r["turn"])) for r in index}:
        mask = [(int(r["stimulus_index"]), r["condition"], int(r["turn"])) == key for r in index]
        if not np.isclose(weights[mask].sum(), 1):
            raise ValueError("Unbalanced context weights")
    return weights, cells


def load_collection(folder):
    completion = json.loads((folder / "completion.json").read_text())
    trials_file = folder / "polyphonic_trials_original_hidden.csv"
    if sha(trials_file) != completion["trial_csv_sha256"]:
        raise ValueError(f"Trial CSV checksum failed: {folder}")
    if not completion["all_requested_cells_collected"]:
        raise ValueError("Incomplete collection")
    index = read_csv(folder / "context_index.csv")
    index.sort(key=lambda r: (int(r["stimulus_index"]), r["condition"], int(r["turn"]), r["context_id"]))
    trials = read_csv(trials_file)
    weights, cells = context_weights(index, trials)
    expected_cells = {(i, c) for i in range(1, 51) for c in CONDITIONS}
    if set(cells) != expected_cells or set(cells.values()) != {100} or len(trials) != 10000:
        raise ValueError("Requires complete 50-character x 2-condition x 100-run collection")
    states = {"prompt_end": [], "target_mean": []}
    artifacts = []
    for row in index:
        cid = row["context_id"]
        meta_file = folder / "states" / f"{cid}.json"
        arrays_file = folder / "states" / f"{cid}.npz"
        meta = json.loads(meta_file.read_text())
        digest = sha(arrays_file)
        message_digest = hashlib.sha256(json.dumps(
            meta["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        if meta["context_id"] != cid or digest != meta["arrays_sha256"] or message_digest != cid:
            raise ValueError(f"Artifact checksum failed: {cid}")
        for key in ("stimulus_index", "turn"):
            if int(meta[key]) != int(row[key]):
                raise ValueError(f"Artifact metadata disagreement: {key}")
        for key in ("character", "condition"):
            if meta[key] != row[key]:
                raise ValueError(f"Artifact metadata disagreement: {key}")
        if int(row["n_input_tokens"]) != len(meta["input_ids"]):
            raise ValueError("Token length disagreement")
        shape = (int(row["hidden_state_count"]), int(row["hidden_size"]))
        with np.load(arrays_file, allow_pickle=False) as z:
            end, target = z["prompt_end"], z["target_tokens"]
            if end.shape != shape or target.shape != (shape[0], len(meta["target_token_positions"]), shape[1]):
                raise ValueError(f"Artifact shape failed: {cid}")
            if target.shape[1] == 0 or not np.isfinite(end).all() or not np.isfinite(target).all():
                raise ValueError("Empty or nonfinite artifact")
            states["prompt_end"].append(end)
            states["target_mean"].append(target.mean(axis=1))
        artifacts.append(dict(context_id=cid, metadata_sha256=sha(meta_file), arrays_sha256=digest))
    states = {k: np.stack(v) for k, v in states.items()}
    return index, weights, states, artifacts


def group_folds(groups, n_splits, seed):
    unique = np.sort(np.unique(groups))
    if len(unique) < n_splits:
        raise ValueError("Too few characters for grouped cross-validation")
    shuffled = np.random.default_rng(seed).permutation(unique)
    mapping = {int(g): f for f, block in enumerate(np.array_split(shuffled, n_splits)) for g in block}
    return np.array([mapping[int(g)] for g in groups])


def make_labels(groups, stages, permutations, seed):
    """Shared character-block flips, identical across models and conditions."""
    unique = np.sort(np.unique(groups))
    flips = np.random.default_rng(seed).choice([-1., 1.], (len(unique), permutations))
    flips = np.column_stack([np.ones(len(unique)), flips])
    lookup = {g: i for i, g in enumerate(unique)}
    return stages[:, None] * flips[[lookup[g] for g in groups]]


def ridge_predictions(train_x, test_x, train_y, weights, alphas=ALPHAS):
    """Weighted standardized dual ridge, unpenalized intercept.

    Label columns can be observed or permuted. Only label-independent matrix
    operations are shared; every permutation fits its own coefficients.
    Objective: weighted MSE (weights sum to 1) + alpha * squared coefficient norm.
    """
    x, test = np.asarray(train_x, dtype=float), np.asarray(test_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    mean = w @ x
    centered = x - mean
    scale = np.sqrt(w @ (centered ** 2))
    constant = scale < 1e-12
    scale[constant] = 1.
    x = centered / scale / np.sqrt(x.shape[1])
    test = (test - mean) / scale / np.sqrt(x.shape[1])
    x[:, constant] = 0.
    test[:, constant] = 0.
    mean_y = w @ y
    weighted_x = x * np.sqrt(w[:, None])
    eig, vec = np.linalg.eigh(weighted_x @ weighted_x.T)
    eig = np.maximum(eig, 0.)
    left = (test @ weighted_x.T) @ vec
    right = vec.T @ ((y - mean_y) * np.sqrt(w[:, None]))
    return np.stack([left @ (right / (eig[:, None] + a)) + mean_y for a in alphas])


def correctness(scores, labels):
    """Exact zero margin gets half credit (no evidence for either class)."""
    margin = scores * labels
    return (margin > 0).astype(float) + .5 * (margin == 0)


def nested_probe(x, groups, conditions, weights, labels, train_condition, seed=SEED):
    """5 outer character folds; 3 inner character folds; tune on source only."""
    folds = group_folds(groups, 5, seed)
    predictions = np.full(labels.shape, np.nan)
    selected = np.full((5, labels.shape[1]), np.nan)
    for fold in range(5):
        train = np.flatnonzero((folds != fold) & (conditions == train_condition))
        test = np.flatnonzero(folds == fold)
        inner = group_folds(groups[train], 3, seed + 100 + fold)
        quality = np.zeros((len(ALPHAS), labels.shape[1]))
        for split in range(3):
            fit = train[inner != split]
            validate = train[inner == split]
            pred = ridge_predictions(x[fit], x[validate], labels[fit], weights[fit])
            quality += np.sum(correctness(pred, labels[validate][None]) *
                              weights[validate][None, :, None], axis=1)
        best = np.argmax(quality >= quality.max(axis=0, keepdims=True) - 1e-10, axis=0)
        pred = ridge_predictions(x[train], x[test], labels[train], weights[train])
        predictions[test] = pred[best, :, np.arange(labels.shape[1])].T
        selected[fold] = ALPHAS[best]
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete held-out predictions")
    return predictions, selected, folds


def character_scores(predictions, labels, groups, conditions, weights, condition):
    scores = []
    for group in np.sort(np.unique(groups)):
        mask = (groups == group) & (conditions == condition)
        scores.append(np.average(correctness(predictions[mask], labels[mask]),
                                 weights=weights[mask], axis=0))
    return np.stack(scores)


def make_plots(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = [("direct", "direct", "-"), ("color", "color", "-"),
              ("direct", "color", "--"), ("color", "direct", "--")]
    for position in ("prompt_end", "target_mean"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
        for ax, model in zip(axes.flat, MODELS):
            for train, test, style in styles:
                points = [r for r in rows if r["model"] == model and r["position"] == position
                          and r["train_condition"] == train and r["test_condition"] == test]
                points.sort(key=lambda r: r["state_index"])
                ax.plot([r["state_index"] for r in points], [r["balanced_accuracy"] for r in points],
                        linestyle=style, label=f"{train} → {test}")
            ax.axhline(.5, color="grey", linewidth=.7, linestyle=":")
            ax.set(title=model.replace("_", " "), xlabel="Saved state index (0 = embedding)",
                   ylabel="Character-balanced held-out accuracy", ylim=(0, 1.03))
        axes[0, 0].legend(fontsize=8, loc="lower right")
        fig.suptitle(f"Read1 vs read2: {position} | descriptive layer curves\n"
                     "Character held out; context/history/order confounded")
        fig.tight_layout()
        fig.savefig(out / f"layers_{position}.png", dpi=160)
        fig.savefig(out / f"layers_{position}.pdf")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collection-tag", default="")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--permutations", type=int, default=999)
    args = p.parse_args()
    if args.permutations < 19:
        p.error("Use at least 19 permutations; default 999")
    out = args.output_dir or Path("local file path removed for patient privacy") / (
        "read_stage_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=False)
    collections = {m: Path("local file path removed for patient privacy") / (f"{m}_full" + (f"_{args.collection_tag}" if args.collection_tag else "")) for m in MODELS}
    protocol = {
        "schema": "read-stage-decoding-v1", "frozen_before_fitting_utc": stamp(),
        "interpretation": "Stage/context separability, not causal switching or literal neural replication.",
        "primary": "Final saved prompt_end state; 4 models x 4 condition transfers = 16 tests.",
        "descriptive": "All saved states at prompt_end and mean target-character tokens; token length baseline.",
        "independent_unit": "Character (50). Contexts deduplicated; sampled repeats weight contexts only.",
        "weighting": "Each character x condition x stage has total weight 1; read2 histories weighted by frequency.",
        "classifier": "Weighted standardized linear ridge; labels -1/+1; exact zero score gets half credit.",
        "feature_scaling": "Training-only weighted mean/SD, then divide by sqrt(feature count).",
        "alphas_descending": ALPHAS.tolist(), "tie_break": "Strongest penalty within 1e-10 weighted score.",
        "outer_folds": 5, "inner_folds": 3, "split_seed": SEED,
        "condition_transfer": "Tune on source condition only; target condition uses only held-out characters.",
        "permutations": args.permutations, "permutation_seed": SEED + 1,
        "permutation_policy": "Swap stage labels as whole-character blocks, shared across all models/conditions; refit nested tuning.",
        "multiplicity": "Max-accuracy permutation adjustment over the 16 primary tests; no inferential layer search.",
        "bootstrap": "10000 character resamples, seed+2; percentile CI conditional on fitted out-of-fold predictions, not refit.",
        "collections": {m: str(f) for m, f in collections.items()},
        "source_hashes": {m: {n: sha(f / n) for n in (
            "completion.json", "context_index.csv", "run_manifest.json", "polyphonic_trials_original_hidden.csv")}
                          for m, f in collections.items()},
        "code_sha256": sha(__file__),
        "protocol_document_sha256": sha(Path("local file path removed for patient privacy")),
        "versions": {n: importlib.metadata.version(n) for n in ("numpy", "matplotlib")},
        "python": sys.version,
        "caveats": [
            "Read2 has an extra instruction, first-answer history, more tokens, and later order.",
            "Color condition encodes color words; there is no visual color input here.",
            "State 0 is an input embedding, not a transformer layer; the last saved state is normalized.",
            "No trial-specific stochastic hidden state is available for identical first prompts.",
            "Permutation exchangeability is a statistical reference, not randomized task order.",
            "Frozen-before-fitting exploratory protocol, not a prospective preregistration.",
        ],
    }
    write_json(out / "protocol.json", protocol)
    shutil.copy2(__file__, out / "snapshot_decode_read_stage.py")
    shutil.copy2(Path("local file path removed for patient privacy"), out / "README_decoding.md")
    all_summary, primary, nulls, units, fold_rows, readiness = [], [], [], [], [], []
    prediction_file = (out / "held_out_predictions.csv").open("w", encoding="utf-8-sig", newline="")
    prediction_writer = csv.DictWriter(prediction_file, [
        "model", "position", "state_index", "train_condition", "test_condition",
        "context_id", "stimulus_index", "character", "read", "weight", "outer_fold",
        "alpha", "score", "credit",
    ])
    prediction_writer.writeheader()
    try:
        for model, folder in collections.items():
            print(f"{stamp()} validating/loading {model}", flush=True)
            index, weights, states, artifacts = load_collection(folder)
            write_csv(out / f"{model}_artifact_hashes.csv", artifacts)
            groups = np.array([int(r["stimulus_index"]) for r in index])
            conditions = np.array([r["condition"] for r in index])
            stages = np.array([2 * int(r["turn"]) - 3 for r in index], dtype=float)
            labels = make_labels(groups, stages, args.permutations, SEED + 1)
            fold_ids = group_folds(groups, 5, SEED)
            fold_rows.extend(dict(model=model, stimulus_index=int(g), outer_fold=int(fold_ids[groups == g][0]))
                             for g in np.unique(groups))
            raw = read_csv(folder / "polyphonic_trials_original_hidden.csv")
            first_contexts = {}
            for r in raw:
                first_contexts.setdefault(r["turn1_context_id"], set()).add(r["second_reading"])
            readiness.append(dict(model=model, read1_contexts=len(first_contexts),
                                  read1_contexts_with_multiple_observed_read2=len(
                                      [v for v in first_contexts.values() if len(v) > 1]),
                                  unique_contexts=len(index), independent_characters=len(np.unique(groups))))
            final_index = states["prompt_end"].shape[1] - 1
            features = [("prompt_end", final_index, states["prompt_end"][:, final_index], True),
                        ("token_length", -1, np.array([int(r["n_input_tokens"]) for r in index])[:, None], False)]
            features += [(position, layer, array[:, layer], False)
                         for position, array in states.items() for layer in range(array.shape[1])
                         if not (position == "prompt_end" and layer == final_index)]
            for position, layer, x, is_primary in features:
                active_labels = labels if is_primary else labels[:, :1]
                for train_condition in CONDITIONS:
                    pred, selected, folds = nested_probe(x, groups, conditions, weights,
                                                        active_labels, train_condition)
                    for test_condition in CONDITIONS:
                        per_char = character_scores(pred, active_labels, groups, conditions,
                                                    weights, test_condition)
                        accuracy = per_char.mean(axis=0)
                        summary = dict(model=model, position=position, state_index=layer,
                                       train_condition=train_condition, test_condition=test_condition,
                                       balanced_accuracy=float(accuracy[0]), characters=50,
                                       primary=is_primary)
                        all_summary.append(summary)
                        if is_primary:
                            bootstrap = np.random.default_rng(SEED + 2).integers(0, 50, (10000, 50))
                            low, high = np.quantile(per_char[bootstrap, 0].mean(axis=1), [.025, .975])
                            primary.append(dict(summary, ci_low=float(low), ci_high=float(high),
                                                p_uncorrected=float((1 + np.sum(accuracy[1:] >= accuracy[0] - 1e-12)) /
                                                                    (args.permutations + 1))))
                            nulls.append(accuracy[1:])
                        for g, value in zip(np.unique(groups), per_char[:, 0]):
                            units.append(dict(summary, stimulus_index=int(g), character_accuracy=float(value)))
                    for i, row in enumerate(index):
                        prediction_writer.writerow(dict(
                            model=model, position=position, state_index=layer, train_condition=train_condition,
                            test_condition=row["condition"], context_id=row["context_id"],
                            stimulus_index=row["stimulus_index"], character=row["character"], read=row["turn"],
                            weight=weights[i], outer_fold=folds[i], alpha=selected[folds[i], 0],
                            score=pred[i, 0], credit=correctness(pred[i, 0], stages[i]).item()))
                if layer % 10 == 0 or is_primary:
                    print(f"{stamp()} {model}: {position} state {layer} complete", flush=True)
            prediction_file.flush()
            write_csv(out / "layer_summary.csv", all_summary)
            write_json(out / "progress.json", dict(last_completed_model=model, updated_utc=stamp()))
            del states
    finally:
        prediction_file.close()
    null_matrix = np.stack(nulls, axis=1)
    max_null = null_matrix.max(axis=1)
    for row in primary:
        row["p_max_family"] = float((1 + np.sum(max_null >= row["balanced_accuracy"] - 1e-12)) /
                                   (args.permutations + 1))
    null_rows = []
    for permutation, values in enumerate(null_matrix, 1):
        for result, value in zip(primary, values):
            null_rows.append(dict(permutation=permutation, model=result["model"],
                                  train_condition=result["train_condition"], test_condition=result["test_condition"],
                                  balanced_accuracy=float(value)))
    write_csv(out / "primary_results.csv", primary)
    write_csv(out / "permutation_scores.csv", null_rows)
    write_csv(out / "character_scores.csv", units)
    write_csv(out / "character_folds.csv", fold_rows)
    write_csv(out / "read2_readiness.csv", readiness)
    make_plots(out, all_summary)
    files = [f for f in out.iterdir() if f.is_file()]
    write_json(out / "completion.json", dict(
        completed_utc=stamp(), models=list(MODELS), primary_tests=len(primary),
        descriptive_and_primary_rows=len(all_summary), permutations=args.permutations,
        all_characters_held_out=True, files_sha256={f.name: sha(f) for f in files}))
    print(f"COMPLETE: {out.resolve()}", flush=True)
    for row in primary:
        print(f"{row['model']} {row['train_condition']}→{row['test_condition']}: "
              f"{row['balanced_accuracy']:.4f}, p_max={row['p_max_family']:.4f}", flush=True)


if __name__ == "__main__":
    main()
