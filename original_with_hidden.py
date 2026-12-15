#!/usr/bin/env python3
"""Fresh original two-turn experiment, with pre-answer hidden states at BOTH turns.

Same stimuli, prompts and scoring as ollama_polyphonic_pilot.py; new BF16
Transformers measurements, not recovered historical Ollama activations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import hidden_backend as backend
import human_conditioned as hc
import ollama_polyphonic_pilot as original

SCHEMA = "original-with-hidden-v1"
ROOT = Path("local file path removed for patient privacy")


def make_context(stimulus, condition, first_raw=None):
    p1, p2 = original.prompts(stimulus.character, condition)
    messages = [{"role": "user", "content": p1}]
    if first_raw is not None:
        # Preserve the exact text including invalid/empty/multiple-reading answers.
        messages += [{"role": "assistant", "content": first_raw},
                     {"role": "user", "content": p2}]
    return {
        "context_id": hashlib.sha256(hc.canonical(messages).encode()).hexdigest(),
        "messages": messages, "character": stimulus.character,
        "stimulus_index": stimulus.stimulus_index, "condition": condition,
        "turn": 1 if first_raw is None else 2,
    }


def score(stimulus, condition, run, key, temperature, first, second, cid1, cid2):
    a = original.extract_first_pinyin(first["raw"])
    b = original.extract_first_pinyin(second["raw"])
    accepted = set(stimulus.readings)
    valid_a, valid_b = a in accepted, b in accepted
    switched = bool(a and b and a != b)
    p1, p2 = original.prompts(stimulus.character, condition)
    row = asdict(original.TrialResult(
        timestamp_utc=hc.stamp(), model=backend.MODEL_SPECS[key][2],
        stimulus_index=stimulus.stimulus_index, character=stimulus.character,
        accepted_readings=list(stimulus.readings), condition=condition, run=run,
        seed=first["batch_seed"], temperature=temperature,
        turn1_prompt=p1, turn2_prompt=p2, turn1_raw=first["raw"], turn2_raw=second["raw"],
        first_reading=a, second_reading=b,
        first_match=stimulus.readings.index(a) + 1 if valid_a else 0,
        second_match=stimulus.readings.index(b) + 1 if valid_b else 0,
        first_valid=valid_a, second_valid=valid_b, switched=switched,
        alternative_retrieval_success=valid_a and valid_b and switched,
        unordered_pair_correct=len(accepted) == 2 and {a, b} == accepted,
        turn1_latency_s=first["batch_latency_s"] / first["batch_size"],
        turn2_latency_s=second["batch_latency_s"] / second["batch_size"],
        turn1_eval_count=len(first["generated_token_ids"]),
        turn2_eval_count=len(second["generated_token_ids"]),
    ))
    row.update(backend="transformers_bfloat16", model_repo=backend.MODEL_SPECS[key][0],
               trial_id=f"{key}:{stimulus.stimulus_index}:{condition}:{run}",
               turn1_context_id=cid1, turn2_context_id=cid2,
               turn1_arrays_file=f"states/{cid1}.npz", turn2_arrays_file=f"states/{cid2}.npz",
               turn1_batch_seed=first["batch_seed"], turn2_batch_seed=second["batch_seed"],
               turn1_batch_size=first["batch_size"], turn2_batch_size=second["batch_size"],
               turn1_generated_token_ids=first["generated_token_ids"],
               turn2_generated_token_ids=second["generated_token_ids"],
               turn1_hit_token_limit=first["hit_token_limit"], turn2_hit_token_limit=second["hit_token_limit"])
    return row


class StateStore:
    def __init__(self, out, model, tokenizer, device):
        self.out, self.model, self.tokenizer, self.device = out, model, tokenizer, device
        self.verified = set()
        self.repeat_checked = False

    def capture(self, context):
        import numpy as np
        cid = context["context_id"]
        encoded, metadata = hc.tokenize_context(self.tokenizer, context)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if (self.out / "states" / f"{cid}.json").exists():
            if cid not in self.verified:
                saved = hc.validate_artifact(self.out, cid)
                if saved["input_ids"] != metadata["input_ids"] or saved["messages"] != context["messages"]:
                    raise ValueError("Cached state does not match the exact input")
                self.verified.add(cid)
            return encoded
        arrays = hc.extract_arrays(self.model, encoded, metadata["target_token_positions"])
        config = backend.text_config(self.model)
        if arrays["prompt_end"].shape != (config.num_hidden_layers + 1, config.hidden_size):
            raise ValueError("Unexpected layer count/width")
        if not self.repeat_checked:
            repeat = hc.extract_arrays(self.model, encoded, metadata["target_token_positions"])
            for name in ("prompt_end", "target_tokens"):
                np.testing.assert_allclose(arrays[name], repeat[name], atol=1e-4, rtol=1e-4)
            hc.write_json(self.out / "repeatability_check.json", {
                "context_id": cid, "passed": True,
                "max_abs_error": float(np.max(np.abs(arrays["prompt_end"] - repeat["prompt_end"]))),
            })
            self.repeat_checked = True
        path = self.out / "states" / f"{cid}.npz"
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **arrays)
        temp.replace(path)
        hc.write_json(path.with_suffix(".json"), {
            **metadata, **context,
            "hidden_state_count": arrays["prompt_end"].shape[0],
            "hidden_size": arrays["prompt_end"].shape[1], "arrays_sha256": hc.sha(path),
        })
        self.verified.add(cid)
        return encoded


def draw(store, context, count, args):
    encoded = store.capture(context)
    answers = []
    for start in range(0, count, args.batch_size):
        n = min(args.batch_size, count - start)
        answers.extend(backend.sample_batch(
            store.model, store.tokenizer, encoded, n,
            backend.batch_seed(args.seed, context["context_id"], start),
            args.temperature, args.max_new_tokens))
    return answers


def run_cell(store, stimulus, condition, args):
    first_context = make_context(stimulus, condition)
    first_answers = draw(store, first_context, args.runs, args)
    groups = defaultdict(list)
    for i, answer in enumerate(first_answers):
        groups[answer["raw"]].append(i)
    rows = [None] * args.runs
    for first_raw, indices in groups.items():
        second_context = make_context(stimulus, condition, first_raw)
        second_answers = draw(store, second_context, len(indices), args)
        for i, answer in zip(indices, second_answers, strict=True):
            rows[i] = score(stimulus, condition, i + 1, args.model_key, args.temperature,
                            first_answers[i], answer, first_context["context_id"], second_context["context_id"])
    return rows


def validate_cell(path, stimulus, condition, args):
    payload = json.loads(path.read_text())
    rows = payload["trials"]
    if hashlib.sha256(hc.canonical(rows).encode()).hexdigest() != payload["trials_sha256"]:
        raise ValueError(f"Damaged trial checkpoint: {path}")
    if [r["run"] for r in rows] != list(range(1, args.runs + 1)):
        raise ValueError("Missing or duplicate replicates")
    for row in rows:
        if (row["character"], row["stimulus_index"], row["condition"]) != (
                stimulus.character, stimulus.stimulus_index, condition):
            raise ValueError("Trial checkpoint stimulus mismatch")
        for turn, raw in ((1, None), (2, row["turn1_raw"])):
            expected = make_context(stimulus, condition, raw)["context_id"]
            if row[f"turn{turn}_context_id"] != expected:
                raise ValueError("Trial history/state linkage mismatch")
    return rows


def export(out, cells, args):
    rows = []
    for stimulus, condition, path in cells:
        rows.extend(validate_cell(path, stimulus, condition, args))
    index = []
    for cid in sorted({r[f"turn{turn}_context_id"] for r in rows for turn in (1, 2)}):
        meta = hc.validate_artifact(out, cid)
        index.append({k: meta[k] for k in ("context_id", "stimulus_index", "character", "condition",
                                          "turn", "hidden_state_count", "hidden_size")})
        index[-1]["arrays_file"] = f"states/{cid}.npz"
        index[-1]["n_input_tokens"] = len(meta["input_ids"])
    jsonl = out / "polyphonic_trials_original_hidden.jsonl"
    temp = jsonl.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(hc.canonical(row) + "\n")
    temp.replace(jsonl)
    csv_rows = [{**r, "accepted_readings": "|".join(r["accepted_readings"]),
                 **{k: hc.canonical(v) for k, v in r.items() if k.endswith("_token_ids")}} for r in rows]
    hc.write_csv(out / "polyphonic_trials_original_hidden.csv", csv_rows)
    hc.write_csv(out / "context_index.csv", index)
    links = [{"trial_id": r["trial_id"], "model": r["model"], "stimulus_index": r["stimulus_index"],
              "character": r["character"], "condition": r["condition"], "run": r["run"], "read": turn,
              "context_id": r[f"turn{turn}_context_id"], "arrays_file": r[f"turn{turn}_arrays_file"]}
             for r in rows for turn in (1, 2)]
    hc.write_csv(out / "trial_representations.csv", links)
    hc.write_json(out / "completion.json", {
        "completed_utc": hc.stamp(), "model": args.model_key, "trial_pairs": len(rows),
        "turns_linked": len(links), "unique_contexts": len(index),
        "runs_per_character_condition": args.runs, "temperature": args.temperature,
        "stimuli_collected": len(cells) // 2, "all_requested_cells_collected": True,
        "all_artifacts_checksum_shape_finite_checks_passed": True,
        "token_limit_hits": {str(t): sum(r[f"turn{t}_hit_token_limit"] for r in rows) for t in (1, 2)},
        "trial_csv_sha256": hc.sha(out / "polyphonic_trials_original_hidden.csv"),
    })
    print(f"COMPLETE: {len(rows)} pairs, {len(links)} turn links, {len(index)} contexts: {out}", flush=True)


def collect(args):
    import torch
    if min(args.runs, args.batch_size, args.max_new_tokens) < 1 or args.temperature <= 0:
        raise ValueError("Positive runs, batch size, token limit and temperature required")
    if args.limit_stimuli is not None and args.limit_stimuli < 1:
        raise ValueError("Positive stimulus limit required")
    if not torch.cuda.is_available():
        raise RuntimeError("This full-study runner requires CUDA (no silent CPU fallback)")
    stimuli = original.load_stimuli(SimpleNamespace(character=None, input=args.input))
    if args.limit_stimuli:
        stimuli = stimuli[:args.limit_stimuli]
    repo, revision, _ = backend.MODEL_SPECS[args.model_key]
    folder = backend.model_dir(args.model_key)
    signature = {
        "schema": SCHEMA, "model_repo": repo, "revision": revision,
        "checkpoint_files": backend.checkpoint_identity(folder, revision),
        "input_sha256": hc.sha(args.input), "stimuli": [asdict(s) for s in stimuli],
        "runs": args.runs, "temperature": args.temperature, "base_seed": args.seed,
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0,
        "dtype": "bfloat16", "device": "cuda", "attention": "sdpa", "enable_thinking": False,
        "code_sha256": {Path(p).name: hc.sha(p) for p in
                        (__file__, backend.__file__, hc.__file__, original.__file__)},
        "versions": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "accelerate", "numpy", "safetensors")},
    }
    # JSON roundtrip makes tuple-valued stimulus readings comparable on resume.
    signature = json.loads(hc.canonical(signature))
    out = args.output_dir or Path("local file path removed for patient privacy") / (args.model_key + "_" + hc.stamp())
    if out.exists():
        if not args.resume or json.loads((out / "run_manifest.json").read_text())["signature"] != signature:
            raise ValueError("Existing output requires --resume and unchanged inputs/code/settings")
    else:
        out.mkdir(parents=True)
        (out / "states").mkdir()
        (out / "cells").mkdir()
        hc.write_json(out / "run_manifest.json", {
            "created_utc": hc.stamp(), "signature": signature,
            "history": "Turn 2 conditions on exact model-generated Turn 1 raw text; no human answers.",
            "states": "Before either answer: every language layer at prompt end and target character in final user message. Embedding at index 0 (Gemma scaled), final index normalized. Float32 storage.",
            "sampling": "Batch multinomial sampling; seeds are SHA256(base_seed, context_id, within-context batch start). Rows in a batch share its RNG seed, not identical draws. Batch size is part of protocol.",
            "latency": "Per-row latency is amortized batch generation time, NOT individual response latency.",
            "interpretation": "Fresh BF16 Transformers rerun. Not historical quantized Ollama states; analyze separately.",
        })
        for p in (__file__, backend.__file__, hc.__file__, original.__file__):
            shutil.copy2(p, out / ("snapshot_" + Path(p).name))
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cells = [(s, condition, out / "cells" / f"{s.stimulus_index:03d}_{condition}.json")
                 for s in stimuli for condition in ("direct", "color")]
        pending = []
        for s, condition, path in cells:
            if path.exists():
                validate_cell(path, s, condition, args)
            else:
                pending.append((s, condition, path))
        print(f"Output: {out}; {len(pending)}/{len(cells)} cells pending", flush=True)
        if pending:
            model, tokenizer = backend.load_local(folder, "cuda", "bfloat16")
            store = StateStore(out, model, tokenizer, "cuda")
            for i, (stimulus, condition, path) in enumerate(pending, 1):
                started = time.perf_counter()
                rows = run_cell(store, stimulus, condition, args)
                hc.write_json(path, {"trials": rows,
                                    "trials_sha256": hashlib.sha256(hc.canonical(rows).encode()).hexdigest()})
                print(f"[{i}/{len(pending)}] {stimulus.character} {condition}: {len(rows)} pairs "
                      f"({time.perf_counter()-started:.1f}s)", flush=True)
        export(out, cells, args)
    return out


def analyze(out):
    """Run the existing separate behavioral script after collection validates."""
    script = Path("local file path removed for patient privacy")
    snapshot = out / "snapshot_analyze_polyphonic_results.py"
    shutil.copy2(script, snapshot)
    analysis = out / "analysis"
    env = {**os.environ, "MPLCONFIGDIR": str((analysis / ".matplotlib").resolve())}
    subprocess.run([sys.executable, str(snapshot), "--input-dir", str(out),
                    "--output-dir", str(analysis)], check=True, env=env)
    hc.write_json(out / "analysis_completion.json", {
        "completed_utc": hc.stamp(), "script_sha256": hc.sha(snapshot),
        "raw_csv_sha256": hc.sha(out / "polyphonic_trials_original_hidden.csv"),
        "trial_table_sha256": hc.sha(analysis / "llm_trial_level_clean.csv"),
        "pair_table_sha256": hc.sha(analysis / "llm_pair_level_clean.csv"),
        "note": "Legacy rank fields index accepted readings, not measured frequency. Latencies are amortized batch times.",
    })


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", choices=backend.MODEL_SPECS, default="qwen3_8b")
    p.add_argument("--input", type=Path, default=original.DEFAULT_STIMULUS_TABLE)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--limit-stimuli", type=int)
    p.add_argument("--skip-analysis", action="store_true", help="Collect only; otherwise run the separate behavioral analysis afterward")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    output = collect(args)
    if not args.skip_analysis:
        analyze(output)
