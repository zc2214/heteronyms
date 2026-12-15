#!/usr/bin/env python3
"""
Two-turn Chinese polyphonic-character experiment using Ollama.

Requirements:
    Python 3.10+
    Ollama running locally: https://ollama.com

Quick start:
    ollama pull qwen3:8b
    python ollama_polyphonic_pilot.py

One character, repeated stochastic runs:
    python ollama_polyphonic_pilot.py \
        --model qwen3:8b \
        --character 行 \
        --readings xíng háng \
        --runs 30 \
        --temperature 0.7 \
        --seed 20260725

Project stimulus table (default):
    python ollama_polyphonic_pilot.py

The default input is local file path removed for patient privacy, with Character and Pinyin_flat columns.

Multiple characters from CSV or Excel:
    python ollama_polyphonic_pilot.py --input "local file path removed for patient privacy"
    python ollama_polyphonic_pilot.py --input "local file path removed for patient privacy"

CSV input may use the project columns:
    Character,Pinyin_flat
    行,hang2 hang4 heng2 xing2

or the original pilot columns:
    character,readings
    行,xíng|háng
    乐,lè|yuè

Each character is tested under two independent conditions:
    1. direct: no color information
    2. color: red on Turn 1, yellow on Turn 2

Within a condition, Turn 2 includes Turn 1 and the model's first response.
Across conditions, no conversation history is shared.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree


DEFAULT_MODEL = "qwen3:8b"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_STIMULUS_TABLE = Path("local file path removed for patient privacy")
DEFAULT_OUTPUT_DIR = Path("local file path removed for patient privacy")
PINYIN_RE = re.compile(
    r"(?<![A-Za-z])"
    r"([A-Za-züÜvV:āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿm̀]+[0-5]?)"
    r"(?![A-Za-z])"
)

TONE_MARKS = {
    "a": "āáǎà",
    "e": "ēéěè",
    "i": "īíǐì",
    "o": "ōóǒò",
    "u": "ūúǔù",
    "ü": "ǖǘǚǜ",
}


@dataclass(frozen=True)
class Stimulus:
    stimulus_index: int
    character: str
    readings: tuple[str, ...]


@dataclass
class TrialResult:
    timestamp_utc: str
    model: str
    stimulus_index: int
    character: str
    accepted_readings: list[str]
    condition: str
    run: int
    seed: int
    temperature: float
    turn1_prompt: str
    turn2_prompt: str
    turn1_raw: str
    turn2_raw: str
    first_reading: str
    second_reading: str
    first_match: int
    second_match: int
    first_valid: bool
    second_valid: bool
    switched: bool
    alternative_retrieval_success: bool
    unordered_pair_correct: bool
    turn1_latency_s: float
    turn2_latency_s: float
    turn1_eval_count: int | None
    turn2_eval_count: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a two-turn polyphonic-character experiment through Ollama."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV/XLSX table; defaults to local file path removed for patient privacy.",
    )
    parser.add_argument("--character", help="Run one character instead of the stimulus table.")
    parser.add_argument("--readings", nargs="+", default=["xíng", "háng"])
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Runs per character x condition x model (default: 100).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--num-predict", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--keep-alive", default="10m")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Local raw-result directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args()


def numbered_pinyin_to_marks(text: str) -> str:
    """Convert one numbered pinyin syllable such as xing2 or lu:4 to tone marks."""
    value = unicodedata.normalize("NFC", text.lower()).replace("u:", "ü").replace("v", "ü")
    match = re.fullmatch(r"([a-zü]+)([0-5])", value)
    if not match:
        return value

    syllable, tone_text = match.groups()
    tone = int(tone_text)
    if tone in {0, 5}:
        return syllable

    if "a" in syllable:
        mark_index = syllable.index("a")
    elif "e" in syllable:
        mark_index = syllable.index("e")
    elif "ou" in syllable:
        mark_index = syllable.index("o")
    else:
        vowel_indices = [i for i, char in enumerate(syllable) if char in TONE_MARKS]
        if not vowel_indices:
            return value
        mark_index = vowel_indices[-1]

    vowel = syllable[mark_index]
    marked = TONE_MARKS[vowel][tone - 1]
    return syllable[:mark_index] + marked + syllable[mark_index + 1 :]


def normalize_reading(text: str) -> str:
    value = unicodedata.normalize("NFC", text.strip().lower())
    value = value.replace("u:", "ü").replace("v", "ü")
    return numbered_pinyin_to_marks(value)


def extract_first_pinyin(raw: str) -> str:
    """Extract the first plausible pinyin token from a model response."""
    cleaned = re.sub(r"<think>.*?</think>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.replace("```", " ")
    for match in PINYIN_RE.finditer(cleaned):
        candidate = normalize_reading(match.group(1))
        # Avoid common English instruction/explanation words if a model disobeys.
        if candidate not in {
            "the", "answer", "is", "pinyin", "pronunciation", "reading",
            "another", "different", "tone",
        }:
            return candidate
    return ""


def _xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Read the first worksheet of a simple XLSX without requiring pandas."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    try:
        with zipfile.ZipFile(path) as workbook:
            shared_root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared = [
                "".join(node.text or "" for node in item.findall(".//x:t", ns))
                for item in shared_root.findall("x:si", ns)
            ]
            sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
        raise ValueError(f"Cannot read Excel stimulus table {path}: {exc}") from exc

    table: list[list[str]] = []
    for row in sheet.findall(".//x:sheetData/x:row", ns):
        values: dict[int, str] = {}
        for cell in row.findall("x:c", ns):
            match = re.match(r"[A-Z]+", cell.get("r", ""))
            if not match:
                continue
            column = 0
            for letter in match.group(0):
                column = column * 26 + ord(letter) - ord("A") + 1
            value_node = cell.find("x:v", ns)
            value = "" if value_node is None else (value_node.text or "")
            if cell.get("t") == "s" and value:
                value = shared[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(n.text or "" for n in cell.findall(".//x:t", ns))
            values[column - 1] = value
        if values:
            table.append([values.get(i, "") for i in range(max(values) + 1)])

    if not table:
        return []
    headers = table[0]
    return [
        {header: row[i] if i < len(row) else "" for i, header in enumerate(headers)}
        for row in table[1:]
    ]


def _stimuli_from_rows(rows: Iterable[dict[str, str]], source: Path) -> list[Stimulus]:
    stimuli: list[Stimulus] = []
    for row_number, row in enumerate(rows, start=2):
        character = (row.get("Character") or row.get("character") or "").strip()
        raw_readings = row.get("Pinyin_flat") or row.get("readings") or ""
        readings = tuple(
            dict.fromkeys(
                normalize_reading(value)
                for value in re.split(r"[|\s]+", raw_readings)
                if value.strip()
            )
        )
        if not character or len(readings) < 2:
            raise ValueError(
                f"{source}, row {row_number}: provide one character and at least "
                "two readings in Character/Pinyin_flat or character/readings."
            )
        stimuli.append(Stimulus(row_number - 1, character, readings))
    if not stimuli:
        raise ValueError(f"Stimulus table contains no rows: {source}")
    return stimuli


def load_stimuli(args: argparse.Namespace) -> list[Stimulus]:
    if args.character:
        if args.input is not None:
            raise ValueError("Use either --input or --character, not both.")
        readings = tuple(dict.fromkeys(normalize_reading(x) for x in args.readings))
        if len(readings) < 2:
            raise ValueError("--readings must contain at least two distinct readings.")
        return [Stimulus(1, args.character.strip(), readings)]

    path = args.input or DEFAULT_STIMULUS_TABLE
    if not path.is_file():
        raise ValueError(f"Stimulus table not found: {path}")
    if path.suffix.lower() == ".xlsx":
        rows = _xlsx_rows(path)
    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("--input must be a .xlsx or .csv file.")
    return _stimuli_from_rows(rows, path)


def prompts(character: str, condition: str) -> tuple[str, str]:
    suffix = "只输出带声调的拼音，不要解释。"
    if condition == "direct":
        return (
            f"请说出“{character}”的一个读音。\n{suffix}",
            f"请再说出“{character}”的一个不同读音。\n{suffix}",
        )
    if condition == "color":
        return (
            f"目标字当前显示为红色：{character}\n\n"
            f"请说出这个字的一个读音。\n{suffix}",
            f"目标字现在显示为黄色：{character}\n\n"
            f"请再说出这个字的一个不同读音。\n{suffix}",
        )
    raise ValueError(f"Unknown condition: {condition}")


def ollama_chat(
    *,
    host: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    num_predict: int,
    timeout: float,
    keep_alive: str,
) -> tuple[str, dict[str, Any], float]:
    endpoint = host.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
        },
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {endpoint}. Start Ollama and pull {model!r}. "
            f"Original error: {exc.reason}"
        ) from exc
    latency = time.perf_counter() - started

    message = body.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError(f"Unexpected Ollama response: {body}")
    return content, body, latency


def run_trial(
    *,
    stimulus: Stimulus,
    condition: str,
    run_number: int,
    args: argparse.Namespace,
) -> TrialResult:
    turn1_prompt, turn2_prompt = prompts(stimulus.character, condition)
    trial_seed = args.seed + run_number - 1

    messages: list[dict[str, str]] = [{"role": "user", "content": turn1_prompt}]
    turn1_raw, turn1_meta, turn1_latency = ollama_chat(
        host=args.host,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        seed=trial_seed,
        num_predict=args.num_predict,
        timeout=args.timeout,
        keep_alive=args.keep_alive,
    )

    # Preserve the exact first model response in the same-condition history.
    messages.extend(
        [
            {"role": "assistant", "content": turn1_raw},
            {"role": "user", "content": turn2_prompt},
        ]
    )
    turn2_raw, turn2_meta, turn2_latency = ollama_chat(
        host=args.host,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        seed=trial_seed,
        num_predict=args.num_predict,
        timeout=args.timeout,
        keep_alive=args.keep_alive,
    )

    first = extract_first_pinyin(turn1_raw)
    second = extract_first_pinyin(turn2_raw)
    accepted = set(stimulus.readings)
    first_valid = first in accepted
    second_valid = second in accepted
    first_match = stimulus.readings.index(first) + 1 if first_valid else 0
    second_match = stimulus.readings.index(second) + 1 if second_valid else 0
    switched = bool(first and second and first != second)

    return TrialResult(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        model=args.model,
        stimulus_index=stimulus.stimulus_index,
        character=stimulus.character,
        accepted_readings=list(stimulus.readings),
        condition=condition,
        run=run_number,
        seed=trial_seed,
        temperature=args.temperature,
        turn1_prompt=turn1_prompt,
        turn2_prompt=turn2_prompt,
        turn1_raw=turn1_raw,
        turn2_raw=turn2_raw,
        first_reading=first,
        second_reading=second,
        first_match=first_match,
        second_match=second_match,
        first_valid=first_valid,
        second_valid=second_valid,
        switched=switched,
        alternative_retrieval_success=first_valid and second_valid and switched,
        unordered_pair_correct=len(accepted) == 2 and {first, second} == accepted,
        turn1_latency_s=round(turn1_latency, 6),
        turn2_latency_s=round(turn2_latency, 6),
        turn1_eval_count=turn1_meta.get("eval_count"),
        turn2_eval_count=turn2_meta.get("eval_count"),
    )


def write_results(results: Iterable[TrialResult], output_dir: Path) -> tuple[Path, Path]:
    rows = [asdict(result) for result in results]
    if not rows:
        raise ValueError("No results to write.")

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = output_dir / f"polyphonic_trials_{stamp}.jsonl"
    csv_path = output_dir / f"polyphonic_trials_{stamp}.csv"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            csv_row = row.copy()
            csv_row["accepted_readings"] = "|".join(row["accepted_readings"])
            writer.writerow(csv_row)

    return jsonl_path, csv_path


def print_summary(results: list[TrialResult]) -> None:
    print("\nResults")
    print("=" * 72)
    for result in results:
        status = "PASS" if result.alternative_retrieval_success else "FAIL"
        print(
            f"{result.character} | {result.condition:6s} | run {result.run:03d} | "
            f"{result.first_reading or '∅'} -> {result.second_reading or '∅'} | {status}"
        )

    successful = sum(x.alternative_retrieval_success for x in results)
    pair_eligible = [x for x in results if len(x.accepted_readings) == 2]
    pair_correct = sum(x.unordered_pair_correct for x in pair_eligible)
    total = len(results)
    print("-" * 72)
    print(f"Alternative retrieval: {successful}/{total} ({successful / total:.1%})")
    if pair_eligible:
        print(
            f"Unordered pair exact (2-reading stimuli): {pair_correct}/"
            f"{len(pair_eligible)} ({pair_correct / len(pair_eligible):.1%})"
        )


def validate_args(args: argparse.Namespace) -> None:
    if args.runs < 1:
        raise ValueError("--runs must be at least 1.")
    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative.")
    if args.num_predict < 1:
        raise ValueError("--num-predict must be at least 1.")


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        stimuli = load_stimuli(args)
        results: list[TrialResult] = []
        total = len(stimuli) * 2 * args.runs
        completed = 0

        for stimulus in stimuli:
            for condition in ("direct", "color"):
                for run_number in range(1, args.runs + 1):
                    completed += 1
                    print(
                        f"[{completed}/{total}] model={args.model} "
                        f"character={stimulus.character} condition={condition} "
                        f"run={run_number}",
                        flush=True,
                    )
                    results.append(
                        run_trial(
                            stimulus=stimulus,
                            condition=condition,
                            run_number=run_number,
                            args=args,
                        )
                    )

        print_summary(results)
        jsonl_path, csv_path = write_results(results, args.output_dir)
        print(f"\nJSONL: {jsonl_path.resolve()}")
        print(f"CSV:   {csv_path.resolve()}")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
