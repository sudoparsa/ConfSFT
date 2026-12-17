"""Training and validation problems.

The paper uses AIME 2000--2023 for training and AIME 2024 for validation.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

import json as _json

import pandas as pd
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk


BOXED_RE = re.compile(r"\\boxed\{")
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Unboxed completions often trail the final number with a bit of wrap-up; past
# this many characters the "last number" is probably not the answer.
FINAL_ANSWER_MAX_TRAILING_CHARS = 160

# Known field mappings for local dataset files (by basename).
_LOCAL_FIELD_MAP: dict[str, tuple[str, str]] = {
    "aime_2024_problems.parquet": ("Problem", "Answer"),
    "aime2025-I.jsonl":           ("problem", "answer"),
    "aime2025-II.jsonl":          ("problem", "answer"),
    "gpqa_diamond.csv":           ("Question", "Correct Answer"),
    "gpqa_main.csv":              ("Question", "Correct Answer"),
    "gpqa_extended.csv":          ("Question", "Correct Answer"),
    "AIME_Dataset_1983_2024.csv": ("Question", "Answer"),
}

# HuggingFace hub dataset configs (split + field names).
_HF_CONFIGS: dict[str, dict] = {
    "HuggingFaceH4/MATH-500":          {"split": "test",  "q": "problem",  "a": None},
    "AI-MO/aimo-validation-aime":      {"split": "train", "q": "problem",  "a": "answer"},
    "HuggingFaceH4/aime_2025":         {"split": "train", "q": "problem",  "a": "answer"},
    "Idavidrein/gpqa":                 {"split": "gpqa_diamond", "q": "Question", "a": "Correct Answer"},
}


@dataclass
class MathDataArgs:
    train_dataset_name: str = "HuggingFaceH4/MATH-500"
    train_split: str = "test"
    eval_dataset_name: str = "HuggingFaceH4/MATH-500"
    eval_split: str = "test"
    # Optional second eval dataset (e.g. GPQA alongside AIME2025).
    eval_dataset_name_2: Optional[str] = None
    eval_split_2: str = "train"
    max_train_samples: Optional[int] = 250
    max_eval_samples: Optional[int] = 250
    data_seed: int = 42
    dataset_cache_dir: Optional[str] = None
    download_mode: Optional[str] = None
    # Optional inclusive year range for the TRAIN set only (e.g. 2020..2024 for
    # the last-5-years AIME ablation). Applied to a local file that has a "Year"
    # column, or a year parseable from an "ID" column. None disables filtering.
    train_min_year: Optional[int] = None
    train_max_year: Optional[int] = None


def extract_boxed_answer(text: str) -> str:
    """Extract the last \\boxed{...} payload, handling one level of nesting."""
    if not text:
        return ""
    matches = list(BOXED_RE.finditer(text))
    if not matches:
        return str(text).strip()
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else text[start:].strip()


def extract_final_math_answer(completion: str) -> str:
    """Extract a numeric (or boxed) final answer from a completion.

    Prefer the last ``\\boxed{...}`` payload: first number inside the box if any,
    otherwise the payload itself (for non-numeric boxed answers). If the model
    never boxed, take the last number near the end of the completion. Without
    this fallback, ``extract_boxed_answer`` returns the whole trace, so unboxed
    but numerically correct answers are scored wrong.
    """
    text = completion or ""
    if BOXED_RE.search(text):
        payload = extract_boxed_answer(text)
        matches = list(NUMBER_RE.finditer(payload))
        if matches:
            return matches[0].group(0).replace(",", "")
        return payload.strip()
    matches = list(NUMBER_RE.finditer(text))
    if not matches:
        return ""
    match = matches[-1]
    if len(text) - match.end() > FINAL_ANSWER_MAX_TRAILING_CHARS:
        return ""
    return match.group(0).replace(",", "")


def _load_local_file(path: str) -> tuple[pd.DataFrame, str, Optional[str]]:
    """Load a local dataset file and return (df, q_field, a_field)."""
    fname = os.path.basename(path)
    ext = os.path.splitext(fname)[1].lower()

    if ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext in (".json", ".jsonl"):
        df = pd.read_json(path, lines=True)
    elif ext == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported local file extension: {ext}")

    q_field, a_field = _LOCAL_FIELD_MAP.get(fname, (None, None))
    # Validate mapped fields against actual columns; fall back to auto-detection if missing.
    if q_field is not None and q_field not in df.columns:
        q_field = None
    if a_field is not None and a_field not in df.columns:
        a_field = None
    if q_field is None:
        q_field = next(
            (c for c in ["problem", "Problem", "question", "Question", "prompt"] if c in df.columns),
            df.columns[0],
        )
    if a_field is None:
        a_field = next(
            (c for c in ["answer", "Answer", "Correct Answer", "solution"] if c in df.columns),
            None,
        )
    import logging as _logging
    _logging.getLogger(__name__).info(
        "Loaded %s: columns=%s  q_field=%r  a_field=%r  rows=%d",
        fname, list(df.columns), q_field, a_field, len(df),
    )
    return df, q_field, a_field


def _df_to_dataset(df: pd.DataFrame, q_field: str, a_field: Optional[str]) -> Dataset:
    records = []
    for _, row in df.iterrows():
        q = str(row[q_field]).strip()
        a = ""
        if a_field and a_field in df.columns:
            val = row[a_field]
            a = extract_boxed_answer(str(val)) if "solution" in a_field.lower() else str(val).strip()
        records.append({"problem": q, "answer": a})
    return Dataset.from_list(records)


def _filter_by_year(df: pd.DataFrame, year_range: tuple[int, int]) -> pd.DataFrame:
    """Keep rows whose year is within the inclusive [lo, hi] range.

    Uses a "Year" column if present; otherwise parses a 4-digit year from an
    "ID"-like column (e.g. "2024-I-3"). If neither is available the filter is
    skipped (the file is returned unchanged) with a warning — this lets a
    year-less file (e.g. the single-year AIME 2024 parquet) be concatenated with
    a multi-year file under the same year_range, contributing all its rows.
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)
    lo, hi = year_range
    year_col = next((c for c in df.columns if str(c).strip().lower() == "year"), None)
    if year_col is not None:
        years = pd.to_numeric(df[year_col], errors="coerce")
    else:
        id_col = next(
            (c for c in df.columns if str(c).strip().lower() in ("id", "problem_id", "identifier")),
            None,
        )
        if id_col is None:
            _log.warning(
                "Year filter [%d, %d] requested but no 'Year'/'ID' column "
                "(columns=%s); keeping all %d rows unfiltered.",
                lo, hi, list(df.columns), len(df),
            )
            return df.reset_index(drop=True)
        years = pd.to_numeric(
            df[id_col].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
        )
    mask = years.between(lo, hi)
    filtered = df[mask].reset_index(drop=True)
    _log.info("Year filter [%d, %d]: kept %d / %d rows", lo, hi, len(filtered), len(df))
    return filtered


def _load_source(
    name_or_path: str,
    split: str,
    cache_dir: Optional[str],
    download_mode: Optional[str],
    year_range: Optional[tuple[int, int]] = None,
) -> Dataset:
    # Support a JSON array of local file paths — load each and concatenate.
    stripped = name_or_path.strip()
    if stripped.startswith("["):
        paths = _json.loads(stripped)
        parts = [_load_source(p, split, cache_dir, download_mode, year_range) for p in paths]
        return concatenate_datasets(parts)

    if os.path.exists(name_or_path):
        if os.path.isdir(name_or_path):
            try:
                return load_from_disk(name_or_path)
            except Exception:
                return load_dataset(
                    name_or_path,
                    split=split,
                    cache_dir=cache_dir,
                    download_mode=download_mode,
                )
        df, q_field, a_field = _load_local_file(name_or_path)
        if year_range is not None:
            df = _filter_by_year(df, year_range)
        return _df_to_dataset(df, q_field, a_field)

    return load_dataset(
        name_or_path,
        split=split,
        cache_dir=cache_dir,
        download_mode=download_mode,
    )


def _standardize(ds: Dataset, max_samples: Optional[int], seed: int) -> Dataset:
    def map_one(ex):
        problem = ex.get("problem") or ex.get("question") or ex.get("Question") or ex.get("prompt")
        if isinstance(problem, list):
            problem = problem[-1]["content"]
        answer = ex.get("answer") or ex.get("Answer") or ex.get("Correct Answer")
        if not answer and ex.get("solution"):
            answer = extract_boxed_answer(str(ex["solution"]))
        return {"problem": str(problem).strip(), "answer": str(answer or "").strip()}

    # Skip map if already standardized (local file path went through _df_to_dataset).
    if set(ds.column_names) == {"problem", "answer"}:
        pass
    else:
        ds = ds.map(map_one, remove_columns=ds.column_names)

    ds = ds.filter(lambda ex: bool(ex["problem"]))
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    return ds


def load_single_dataset(
    name_or_path: str,
    split: str,
    max_samples: Optional[int],
    seed: int,
    cache_dir: Optional[str] = None,
    download_mode: Optional[str] = None,
    year_range: Optional[tuple[int, int]] = None,
) -> Dataset:
    """Load and standardize a single dataset by HF hub name or local file path."""
    ds = _load_source(name_or_path, split, cache_dir, download_mode, year_range)
    return _standardize(ds, max_samples, seed)


def _train_year_range(args: MathDataArgs) -> Optional[tuple[int, int]]:
    if args.train_min_year is None and args.train_max_year is None:
        return None
    lo = args.train_min_year if args.train_min_year is not None else -10**9
    hi = args.train_max_year if args.train_max_year is not None else 10**9
    return (lo, hi)


def load_math_datasets(args: MathDataArgs) -> tuple[Dataset, Dataset]:
    train = load_single_dataset(
        args.train_dataset_name,
        args.train_split,
        args.max_train_samples,
        args.data_seed,
        args.dataset_cache_dir,
        args.download_mode,
        _train_year_range(args),
    )
    eval_ds = load_single_dataset(
        args.eval_dataset_name,
        args.eval_split,
        args.max_eval_samples,
        args.data_seed + 1,
        args.dataset_cache_dir,
        args.download_mode,
    )
    return train, eval_ds


def load_extra_eval_dataset(args: MathDataArgs) -> Optional[Dataset]:
    """Load the optional second eval dataset (eval_dataset_name_2), or None."""
    if not args.eval_dataset_name_2:
        return None
    return load_single_dataset(
        args.eval_dataset_name_2,
        args.eval_split_2,
        args.max_eval_samples,
        args.data_seed + 2,
        args.dataset_cache_dir,
        args.download_mode,
    )
