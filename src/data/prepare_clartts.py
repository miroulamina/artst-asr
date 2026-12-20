"""Download ClArTTS, prepare 16 kHz manifests, and report corpus statistics.

Run from the repository root:
    python -m src.data.prepare_clartts --output-dir data

The official Hugging Face test split is preserved. Ten percent of the valid
official training split is assigned to validation using a fixed seed.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from config import CONFIG
from src.data.text import normalize_arabic_text


DATASET_ID = "MBZUAI/ClArTTS"
MANIFEST_COLUMNS = ("audio_path", "text", "dialect")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ClArTTS train/validation/test manifests and audio"
    )
    parser.add_argument("--output-dir", type=Path, default=CONFIG.data_dir)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=CONFIG.train.seed)
    parser.add_argument("--dialect", default="CA", help="Label for ClArTTS (Classical Arabic)")
    parser.add_argument("--minimum-total-hours", type=float, default=10.0)
    return parser.parse_args()


def _mono_float32(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples)
    if samples.ndim == 2:
        # soundfile uses [samples, channels]; HF decoders may use [channels, samples].
        if samples.shape[0] <= 8 and samples.shape[1] > samples.shape[0]:
            samples = samples.mean(axis=0)
        else:
            samples = samples.mean(axis=1)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"Expected non-empty mono audio, got shape {samples.shape}")
    samples = samples.astype(np.float32, copy=False)
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite samples")
    return samples


def _decode_audio(audio: Any, row: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    """Read ClArTTS arrays and compatible Hugging Face audio representations."""
    if hasattr(audio, "get_all_samples"):
        decoded = audio.get_all_samples()
        samples = decoded.data.detach().cpu().numpy()
        sample_rate = int(decoded.sample_rate)
        if sample_rate <= 0:
            raise ValueError(f"Invalid source sample rate: {sample_rate}")
        return _mono_float32(samples), sample_rate

    if isinstance(audio, dict) and "array" in audio:
        sample_rate = int(audio.get("sampling_rate") or row.get("sampling_rate") or 0)
        if sample_rate <= 0:
            raise ValueError(f"Invalid source sample rate: {sample_rate}")
        return _mono_float32(audio["array"]), sample_rate

    # MBZUAI/ClArTTS stores `audio` as a numeric array and exposes the source
    # rate in a sibling `sampling_rate` column (it is not a datasets.Audio
    # feature, so casting the column to Audio would fail).
    if isinstance(audio, (np.ndarray, list, tuple)):
        sample_rate = int(row.get("sampling_rate") or 0)
        if sample_rate <= 0:
            raise ValueError(f"Invalid source sample rate: {sample_rate}")
        return _mono_float32(audio), sample_rate

    if isinstance(audio, dict):
        payload = audio.get("bytes")
        source_path = audio.get("path")
    else:
        payload, source_path = None, audio

    if payload is not None:
        samples, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    elif source_path:
        samples, sample_rate = sf.read(str(source_path), dtype="float32", always_2d=True)
    else:
        raise ValueError("Audio row has neither encoded bytes nor a readable path")

    sample_rate = int(sample_rate or row.get("sampling_rate", 0))
    if sample_rate <= 0:
        raise ValueError(f"Could not determine source sample rate (got {sample_rate})")
    return _mono_float32(samples), sample_rate


def _duration_hint(row: Dict[str, Any]) -> float | None:
    try:
        duration = float(row.get("duration"))
    except (TypeError, ValueError):
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def _safe_stem(value: Any, fallback: str) -> str:
    stem = Path(str(value or fallback)).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (stem or fallback)[:80]


def _prepare_split(
    dataset_split: Iterable[Dict[str, Any]],
    source_split: str,
    audio_dir: Path,
    repo_root: Path,
    dialect: str,
) -> Tuple[List[Dict[str, Any]], Counter]:
    rows: List[Dict[str, Any]] = []
    skipped: Counter = Counter()
    audio_dir.mkdir(parents=True, exist_ok=True)

    for index, sample in enumerate(dataset_split):
        text = sample.get("text")
        if not isinstance(text, str) or not text.strip():
            skipped["empty_transcript"] += 1
            continue
        cleaned_text = normalize_arabic_text(text)
        if not cleaned_text:
            skipped["empty_after_text_cleaning"] += 1
            continue

        hint = _duration_hint(sample)
        if hint is not None and hint > CONFIG.data.max_audio_duration_sec:
            skipped["over_40_seconds"] += 1
            continue

        try:
            wav, source_rate = _decode_audio(sample.get("audio"), sample)
            duration = wav.size / source_rate
            if duration < CONFIG.data.min_audio_duration_sec:
                skipped["under_minimum_duration"] += 1
                continue
            if duration > CONFIG.data.max_audio_duration_sec:
                skipped["over_40_seconds"] += 1
                continue
            if source_rate != CONFIG.data.sample_rate:
                wav = librosa.resample(
                    wav,
                    orig_sr=source_rate,
                    target_sr=CONFIG.data.sample_rate,
                    res_type="soxr_hq",
                )
            wav = _mono_float32(wav)
            if wav.size > CONFIG.data.max_audio_samples:
                wav = wav[: CONFIG.data.max_audio_samples]

            audio_value = sample.get("audio")
            audio_path = audio_value.get("path") if isinstance(audio_value, dict) else None
            source_name = sample.get("file") or audio_path or f"clip_{index}"
            filename = f"{source_split}-{index:05d}-{_safe_stem(source_name, f'clip_{index}')}.wav"
            output_path = audio_dir / filename
            sf.write(output_path, wav, CONFIG.data.sample_rate, subtype="PCM_16")
        except Exception as exc:
            # The corpus can contain malformed rows; preserve the reason in the
            # report while allowing the rest of the split to be prepared.
            skipped[f"decode_or_write_error: {type(exc).__name__}: {exc}"] += 1
            continue

        try:
            relative_path = output_path.resolve().relative_to(repo_root)
            manifest_path = relative_path.as_posix()
        except ValueError:
            manifest_path = Path(os.path.relpath(output_path.resolve(), repo_root)).as_posix()

        rows.append(
            {
                "audio_path": manifest_path,
                "text": cleaned_text,
                "dialect": dialect,
                "duration_seconds": wav.size / CONFIG.data.sample_rate,
            }
        )

    return rows, skipped


def _write_manifest(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=(*MANIFEST_COLUMNS, "duration_seconds")).drop(
        columns=["duration_seconds"], errors="ignore"
    ).to_csv(path, index=False, encoding="utf-8")


def _split_train_validation(
    rows: List[Dict[str, Any]], val_ratio: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 2:
        raise ValueError("At least two valid training clips are required for a train/val split")
    val_count = min(len(shuffled) - 1, max(1, round(len(shuffled) * val_ratio)))
    validation = shuffled[:val_count]
    train = shuffled[val_count:]
    return train, validation


def _duration_plot(rows_by_split: Dict[str, List[Dict[str, Any]]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for split_name, rows in rows_by_split.items():
        if rows:
            durations = [row["duration_seconds"] for row in rows]
            ax.hist(durations, bins=40, alpha=0.5, label=f"{split_name} (n={len(rows)})")
    ax.set(title="ClArTTS clip duration distribution", xlabel="Duration (seconds)", ylabel="Clips")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0.05 <= args.val_ratio <= 0.10:
        raise SystemExit("--val-ratio must be between 0.05 and 0.10")
    if args.minimum_total_hours < 0:
        raise SystemExit("--minimum-total-hours cannot be negative")

    from datasets import load_dataset

    output_dir = args.output_dir.expanduser().resolve()
    repo_root = Path.cwd().resolve()
    audio_dir = output_dir / "clartts" / "audio"
    print(f"Loading {args.dataset_id}; the corpus download is about 3.2 GB.")
    dataset = load_dataset(args.dataset_id)
    if "train" not in dataset or "test" not in dataset:
        raise ValueError("ClArTTS must provide official 'train' and 'test' splits")

    train_rows, train_skipped = _prepare_split(
        dataset["train"], "train", audio_dir, repo_root, args.dialect
    )
    test_rows, test_skipped = _prepare_split(
        dataset["test"], "test", audio_dir, repo_root, args.dialect
    )
    train_rows, val_rows = _split_train_validation(train_rows, args.val_ratio, args.seed)
    rows_by_split = {"train": train_rows, "val": val_rows, "test": test_rows}

    for split_name, rows in rows_by_split.items():
        _write_manifest(rows, output_dir / f"{split_name}.csv")

    stats = {
        "dataset_id": args.dataset_id,
        "license": "CC BY 4.0",
        "language_variety": "Classical Arabic (CA)",
        "sample_rate_hz": CONFIG.data.sample_rate,
        "max_clip_seconds": CONFIG.data.max_audio_duration_sec,
        "validation_ratio_of_valid_official_train": args.val_ratio,
        "seed": args.seed,
        "skipped": {
            "official_train": dict(train_skipped),
            "official_test": dict(test_skipped),
        },
        "splits": {},
    }
    total_hours = 0.0
    for split_name, rows in rows_by_split.items():
        seconds = sum(row["duration_seconds"] for row in rows)
        hours = seconds / 3600.0
        total_hours += hours
        stats["splits"][split_name] = {
            "clips": len(rows),
            "hours": round(hours, 4),
            "duration_seconds": round(seconds, 2),
        }
    stats["total_hours"] = round(total_hours, 4)

    report_dir = output_dir / "clartts"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _duration_plot(rows_by_split, report_dir / "duration_histogram.png")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if total_hours < args.minimum_total_hours:
        raise SystemExit(
            f"Prepared corpus has {total_hours:.2f} hours, below the required "
            f"{args.minimum_total_hours:.2f} hours. Review skipped rows and corpus version."
        )


if __name__ == "__main__":
    main()
