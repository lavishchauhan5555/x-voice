"""Prepare X-Voice Stage 2 data from the per-language custom raw.arrow layout.

The source ``text`` values must already use the Stage 1 IPA/tokenizer text
representation. This avoids phonemizing those rows a second time.
"""

import argparse
import bisect
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from datasets import Dataset
from datasets.arrow_writer import ArrowWriter


FOLDER_TO_LANGUAGE_ID = {
    "bodo": "bd",
    "manipuri": "mn",
    "santali": "st",
    "chakma": "ck",
    "garo": "gr",
    "nagamese": "ng",
}


def _finish_writer(writer):
    if writer is not None:
        writer.finalize()


def merge_sources(input_roots, vocab_path, output_dir, language=None, start_row=0, limit_rows=None):
    vocab_path = Path(vocab_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")

    sources = []
    for input_root in map(Path, input_roots):
        if not input_root.is_dir():
            raise FileNotFoundError(f"Input root not found: {input_root}")
        for arrow_path in sorted(input_root.rglob("raw.arrow")):
            folder_lang = FOLDER_TO_LANGUAGE_ID.get(arrow_path.parent.name.lower())
            if language and folder_lang != language:
                continue
            wav_dir = arrow_path.parent / "wavs"
            duration_path = arrow_path.parent / "duration.json"
            if not wav_dir.is_dir():
                raise FileNotFoundError(f"Missing WAV folder: {wav_dir}")
            sources.append((arrow_path, wav_dir, duration_path, folder_lang))

    if not sources:
        raise FileNotFoundError(
            "No matching per-language raw.arrow files found. Check input roots, "
            "folder names, and the selected language."
        )

    output_arrow = output_dir / "raw.arrow"
    duration_values = []
    expected_columns = None
    writer = None
    total_rows = 0
    matching_row_index = 0
    try:
        for arrow_path, wav_dir, duration_path, folder_lang in sources:
            source = Dataset.from_file(str(arrow_path))
            columns = set(source.column_names) | {"language_id", "duration"}
            if "audio_path" not in source.column_names or "text" not in source.column_names:
                raise ValueError(f"{arrow_path} must contain audio_path and text columns")
            if expected_columns is None:
                expected_columns = columns
                writer = ArrowWriter(path=str(output_arrow), writer_batch_size=256)
            elif columns != expected_columns:
                raise ValueError(
                    f"Arrow columns differ in {arrow_path}: expected "
                    f"{sorted(expected_columns)}, got {sorted(columns)}"
                )

            durations = []
            use_json_durations = False
            if duration_path.is_file():
                raw_duration_data = json.loads(duration_path.read_text(encoding="utf-8"))
                durations = (
                    raw_duration_data.get("duration", [])
                    if isinstance(raw_duration_data, dict)
                    else raw_duration_data
                )
                use_json_durations = len(durations) == len(source)
                if durations and not use_json_durations:
                    print(
                        f"[{arrow_path.parent.name}] duration count {len(durations)} "
                        f"does not match Arrow rows {len(source)}; use row/WAV durations."
                    )

            wav_by_name = None

            for index, row in enumerate(source):
                original_path = Path(str(row["audio_path"]))
                if original_path.is_file():
                    resolved_wav = original_path.resolve()
                else:
                    if wav_by_name is None:
                        wav_by_name = defaultdict(list)
                        for wav_path in wav_dir.rglob("*"):
                            if wav_path.is_file() and wav_path.suffix.lower() == ".wav":
                                wav_by_name[wav_path.name].append(wav_path)
                    matches = wav_by_name.get(original_path.name, [])
                    if not matches:
                        raise FileNotFoundError(
                            f"No matching WAV for {row['audio_path']} under {wav_dir}"
                        )
                    if len(matches) > 1:
                        raise ValueError(
                            f"Ambiguous WAV filename {original_path.name} under {wav_dir}; "
                            "make filenames unique or resolve paths using subfolders."
                        )
                    resolved_wav = matches[0].resolve()

                row["audio_path"] = str(resolved_wav)
                existing_language = row.get("language_id")
                language_id = str(existing_language or folder_lang or "")
                if not language_id:
                    raise ValueError(
                        f"No language_id in rows and no folder mapping for "
                        f"{arrow_path.parent.name!r}"
                    )
                if language and language_id != language:
                    continue
                selected_index = matching_row_index
                matching_row_index += 1
                if selected_index < start_row:
                    continue
                if limit_rows is not None and selected_index >= start_row + limit_rows:
                    continue
                row["language_id"] = language_id

                row_duration = row.get("duration")
                if use_json_durations:
                    duration = float(durations[index])
                elif row_duration is not None and float(row_duration) > 0:
                    duration = float(row_duration)
                else:
                    duration = float(sf.info(str(resolved_wav)).duration)
                row["duration"] = duration

                writer.write(row)
                duration_values.append(duration)
                total_rows += 1

            print(f"[{arrow_path.parent.name}] read {len(source):,} rows")
    except Exception:
        _finish_writer(writer)
        raise
    else:
        _finish_writer(writer)

    if not total_rows:
        raise ValueError("No rows matched the selected language.")
    shutil.copy2(vocab_path, output_dir / "vocab.txt")
    (output_dir / "duration.json").write_text(
        json.dumps({"duration": duration_values}, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Merged {total_rows:,} rows to {output_dir}")


def _read_rows(dataset_dir):
    dataset_dir = Path(dataset_dir)
    arrow_path = dataset_dir / "raw.arrow"
    if not arrow_path.is_file():
        raise FileNotFoundError(f"Missing merged raw.arrow: {arrow_path}")
    dataset = Dataset.from_file(str(arrow_path))
    meta = json.loads((dataset_dir / "duration.json").read_text(encoding="utf-8"))
    durations = meta["duration"]
    if len(durations) != len(dataset):
        raise ValueError("duration.json row count does not match raw.arrow")
    return dataset, durations


def prepare_generation_data(source_dir, output_root, dataset_name, language=None, seed=666):
    """Build rows where each row's own audio is the prompt voice reference.

    Inference conditions on ``audio_path`` and saves output under ``rel_path``;
    ``prepare_sft_data`` then pairs that prompt with the same row's target WAV.
    """
    source, durations = _read_rows(source_dir)
    selected = []
    text_pools = defaultdict(list)
    for index, row in enumerate(source):
        lang = str(row.get("language_id", ""))
        if language and lang != language:
            continue
        raw_text = row.get("text")
        if raw_text is None:
            continue
        text = str(raw_text).strip()
        duration = float(durations[index])
        if not text or not 0.3 <= duration <= 30:
            continue
        selected.append((index, row, duration, text, lang))
        text_pools[lang].append((index, text, len(text.encode("utf-8"))))

    if not selected:
        raise ValueError("No non-empty text/audio rows matched the language and duration filters")

    rng = random.Random(seed)
    pool_by_lang = {}
    lengths_by_lang = {}
    for lang, pool in text_pools.items():
        pool.sort(key=lambda item: item[2])
        pool_by_lang[lang] = pool
        lengths_by_lang[lang] = [item[2] for item in pool]

    output_dir = Path(output_root) / f"{dataset_name}_custom_gp"
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = ArrowWriter(path=str(output_dir / "raw.arrow"), writer_batch_size=256)
    frame_lengths = []
    valid_rows = 0
    try:
        for source_index, row, duration, ref_text, lang in selected:
            ref_bytes = max(1, len(ref_text.encode("utf-8")))
            pool = pool_by_lang[lang]
            lengths = lengths_by_lang[lang]
            low, high = ref_bytes * 0.1, ref_bytes * 0.4
            start = bisect.bisect_left(lengths, low)
            end = bisect.bisect_right(lengths, high)
            if start == end or (end - start == 1 and pool[start][0] == source_index):
                start, end = 0, len(pool)
            picked = None
            for _ in range(8):
                candidate = pool[rng.randrange(start, end)]
                if candidate[0] != source_index:
                    picked = candidate
                    break
            if picked is None and end - start > 1:
                picked = next(item for item in pool[start:end] if item[0] != source_index)
            gen_text = picked[1] if picked else ref_text
            gen_bytes = max(1, len(gen_text.encode("utf-8")))

            ref_frames = int(duration * 24_000 / 256)
            total_mel_len = ref_frames + max(1, int(ref_frames * gen_bytes / ref_bytes))
            if total_mel_len > 8192:
                continue

            audio_name = Path(str(row["audio_path"])).name
            rel_path = f"{lang}/{source_index:09d}_{audio_name}"
            writer.write({
                "ref_text": ref_text,
                "gen_text": gen_text,
                "ref_text_ipa": ref_text,
                "gen_text_ipa": gen_text,
                "duration": duration,
                "total_mel_len": total_mel_len,
                "language_id": lang,
                "rel_path": rel_path,
                "audio_path": str(row["audio_path"]),
            })
            frame_lengths.append(total_mel_len)
            valid_rows += 1
    except Exception:
        writer.finalize()
        raise
    else:
        writer.finalize()

    if not valid_rows:
        raise ValueError("No rows fit Stage 2's 8192-frame limit")
    (output_dir / "duration.json").write_text(
        json.dumps({"duration": frame_lengths}, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(Path(source_dir) / "vocab.txt", output_dir / "vocab.txt")
    print(f"Generation rows: {valid_rows:,}; saved to {output_dir}")


def prepare_sft_data(generation_dir, prompt_root, output_root, dataset_name):
    generation_dir = Path(generation_dir)
    prompt_root = Path(prompt_root)
    output_dir = Path(output_root) / f"{dataset_name}_custom_sft"
    output_dir.mkdir(parents=True, exist_ok=True)
    gp_dataset, _ = _read_rows(generation_dir)
    writer = ArrowWriter(path=str(output_dir / "raw.arrow"), writer_batch_size=256)
    durations, prompt_frames = [], []
    valid_rows, failed_rows = 0, 0
    try:
        for row in gp_dataset:
            rel_no_suffix = str(Path(row["rel_path"]).with_suffix(""))
            pt_path = prompt_root / f"{rel_no_suffix}.pt"
            json_path = prompt_root / f"{rel_no_suffix}.json"
            if not pt_path.is_file() or not json_path.is_file():
                failed_rows += 1
                continue
            try:
                metadata = json.loads(json_path.read_text(encoding="utf-8"))
                frames = int(metadata["gen_len"])
                prompt_text = str(metadata["text_ipa"])
            except (OSError, ValueError, KeyError, TypeError):
                failed_rows += 1
                continue

            target_text = str(row["ref_text_ipa"])
            duration = float(row["duration"])
            # Keep the original WAV as the target paired with its generated prompt.
            writer.write({
                "audio_path": str(row["audio_path"]),
                "text": target_text,
                "total_text": prompt_text + "_ _" + target_text,
                "duration": duration,
                "language_id": str(row["language_id"]),
                "prompt_path": str(pt_path.resolve()),
                "prompt_frames": frames,
                "rel_path": str(row["rel_path"]),
            })
            durations.append(duration)
            prompt_frames.append(frames)
            valid_rows += 1
    except Exception:
        writer.finalize()
        raise
    else:
        writer.finalize()

    if not valid_rows:
        raise ValueError("No prompt pairs were found; check generation completion and paths")
    (output_dir / "duration.json").write_text(json.dumps({
        "duration": durations,
        "prompt_frames": prompt_frames,
        "total_samples": valid_rows,
        "total_hours": sum(durations) / 3600,
    }, ensure_ascii=False), encoding="utf-8")
    vocab_path = generation_dir / "vocab.txt"
    if vocab_path.is_file():
        shutil.copy2(vocab_path, output_dir / "vocab.txt")
    print(f"SFT rows: {valid_rows:,}; missing/corrupt prompt pairs: {failed_rows:,}; saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    merge = subparsers.add_parser("merge", help="Merge per-language Stage 1 raw.arrow files")
    merge.add_argument("--input-roots", nargs="+", required=True)
    merge.add_argument("--vocab", required=True)
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--language", choices=sorted(FOLDER_TO_LANGUAGE_ID.values()))
    merge.add_argument("--start-row", type=int, default=0)
    merge.add_argument("--limit-rows", type=int)

    gen = subparsers.add_parser("prepare-gen", help="Prepare IPA-ready Stage 2 prompt-inference rows")
    gen.add_argument("--source-dir", required=True)
    gen.add_argument("--output-root", required=True)
    gen.add_argument("--dataset-name", required=True)
    gen.add_argument("--language", choices=sorted(FOLDER_TO_LANGUAGE_ID.values()))
    gen.add_argument("--seed", type=int, default=666)

    sft = subparsers.add_parser("prepare-sft", help="Build SFT Arrow rows from generated prompt files")
    sft.add_argument("--generation-dir", required=True)
    sft.add_argument("--prompt-root", required=True)
    sft.add_argument("--output-root", required=True)
    sft.add_argument("--dataset-name", required=True)

    args = parser.parse_args()
    if args.command == "merge":
        merge_sources(args.input_roots, args.vocab, args.output_dir, args.language, args.start_row, args.limit_rows)
    elif args.command == "prepare-gen":
        prepare_generation_data(args.source_dir, args.output_root, args.dataset_name, args.language, args.seed)
    else:
        prepare_sft_data(args.generation_dir, args.prompt_root, args.output_root, args.dataset_name)


if __name__ == "__main__":
    main()
