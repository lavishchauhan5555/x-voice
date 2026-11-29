# %% [markdown]
# # Prepare X-Voice Stage 2 data from your Kaggle `raw.arrow` files
#
# This notebook uses your per-language layout: each language folder contains `raw.arrow`, `duration.json`, and `wavs/`. It keeps Stage 1's already-tokenized `text`, your multilingual custom vocabulary, and the six added language IDs (`bd`, `mn`, `st`, `ck`, `gr`, `ng`). It generates prompts with your Stage 1 fine-tuned checkpoint, then creates Stage 2 SFT data.
#
# The notebook downloads your Stage 1 checkpoint and vocabulary from `lavish5555/xvoice-multilingual`. Attach the two audio datasets under **Add Input**, and enable a GPU plus Internet.# %% [markdown]
# ## Cell 1 ? Set input paths and language coverage
#
# The notebook defaults to **all six languages**. Change `LANGUAGE_FILTER` only if you need smaller output shards. `MAX_ROWS = None` includes every row.# %%
from pathlib import Path
import os, json

INPUT_ROOTS = [
    Path('/kaggle/input/datasets/lavishchauhan5555/indicvoices-r-f5tts'),
    Path('/kaggle/input/datasets/lavishchauhan5555/vaani-tribal-f5tts'),
]
HF_REPO_ID = 'lavish5555/xvoice-multilingual'
CHECKPOINT_FILENAME = 'model_last.pt'
VOCAB_FILENAME = 'vocab_multilingual.txt'

LANGUAGE_FILTER = None  # None prepares all six; optional: bd, mn, st, ck, gr, ng
START_ROW = 0
MAX_ROWS = None  # None includes every row
DATASET_NAME = (f'XVoice_{LANGUAGE_FILTER}_{START_ROW:08d}' if LANGUAGE_FILTER else f'XVoice_All6_{START_ROW:08d}')
OUTPUT_BUNDLE = Path('/kaggle/working/stage2_bundle')
S1_CONFIG_NAME = 'XVoice_6_Language_S1'
S1_STEP = 1  # internal checkpoint alias for inference_gp.py
# %% [markdown]
# ## Cell 2 ? Confirm GPU and attached files# %%
import torch

print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), 'Enable a GPU accelerator in Kaggle settings.'
for path in INPUT_ROOTS:
    assert path.is_dir(), f'Missing input dataset: {path}'
# %% [markdown]
# ## Cell 3 ? Find the six per-language Arrow sources
#
# This scan checks the exact folder names used by the language mapping. All six IDs must be present for an all-language run.# %%
FOLDER_TO_LANGUAGE_ID = {
    'bodo': 'bd', 'manipuri': 'mn', 'santali': 'st',
    'chakma': 'ck', 'garo': 'gr', 'nagamese': 'ng',
}
raw_files = sorted(p for root in INPUT_ROOTS for p in root.rglob('raw.arrow'))
found_languages = {FOLDER_TO_LANGUAGE_ID[p.parent.name.lower()] for p in raw_files if p.parent.name.lower() in FOLDER_TO_LANGUAGE_ID}
print('raw.arrow files found:', len(raw_files))
for path in raw_files:
    language = FOLDER_TO_LANGUAGE_ID.get(path.parent.name.lower(), 'unknown')
    print(language, path, 'wavs:', (path.parent / 'wavs').is_dir(), 'duration:', (path.parent / 'duration.json').is_file())
if LANGUAGE_FILTER is None:
    missing_languages = set(FOLDER_TO_LANGUAGE_ID.values()) - found_languages
    assert not missing_languages, f'Missing language folders: {sorted(missing_languages)}'
else:
    assert LANGUAGE_FILTER in found_languages, f'No raw.arrow folder mapped to {LANGUAGE_FILTER}'
# %% [markdown]
# ## Cell 4 ? Clone and install your X-Voice repository
#
# This uses the same GitHub repository as your Stage 1 inference notebook.# %%
%cd /kaggle/working
!git clone https://github.com/lavishchauhan5555/x-voice.git /kaggle/working/X-Voice
%cd /kaggle/working/X-Voice
!apt-get -qq update && apt-get -qq install -y ffmpeg espeak-ng
!python -m pip install -q -e .
# %% [markdown]
# ## Cell 4A ? Install the Stage 2 preparation helper
#
# This notebook writes its helper script into the cloned repository. It works even if that helper has not been pushed to GitHub yet.
# %%
from pathlib import Path

helper_path = Path('/kaggle/working/X-Voice/src/x_voice/train/datasets/prepare_custom_arrow_s2.py')
helper_path.parent.mkdir(parents=True, exist_ok=True)
helper_path.write_text('"""Prepare X-Voice Stage 2 data from the per-language custom raw.arrow layout.\n\nThe source ``text`` values must already use the Stage 1 IPA/tokenizer text\nrepresentation. This avoids phonemizing those rows a second time.\n"""\n\nimport argparse\nimport bisect\nimport json\nimport random\nimport shutil\nfrom collections import defaultdict\nfrom pathlib import Path\n\nimport soundfile as sf\nfrom datasets import Dataset\nfrom datasets.arrow_writer import ArrowWriter\n\n\nFOLDER_TO_LANGUAGE_ID = {\n    "bodo": "bd",\n    "manipuri": "mn",\n    "santali": "st",\n    "chakma": "ck",\n    "garo": "gr",\n    "nagamese": "ng",\n}\n\n\ndef _finish_writer(writer):\n    if writer is not None:\n        writer.finalize()\n\n\ndef merge_sources(input_roots, vocab_path, output_dir, language=None, start_row=0, limit_rows=None):\n    vocab_path = Path(vocab_path)\n    output_dir = Path(output_dir)\n    output_dir.mkdir(parents=True, exist_ok=True)\n    if not vocab_path.is_file():\n        raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")\n\n    sources = []\n    for input_root in map(Path, input_roots):\n        if not input_root.is_dir():\n            raise FileNotFoundError(f"Input root not found: {input_root}")\n        for arrow_path in sorted(input_root.rglob("raw.arrow")):\n            folder_lang = FOLDER_TO_LANGUAGE_ID.get(arrow_path.parent.name.lower())\n            if language and folder_lang != language:\n                continue\n            wav_dir = arrow_path.parent / "wavs"\n            duration_path = arrow_path.parent / "duration.json"\n            if not wav_dir.is_dir():\n                raise FileNotFoundError(f"Missing WAV folder: {wav_dir}")\n            sources.append((arrow_path, wav_dir, duration_path, folder_lang))\n\n    if not sources:\n        raise FileNotFoundError(\n            "No matching per-language raw.arrow files found. Check input roots, "\n            "folder names, and the selected language."\n        )\n\n    output_arrow = output_dir / "raw.arrow"\n    duration_values = []\n    expected_columns = None\n    writer = None\n    total_rows = 0\n    matching_row_index = 0\n    try:\n        for arrow_path, wav_dir, duration_path, folder_lang in sources:\n            source = Dataset.from_file(str(arrow_path))\n            columns = set(source.column_names) | {"language_id", "duration"}\n            if "audio_path" not in source.column_names or "text" not in source.column_names:\n                raise ValueError(f"{arrow_path} must contain audio_path and text columns")\n            if expected_columns is None:\n                expected_columns = columns\n                writer = ArrowWriter(path=str(output_arrow), writer_batch_size=256)\n            elif columns != expected_columns:\n                raise ValueError(\n                    f"Arrow columns differ in {arrow_path}: expected "\n                    f"{sorted(expected_columns)}, got {sorted(columns)}"\n                )\n\n            durations = []\n            use_json_durations = False\n            if duration_path.is_file():\n                raw_duration_data = json.loads(duration_path.read_text(encoding="utf-8"))\n                durations = (\n                    raw_duration_data.get("duration", [])\n                    if isinstance(raw_duration_data, dict)\n                    else raw_duration_data\n                )\n                use_json_durations = len(durations) == len(source)\n                if durations and not use_json_durations:\n                    print(\n                        f"[{arrow_path.parent.name}] duration count {len(durations)} "\n                        f"does not match Arrow rows {len(source)}; use row/WAV durations."\n                    )\n\n            wav_by_name = None\n\n            for index, row in enumerate(source):\n                original_path = Path(str(row["audio_path"]))\n                if original_path.is_file():\n                    resolved_wav = original_path.resolve()\n                else:\n                    if wav_by_name is None:\n                        wav_by_name = defaultdict(list)\n                        for wav_path in wav_dir.rglob("*"):\n                            if wav_path.is_file() and wav_path.suffix.lower() == ".wav":\n                                wav_by_name[wav_path.name].append(wav_path)\n                    matches = wav_by_name.get(original_path.name, [])\n                    if not matches:\n                        raise FileNotFoundError(\n                            f"No matching WAV for {row[\'audio_path\']} under {wav_dir}"\n                        )\n                    if len(matches) > 1:\n                        raise ValueError(\n                            f"Ambiguous WAV filename {original_path.name} under {wav_dir}; "\n                            "make filenames unique or resolve paths using subfolders."\n                        )\n                    resolved_wav = matches[0].resolve()\n\n                row["audio_path"] = str(resolved_wav)\n                existing_language = row.get("language_id")\n                language_id = str(existing_language or folder_lang or "")\n                if not language_id:\n                    raise ValueError(\n                        f"No language_id in rows and no folder mapping for "\n                        f"{arrow_path.parent.name!r}"\n                    )\n                if language and language_id != language:\n                    continue\n                selected_index = matching_row_index\n                matching_row_index += 1\n                if selected_index < start_row:\n                    continue\n                if limit_rows is not None and selected_index >= start_row + limit_rows:\n                    continue\n                row["language_id"] = language_id\n\n                row_duration = row.get("duration")\n                if use_json_durations:\n                    duration = float(durations[index])\n                elif row_duration is not None and float(row_duration) > 0:\n                    duration = float(row_duration)\n                else:\n                    duration = float(sf.info(str(resolved_wav)).duration)\n                row["duration"] = duration\n\n                writer.write(row)\n                duration_values.append(duration)\n                total_rows += 1\n\n            print(f"[{arrow_path.parent.name}] read {len(source):,} rows")\n    except Exception:\n        _finish_writer(writer)\n        raise\n    else:\n        _finish_writer(writer)\n\n    if not total_rows:\n        raise ValueError("No rows matched the selected language.")\n    shutil.copy2(vocab_path, output_dir / "vocab.txt")\n    (output_dir / "duration.json").write_text(\n        json.dumps({"duration": duration_values}, ensure_ascii=False), encoding="utf-8"\n    )\n    print(f"Merged {total_rows:,} rows to {output_dir}")\n\n\ndef _read_rows(dataset_dir):\n    dataset_dir = Path(dataset_dir)\n    arrow_path = dataset_dir / "raw.arrow"\n    if not arrow_path.is_file():\n        raise FileNotFoundError(f"Missing merged raw.arrow: {arrow_path}")\n    dataset = Dataset.from_file(str(arrow_path))\n    meta = json.loads((dataset_dir / "duration.json").read_text(encoding="utf-8"))\n    durations = meta["duration"]\n    if len(durations) != len(dataset):\n        raise ValueError("duration.json row count does not match raw.arrow")\n    return dataset, durations\n\n\ndef prepare_generation_data(source_dir, output_root, dataset_name, language=None, seed=666):\n    """Build rows where each row\'s own audio is the prompt voice reference.\n\n    Inference conditions on ``audio_path`` and saves output under ``rel_path``;\n    ``prepare_sft_data`` then pairs that prompt with the same row\'s target WAV.\n    """\n    source, durations = _read_rows(source_dir)\n    selected = []\n    text_pools = defaultdict(list)\n    for index, row in enumerate(source):\n        lang = str(row.get("language_id", ""))\n        if language and lang != language:\n            continue\n        raw_text = row.get("text")\n        if raw_text is None:\n            continue\n        text = str(raw_text).strip()\n        duration = float(durations[index])\n        if not text or not 0.3 <= duration <= 30:\n            continue\n        selected.append((index, row, duration, text, lang))\n        text_pools[lang].append((index, text, len(text.encode("utf-8"))))\n\n    if not selected:\n        raise ValueError("No non-empty text/audio rows matched the language and duration filters")\n\n    rng = random.Random(seed)\n    pool_by_lang = {}\n    lengths_by_lang = {}\n    for lang, pool in text_pools.items():\n        pool.sort(key=lambda item: item[2])\n        pool_by_lang[lang] = pool\n        lengths_by_lang[lang] = [item[2] for item in pool]\n\n    output_dir = Path(output_root) / f"{dataset_name}_custom_gp"\n    output_dir.mkdir(parents=True, exist_ok=True)\n    writer = ArrowWriter(path=str(output_dir / "raw.arrow"), writer_batch_size=256)\n    frame_lengths = []\n    valid_rows = 0\n    try:\n        for source_index, row, duration, ref_text, lang in selected:\n            ref_bytes = max(1, len(ref_text.encode("utf-8")))\n            pool = pool_by_lang[lang]\n            lengths = lengths_by_lang[lang]\n            low, high = ref_bytes * 0.1, ref_bytes * 0.4\n            start = bisect.bisect_left(lengths, low)\n            end = bisect.bisect_right(lengths, high)\n            if start == end or (end - start == 1 and pool[start][0] == source_index):\n                start, end = 0, len(pool)\n            picked = None\n            for _ in range(8):\n                candidate = pool[rng.randrange(start, end)]\n                if candidate[0] != source_index:\n                    picked = candidate\n                    break\n            if picked is None and end - start > 1:\n                picked = next(item for item in pool[start:end] if item[0] != source_index)\n            gen_text = picked[1] if picked else ref_text\n            gen_bytes = max(1, len(gen_text.encode("utf-8")))\n\n            ref_frames = int(duration * 24_000 / 256)\n            total_mel_len = ref_frames + max(1, int(ref_frames * gen_bytes / ref_bytes))\n            if total_mel_len > 8192:\n                continue\n\n            audio_name = Path(str(row["audio_path"])).name\n            rel_path = f"{lang}/{source_index:09d}_{audio_name}"\n            writer.write({\n                "ref_text": ref_text,\n                "gen_text": gen_text,\n                "ref_text_ipa": ref_text,\n                "gen_text_ipa": gen_text,\n                "duration": duration,\n                "total_mel_len": total_mel_len,\n                "language_id": lang,\n                "rel_path": rel_path,\n                "audio_path": str(row["audio_path"]),\n            })\n            frame_lengths.append(total_mel_len)\n            valid_rows += 1\n    except Exception:\n        writer.finalize()\n        raise\n    else:\n        writer.finalize()\n\n    if not valid_rows:\n        raise ValueError("No rows fit Stage 2\'s 8192-frame limit")\n    (output_dir / "duration.json").write_text(\n        json.dumps({"duration": frame_lengths}, ensure_ascii=False), encoding="utf-8"\n    )\n    shutil.copy2(Path(source_dir) / "vocab.txt", output_dir / "vocab.txt")\n    print(f"Generation rows: {valid_rows:,}; saved to {output_dir}")\n\n\ndef prepare_sft_data(generation_dir, prompt_root, output_root, dataset_name):\n    generation_dir = Path(generation_dir)\n    prompt_root = Path(prompt_root)\n    output_dir = Path(output_root) / f"{dataset_name}_custom_sft"\n    output_dir.mkdir(parents=True, exist_ok=True)\n    gp_dataset, _ = _read_rows(generation_dir)\n    writer = ArrowWriter(path=str(output_dir / "raw.arrow"), writer_batch_size=256)\n    durations, prompt_frames = [], []\n    valid_rows, failed_rows = 0, 0\n    try:\n        for row in gp_dataset:\n            rel_no_suffix = str(Path(row["rel_path"]).with_suffix(""))\n            pt_path = prompt_root / f"{rel_no_suffix}.pt"\n            json_path = prompt_root / f"{rel_no_suffix}.json"\n            if not pt_path.is_file() or not json_path.is_file():\n                failed_rows += 1\n                continue\n            try:\n                metadata = json.loads(json_path.read_text(encoding="utf-8"))\n                frames = int(metadata["gen_len"])\n                prompt_text = str(metadata["text_ipa"])\n            except (OSError, ValueError, KeyError, TypeError):\n                failed_rows += 1\n                continue\n\n            target_text = str(row["ref_text_ipa"])\n            duration = float(row["duration"])\n            # Keep the original WAV as the target paired with its generated prompt.\n            writer.write({\n                "audio_path": str(row["audio_path"]),\n                "text": target_text,\n                "total_text": prompt_text + "_ _" + target_text,\n                "duration": duration,\n                "language_id": str(row["language_id"]),\n                "prompt_path": str(pt_path.resolve()),\n                "prompt_frames": frames,\n                "rel_path": str(row["rel_path"]),\n            })\n            durations.append(duration)\n            prompt_frames.append(frames)\n            valid_rows += 1\n    except Exception:\n        writer.finalize()\n        raise\n    else:\n        writer.finalize()\n\n    if not valid_rows:\n        raise ValueError("No prompt pairs were found; check generation completion and paths")\n    (output_dir / "duration.json").write_text(json.dumps({\n        "duration": durations,\n        "prompt_frames": prompt_frames,\n        "total_samples": valid_rows,\n        "total_hours": sum(durations) / 3600,\n    }, ensure_ascii=False), encoding="utf-8")\n    vocab_path = generation_dir / "vocab.txt"\n    if vocab_path.is_file():\n        shutil.copy2(vocab_path, output_dir / "vocab.txt")\n    print(f"SFT rows: {valid_rows:,}; missing/corrupt prompt pairs: {failed_rows:,}; saved to {output_dir}")\n\n\ndef main():\n    parser = argparse.ArgumentParser(description=__doc__)\n    subparsers = parser.add_subparsers(dest="command", required=True)\n\n    merge = subparsers.add_parser("merge", help="Merge per-language Stage 1 raw.arrow files")\n    merge.add_argument("--input-roots", nargs="+", required=True)\n    merge.add_argument("--vocab", required=True)\n    merge.add_argument("--output-dir", required=True)\n    merge.add_argument("--language", choices=sorted(FOLDER_TO_LANGUAGE_ID.values()))\n    merge.add_argument("--start-row", type=int, default=0)\n    merge.add_argument("--limit-rows", type=int)\n\n    gen = subparsers.add_parser("prepare-gen", help="Prepare IPA-ready Stage 2 prompt-inference rows")\n    gen.add_argument("--source-dir", required=True)\n    gen.add_argument("--output-root", required=True)\n    gen.add_argument("--dataset-name", required=True)\n    gen.add_argument("--language", choices=sorted(FOLDER_TO_LANGUAGE_ID.values()))\n    gen.add_argument("--seed", type=int, default=666)\n\n    sft = subparsers.add_parser("prepare-sft", help="Build SFT Arrow rows from generated prompt files")\n    sft.add_argument("--generation-dir", required=True)\n    sft.add_argument("--prompt-root", required=True)\n    sft.add_argument("--output-root", required=True)\n    sft.add_argument("--dataset-name", required=True)\n\n    args = parser.parse_args()\n    if args.command == "merge":\n        merge_sources(args.input_roots, args.vocab, args.output_dir, args.language, args.start_row, args.limit_rows)\n    elif args.command == "prepare-gen":\n        prepare_generation_data(args.source_dir, args.output_root, args.dataset_name, args.language, args.seed)\n    else:\n        prepare_sft_data(args.generation_dir, args.prompt_root, args.output_root, args.dataset_name)\n\n\nif __name__ == "__main__":\n    main()\n', encoding='utf-8')
print('Installed notebook-bundled Stage 2 preparation helper:', helper_path)
# %% [markdown]
# ## Cell 5 ? Download your Stage 1 checkpoint and vocabulary
#
# These are your supplied files: `model_last.pt` and `vocab_multilingual.txt` from `lavish5555/xvoice-multilingual`. If the repo is private or gated, add a Hugging Face read token in Kaggle Secrets named `HF_TOKEN`. The notebook uses these same files for prompt generation and Stage 2 training.
# %%
from huggingface_hub import hf_hub_download
from kaggle_secrets import UserSecretsClient

# If the HF repo is private/gated, add a Hugging Face read token as a Kaggle Secret named HF_TOKEN.
try:
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    HF_TOKEN = None

try:
    S1_CHECKPOINT = Path(hf_hub_download(
        repo_id=HF_REPO_ID, filename=CHECKPOINT_FILENAME, token=HF_TOKEN))
    VOCAB_PATH = Path(hf_hub_download(
        repo_id=HF_REPO_ID, filename=VOCAB_FILENAME, token=HF_TOKEN))
except Exception as exc:
    raise RuntimeError(
        f'Could not download from {HF_REPO_ID}. Verify the repo ID, filenames, and branch. '
        'If the repo is private or gated, add a Hugging Face read token in Kaggle Secrets as HF_TOKEN.'
    ) from exc

print('Stage 1 checkpoint:', S1_CHECKPOINT, f'({S1_CHECKPOINT.stat().st_size / (1024**3):.2f} GiB)')
print('Vocabulary:', VOCAB_PATH)
assert S1_CHECKPOINT.is_file() and VOCAB_PATH.is_file()
# %% [markdown]
# ## Cell 6 ? Extract Stage 1 EMA weights
#
# This avoids carrying Stage 1's optimizer state into Stage 2. The Stage 1 weights and vocabulary must come from the same fine-tune.# %%
import torch

REPO = Path('/kaggle/working/X-Voice')
raw_ckpt = torch.load(S1_CHECKPOINT, map_location='cpu', weights_only=True)
if 'ema_model_state_dict' not in raw_ckpt:
    raise ValueError('Expected model_last.pt or a numbered X-Voice checkpoint containing ema_model_state_dict')
S1_WEIGHTS = Path('/kaggle/working/s1_ema_weights.pt')
torch.save({'ema_model_state_dict': raw_ckpt['ema_model_state_dict']}, S1_WEIGHTS)
print('Stage 1 EMA weights:', S1_WEIGHTS)
# %% [markdown]
# ## Cell 7 ? Download Vocos for prompt inference
#
# `inference_gp.py` loads this local directory even when generated WAV files are disabled.# %%
VOCODER = REPO / 'my_vocoder/vocos-mel-24khz'
if not (VOCODER / 'config.yaml').is_file():
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id='charactr/vocos-mel-24khz', local_dir=str(VOCODER))
assert (VOCODER / 'config.yaml').is_file()
print('Vocoder files:', VOCODER)
# %% [markdown]
# ## Cell 8 ? Merge all six languages (or the optional filter/chunk)
#
# The helper follows your shared merge logic: it finds `raw.arrow`, matching `wavs/` and `duration.json`, resolves audio paths, fills missing language IDs from folder names, and copies the extended vocab. It assumes `text` is already Stage 1 IPA/token text and does not phonemize it again. With `LANGUAGE_FILTER = None` it merges all six language folders.# %%
import subprocess, sys

MERGED_DIR = REPO / 'data' / f'{DATASET_NAME}_source'
merge_cmd = [
    sys.executable, 'src/x_voice/train/datasets/prepare_custom_arrow_s2.py', 'merge',
    '--input-roots', *map(str, INPUT_ROOTS), '--vocab', str(VOCAB_PATH),
    '--output-dir', str(MERGED_DIR), '--start-row', str(START_ROW),
]
if LANGUAGE_FILTER:
    merge_cmd.extend(['--language', LANGUAGE_FILTER])
if MAX_ROWS is not None:
    merge_cmd.extend(['--limit-rows', str(MAX_ROWS)])
print('Preparing:', DATASET_NAME, 'language filter:', LANGUAGE_FILTER or 'all six')
subprocess.run(merge_cmd, cwd=REPO, check=True)
# %% [markdown]
# ## Cell 9 ? Inspect the merged Arrow rows# %%
from datasets import Dataset

merged = Dataset.from_file(str(MERGED_DIR / 'raw.arrow'))
print('Merged rows:', len(merged))
print('Languages:', sorted(set(merged['language_id'])))
print('Example row:', merged[0])
assert Path(merged[0]['audio_path']).is_file()
# %% [markdown]
# ## Cell 10 ? Write the matching Stage 1 model config
#
# This follows your `XVoice_6_Language_Inference_Colab.ipynb`: the base Stage 1 architecture and mel settings, `custom` tokenizer, exact extended vocab, and all six added language IDs. These settings stay the same for an all-language run or an optional storage shard.# %%
import yaml

LANGUAGES = ['bg','cs','da','de','el','en','es','et','fi','fr','hr','hu','id','it','ja','ko','lt','lv','mt','nl','pl','pt','ro','ru','sk','sl','sv','th','vi','zh','bd','mn','st','ck','gr','ng']
model_cfg = yaml.safe_load((REPO / 'src/x_voice/configs/XVoice_Base_Stage1.yaml').read_text(encoding='utf-8'))
model_cfg['model']['tokenizer'] = 'custom'
model_cfg['model']['tokenizer_path'] = str(VOCAB_PATH)
model_cfg['model']['arch']['languages'] = LANGUAGES
model_cfg['model']['vocoder']['is_local'] = True
model_cfg['model']['vocoder']['local_path'] = str(VOCODER)
S1_CONFIG_PATH = REPO / f'src/x_voice/configs/{S1_CONFIG_NAME}.yaml'
S1_CONFIG_PATH.write_text(yaml.safe_dump(model_cfg, sort_keys=False), encoding='utf-8')
print('Saved model config:', S1_CONFIG_PATH)
# %% [markdown]
# ## Cell 11 ? Put the Stage 1 weights where inference_gp expects them# %%
import shutil

S1_ALIAS = REPO / f'ckpts/{S1_CONFIG_NAME}/model_{S1_STEP}.pt'
S1_ALIAS.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(S1_WEIGHTS, S1_ALIAS)
print('Inference checkpoint alias:', S1_ALIAS)
# %% [markdown]
# ## Cell 12 ? Prepare prompt-generation Arrow data for every language# %%
DATA_DIR = REPO / 'data'
gen_cmd = [
    sys.executable, 'src/x_voice/train/datasets/prepare_custom_arrow_s2.py', 'prepare-gen',
    '--source-dir', str(MERGED_DIR), '--output-root', str(DATA_DIR),
    '--dataset-name', DATASET_NAME,
]
if LANGUAGE_FILTER:
    gen_cmd.extend(['--language', LANGUAGE_FILTER])
subprocess.run(gen_cmd, cwd=REPO, check=True)
GEN_INPUT = DATA_DIR / f'{DATASET_NAME}_custom_gp'
print('Prompt-generation Arrow:', GEN_INPUT / 'raw.arrow')
# %% [markdown]
# ## Cell 13 ? Inspect prompt-generation rows# %%
gen_rows = Dataset.from_file(str(GEN_INPUT / 'raw.arrow'))
print('Rows for inference:', len(gen_rows))
print('Example:', gen_rows[0])
# %% [markdown]
# ## Cell 14 ? Write the inference config# %%
INFER_CONFIG = REPO / 'src/x_voice/configs/XVoice_S2_Generation_Kaggle.yaml'
infer_cfg = {
    'datasets': {'name': DATASET_NAME, 'batch_size_per_gpu': 4000, 'batch_size_type': 'frame', 'max_samples': 8, 'num_workers': 2},
    'source': {'expname': S1_CONFIG_NAME, 'ckptstep': S1_STEP},
    'infer': {'nfe_step': 32, 'cfg_strength': 2.0, 'sway_sampling_coef': -1.0, 'gen_root': str(OUTPUT_BUNDLE), 'save_wav': False},
    'attn': {'attn_backend': 'torch', 'attn_mask_enabled': False},
}
INFER_CONFIG.write_text(yaml.safe_dump(infer_cfg, sort_keys=False), encoding='utf-8')
OUTPUT_BUNDLE.mkdir(parents=True, exist_ok=True)
print('Inference config:', INFER_CONFIG)
print('Prompt output root:', OUTPUT_BUNDLE)
# %% [markdown]
# ## Cell 15 ? Generate same-voice prompt features
#
# For every row, inference uses that row's own `audio_path` as `cond` (the reference mel), with the row's `language_id`. The new prompt is therefore synthesized in the voice of that row's recording. The sampled `gen_text` comes from the same language pool; it does not supply the voice. If you want one fixed speaker across the whole training set, first filter the source rows to that speaker.
#
# Reduce `batch_size_per_gpu` in Cell 13 if you hit CUDA out-of-memory.# %%
env = os.environ.copy()
env['USE_TF'] = '0'
subprocess.run([
    'accelerate', 'launch', '--num_processes=1',
    'src/x_voice/train/inference_gp.py', '--config-name', INFER_CONFIG.name,
], cwd=REPO, env=env, check=True)
PROMPT_ROOT = OUTPUT_BUNDLE / f'{DATASET_NAME}_gen'
assert PROMPT_ROOT.is_dir(), f'Missing prompt output: {PROMPT_ROOT}'
print('Generated prompt files:', sum(1 for p in PROMPT_ROOT.rglob('*.pt')))
# %% [markdown]
# ## Cell 16 ? Pair each prompt with its matching training audio
#
# The SFT builder uses the same row's original `audio_path` as the training target and its generated `.pt` file as the prompt. This keeps reference voice and target voice aligned for each sample.# %%
SFT_DIR = OUTPUT_BUNDLE / f'{DATASET_NAME}_custom_sft'
subprocess.run([
    sys.executable, 'src/x_voice/train/datasets/prepare_custom_arrow_s2.py', 'prepare-sft',
    '--generation-dir', str(GEN_INPUT), '--prompt-root', str(PROMPT_ROOT),
    '--output-root', str(OUTPUT_BUNDLE), '--dataset-name', DATASET_NAME,
], cwd=REPO, check=True)
shutil.copy2(VOCAB_PATH, SFT_DIR / 'vocab.txt')
# %% [markdown]
# ## Cell 17 ? Validate the SFT Arrow and save shard metadata# %%
sft_rows = Dataset.from_file(str(SFT_DIR / 'raw.arrow'))
sft_meta = json.loads((SFT_DIR / 'duration.json').read_text(encoding='utf-8'))
assert len(sft_rows) == len(sft_meta['duration']) == len(sft_meta['prompt_frames'])
assert Path(sft_rows[0]['audio_path']).is_file()
assert Path(sft_rows[0]['prompt_path']).is_file()
(OUTPUT_BUNDLE / 'shard.json').write_text(json.dumps({
    'dataset_name': DATASET_NAME,
    'language_filter': LANGUAGE_FILTER,
    'language_ids': sorted(set(sft_rows['language_id'])),
    'start_row': START_ROW, 'max_rows': MAX_ROWS,
}, indent=2), encoding='utf-8')
print('Final SFT rows:', len(sft_rows))
print('Languages:', sorted(set(sft_rows['language_id'])))
print('Example:', sft_rows[0])
# %% [markdown]
# ## Cell 18 ? Check size and save this Kaggle output
#
# The default run contains all six languages. Prompt `.pt` files dominate output size; original WAVs remain in the attached input datasets and are not copied. If one all-language run is too large, set `LANGUAGE_FILTER` to a language, run each language as its own Kaggle Dataset shard, and attach all shards together in the training notebook. If a single language is too large, also use `MAX_ROWS` and advance `START_ROW` for additional chunks.# %%
bundle_bytes = sum(p.stat().st_size for p in OUTPUT_BUNDLE.rglob('*') if p.is_file())
print(f'Bundle size: {bundle_bytes / (1024**3):.2f} GiB')
print('Bundle path:', OUTPUT_BUNDLE)
# %%
!df -h /kaggle/working
# %% [markdown]
# ## Final handoff ? save this folder for Stage 2 training
#
# Save or publish **`/kaggle/working/stage2_bundle/`** as a Kaggle Dataset (or attach this notebook output to the training notebook). Preserve the complete folder structure. It should contain:
#
# ```text
# stage2_bundle/
# |-- XVoice_All6_00000000_custom_sft/
# |   |-- raw.arrow
# |   |-- duration.json
# |   `-- vocab.txt
# `-- XVoice_All6_00000000_gen/
#     `-- <language-id>/... .pt and .json prompt files
# ```
#
# If `LANGUAGE_FILTER` or row chunks were used, the folder names use those run names instead; save every bundle and add one matching entry per bundle to `S2_SHARDS` in `XVoice_Stage2_Training_Kaggle.ipynb`. Set each shard root to the attached input path ending in `/stage2_bundle`. Reattach the two original audio datasets too, because the SFT rows point to WAVs in those inputs. The temporary `*_source` and `*_custom_gp` folders inside the cloned repository are not needed by the separate training notebook.
