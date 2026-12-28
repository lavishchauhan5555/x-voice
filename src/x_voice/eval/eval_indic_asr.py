import argparse
import gc
import json
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import jiwer
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm


SRAVAANI_MODEL = "ARTPARK-IISc/SraVaani-1.0"
SUPPORTED_LANGUAGES = {
    "bd": {
        "name": "Bodo",
        "aliases": {"bd", "bolo", "bodo", "brx", "brx-in"},
        "sarvam": "brx-IN",
        "ai4bharat": "brx",
    },
    "mn": {
        "name": "Manipuri",
        "aliases": {"mn", "manipuri", "mni", "mni-in"},
        "sarvam": "mni-IN",
        "ai4bharat": "mni",
    },
    "st": {
        "name": "Santali",
        "aliases": {"st", "santali", "sat", "sat-in"},
        "sarvam": "sat-IN",
        "ai4bharat": "sat",
    },
    "ck": {"name": "Chakma", "aliases": {"ck", "chakma"}},
    "gr": {"name": "Garo", "aliases": {"gr", "garo"}},
    "ng": {"name": "Nagamese", "aliases": {"ng", "nagamese"}},
}
LANGUAGE_ALIASES = {
    alias: code
    for code, language in SUPPORTED_LANGUAGES.items()
    for alias in language["aliases"]
}
BACKENDS = ("sarvam", "ai4bharat", "sravaani")


def normalize_language(value: Any) -> str:
    key = str(value).strip().lower()
    try:
        return LANGUAGE_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(f"Unknown language {value!r}. Expected one of: {supported}") from exc


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.strip().lower())
    cleaned = "".join(
        char
        for char in text
        if not unicodedata.category(char).startswith(("P", "S"))
    )
    return " ".join(cleaned.split())


def load_manifest(manifest_path: Path, gen_dir: Path | None) -> pd.DataFrame:
    if manifest_path.suffix.lower() == ".jsonl":
        records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        frame = pd.DataFrame(records)
    else:
        frame = pd.read_csv(manifest_path)

    required = {"gen_wav", "text", "lang"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Manifest contains no utterances.")

    if "utt_id" not in frame.columns:
        frame["utt_id"] = frame["gen_wav"].map(lambda path: Path(path).stem)

    base_dir = gen_dir if gen_dir is not None else manifest_path.parent
    resolved_paths = []
    normalized_languages = []
    for raw_path, raw_language in zip(frame["gen_wav"], frame["lang"]):
        path = Path(str(raw_path)).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {path}")
        resolved_paths.append(str(path))
        normalized_languages.append(normalize_language(raw_language))

    frame["gen_wav"] = resolved_paths
    frame["lang"] = normalized_languages
    frame["text"] = frame["text"].fillna("").astype(str)
    frame["utt_id"] = frame["utt_id"].astype(str)
    return frame


def load_mono_16k(wav_path: str) -> torch.Tensor:
    audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio.mean(axis=1).copy())
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sample_rate, new_freq=16000
        )
    return waveform


def make_16k_wav(wav_path: str, temp_dir: str) -> str:
    waveform = load_mono_16k(wav_path)
    target_path = Path(temp_dir) / "audio_16k.wav"
    sf.write(target_path, waveform.numpy(), 16000)
    return str(target_path)


def _record_result(
    backend: str,
    row: pd.Series,
    transcript: str | None,
    status: str,
    error: str = "",
) -> dict[str, Any]:
    result = {
        "utt_id": row["utt_id"],
        "lang": row["lang"],
        "gen_wav": row["gen_wav"],
        "text": row["text"],
        "asr_backend": backend,
        "asr_text": transcript or "",
        "CER": float("nan"),
        "WER": float("nan"),
        "status": status,
        "error": error,
    }
    if status == "ok":
        reference = normalize_text(row["text"])
        hypothesis = normalize_text(transcript or "")
        if not reference:
            result["status"] = "empty_reference"
        else:
            result["CER"] = jiwer.cer(reference, hypothesis)
            result["WER"] = jiwer.wer(reference, hypothesis)
    return result


def _transcribe_sarvam(
    client: Any, audio_path: str, language: str, model_name: str
) -> str:
    with open(audio_path, "rb") as audio_file:
        response = client.speech_to_text.transcribe(
            file=audio_file,
            model=model_name,
            language_code=SUPPORTED_LANGUAGES[language]["sarvam"],
            mode="transcribe",
        )
    return response.transcript


def _load_ai4bharat(language: str, decoder: str, device: str) -> Any:
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError as exc:
        raise RuntimeError(
            "AI4Bharat inference requires the AI4Bharat NeMo installation; "
            "see eval/README.md for its setup instructions."
        ) from exc

    model_id = (
        "ai4bharat/indicconformer_stt_"
        f"{SUPPORTED_LANGUAGES[language]['ai4bharat']}_hybrid_ctc_rnnt_large"
    )
    model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)
    model.cur_decoder = decoder
    model.to(device).eval()
    return model


def _transcribe_ai4bharat(
    model: Any, audio_path: str, language: str
) -> str:
    result = model.transcribe(
        [audio_path],
        batch_size=1,
        language_id=SUPPORTED_LANGUAGES[language]["ai4bharat"],
    )[0]
    return result.text if hasattr(result, "text") else str(result)


def _load_sravaani(model_name: str, hf_token: str | None, device: str) -> Any:
    from transformers import AutoModel

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if hf_token:
        kwargs["token"] = hf_token
    model = AutoModel.from_pretrained(model_name, **kwargs)
    return model.to(device).eval()


def _transcribe_sravaani(model: Any, audio_path: str) -> str:
    hypotheses = model.transcribe(audio_path, return_hypotheses=True)
    hypothesis = hypotheses[0] if isinstance(hypotheses, (list, tuple)) else hypotheses
    return hypothesis.text if hasattr(hypothesis, "text") else str(hypothesis)


def _score_backend(
    frame: pd.DataFrame, backend: str, args: argparse.Namespace, device: str
) -> list[dict[str, Any]]:
    supported = {
        "sarvam": {"bd", "mn", "st"},
        "ai4bharat": {"bd", "mn", "st"},
        "sravaani": set(SUPPORTED_LANGUAGES),
    }[backend]
    results: list[dict[str, Any]] = []
    runnable = frame[frame["lang"].isin(supported)]
    for _, row in frame[~frame["lang"].isin(supported)].iterrows():
        results.append(
            _record_result(
                backend,
                row,
                None,
                "unsupported",
                "This ASR backend has no documented support for this language.",
            )
        )

    if backend == "sarvam" and runnable.empty:
        return results

    if backend == "sravaani":
        model = _load_sravaani(args.sravaani_model, args.hf_token, device)
        try:
            for _, row in tqdm(runnable.iterrows(), total=len(runnable), desc="SraVaani"):
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        audio_path = make_16k_wav(row["gen_wav"], temp_dir)
                        transcript = _transcribe_sravaani(model, audio_path)
                    results.append(_record_result(backend, row, transcript, "ok"))
                except Exception as exc:
                    print(f"[ERROR] {backend} failed for {row['utt_id']}: {exc}")
                    results.append(_record_result(backend, row, None, "error", str(exc)))
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    if backend == "ai4bharat":
        for language, group in runnable.groupby("lang", sort=False):
            model = _load_ai4bharat(language, args.ai4bharat_decoder, device)
            try:
                for _, row in tqdm(
                    group.iterrows(), total=len(group), desc=f"AI4Bharat {language}"
                ):
                    try:
                        with tempfile.TemporaryDirectory() as temp_dir:
                            audio_path = make_16k_wav(row["gen_wav"], temp_dir)
                            transcript = _transcribe_ai4bharat(model, audio_path, language)
                        results.append(_record_result(backend, row, transcript, "ok"))
                    except Exception as exc:
                        print(f"[ERROR] {backend} failed for {row['utt_id']}: {exc}")
                        results.append(
                            _record_result(backend, row, None, "error", str(exc))
                        )
            finally:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return results

    from sarvamai import SarvamAI

    api_key = args.sarvam_api_key or os.environ.get("SARVAM_API_SUBSCRIPTION_KEY")
    if not api_key:
        raise ValueError(
            "Set SARVAM_API_SUBSCRIPTION_KEY or pass --sarvam-api-key to use Sarvam."
        )
    client = SarvamAI(api_subscription_key=api_key)
    for _, row in tqdm(runnable.iterrows(), total=len(runnable), desc="Sarvam"):
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                audio_path = make_16k_wav(row["gen_wav"], temp_dir)
                transcript = _transcribe_sarvam(
                    client, audio_path, row["lang"], args.sarvam_model
                )
            results.append(_record_result(backend, row, transcript, "ok"))
        except Exception as exc:
            print(f"[ERROR] {backend} failed for {row['utt_id']}: {exc}")
            results.append(_record_result(backend, row, None, "error", str(exc)))
    return results


def summarize_results(results: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": {}, "by_language": {}}
    for backend, backend_rows in results.groupby("asr_backend", sort=False):
        scored = backend_rows[backend_rows["status"] == "ok"]
        summary["overall"][backend] = {
            "utterances": int(len(backend_rows)),
            "scored": int(len(scored)),
            "unsupported": int((backend_rows["status"] == "unsupported").sum()),
            "errors": int((backend_rows["status"] == "error").sum()),
            "mean_CER": round(float(scored["CER"].mean()), 4)
            if not scored.empty
            else None,
            "mean_WER": round(float(scored["WER"].mean()), 4)
            if not scored.empty
            else None,
        }
        for language, language_rows in backend_rows.groupby("lang", sort=False):
            language_scored = language_rows[language_rows["status"] == "ok"]
            summary["by_language"].setdefault(language, {})[backend] = {
                "language_name": SUPPORTED_LANGUAGES[language]["name"],
                "utterances": int(len(language_rows)),
                "scored": int(len(language_scored)),
                "status_counts": {
                    str(status): int(count)
                    for status, count in language_rows["status"].value_counts().items()
                },
                "mean_CER": round(float(language_scored["CER"].mean()), 4)
                if not language_scored.empty
                else None,
                "mean_WER": round(float(language_scored["WER"].mean()), 4)
                if not language_scored.empty
                else None,
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Indian-language ASR with CER/WER."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--gen-dir",
        type=Path,
        default=None,
        help="Optional base directory for relative gen_wav paths.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("eval_indic_asr"))
    parser.add_argument(
        "--asr-backends",
        default="sarvam,ai4bharat,sravaani",
        help="Comma-separated subset of: sarvam,ai4bharat,sravaani.",
    )
    parser.add_argument("--sarvam-model", default="saaras:v4")
    parser.add_argument("--sarvam-api-key", default=None)
    parser.add_argument("--ai4bharat-decoder", choices=("rnnt", "ctc"), default="rnnt")
    parser.add_argument("--sravaani-model", default=SRAVAANI_MODEL)
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    backends = [item.strip().lower() for item in args.asr_backends.split(",") if item.strip()]
    if not backends or len(set(backends)) != len(backends):
        parser.error("--asr-backends must contain unique backend names.")
    unknown_backends = set(backends) - set(BACKENDS)
    if unknown_backends:
        parser.error(f"Unknown ASR backend(s): {', '.join(sorted(unknown_backends))}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_manifest(args.manifest, args.gen_dir)
    print(
        "ASR coverage: Sarvam/AI4Bharat support Bodo, Manipuri, and Santali; "
        "SraVaani also supports Chakma, Garo, and Nagamese."
    )

    results = []
    for backend in backends:
        print(f"\nRunning {backend} on {len(frame)} utterances...")
        results.extend(_score_backend(frame, backend, args, device))

    results_frame = pd.DataFrame(results)
    csv_path = args.output_dir / "asr_predictions.csv"
    summary_path = args.output_dir / "asr_summary.json"
    results_frame.to_csv(csv_path, index=False)
    summary = summarize_results(results_frame)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved utterance-level scores: {csv_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
