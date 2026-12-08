# Evaluation
## Preparation
Install packages for evaluation:

```bash
pip install -e .[eval]
```

> [!IMPORTANT]
> For [faster-whisper](https://github.com/SYSTRAN/faster-whisper), for various compatibilities:   
> `pip install ctranslate2==4.5.0` if CUDA 12 and cuDNN 9;  
> `pip install ctranslate2==4.4.0` if CUDA 12 and cuDNN 8;  
> `pip install ctranslate2==3.24.0` if CUDA 11 and cuDNN 8.

### Prepare Test Datasets

1. *Seed-TTS testset*: Download from [seed-tts-eval](https://github.com/BytedanceSpeech/seed-tts-eval).
2. *LEMAS-TTS testset*: Download from [LEMAS-Dataset-eval](https://huggingface.co/datasets/LEMAS-Project/LEMAS-Dataset-eval).
3. **X-Voice testset**: Download from [X-Voice-Testset](https://huggingface.co/datasets/XRXRX/X-Voice-Testset).
4. Unzip the downloaded datasets and place them in the `./data/` directory.

### Prepare Evaluation Models

1. Chinese ASR Model: [Paraformer-zh](https://huggingface.co/funasr/paraformer-zh)
2. English ASR Model: [Faster-Whisper](https://huggingface.co/Systran/faster-whisper-large-v3)
3. WavLM Model: Download from [Google Drive](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view).

## CER/WER on the six X-Voice fine-tuning languages

The standalone [`eval_indic_asr.py`](eval_indic_asr.py) script scores the
generated audio against reference text with CER and WER. It accepts CSV or
JSONL manifests with `gen_wav`, `text`, and `lang` columns. Language IDs may be
the X-Voice codes `bd`, `mn`, `st`, `ck`, `gr`, and `ng`, or the language names
Bodo (also accepted as `Bolo`), Manipuri, Santali, Chakma, Garo, and Nagamese.

Saaras v4 (Sarvam) and AI4Bharat IndicConformer cover Bodo, Manipuri, and
Santali. The AI4Bharat models are language-specific. SraVaani supports all six
languages and is used for Chakma, Garo, and Nagamese. Results from unsupported
backend/language combinations are marked `unsupported`, rather than scored as
if the transcript were valid.

Install the base evaluation dependencies and Sarvam SDK:

```bash
pip install -e ".[eval]"
```

For Sarvam, set `SARVAM_API_SUBSCRIPTION_KEY`. Sarvam transcribes audio through
its hosted API; do not send recordings there unless your data-use requirements
permit it. For SraVaani, request access to
[ARTPARK-IISc/SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0),
accept its Hugging Face conditions, and set `HF_TOKEN`. It uses
`trust_remote_code=True`.

AI4Bharat inference uses its NeMo implementation, not a Transformers ASR
pipeline. Follow the setup instructions in the
[AI4Bharat IndicConformerASR repository](https://github.com/AI4Bharat/IndicConformerASR)
and install the `nemo-v2` branch. NeMo has a substantial dependency stack; a
separate environment may be preferable to the X-Voice environment.

Example manifest:

```csv
utt_id,gen_wav,text,lang
utt001,generated/bd/utt001.wav,REFERENCE TRANSCRIPT,bd
utt002,generated/ck/utt002.wav,REFERENCE TRANSCRIPT,ck
```

Use the original human-readable transcript in `text` (in the script/language
you expect ASR to produce), not the IPA/phoneme representation used as a TTS
training input. CER/WER normalization lowercases and removes punctuation and
symbols but does not transliterate between scripts.

Run all three backends:

```bash
python src/x_voice/eval/eval_indic_asr.py \
  --manifest path/to/manifest.csv \
  --output-dir eval_indic_asr
```

To run only SraVaani, use `--asr-backends sravaani`. Select any comma-separated
subset of `sarvam`, `ai4bharat`, and `sravaani`. The script saves utterance
transcripts and per-utterance scores to `asr_predictions.csv`, plus mean
per-utterance CER/WER by language and backend to `asr_summary.json`. Compare
systems on the same supported language subset; the reported means are not
directly comparable when their scored utterance counts differ.

## On LEMAS / X-Voice testset
> [!NOTE]  
> ASR model will be automatically downloaded.
> Otherwise, you should update the `asr_ckpt_dir` path values in [utils/run_wer.py](https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/eval/utils/run_wer.py#L96-L99).
> 
> WavLM model must be downloaded and your `wavlm_ckpt_dir` path updated in [eval_multilingual.sh](https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/eval/eval_multilingual.sh#L94).

```
bash src/x_voice/eval/eval_multilingual.sh
```

### Argument Reference

| Argument | Description |
| --- | --- |
| ``num_gpus`` | Number of GPUs used for inference and WER/SIM evaluation. |
| ``dataset`` | Dataset to evaluate: ``x_voice_eval`` or ``lemas_eval``. |
| ``exp_name``, ``ckpt`` | The experiment name and checkpoint to evaluate. |
| ``drop_text`` | Whether to remove reference text input. Use **True** for stage-2 models and **False** for stage-1 models. |
| ``test_set`` | Space-separated target languages to evaluate. |
| ``ref_set`` | Space-separated reference languages. Required for cross-lingual evaluation and must match ``test_set`` in length. |
| ``sp_type`` | Duration prediction mode: ``pretrained``, ``utf``, or ``syllable``. |
| ``srp_exp_name``, ``srp_ckpt`` | Required when ``sp_type=pretrained``. |
| ``cfg_schedule``, ``cfg_decay_time`` | Options for CFG strength scheduling. |
| ``decoupled``, ``cfg_strength2`` | Options for decoupled CFG. |
| ``reverse`` | If ``True``, swap generated and reference audio positions. |

> [!NOTE]
> - Cross-lingual evaluation: provide both ``test_set`` and ``ref_set`` with equal length. Pairs are matched by position.
>   - Example: ``test_set="zh en"`` and ``ref_set="it zh"`` means *Italian->Chinese* and *Chinese->English* synthesis.
> - Intra-lingual evaluation: provide only ``test_set``.
> - If ``drop_text=True``, you can only use ``sp_type=pretrained``. Without reference text, the script cannot estimate target duration from text-length ratio, so ``utf`` and ``syllable`` are not applicable.

## On SeedTTS testset
To ensure a fair comparison, we kept the original evaluation code used in F5-TTS for SeedTTS-testset.

> [!NOTE]  
> ASR model will be automatically downloaded if `--local` not set for evaluation scripts.  
> Otherwise, you should update the `asr_ckpt_dir` path values in [eval_seedtts_testset.py](https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/eval/eval_seedtts_testset.py#L45-L48).
> 
> WavLM model must be downloaded and your `wavlm_ckpt_dir` path updated in [eval_seedtts_testset.py](https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/eval/eval_seedtts_testset.py#L52).

```
bash src/x_voice/eval/eval_multilingual_seedtts.sh
```
Arguments can refer to [Evaluation on LEMAS / X-Voice](#argument-reference).
