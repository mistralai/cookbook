# Long-Form French Audio Transcription & Diarization with Mistral Voxtral

Production-tested cookbook recipe demonstrating how to transcribe and evaluate long-form multi-speaker French audio (`> 30 min` to multi-hour recordings) using **Mistral Voxtral (`voxtral-small-transcribe-3`)** on the Mistral EU endpoint (`https://api.eu.mistral.ai`).

## What Is Inside

- [`french_longform_asr_voxtral_evaluation.ipynb`](./french_longform_asr_voxtral_evaluation.ipynb): Google Colab–ready Jupyter Notebook covering:
  1. **15-minute overlapping audio chunking (`900 s` chunks, `15 s` overlap)** with `ffmpeg` (~40% fewer diarization seams than 10-minute windows while fitting safely inside a `95 s` read timeout).
  2. **Bounded concurrent EU inference (`max_workers=3`)** calling `voxtral-small-transcribe-3` (automatic fallback `voxtral-mini-transcribe-3`) with `diarize=True`, segment timestamps, and optional French domain `context_bias`.
  3. **Deterministic cross-chunk speaker realignment & seam deduplication** recovering `Intervenant 1 ↔ Intervenant 2` diarization inversions at chunk boundaries via lexical matching, trigrams, timestamp overlap, and 2-speaker bijection (includes an offline self-test requiring no API key).
  4. **Reproducible French evaluation harness** (normalized WER + recall across 40 frozen domain acronyms and proper nouns) anchored on the 3 public Canal-U semi-structured research interviews from **Open French ASR Benchmark v2.0** ([Zenodo DOI `10.5281/zenodo.24087382`](https://doi.org/10.5281/zenodo.24087382) · [CNRS HAL `hal-05865820`](https://hal.science/hal-05865820)), where **Mistral Voxtral Small Transcribe 3** ranks **#1 among standalone APIs / #2 overall out of 20 systems** (`95.0` true word edits per 10 min, `8.41%` WER, `8.43%` cpWER, `34.4×` real-time speed).
- [`PR_MISTRAL_COOKBOOK.md`](./PR_MISTRAL_COOKBOOK.md): Ready-to-open Pull Request description for [`github.com/mistralai/cookbook`](https://github.com/mistralai/cookbook) (`cookbook/mistral/audio/french-longform-asr-voxtral/`).

## Quickstart

```bash
pip install "httpx==0.28.1" "mistralai==1.9.11" "jiwer==3.1.0" "pandas==2.2.3"
export MISTRAL_API_KEY="your_mistral_api_key"
jupyter notebook french_longform_asr_voxtral_evaluation.ipynb
```

## License

- Notebook & Python code: **MIT License**
- Referenced Benchmark v2.0 dataset & gold transcripts: **CC-BY-4.0** (`10.5281/zenodo.24087382`)
