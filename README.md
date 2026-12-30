# ASR Benchmark: faster-whisper pipeline + WER evaluation harness

Phase 1 (English): transcription pipeline, reusable evaluation harness, benchmark of Whisper
tiny/base/small, and an honest study of whether VAD and noise reduction help.
Phase 2 (planned): Sinhala baseline + fine-tuning, reusing the same harness.

## Architecture
```mermaid
flowchart LR
    A[Audio file / mic] --> B[Decode + resample<br/>16 kHz mono]
    B --> C{Denoise?<br/>noisereduce}
    C --> D{VAD?<br/>Silero}
    D --> E[faster-whisper<br/>tiny/base/small, int8]
    E --> F[Text + timestamped segments]
    F --> G[Normalise ref + hyp]
    G --> H[jiwer WER<br/>latency, RTF]
    M[(manifest.jsonl)] --> B
    H --> R[(results/runs/*.json)]
```

## Results  (fill in from results/summary.md; hardware: <your CPU>, int8)
TODO: paste tables here: model comparison, SNR sweep, preprocessing ablation, own-data slices.

## Findings, limitations, lessons learned
TODO: be honest about: small sample sizes, one noise type, read-speech vs spontaneous speech,
normaliser choices, whether preprocessing helped or hurt, hallucination examples.

## Quickstart
See "Run it on your laptop" below (or the chat instructions).

## Run it on your laptop
```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[app,dev]"
pytest -q                            # sanity check (no downloads needed)

# 1. LibriSpeech manifests (downloads ~340 MB per split)
python scripts/make_librispeech_manifest.py --splits test-clean test-other --n 200
# 2. quick smoke test (first run downloads the tiny model)
python scripts/run_benchmark.py --manifests librispeech_test-clean --models tiny --limit 10
# 3. synthetic noise sets
python scripts/make_noisy_manifest.py --source librispeech_test-clean --snrs 20 10 5
# 4. your own recordings (see data/own/RECORDING_GUIDE.md)
python scripts/make_own_manifest.py
# 5. full benchmark + preprocessing study, then tables
python scripts/run_benchmark.py --preset models
python scripts/run_benchmark.py --preset preprocess
python scripts/summarize.py
python scripts/error_analysis.py results/runs/own__small__none.json --top 20
python scripts/silence_demo.py --model small
# 6. demo
streamlit run app/streamlit_app.py
```
Tuning rule: choose VAD settings on `librispeech_dev-*` (add `--vad-threshold` / `--vad-min-silence-ms`),
then report on `test-*`.
