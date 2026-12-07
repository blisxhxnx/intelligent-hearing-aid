# Intelligent Hearing Aid

A real-time digital hearing aid in Python. It captures audio from a microphone, cleans and amplifies speech, and plays it through headphones or a **Bluetooth speaker** with low latency. A live web dashboard shows what the processing is doing.

## Signal-processing chain

Each block of audio (1024 samples at 48 kHz, about 21 ms) goes through:

```
Microphone → Voice Activity Detection → Noise Reduction → AGC → 4-band EQ → Dynamic Volume → Limiter → Speaker
```

| Stage | What it does |
|---|---|
| **Voice Activity Detection (VAD)** | Estimates the probability that speech is present, which guides the other stages |
| **Noise reduction** | Spectral subtraction. It learns the noise profile when no one is speaking and removes it from the spectrum, with temporal smoothing to avoid "musical noise" |
| **Automatic Gain Control (AGC)** | Brings loud sounds down quickly (20 ms attack) and quiet speech up slowly (300 ms release) |
| **Adaptive 4-band EQ** | Biquad filters: low shelf (~200 Hz), peaking at ~600 Hz and ~1.5 kHz, high shelf (~4 kHz), with boosts adapted to speech |
| **Dynamic volume** | Adjusts the overall level based on the signal |
| **Soft limiter** | Prevents clipping and protects hearing |

## Web dashboard

A Flask server (http://localhost:5000) shows live:
- input and output levels (RMS) and the AGC gain
- speech probability
- spectra and waveforms at each stage (input → denoised → AGC → output)
- current EQ gains and noise-reduction status

## Setup

```bash
pip install -r requirements.txt
```
Requires a working microphone and output device. Bluetooth speakers are detected automatically.

## Run

Run from the project folder so the dashboard can find `web/`:

```bash
python mce/intelligent_hearing_aid.py
```

Useful options:

```bash
python mce/intelligent_hearing_aid.py --list-devices          # show audio devices
python mce/intelligent_hearing_aid.py --profile speech        # presets: flat | soft-nr | speech
python mce/intelligent_hearing_aid.py --nr-strength 0.4       # stronger noise reduction
python mce/intelligent_hearing_aid.py --tone-test             # play a test tone
python mce/intelligent_hearing_aid.py --no-web                # run without the dashboard
```

Every stage can be switched off for comparison: `--disable-nr`, `--disable-agc`, `--disable-eq`, `--disable-volume`.

## Project structure

```
├── mce/intelligent_hearing_aid.py   # audio engine, DSP stages, Flask server
├── web/                             # dashboard (HTML / CSS / JS)
└── requirements.txt
```

> This is an educational prototype, not a certified medical device.
