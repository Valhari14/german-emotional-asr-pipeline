# German Emotional ASR Dataset - Pipeline

A reproducible pipeline for building 84 German voice seeds (3 age groups x 2 genders x 2 pitch classes x 7 emotions) and synthesizing the 8,400-sample German Emotional ASR Dataset (100 samples per seed).

## Dataset

The generated dataset is published on Hugging Face: **[Valhari14/german-emotional-asr-dataset](https://huggingface.co/datasets/Valhari14/german-emotional-asr-dataset)**.

## Pipeline Overview

```text
5 Source Corpora
       |
       v
01_preprocess.py
       |
       v
02_generate_seeds.py
       |
       v
03_postprocess_seeds.py
       |
       v
04_generate_dataset.py
```

## Repository Structure

| File | Description |
|---|---|
| `config.py` | Speaker matrix, corpus paths, F0 bounds, XTTS-v2 and KugelAudio parameters, and QA gates |
| `scoring.py` | Audio QA gates, Whisper CER/truncation checks, and per-emotion acoustic ranking |
| `01_preprocess.py` | Parse 5 corpora, neutral-only pYIN F0 pitch split, and write slot_mapping.json |
| `02_generate_seeds.py` | Hybrid seed generation (KugelAudio direct cloning vs. XTTS-v2 latent blending) |
| `03_postprocess_seeds.py` | Key (semitones) and BPM (tempo) adjustment via librosa |
| `04_generate_dataset.py` | Synthesize 8,400 samples (100 per seed) with KugelAudio-0-Open and Whisper large-v3 QA |
| `requirements.txt` | Python dependencies |

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Preprocess Source Corpora

Parse and preprocess the five source corpora.

```bash
python 01_preprocess.py \
    --datasets_dir ./datasets \
    --output_dir ./processed
```

**Input corpora:** EMO-DB 2.0, Common Voice DE 26.0, BAS SK-Public, CREMA-D, C-BESD.

### 3. Generate Voice Seeds

Generate 84 hybrid voice seed candidates.

```bash
python 02_generate_seeds.py \
    --slot_mapping ./processed/slot_mapping.json \
    --output_dir ./seeds_raw \
    --num_takes 12
```

### 4. Postprocess & Curate Seeds

Perform manual listening review and Key/BPM pitch adjustment.

```bash
python 03_postprocess_seeds.py \
    --seeds_dir ./seeds_raw \
    --output_dir ./seeds \
    --adjustments ./pitch_adjustments.json
```

### 5. Generate the Dataset

Synthesize 8,400 samples (100 per seed) with Whisper large-v3 QA.

```bash
python 04_generate_dataset.py \
    --seeds_dir ./seeds \
    --output_dir ./dataset \
    --samples_per_seed 100
```

## Methodology

### Stage 1: Source Subsetting & Pitch Classification

**Script:** `01_preprocess.py`

- Filters the 5 licensed corpora into demographic buckets.
- Measures speaker F0 on neutral clips only using `librosa.pyin` (16 kHz).
- Splits speakers into high and low pitch classes using the 33rd/67th percentiles per age and gender group.

### Stage 2: Hybrid Seed Generation

**Script:** `02_generate_seeds.py`

- Uses KugelAudio direct cloning when a native German emotional clip exists (EMO-DB).
- Uses XTTS-v2 latent blending (German neutral identity + non-German emotional prosody) for non-German emotional sources (CREMA-D, C-BESD) to prevent English/foreign accent transfer.

### Stage 3: Manual Curation & Key/BPM Adjustment

**Script:** `03_postprocess_seeds.py`

- Reviews candidate seeds by ear.
- Adjusts musical key (semitones) and BPM (tempo) to sharpen high vs. low pitch contrast.

### Stage 4: Dataset Synthesis & Quality Assurance

**Script:** `04_generate_dataset.py`

- Streams German Wikipedia (`20231101.de`).
- Prioritizes digit-free sentences.
- Synthesizes samples with per-emotion KugelAudio overrides.
- Enforces QA gates.
- Selects the best take per sentence using `acoustic_expressiveness`.


## Hyperparameters

### Global Pitch & Audio QA Gates

| Parameter | Stage 1 / 2 (Seeds) | Stage 4 (Dataset) | Notes |
|---|---|---|---|
| Sample rate | 16,000 Hz (F0) / 24,000 Hz (TTS) | 24,000 Hz | Mono float32 WAV |
| pYIN F0 range | Children: 100-600 Hz; Adult/Elder M: 75-300 Hz; F: 100-500 Hz | - | Children fmin lowered from 200 to 100 Hz for teens; 33rd/67th percentile split |
| Duration gate | 3.0-15.0 s | 4.5-10.0 s | Calibrated from 4.0-13.0 s to target 5-9 s band |
| Amplitude gates | Peak >= 0.01, RMS >= 0.005 | Peak >= 0.01, RMS >= 0.005 | Silence trimmed at 0.0015 (3000 sample pad) |
| Whisper ASR / CER | Medium, CER <= 0.25 | Large-v3, CER <= 0.18 | Relaxed from 0.15 to 0.18; rejects truncation and garbled audio |
| Text length | Expressive German prompts | 61-99 chars (~11.5 chars/s) | Calibrated from 50-220 chars |

### Per-Emotion Parameters

| Emotion | XTTS-v2 (alpha, temp, speed) | KugelAudio (cfg, temp, end_penalty) | Text Window (chars) | Acoustic Ranking (energy_var, pitch_var) |
|---|---|---|---|---|
| Anger | 0.80, 0.90, 1.15 | 2.8, 0.90, 5.5 | 65-88 | 2.0, 1.5 |
| Happiness | 0.80, 0.85, 1.10 | 2.0, 0.90, 6.0 | 65-88 | 1.5, 2.5 |
| Fear | 0.70, 0.80, 1.05 | 1.8, 0.80, 6.0 | 72-95 | 1.5, 3.0 |
| Surprise | 0.70, 0.85, 1.00 | 1.5, 0.85, 7.0 | 61-80 | 2.0, 2.5 (penalized if CER > 0.08) |
| Disgust | 0.70, 0.75, 0.95 | 2.0, 0.85, 7.0 | 61-82 | 1.0, 1.5 (penalized if CER > 0.08) |
| Sadness | 0.70, 0.65, 0.85 | 2.0, 0.80, 4.5 | 76-99 | (1.5 - energy_var) x 1.5 + pitch_var x 1.0 |
| Neutral | 0.00, 0.50, 1.00 | 2.8, 0.90, 4.5 | 71-91 | max(0, 1.0 - energy_var) + max(0, 0.5 - pitch_var) |


## Notes on Iterative Tuning & Curation

### Iterative Parameter Tuning

All generation and QA parameters (XTTS-v2 alpha/temperature/speed, KugelAudio cfg_scale/speech_end_penalty, text character windows, and CER/duration gates) were obtained through iterative trial and error and adjusted per combination as needed across runs.

### Manual Review of the 84 Seeds

Automated scoring only filters unintelligible takes and ranks acoustic variation; it cannot verify emotional naturalness or voice identity. All 84 seeds were manually reviewed before final selection.

### Key/BPM Shifting for Pitch Clarity

Children's voices and overlapping speakers often lack a clear natural high vs. low pitch distinction. Where source speakers lacked a clear perceptual gap between high and low pitch classes, seeds were shifted in musical key (semitones) and BPM (tempo).

- `03_postprocess_seeds.py` provides the `librosa` implementation.
- Where larger shifts introduced phase-vocoder artifacts, [vocalremover.org/pitch](https://vocalremover.org/pitch) was used during curation.

### Bulk Review of the 8,400 Samples

After Stage 4 synthesis and Whisper large-v3 QA filtering, bulk spot-checks were performed across the 8,400 generated samples to verify audio quality, pacing, and demographic consistency before publishing.

## References

The speaker-level F0 classification design (neutral speech only, gender/age-group normalization, pYIN median F0, and group-specific F0 ranges) draws from:

- Parler-TTS ([arXiv:2402.01912](https://arxiv.org/abs/2402.01912)) - speaker-level pitch labeling and relative bucketing
- PromptTTS ([arXiv:2211.12171](https://arxiv.org/abs/2211.12171)) - gender-normalized pitch classification from neutral speech
- ParaSpeechCaps ([arXiv:2503.04713](https://arxiv.org/abs/2503.04713)) - speaker-level F0 statistics
- SwiftF0 benchmark ([arXiv:2508.18440](https://arxiv.org/abs/2508.18440)) & Praat documentation - demographic F0 range bounds (with children `fmin` lowered to 100 Hz to include older teens)