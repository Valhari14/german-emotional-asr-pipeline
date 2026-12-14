"""
Audio QA gates, Whisper CER verification, and acoustic ranking.

Note: Automated checks validate intelligibility (CER), duration, amplitude, truncation, and acoustic expressiveness (energy/pitch variation).
Actual emotional quality of the 84 seeds was verified by manual listening review.
"""

import re
from difflib import SequenceMatcher
from typing import Optional

import librosa
import numpy as np

from config import (
    MAX_AUDIO_DURATION,
    MIN_AUDIO_DURATION,
    MIN_AUDIO_PEAK,
    MIN_AUDIO_RMS,
    SAMPLE_RATE,
    TRIM_PAD_SAMPLES,
    TRIM_THRESHOLD,
)


def compute_cer(ref: str, hyp: str) -> float:
    """Character Error Rate (Levenshtein distance / len(ref))."""
    ref_n = re.sub(r"[^\w\s]", "", ref.lower()).strip()
    hyp_n = re.sub(r"[^\w\s]", "", hyp.lower()).strip()
    if not ref_n:
        return 1.0
    m, n = len(ref_n), len(hyp_n)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            dp[j] = prev[j - 1] if ref_n[i - 1] == hyp_n[j - 1] else 1 + min(prev[j], dp[j - 1], prev[j - 1])
    return dp[n] / m


def trim_silence(audio: np.ndarray) -> np.ndarray:
    """Trim leading/trailing near-silence while keeping a short natural pad."""
    mask = np.abs(audio) > TRIM_THRESHOLD
    if not np.any(mask):
        return audio
    idx = np.where(mask)[0]
    return audio[max(0, idx[0] - TRIM_PAD_SAMPLES) : min(len(audio), idx[-1] + TRIM_PAD_SAMPLES)]


def audio_invalid_reason(
    audio: np.ndarray,
    min_dur: float = MIN_AUDIO_DURATION,
    max_dur: float = MAX_AUDIO_DURATION,
    sr: int = SAMPLE_RATE,
) -> Optional[str]:
    """Return rejection reason if audio fails duration or amplitude gates, else None."""
    if len(audio) == 0:
        return "empty"
    dur = len(audio) / sr
    if dur < min_dur:
        return "too_short"
    if dur > max_dur:
        return "too_long"
    if float(np.max(np.abs(audio))) < MIN_AUDIO_PEAK:
        return "near_silence"
    if float(np.sqrt(np.mean(audio ** 2))) < MIN_AUDIO_RMS:
        return "low_rms"
    return None


def check_transcript_quality(ref: str, hyp: str, cer: float, max_cer: float) -> tuple[bool, str]:
    """Reject garbled/hallucinated audio, high CER, or truncated sentence endings."""
    rw = re.sub(r"[^\w\s]", "", ref.lower()).split()
    hw = re.sub(r"[^\w\s]", "", hyp.lower()).split()
    if not hw or (len(rw) >= 4 and len(hw) < len(rw) * 0.45):
        return False, "garbage_audio"
    if len(hw) > len(rw) * 1.8 and cer > 0.15:
        return False, "garbage_audio"
    if cer > max_cer:
        return False, "high_cer"
    if len(rw) >= 4:
        tail_ref = "".join(rw[-2:])[:10]
        tail_hyp = "".join(hw[-3:])
        if SequenceMatcher(None, tail_ref, tail_hyp).ratio() < 0.45:
            return False, "truncated"
    return True, "ok"


# Per-emotion acoustic expressiveness weights (energy_var_w, pitch_var_w),
_EMOTION_WEIGHTS = {
    "anger":     (2.0, 1.5),
    "happiness": (1.5, 2.5),
    "fear":      (1.5, 3.0),
    "surprise":  (2.0, 2.5),
    "disgust":   (1.0, 1.5),
}


def acoustic_expressiveness(audio: np.ndarray, emotion: str, cer: float = 0.0, sr: int = SAMPLE_RATE) -> float:
    """Rank passing takes using per-emotion RMS energy and pYIN pitch variation."""
    rms = librosa.feature.rms(y=audio.astype(np.float32), frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
    energy_var = min(float(np.std(rms) / (np.mean(rms) + 1e-8)), 1.5)

    f0, _, _ = librosa.pyin(audio.astype(np.float32), fmin=60, fmax=500, sr=sr, frame_length=2048)
    valid = f0[~np.isnan(f0)]
    pitch_var = float(np.std(valid) / (np.mean(valid) + 1e-8)) if len(valid) > 10 else 0.0

    if emotion == "neutral":
        score = max(0.0, 1.0 - energy_var) + max(0.0, 0.5 - pitch_var)
    elif emotion == "sadness":
        score = (1.5 - energy_var) * 1.5 + pitch_var * 1.0
    else:
        ew, pw = _EMOTION_WEIGHTS.get(emotion, (1.5, 1.5))
        score = energy_var * ew + pitch_var * pw

    # For disgust/surprise, penalize higher-CER takes so expressiveness doesn't beat text fidelity
    if emotion in {"disgust", "surprise"} and cer > 0.08:
        score -= min(1.0, (cer - 0.08) / 0.07) * 1.5
    return float(score)
