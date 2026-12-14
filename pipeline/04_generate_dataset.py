"""
Stage 4: Synthesize 8,400 German Emotional ASR Samples.

Synthesizes 100 German Wikipedia sentences per voice seed with KugelAudio-0-Open, enforces audio gates (4.5-10.0s, peak >= 0.01, RMS >= 0.005) and 
Whisper(large-v3) ASR verification (CER <= 0.18, no truncation/garbage), and saves the highest-scoring passing take per sentence.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from scipy.io.wavfile import write as wav_write

from config import (
    DATASET_WHISPER_MODEL,
    DEFAULT_EMOTION_CFG,
    EMOTION_GEN_OVERRIDES,
    EMOTION_TEXT_WINDOWS,
    KUGEL_MODEL_ID,
    MAX_CER_DEFAULT,
    MAX_TEXT_CHARS,
    METADATA_FIELDS,
    MIN_TEXT_CHARS,
    SAMPLE_RATE,
    SAMPLES_PER_SEED,
    SEED_EXTENSIONS,
)
from scoring import (
    acoustic_expressiveness,
    audio_invalid_reason,
    check_transcript_quality,
    compute_cer,
    trim_silence,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("dataset_gen")


def discover_seeds(seeds_dir: Path, age_filter: Optional[str] = None) -> list[dict]:
    seeds = []
    for p in sorted(seeds_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() in SEED_EXTENSIONS):
            continue
        parts = p.stem.replace("-", "_").split("_")
        if len(parts) < 4 or (age_filter and parts[0].lower() != age_filter.lower()):
            continue
        seeds.append({
            "path": str(p), "filename": p.name,
            "age_group": parts[0], "gender": parts[1],
            "pitch_class": parts[2], "emotion": "_".join(parts[3:]),
        })
    return seeds


def build_sentence_pool(target_size: int, random_seed: int = 42) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.de", split="train", streaming=True)
    raw: list[str] = []
    for row in ds:
        protected = re.sub(r"\b(Dr|Prof|Mr|Mrs|Ms|St|Nr|Bd|Hrsg|ca|z\.B|u\.a|d\.h|etc|vgl|bzw|usw)\.", r"\1<DOT>", str(row.get("text", "")))
        for piece in re.split(r"(?<=[.!?])\s+", protected):
            s = re.sub(r"\[[^\]]*\]|\([^)]*\)|https?://\S+", "", piece.replace("<DOT>", "."))
            s = re.sub(r"\s+", " ", s).strip()
            if MIN_TEXT_CHARS <= len(s) <= MAX_TEXT_CHARS and re.match(r"^[A-ZÄÖÜ]", s) and not re.search(r"[{}<>|=\\/_*#@$€£%]", s):
                raw.append(s)
        if len(raw) >= target_size * 5:
            break

    rng = random.Random(random_seed)
    scored = sorted(
        set(raw),
        key=lambda s: (1 if any(c.isdigit() for c in s) else 0, rng.random()),
    )
    return scored[:target_size]


def emotion_filtered_pool(pool: list[str], emotion: str, random_seed: int = 42) -> list[str]:
    pmin, pmax = EMOTION_TEXT_WINDOWS.get(emotion, (MIN_TEXT_CHARS, MAX_TEXT_CHARS))
    rng, mid = random.Random(random_seed), (pmin + pmax) / 2.0
    return sorted(
        pool,
        key=lambda s: (1 if any(c.isdigit() for c in s) else 0, 0 if pmin <= len(s) <= pmax else 1, abs(len(s) - mid), rng.random()),
    )


def verify_whisper(wm, audio: np.ndarray, ref_text: str, max_cer: float) -> tuple[bool, float, str]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        wav_write(tmp_path, SAMPLE_RATE, (np.clip(audio, -1.0, 1.0) * 32767).astype("int16"))
        segments, _ = wm.transcribe(tmp_path, language="de", beam_size=1)
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    cer = compute_cer(ref_text, hyp)
    passed, _ = check_transcript_quality(ref_text, hyp, cer, max_cer)
    return passed, cer, hyp


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Generate 8,400-sample German emotional ASR dataset.")
    parser.add_argument("--seeds_dir", default="../seeds")
    parser.add_argument("--output_dir", default="./dataset")
    parser.add_argument("--kugelaudio_path", default=None)
    parser.add_argument("--model_id", default=KUGEL_MODEL_ID)
    parser.add_argument("--samples_per_seed", type=int, default=SAMPLES_PER_SEED)
    parser.add_argument("--max_attempts", type=int, default=3)
    parser.add_argument("--max_cer", type=float, default=MAX_CER_DEFAULT)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--age_filter", default=None)
    parser.add_argument("--sentence_pool_size", type=int, default=6000)
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    candidates = [Path(args.kugelaudio_path) / "src"] if args.kugelaudio_path else [Path(__file__).resolve().parent / "kugelaudio" / "src", Path(__file__).resolve().parent.parent / "kugelaudio" / "src"]
    for sp in candidates:
        if sp.exists() and str(sp) not in sys.path:
            sys.path.insert(0, str(sp))
            break
    from faster_whisper import WhisperModel
    from kugelaudio_open.utils import chunk_and_generate, load_model_and_processor

    out_dir = Path(args.output_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_path, cp_path = out_dir / "metadata.csv", out_dir / "checkpoint.json"

    seeds = discover_seeds(Path(args.seeds_dir), args.age_filter)
    pool = build_sentence_pool(args.sentence_pool_size, args.random_seed)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    model, processor = load_model_and_processor(args.model_id, torch_dtype=dtype)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wm = WhisperModel(DATASET_WHISPER_MODEL, device=device, compute_type="float16" if device == "cuda" else "int8")

    state = json.loads(cp_path.read_text()) if cp_path.exists() else {"accepted_counts": {}, "total_rejected": 0}
    counts = state["accepted_counts"]
    if not meta_path.exists():
        with open(meta_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=METADATA_FIELDS).writeheader()

    rng = random.Random(args.random_seed)
    for seed in seeds:
        sn = seed["filename"]
        done = int(counts.get(sn, 0))
        if done >= args.samples_per_seed:
            continue

        vc = model.extract_voice_prompt(seed["path"]) if hasattr(model, "extract_voice_prompt") else {"voice_prompt": seed["path"]}
        lp = emotion_filtered_pool(pool, seed["emotion"], rng.randint(0, 2**31))
        ov = EMOTION_GEN_OVERRIDES.get(seed["emotion"], {})
        cfg = args.cfg_scale if args.cfg_scale is not None else ov.get("cfg_scale", DEFAULT_EMOTION_CFG.get(seed["emotion"], 2.2))
        temp = ov.get("temperature", args.temperature)
        sep = ov.get("speech_end_penalty", 4.5)
        pi = 0

        while done < args.samples_per_seed:
            text = lp[pi % len(lp)]
            pi += 1
            candidates = []

            for att in range(args.max_attempts):
                h = int.from_bytes(hashlib.sha256(f"{sn}|{text}|{att}".encode()).digest()[:4], "big")
                torch.manual_seed(h)
                kwargs = {
                    "cfg_scale": cfg, "do_sample": True, "temperature": temp,
                    "speech_end_penalty": sep, "min_speech_diffusion_tokens": 18,
                    **({"voice_cache": vc} if "voice_prompt" not in vc else {"voice_prompt": vc["voice_prompt"]}),
                }
                audio = trim_silence(np.nan_to_num(chunk_and_generate(model, processor, text, **kwargs).cpu().float().numpy().squeeze()))
                if audio_invalid_reason(audio) is not None:
                    state["total_rejected"] += 1
                    continue
                passed, cer, hyp = verify_whisper(wm, audio, text, args.max_cer)
                if not passed:
                    state["total_rejected"] += 1
                    continue
                candidates.append((acoustic_expressiveness(audio, seed["emotion"], cer=cer), audio, cer, hyp))

            if not candidates:
                continue
            _, best_audio, best_cer, best_hyp = max(candidates, key=lambda x: x[0])
            done += 1
            out_name = f"{Path(sn).stem}_{done:04d}.wav"
            sf.write(str(audio_dir / out_name), best_audio, SAMPLE_RATE, subtype="FLOAT")
            with open(meta_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=METADATA_FIELDS).writerow({
                    "filename": out_name, "age_group": seed["age_group"], "gender": seed["gender"],
                    "pitch_class": seed["pitch_class"], "emotion": seed["emotion"], "source_seed": sn,
                    "transcript": text, "whisper_transcript": best_hyp,
                    "cer": round(best_cer, 4), "duration": round(len(best_audio) / SAMPLE_RATE, 2),
                })
            counts[sn] = done
            cp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
