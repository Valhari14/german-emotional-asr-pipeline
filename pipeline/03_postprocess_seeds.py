"""
Stage 3: Key (Pitch) & BPM (Tempo) Seed Adjustment.
Key/BPM Pitch & Tempo adjustment step used after manual review to sharpen `high` vs `low` pitch separation.
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from config import SAMPLE_RATE, SEED_EXTENSIONS


def shift_pitch_and_tempo(audio: np.ndarray, sr: int, semitones: float = 0.0, tempo_rate: float = 1.0) -> np.ndarray:
    out = audio.astype(np.float32)
    if abs(semitones) > 1e-4:
        out = librosa.effects.pitch_shift(out, sr=sr, n_steps=semitones)
    if abs(tempo_rate - 1.0) > 1e-4:
        out = librosa.effects.time_stretch(out, rate=tempo_rate)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    return out * (0.99 / peak) if peak > 0.99 else out


def process_file(in_path: Path, out_path: Path, semitones: float, tempo_rate: float) -> None:
    audio, sr = librosa.load(str(in_path), sr=SAMPLE_RATE, mono=True)
    processed = shift_pitch_and_tempo(audio, sr, semitones=semitones, tempo_rate=tempo_rate)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), processed, sr, subtype="FLOAT")
    print(f"[OK] {in_path.name} -> {out_path.name} (semitones={semitones:+.2f}, tempo={tempo_rate:.2f}x)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Key (semitones) & BPM (tempo) seed adjustment.")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--semitones", type=float, default=0.0)
    parser.add_argument("--tempo_rate", type=float, default=1.0)
    parser.add_argument("--seeds_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--adjustments", type=Path, help="JSON mapping {seed_stem: {semitones, tempo_rate}}")
    args = parser.parse_args()

    if args.input and args.output:
        process_file(args.input, args.output, args.semitones, args.tempo_rate)
        return

    if args.seeds_dir and args.output_dir:
        adj = json.loads(args.adjustments.read_text(encoding="utf-8")) if args.adjustments else {}
        for p in sorted(args.seeds_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SEED_EXTENSIONS:
                cfg = adj.get(p.stem, {})
                process_file(p, args.output_dir / f"{p.stem}.wav", float(cfg.get("semitones", args.semitones)), float(cfg.get("tempo_rate", args.tempo_rate)))
        return

    parser.error("Provide either (--input and --output) or (--seeds_dir and --output_dir).")


if __name__ == "__main__":
    main()
