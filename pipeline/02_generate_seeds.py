"""
Stage 2: Hybrid Generation of 84 German Voice Seeds.

Generates candidate voice seeds per slot using:
  - Path A (Direct Cloning via KugelAudio-0-Open): when native German emotional speech exists (e.g. EMO-DB).
  - Path B (XTTS-v2 Latent-Space Blending): when no German emotional clip exists.
    Blends German-neutral identity (gpt_cond_de) with non-German emotional prosody (gpt_cond_en) while keeping `speaker_emb_de` fixed to prevent English accent transfer.

Shortlists candidates by Whisper(medium) CER + acoustic variation so they can be manually reviewed and curated into the final 84 seeds.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import whisper
from scipy.io.wavfile import write as wav_write
from TTS.api import TTS

from config import (
    GERMAN_EMOTION_TEXTS,
    KUGEL_MODEL_ID,
    KUGEL_SEED_DEFAULTS,
    SAMPLE_RATE,
    SEED_WHISPER_MODEL,
    XTTS2_PARAMS,
)
from scoring import (
    acoustic_expressiveness,
    audio_invalid_reason,
    check_transcript_quality,
    compute_cer,
    trim_silence,
)

os.environ.setdefault("COQUI_TOS_AGREED", "1")


class KugelCloner:
    def __init__(self, device: str = "cuda", model_id: str = KUGEL_MODEL_ID, kpath: Optional[str] = None):
        candidates = [Path(kpath) / "src"] if kpath else [Path(__file__).resolve().parent / "kugelaudio" / "src", Path(__file__).resolve().parent.parent / "kugelaudio" / "src"]
        for sp in candidates:
            if sp.exists() and str(sp) not in sys.path:
                sys.path.insert(0, str(sp))
                break
        from kugelaudio_open.models import KugelAudioForConditionalGenerationInference
        from kugelaudio_open.processors import KugelAudioProcessor
        from kugelaudio_open.utils import chunk_and_generate

        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
        self.model = KugelAudioForConditionalGenerationInference.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        self.processor = KugelAudioProcessor.from_pretrained(kpath or model_id)
        self.chunk_gen = chunk_and_generate

    def generate_take(self, voice_ref: str, text: str, take_idx: int) -> Optional[np.ndarray]:
        seed = int(hashlib.sha256(f"{voice_ref}|{text}|{take_idx}".encode()).digest()[:4].hex(), 16)
        torch.manual_seed(seed)
        audio = self.chunk_gen(
            self.model, self.processor, text, voice_prompt=voice_ref, **KUGEL_SEED_DEFAULTS
        ).cpu().float().numpy().squeeze()
        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak
        return audio if len(audio) / SAMPLE_RATE >= 2.0 else None


class XTTSLatentBlender:
    def __init__(self, device: str = "cuda"):
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        self.model = self.tts.synthesizer.tts_model

    def generate_take(
        self, de_voice_ref: str, en_emotion_ref: Optional[str], emotion: str, text: str
    ) -> Optional[np.ndarray]:
        params = XTTS2_PARAMS[emotion]
        alpha = params["alpha"]
        gen_kwargs = {k: v for k, v in params.items() if k != "alpha"}

        gpt_cond_de, speaker_emb_de = self.model.get_conditioning_latents(
            audio_path=de_voice_ref, gpt_cond_len=6, gpt_cond_chunk_len=6,
            max_ref_length=10, sound_norm_refs=True,
        )
        if en_emotion_ref and alpha > 0.0 and os.path.exists(en_emotion_ref):
            gpt_cond_en, _ = self.model.get_conditioning_latents(
                audio_path=en_emotion_ref, gpt_cond_len=6, gpt_cond_chunk_len=6,
                max_ref_length=10, sound_norm_refs=True,
            )
            de_n = gpt_cond_de / (gpt_cond_de.norm(dim=-1, keepdim=True) + 1e-8)
            en_n = gpt_cond_en / (gpt_cond_en.norm(dim=-1, keepdim=True) + 1e-8)
            blended_cond = ((1.0 - alpha) * de_n + alpha * en_n) * gpt_cond_de.norm(dim=-1, keepdim=True)
        else:
            blended_cond = gpt_cond_de

        wav = np.asarray(
            self.model.inference(
                text=text, language="de", gpt_cond_latent=blended_cond,
                speaker_embedding=speaker_emb_de, do_sample=True, **gen_kwargs,
            )["wav"],
            dtype=np.float32,
        )
        return wav if len(wav) / SAMPLE_RATE >= 2.0 else None


def transcribe_with_cer(wm, audio: np.ndarray, ref_text: str) -> tuple[str, float]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        wav_write(tmp_path, SAMPLE_RATE, (np.clip(audio, -1.0, 1.0) * 32767).astype("int16"))
        hyp = wm.transcribe(tmp_path, language="de", task="transcribe").get("text", "").strip()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return hyp, compute_cer(ref_text, hyp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Generate candidate voice seeds.")
    parser.add_argument("--slot_mapping", required=True)
    parser.add_argument("--output_dir", default="./seeds_raw")
    parser.add_argument("--num_takes", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kugelaudio_path", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = json.loads(Path(args.slot_mapping).read_text(encoding="utf-8"))

    wm = whisper.load_model(SEED_WHISPER_MODEL, device=args.device)
    kugel = KugelCloner(device=args.device, kpath=args.kugelaudio_path)
    xtts = XTTSLatentBlender(device=args.device)

    report = {}
    for slot_name, info in sorted(slots.items()):
        emotion, method = info["emotion"], info["method"]
        best = None

        for text in GERMAN_EMOTION_TEXTS[emotion]:
            for take_idx in range(args.num_takes):
                if method == "direct_clone" and info["de_emotion_clips"]:
                    audio = kugel.generate_take(info["de_emotion_clips"][0], text, take_idx)
                elif method == "german_neutral" and info["de_voice_clips"]:
                    audio = kugel.generate_take(info["de_voice_clips"][0], text, take_idx)
                elif info["de_voice_clips"]:
                    en_ref = info["en_emotion_clips"][0] if info["en_emotion_clips"] else None
                    audio = xtts.generate_take(info["de_voice_clips"][0], en_ref, emotion, text)
                else:
                    continue

                if audio is None:
                    continue
                audio = trim_silence(np.nan_to_num(audio))
                if audio_invalid_reason(audio, min_dur=3.0, max_dur=15.0) is not None:
                    continue
                hyp, cer = transcribe_with_cer(wm, audio, text)
                passed, _ = check_transcript_quality(text, hyp, cer, max_cer=0.25)
                if not passed:
                    continue
                score = acoustic_expressiveness(audio, emotion, cer=cer) - cer
                if best is None or score > best["score"]:
                    best = {"audio": audio, "cer": cer, "score": score, "method": method}

        if best is not None:
            wav_path = out_dir / f"{slot_name}.wav"
            wav_write(str(wav_path), SAMPLE_RATE, (np.clip(best["audio"], -1.0, 1.0) * 32767).astype("int16"))
            report[slot_name] = {"file": wav_path.name, "method": best["method"], "cer": round(best["cer"], 4)}
            print(f"[OK] {slot_name} ({best['method']}) cer={best['cer']:.3f}")

    (out_dir / "generation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
