"""
Stage 1: Source Corpus Subsetting and Pitch Classification.

Parses the 5 corpora (EMO-DB, Common Voice DE, BAS SK-Public, CREMA-D, C-BESD), extracts neutral-only pYIN median F0, 
classifies speakers into `high` / `low` pitch via 33rd/67th percentile split, and outputs `slot_mapping.json` for all 84 speaker slots.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from config import (
    AGE_GROUPS,
    EMOTIONS,
    F0_RANGES,
    GENDERS,
    PITCH_CLASSES,
    PREPROCESS_SR,
    DatasetPaths,
)

EMOTION_MAP = {
    "anger": "anger", "angry": "anger", "ANG": "anger", "W": "anger", "Angry": "anger",
    "fear": "fear", "fearful": "fear", "FEA": "fear", "A": "fear",
    "sadness": "sadness", "sad": "sadness", "SAD": "sadness", "T": "sadness", "Sad": "sadness",
    "happiness": "happiness", "happy": "happiness", "HAP": "happiness", "F": "happiness", "Happy": "happiness",
    "surprise": "surprise", "surprised": "surprise", "Surprise": "surprise",
    "disgust": "disgust", "disgusted": "disgust", "DIS": "disgust", "E": "disgust", "Disgusted": "disgust",
    "neutral": "neutral", "NEU": "neutral", "N": "neutral", "Neutral": "neutral", "calm": "neutral", "L": "neutral",
}

EMODB_GENDER = {
    "03": "male", "08": "female", "09": "female", "10": "male", "11": "male",
    "12": "male", "13": "female", "14": "female", "15": "male", "16": "female",
}

CREMAD_DEMOGRAPHICS = {
    "1001": ("male", 30), "1002": ("female", 25), "1003": ("male", 28), "1004": ("female", 32),
    "1005": ("male", 45), "1006": ("female", 55), "1007": ("male", 60), "1008": ("female", 22),
    "1009": ("male", 35), "1010": ("female", 40), "1011": ("male", 50), "1012": ("female", 65),
    "1013": ("male", 22), "1014": ("female", 28), "1015": ("male", 70), "1016": ("female", 48),
    "1017": ("male", 33), "1018": ("female", 38), "1019": ("male", 42), "1020": ("female", 56),
    "1021": ("male", 26), "1022": ("female", 31), "1023": ("male", 58), "1024": ("female", 44),
    "1025": ("male", 24), "1026": ("female", 62), "1027": ("male", 37), "1028": ("female", 29),
    "1029": ("male", 52), "1030": ("female", 35), "1031": ("male", 41), "1032": ("female", 27),
    "1033": ("male", 68), "1034": ("female", 53), "1035": ("male", 29), "1036": ("female", 46),
    "1037": ("male", 55), "1038": ("female", 33), "1039": ("male", 47), "1040": ("female", 60),
    "1041": ("male", 23), "1042": ("female", 36), "1043": ("male", 63), "1044": ("female", 42),
    "1045": ("male", 31), "1046": ("female", 58), "1047": ("male", 39), "1048": ("female", 26),
    "1049": ("male", 72), "1050": ("female", 50), "1051": ("male", 34), "1052": ("female", 45),
    "1053": ("male", 57), "1054": ("female", 30), "1055": ("male", 25), "1056": ("female", 67),
    "1057": ("male", 43), "1058": ("female", 37), "1059": ("male", 65), "1060": ("female", 24),
    "1061": ("male", 48), "1062": ("female", 54), "1063": ("male", 27), "1064": ("female", 41),
    "1065": ("male", 36), "1066": ("female", 63), "1067": ("male", 54), "1068": ("female", 34),
    "1069": ("male", 61), "1070": ("female", 47), "1071": ("male", 30), "1072": ("female", 57),
    "1073": ("male", 44), "1074": ("female", 23), "1075": ("male", 59), "1076": ("female", 39),
    "1077": ("male", 32), "1078": ("female", 66), "1079": ("male", 46), "1080": ("female", 43),
    "1081": ("male", 28), "1082": ("female", 52), "1083": ("male", 66), "1084": ("female", 29),
    "1085": ("male", 38), "1086": ("female", 61), "1087": ("male", 51), "1088": ("female", 35),
    "1089": ("male", 62), "1090": ("female", 48), "1091": ("male", 40),
}


def age_to_group(age: int) -> str:
    return "children" if age <= 18 else ("adult" if age <= 54 else "elder")


def parse_emodb(paths: DatasetPaths) -> list[dict]:
    clips = []
    if not os.path.exists(paths.emodb):
        return clips
    for wp in sorted(glob.glob(f"{paths.emodb}/*.wav")):
        fn = os.path.basename(wp).replace(".wav", "")
        if len(fn) < 6 or fn[:2] not in EMODB_GENDER:
            continue
        emo = EMOTION_MAP.get(fn[5].upper())
        if emo:
            clips.append({
                "path": wp, "dataset": "emodb", "language": "de",
                "speaker_id": f"emodb_{fn[:2]}", "age_group": "adult",
                "gender": EMODB_GENDER[fn[:2]], "emotion": emo,
            })
    return clips


def parse_cremad(paths: DatasetPaths) -> list[dict]:
    clips = []
    if not os.path.exists(paths.cremad):
        return clips
    for wp in sorted(glob.glob(f"{paths.cremad}/*.wav")):
        parts = os.path.basename(wp).replace(".wav", "").split("_")
        if len(parts) != 4:
            continue
        aid, _, ec, _ = parts
        emo = EMOTION_MAP.get(ec)
        if emo and aid in CREMAD_DEMOGRAPHICS:
            gender, age = CREMAD_DEMOGRAPHICS[aid]
            clips.append({
                "path": wp, "dataset": "cremad", "language": "en",
                "speaker_id": f"cremad_{aid}", "age_group": age_to_group(age),
                "gender": gender, "emotion": emo,
            })
    return clips


def parse_cbesd(paths: DatasetPaths) -> list[dict]:
    clips = []
    if not os.path.exists(paths.cbesd):
        return clips
    for ef in os.listdir(paths.cbesd):
        ep = os.path.join(paths.cbesd, ef)
        emo = EMOTION_MAP.get(ef.lower()) or EMOTION_MAP.get(ef.upper())
        if not (os.path.isdir(ep) and emo):
            continue
        for wp in sorted(glob.glob(f"{ep}/*.wav")):
            fn = os.path.basename(wp)
            gender = "female" if "EF" in fn else ("male" if "EM" in fn else None)
            if gender:
                clips.append({
                    "path": wp, "dataset": "cbesd", "language": "en",
                    "speaker_id": f"cbesd_{gender}_{ef}", "age_group": "children",
                    "gender": gender, "emotion": emo,
                })
    return clips


def parse_common_voice_de(paths: DatasetPaths) -> list[dict]:
    clips = []
    cd = paths.common_voice_de
    if not os.path.exists(cd):
        return clips
    bd = os.path.dirname(cd)
    tp = next((os.path.join(bd, n) for n in ("validated.tsv", "train.tsv") if os.path.exists(os.path.join(bd, n))), None)
    if not tp:
        return clips

    age_map = {
        "teens": "children", "twenties": "adult", "thirties": "adult",
        "fourties": "adult", "fifties": "adult",
        "sixties": "elder", "seventies": "elder", "eighties": "elder",
    }
    targets = {
        ("children", "male"): 200, ("children", "female"): 200,
        ("adult", "male"): 600, ("adult", "female"): 600,
        ("elder", "male"): 300, ("elder", "female"): 300,
    }
    counts = defaultdict(int)
    with open(tp, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cp = os.path.join(cd, row.get("path", ""))
            if not os.path.exists(cp):
                continue
            gr = row.get("gender", "").lower()
            gender = "male" if ("male" in gr and "female" not in gr) else ("female" if "female" in gr else None)
            ag = age_map.get(row.get("age", "").lower())
            if not (gender and ag) or counts[(ag, gender)] >= targets[(ag, gender)]:
                continue
            clips.append({
                "path": cp, "dataset": "common_voice_de", "language": "de",
                "speaker_id": f"cv_{row.get('client_id', '')[:12]}",
                "age_group": ag, "gender": gender, "emotion": "neutral",
            })
            counts[(ag, gender)] += 1
            if all(counts[k] >= v for k, v in targets.items()):
                break
    return clips


def parse_bas_sk_public(paths: DatasetPaths) -> list[dict]:
    clips = []
    if not os.path.exists(paths.bas_sk_public):
        return clips
    meta_csv = os.path.join(paths.bas_sk_public, "metadata.csv")
    if os.path.exists(meta_csv):
        with open(meta_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wp = os.path.join(paths.bas_sk_public, row["path"])
                if os.path.exists(wp):
                    clips.append({
                        "path": wp, "dataset": "bas_sk_public", "language": "de",
                        "speaker_id": f"bas_{row.get('speaker_id', 'spk')}",
                        "age_group": row.get("age_group", "elder"),
                        "gender": row.get("gender", "male"), "emotion": "neutral",
                    })
    return clips


def analyze_clip(clip: dict) -> Optional[dict]:
    """Filter to 3-15s clips and compute neutral-only pYIN median F0."""
    try:
        y, sr = librosa.load(clip["path"], sr=PREPROCESS_SR, mono=True, duration=16.0)
    except Exception:
        return None
    dur = len(y) / sr
    if dur < 3.0 or dur > 15.0:
        return None

    f0_median = None
    if clip["emotion"] == "neutral":
        fmin, fmax = F0_RANGES.get(f"{clip['age_group']}_{clip['gender']}", (75, 500))
        f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048)
        valid = f0[~np.isnan(f0)]
        valid = valid[valid > fmin + 1.0]
        if len(valid) >= 5:
            f0_median = round(float(np.median(valid)), 1)

    return {**clip, "duration": round(dur, 2), "f0_median": f0_median}


def classify_pitch(clips: list[dict]) -> list[dict]:
    """Classify speakers as `high` or `low` pitch via 33rd/67th percentile split."""
    spk_f0s = defaultdict(list)
    for c in clips:
        if c["emotion"] == "neutral" and c.get("f0_median") is not None:
            spk_f0s[c["speaker_id"]].append(c["f0_median"])
    spk_f0 = {s: float(np.median(fs)) for s, fs in spk_f0s.items() if fs}

    groups = defaultdict(list)
    for c in clips:
        groups[f"{c['age_group']}_{c['gender']}"].append(c)

    for gc in groups.values():
        spks = sorted({c["speaker_id"] for c in gc if c["speaker_id"] in spk_f0}, key=lambda s: spk_f0[s])
        if len(spks) < 3:
            for c in gc:
                c["pitch_class"] = "high"
            continue
        low_t = spk_f0[spks[len(spks) // 3]]
        high_t = spk_f0[spks[len(spks) - (len(spks) // 3)]]
        spk_cls = {
            s: ("low" if spk_f0[s] <= low_t else ("high" if spk_f0[s] >= high_t else ("low" if spk_f0[s] - low_t < high_t - spk_f0[s] else "high")))
            for s in spks
        }
        for c in gc:
            c["pitch_class"] = spk_cls.get(c["speaker_id"], "high")
    return clips


def build_slot_mapping(clips: list[dict]) -> dict:
    """Map all 84 slots to reference clips and hybrid generation method."""
    mapping = {}
    for ag in AGE_GROUPS:
        for g in GENDERS:
            for pc in PITCH_CLASSES:
                de_neutral = [
                    c["path"] for c in clips
                    if c["language"] == "de" and c["emotion"] == "neutral"
                    and c["age_group"] == ag and c["gender"] == g and c.get("pitch_class") == pc
                ][:10]
                for emo in EMOTIONS:
                    de_emo = [
                        c["path"] for c in clips
                        if c["language"] == "de" and c["emotion"] == emo
                        and c["age_group"] == ag and c["gender"] == g and c.get("pitch_class") == pc
                    ][:10]
                    en_emo = [
                        c["path"] for c in clips
                        if c["language"] == "en" and c["emotion"] == emo
                        and c["age_group"] == ag and c["gender"] == g and c.get("pitch_class") == pc
                    ][:10]
                    method = "german_neutral" if emo == "neutral" else ("direct_clone" if de_emo else "xtts2_blend")
                    mapping[f"{ag}_{g}_{pc}_{emo}"] = {
                        "age_group": ag, "gender": g, "pitch_class": pc, "emotion": emo,
                        "method": method,
                        "de_voice_clips": de_neutral,
                        "de_emotion_clips": de_emo,
                        "en_emotion_clips": en_emo,
                    }
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Preprocess 5 corpora into 84-slot mapping.")
    parser.add_argument("--datasets_dir", default="./datasets")
    parser.add_argument("--output_dir", default="./processed")
    parser.add_argument("--workers", type=int, default=min(16, cpu_count()))
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = DatasetPaths(args.datasets_dir)

    raw = (
        parse_emodb(paths) + parse_cremad(paths) + parse_cbesd(paths)
        + parse_common_voice_de(paths) + parse_bas_sk_public(paths)
    )
    with Pool(args.workers) as pool:
        analyzed = [c for c in pool.map(analyze_clip, raw) if c is not None]
    analyzed = classify_pitch(analyzed)

    mapping = build_slot_mapping(analyzed)
    (out / "clips_metadata.json").write_text(json.dumps(analyzed, indent=2), encoding="utf-8")
    (out / "slot_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"Processed {len(analyzed)} clips -> {len(mapping)} slots in {out}")


if __name__ == "__main__":
    main()
