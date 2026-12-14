"""
Pipeline configuration and tuned parameters for the German Emotional ASR Dataset (84 seeds -> 8,400 samples).
"""

from dataclasses import dataclass
from pathlib import Path

# Speaker matrix: 3 age groups × 2 genders × 2 pitch classes × 7 emotions = 84 seeds
AGE_GROUPS = ["children", "adult", "elder"]
GENDERS = ["male", "female"]
PITCH_CLASSES = ["high", "low"]
EMOTIONS = ["anger", "fear", "sadness", "happiness", "surprise", "disgust", "neutral"]

SAMPLES_PER_SEED = 100
SEED_EXTENSIONS = {".wav", ".mp3"}
SAMPLE_RATE = 24000


@dataclass
class DatasetPaths:
    """Paths to the 5 licensed source corpora."""
    base: str = "./datasets"

    def __post_init__(self):
        b = Path(self.base)
        self.emodb = str(b / "emodb" / "wav")
        self.cremad = str(b / "cremad" / "AudioWAV")
        self.cbesd = str(b / "besd" / "BESD" / "ENGLISH")
        self.common_voice_de = str(b / "cv-corpus-26.0" / "de" / "clips")
        self.bas_sk_public = str(b / "bas_sk_public")


# Stage 1: pYIN F0 bounds per (age_group, gender) - children fmin=100 Hz to capture teens
PREPROCESS_SR = 16000
F0_RANGES = {
    "children_male": (100, 600), "children_female": (100, 600),
    "adult_male": (75, 300),     "adult_female": (100, 500),
    "elder_male": (75, 300),     "elder_female": (100, 500),
}

# Stage 2: Hybrid seed generation
KUGEL_MODEL_ID = "kugelaudio/kugelaudio-0-open"
SEED_WHISPER_MODEL = "medium"

# Path A: Direct cloning (KugelAudio)
KUGEL_SEED_DEFAULTS = {
    "cfg_scale": 2.4,
    "speech_end_penalty": 4.5,
    "min_speech_diffusion_tokens": 12,
}

# Path B: XTTS-v2 latent blending (German neutral identity + non-German emotional ref)
XTTS2_PARAMS = {
    "anger":     {"alpha": 0.80, "temperature": 0.90, "speed": 1.15, "top_k": 80, "top_p": 0.90, "repetition_penalty": 3.0},
    "fear":      {"alpha": 0.70, "temperature": 0.80, "speed": 1.05, "top_k": 70, "top_p": 0.88, "repetition_penalty": 4.0},
    "sadness":   {"alpha": 0.70, "temperature": 0.65, "speed": 0.85, "top_k": 50, "top_p": 0.85, "repetition_penalty": 5.0},
    "happiness": {"alpha": 0.80, "temperature": 0.85, "speed": 1.10, "top_k": 80, "top_p": 0.90, "repetition_penalty": 3.5},
    "surprise":  {"alpha": 0.70, "temperature": 0.85, "speed": 1.00, "top_k": 75, "top_p": 0.88, "repetition_penalty": 3.5},
    "disgust":   {"alpha": 0.70, "temperature": 0.75, "speed": 0.95, "top_k": 60, "top_p": 0.85, "repetition_penalty": 4.0},
    "neutral":   {"alpha": 0.00, "temperature": 0.50, "speed": 1.00, "top_k": 50, "top_p": 0.80, "repetition_penalty": 2.0},
}

GERMAN_EMOTION_TEXTS = {
    "anger": [
        "Du hast es schon wieder gemacht, obwohl ich dir gesagt habe, es sein zu lassen! Du hörst jetzt sofort auf!",
        "Hören Sie sofort auf damit! Ich habe es satt, immer wieder die gleichen Ausreden zu hören!",
    ],
    "sadness": [
        "Es ist vorbei. Alles ist verloren und ich weiß nicht, wie ich weitermachen soll.",
        "Niemand versteht, wie ich mich fühle. Alles fühlt sich leer an.",
    ],
    "happiness": [
        "Das sind die besten Nachrichten, die ich je bekommen habe! Das ist einfach wunderbar!",
        "Fantastisch! Das ist der schönste Tag meines Lebens, ich bin überglücklich!",
    ],
    "fear": [
        "Was war das für ein Geräusch? Da ist jemand im Haus, ich habe solche Angst.",
        "Mir wird ganz kalt vor Angst, etwas stimmt hier nicht. Bitte komm schnell her!",
    ],
    "disgust": [
        "Das ist einfach widerlich, mir wird schlecht, wenn ich das sehe.",
        "Igitt, was ist das für ein furchtbarer Gestank hier? Das ist ja ekelhaft!",
    ],
    "surprise": [
        "Was?! Das kann doch nicht wahr sein! Damit habe ich überhaupt nicht gerechnet!",
        "Moment mal, hast du das gerade wirklich gesagt? Das ist völlig unerwartet!",
    ],
    "neutral": [
        "Die Straßenbahn fährt alle zehn Minuten vom Hauptbahnhof bis zur Universität.",
        "Der Fluss fließt langsam durch das Tal und mündet in einen großen See.",
    ],
}

# Stage 4: Dataset synthesis and QA gates
DATASET_WHISPER_MODEL = "large-v3"
MAX_CER_DEFAULT = 0.18
MIN_AUDIO_DURATION = 4.5
MAX_AUDIO_DURATION = 10.0
MIN_AUDIO_PEAK = 0.01
MIN_AUDIO_RMS = 0.005
TRIM_THRESHOLD = 0.0015
TRIM_PAD_SAMPLES = 3000

# Text bounds calibrated for the 5-9s target audio band
MIN_TEXT_CHARS = 61
MAX_TEXT_CHARS = 99

# Per-emotion preferred text sub-windows inside [MIN_TEXT_CHARS, MAX_TEXT_CHARS]
EMOTION_TEXT_WINDOWS = {
    "disgust":   (61, 82),
    "surprise":  (61, 80),
    "sadness":   (76, 99),
    "fear":      (72, 95),
    "happiness": (65, 88),
    "anger":     (65, 88),
    "neutral":   (71, 91),
}

# Per-emotion KugelAudio overrides (tuned to prevent runaway duration & text drift)
EMOTION_GEN_OVERRIDES = {
    "disgust":   {"cfg_scale": 2.0, "temperature": 0.85, "speech_end_penalty": 7.0},
    "surprise":  {"cfg_scale": 1.5, "temperature": 0.85, "speech_end_penalty": 7.0},
    "fear":      {"cfg_scale": 1.8, "temperature": 0.80, "speech_end_penalty": 6.0},
    "sadness":   {"temperature": 0.80},
    "anger":     {"speech_end_penalty": 5.5},
    "happiness": {"speech_end_penalty": 6.0},
}

DEFAULT_EMOTION_CFG = {
    "anger": 2.8, "happiness": 2.0, "surprise": 1.0, "fear": 1.0,
    "sadness": 2.0, "disgust": 1.0, "neutral": 2.8,
}

METADATA_FIELDS = [
    "filename", "age_group", "gender", "pitch_class", "emotion",
    "source_seed", "transcript", "whisper_transcript", "cer", "duration",
]
