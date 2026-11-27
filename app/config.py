from pathlib import Path
import os

from dotenv import load_dotenv


# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# ============================================================
# HUGGING FACE TOKEN
# ============================================================

HF_TOKEN = os.getenv("HF_TOKEN")


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"

CLEANED_DIR = PROCESSED_DIR / "cleaned"
VAD_DIR = PROCESSED_DIR / "vad"
SEGMENTS_DIR = PROCESSED_DIR / "segments"
OVERLAP_DIR = PROCESSED_DIR / "overlap"
SEPARATED_DIR = PROCESSED_DIR / "separated"
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"


# ============================================================
# MODEL DIRECTORIES
# ============================================================

MODELS_DIR = BASE_DIR / "models"

DIARIZATION_MODEL_DIR = MODELS_DIR / "diarization"
SPEAKER_ENCODER_MODEL_DIR = MODELS_DIR / "speaker_encoder"
SEPARATOR_MODEL_DIR = MODELS_DIR / "separator"


# ============================================================
# RESULT DIRECTORY
# ============================================================

RESULTS_DIR = BASE_DIR / "results"


# ============================================================
# FILES
# ============================================================

SPEAKER_MEMORY_FILE = DATA_DIR / "speaker_memory.json"


# ============================================================
# AUDIO SETTINGS
# ============================================================

SAMPLE_RATE = 16000
CHANNELS = 1


# ============================================================
# AUDIO PROCESSING SETTINGS
# ============================================================

MIN_SEGMENT_DURATION = 0.5
MAX_SEGMENT_DURATION = 10.0

MERGE_GAP = 0.30


# ============================================================
# VAD SETTINGS
# ============================================================

MIN_SPEECH_DURATION = 0.5
MIN_SILENCE_DURATION = 0.3


# ============================================================
# SPEAKER EMBEDDING
# ============================================================

EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"


# ============================================================
# DIARIZATION
# ============================================================

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


# ============================================================
# SPEAKER MATCHING
# ============================================================

SIMILARITY_THRESHOLD = 0.70


# ============================================================
# CLUSTERING
# ============================================================

MIN_CLUSTER_SIZE = 2
MIN_SAMPLES = 1


# ============================================================
# INPUT AUDIO
# ============================================================

INPUT_MP3 = RAW_DIR / "input.mp3"
INPUT_WAV = RAW_DIR / "input.wav"


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

def create_directories():

    directories = [
        RAW_DIR,
        CLEANED_DIR,
        VAD_DIR,
        SEGMENTS_DIR,
        OVERLAP_DIR,
        SEPARATED_DIR,
        EMBEDDINGS_DIR,
        DIARIZATION_MODEL_DIR,
        SPEAKER_ENCODER_MODEL_DIR,
        SEPARATOR_MODEL_DIR,
        RESULTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


if __name__ == "__main__":

    create_directories()

    print("========================================")
    print(" Speaker Identification Project")
    print("========================================")
    print()
    print("Project directory:")
    print(BASE_DIR)
    print()
    print("HF token configured:", bool(HF_TOKEN))
    print()
    print("Required directories are ready.")
