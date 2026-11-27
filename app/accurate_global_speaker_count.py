from pathlib import Path
import csv
import subprocess
import tempfile

import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from app.speaker_encoder import load_audio, load_ecapa_model
from app.diarization import SpeakerDiarizer


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DIR = Path(r".\data\raw")

OUTPUT_DIR = Path(
    r".\data\processed\accurate_speaker_count"
)

REPORT_FILE = OUTPUT_DIR / "accurate_speaker_report.csv"

WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5

MIN_SPEECH_RATIO = 0.25

MIN_SPEAKER_COUNT = 2
MAX_SPEAKER_COUNT = 10


# ============================================================
# FIND AUDIO FILES
# ============================================================

def find_audio_files():

    extensions = [
        "*.wav",
        "*.mp3",
        "*.m4a",
        "*.flac",
        "*.ogg",
    ]

    files = []

    for extension in extensions:
        files.extend(RAW_DIR.glob(extension))

    return sorted(files)


# ============================================================
# CONVERT AUDIO TO STANDARD PCM WAV
# ============================================================

def create_standard_wav(input_file, output_file):

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_file),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


# ============================================================
# CREATE SPEECH CONTEXTS
# ============================================================

def create_contexts(waveform, sample_rate=16000):

    waveform = waveform.squeeze(0)

    window_samples = int(
        WINDOW_SECONDS * sample_rate
    )

    hop_samples = int(
        HOP_SECONDS * sample_rate
    )

    total_samples = waveform.numel()

    contexts = []

    position = 0

    while position + window_samples <= total_samples:

        chunk = waveform[
            position:
            position + window_samples
        ]

        rms = torch.sqrt(
            torch.mean(chunk ** 2) + 1e-9
        ).item()

        peak = torch.max(
            torch.abs(chunk)
        ).item()

        # Adaptive activity threshold
        if rms > 0.01 or peak > 0.05:

            contexts.append(
                (
                    position / sample_rate,
                    (position + window_samples)
                    / sample_rate,
                    chunk.unsqueeze(0),
                )
            )

        position += hop_samples

    return contexts


# ============================================================
# CREATE ECAPA EMBEDDINGS
# ============================================================

def create_embeddings(
    contexts,
    model,
):

    embeddings = []

    total = len(contexts)

    for index, (_, _, waveform) in enumerate(
        contexts,
        1,
    ):

        with torch.no_grad():

            embedding = model.encode_batch(
                waveform
            )

        embedding = embedding.squeeze()

        embedding = F.normalize(
            embedding,
            p=2,
            dim=0,
        )

        embeddings.append(
            embedding.cpu()
        )

        if (
            index % 20 == 0
            or index == total
        ):

            print(
                f"  {index}/{total}"
            )

    return torch.stack(embeddings)


# ============================================================
# FIND BEST SPEAKER COUNT
# ============================================================

def estimate_speaker_count(
    embeddings,
):

    sample_count = len(embeddings)

    if sample_count < 4:

        return None, None

    max_clusters = min(
        MAX_SPEAKER_COUNT,
        sample_count - 1,
    )

    best_count = None
    best_score = -1.0

    X = embeddings.numpy()

    for count in range(
        MIN_SPEAKER_COUNT,
        max_clusters + 1,
    ):

        clustering = AgglomerativeClustering(
            n_clusters=count,
            metric="cosine",
            linkage="average",
        )

        labels = clustering.fit_predict(X)

        unique_labels = len(
            set(labels)
        )

        if unique_labels < 2:
            continue

        try:

            score = silhouette_score(
                X,
                labels,
                metric="cosine",
            )

        except Exception:
            continue

        if score > best_score:

            best_score = score
            best_count = count

    return best_count, best_score


# ============================================================
# PYANNOTE COUNT
# ============================================================

def pyannote_speaker_count(
    diarizer,
    wav_file,
):

    segments = diarizer.diarize(
        wav_file
    )

    speakers = sorted(
        set(
            segment["speaker"]
            for segment in segments
        )
    )

    return len(speakers)


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(
    audio_file,
    ecapa_model,
    diarizer,
):

    print()
    print("=" * 70)
    print(
        f"FILE: {audio_file.name}"
    )
    print("=" * 70)

    print(
        "Converting to standard 16 kHz PCM WAV..."
    )

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        standard_wav = (
            temp_dir
            / f"{audio_file.stem}_16k.wav"
        )

        create_standard_wav(
            audio_file,
            standard_wav,
        )

        print(
            "Loading standardized audio..."
        )

        waveform = load_audio(
            standard_wav
        )

        duration = (
            waveform.shape[-1]
            / 16000.0
        )

        print(
            f"Duration: {duration:.2f} sec"
        )

        # ----------------------------------------------------
        # ECAPA
        # ----------------------------------------------------

        contexts = create_contexts(
            waveform,
            16000,
        )

        print(
            f"Speech contexts: {len(contexts)}"
        )

        if len(contexts) < 4:

            return {
                "file": audio_file.name,
                "duration": round(
                    duration,
                    2,
                ),
                "ecapa": "",
                "silhouette": "",
                "pyannote": "",
                "final": "",
                "confidence": "TOO_SHORT",
                "status": "OK",
            }

        print()
        print(
            "Creating ECAPA embeddings..."
        )

        embeddings = create_embeddings(
            contexts,
            ecapa_model,
        )

        print()
        print(
            "Testing speaker counts..."
        )

        ecapa_count, silhouette = (
            estimate_speaker_count(
                embeddings
            )
        )

        print(
            f"ECAPA estimate: "
            f"{ecapa_count} speakers"
        )

        if silhouette is not None:

            print(
                f"ECAPA silhouette: "
                f"{silhouette:.4f}"
            )

        # ----------------------------------------------------
        # PYANNOTE
        # ----------------------------------------------------

        print()
        print(
            "Running pyannote cross-check "
            "on standardized WAV..."
        )

        pyannote_count = (
            pyannote_speaker_count(
                diarizer,
                standard_wav,
            )
        )

        print(
            f"Pyannote estimate: "
            f"{pyannote_count} speakers"
        )

        # ----------------------------------------------------
        # FINAL DECISION
        # ----------------------------------------------------

        if (
            ecapa_count is not None
            and ecapa_count == pyannote_count
        ):

            final_count = ecapa_count
            confidence = "HIGHER"

        else:

            final_count = ecapa_count

            confidence = (
                "REVIEW_REQUIRED"
            )

        print()
        print(
            f"FINAL ESTIMATE: "
            f"{final_count}"
        )

        print(
            f"CONFIDENCE: "
            f"{confidence}"
        )

        return {
            "file": audio_file.name,
            "duration": round(
                duration,
                2,
            ),
            "ecapa": ecapa_count
                if ecapa_count is not None
                else "",
            "silhouette": round(
                silhouette,
                4,
            )
            if silhouette is not None
            else "",
            "pyannote": pyannote_count,
            "final": final_count
                if final_count is not None
                else "",
            "confidence": confidence,
            "status": "OK",
        }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "       ACCURATE GLOBAL SPEAKER COUNT"
    )
    print("=" * 70)

    audio_files = find_audio_files()

    print(
        f"\nRaw audio files found: "
        f"{len(audio_files)}"
    )

    if not audio_files:

        raise RuntimeError(
            "No audio files found in data/raw."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD ECAPA ONCE
    # --------------------------------------------------------

    print()
    print(
        "Loading ECAPA model..."
    )

    ecapa_model = load_ecapa_model()

    # --------------------------------------------------------
    # LOAD PYANNOTE ONCE
    # --------------------------------------------------------

    print()
    print(
        "Loading pyannote diarization..."
    )

    diarizer = SpeakerDiarizer()

    # --------------------------------------------------------
    # PROCESS FILES
    # --------------------------------------------------------

    results = []

    for index, audio_file in enumerate(
        audio_files,
        1,
    ):

        print()
        print("#" * 70)

        print(
            f"PROCESSING "
            f"{index}/{len(audio_files)}"
        )

        print("#" * 70)

        try:

            result = process_file(
                audio_file,
                ecapa_model,
                diarizer,
            )

        except Exception as exc:

            print()
            print(
                f"ERROR: "
                f"{audio_file.name}"
            )

            print(exc)

            result = {
                "file": audio_file.name,
                "duration": "",
                "ecapa": "",
                "silhouette": "",
                "pyannote": "",
                "final": "",
                "confidence": "ERROR",
                "status": str(exc),
            }

        results.append(result)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    with REPORT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file",
                "duration",
                "ecapa",
                "silhouette",
                "pyannote",
                "final",
                "confidence",
                "status",
            ],
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "                 FINAL REPORT"
    )
    print("=" * 70)

    for result in results:

        print()
        print(
            f"File: "
            f"{result['file']}"
        )

        print(
            f"ECAPA: "
            f"{result['ecapa']}"
        )

        print(
            f"Pyannote: "
            f"{result['pyannote']}"
        )

        print(
            f"Final estimate: "
            f"{result['final']}"
        )

        print(
            f"Confidence: "
            f"{result['confidence']}"
        )

    print()
    print(
        f"Report:"
    )

    print(
        REPORT_FILE
    )

    print("=" * 70)


if __name__ == "__main__":
    main()