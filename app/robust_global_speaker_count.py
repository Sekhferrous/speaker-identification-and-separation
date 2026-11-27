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
# CONFIG
# ============================================================

RAW_DIR = Path(r".\data\raw")

OUTPUT_DIR = Path(
    r".\data\processed\robust_speaker_count"
)

REPORT_FILE = (
    OUTPUT_DIR / "robust_speaker_report.csv"
)

SAMPLE_RATE = 16000

# Longer windows give ECAPA more speaker information.
WINDOW_SECONDS = 3.0

# Overlapping windows.
HOP_SECONDS = 1.0

MIN_SPEAKER_COUNT = 2
MAX_SPEAKER_COUNT = 10

# Very low-energy windows are ignored.
MIN_RMS = 0.008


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
        files.extend(
            RAW_DIR.glob(extension)
        )

    return sorted(files)


# ============================================================
# STANDARDIZE AUDIO
# ============================================================

def create_standard_wav(
    input_file,
    output_file,
):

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
# CREATE LONGER CONTEXTS
# ============================================================

def create_contexts(
    waveform,
    sample_rate,
):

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

    while (
        position + window_samples
        <= total_samples
    ):

        chunk = waveform[
            position:
            position + window_samples
        ]

        rms = torch.sqrt(
            torch.mean(chunk ** 2)
            + 1e-9
        ).item()

        peak = torch.max(
            torch.abs(chunk)
        ).item()

        if (
            rms >= MIN_RMS
            or peak >= 0.05
        ):

            contexts.append(
                {
                    "start": (
                        position
                        / sample_rate
                    ),
                    "end": (
                        position
                        + window_samples
                    )
                    / sample_rate,
                    "waveform": chunk.unsqueeze(0),
                }
            )

        position += hop_samples

    return contexts


# ============================================================
# ECAPA EMBEDDINGS
# ============================================================

def create_embeddings(
    contexts,
    model,
):

    embeddings = []

    print()

    print(
        "Creating speaker embeddings..."
    )

    total = len(contexts)

    for index, context in enumerate(
        contexts,
        1,
    ):

        waveform = context[
            "waveform"
        ]

        with torch.no_grad():

            embedding = (
                model.encode_batch(
                    waveform
                )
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
            index % 10 == 0
            or index == total
        ):

            print(
                f"  {index}/{total}"
            )

    return torch.stack(
        embeddings
    )


# ============================================================
# CLUSTERING TEST
# ============================================================

def test_cluster_counts(
    embeddings,
):

    X = embeddings.numpy()

    sample_count = len(X)

    results = []

    max_count = min(
        MAX_SPEAKER_COUNT,
        sample_count - 1,
    )

    if max_count < MIN_SPEAKER_COUNT:

        return results

    for count in range(
        MIN_SPEAKER_COUNT,
        max_count + 1,
    ):

        try:

            clustering = (
                AgglomerativeClustering(
                    n_clusters=count,
                    metric="cosine",
                    linkage="average",
                )
            )

            labels = (
                clustering.fit_predict(X)
            )

            unique = len(
                set(labels)
            )

            if unique < 2:
                continue

            silhouette = (
                silhouette_score(
                    X,
                    labels,
                    metric="cosine",
                )
            )

            results.append(
                {
                    "count": count,
                    "silhouette": float(
                        silhouette
                    ),
                }
            )

        except Exception:

            continue

    return results


# ============================================================
# FIND STABLE COUNT
# ============================================================

def choose_stable_count(
    cluster_results,
):

    if not cluster_results:

        return None

    # Sort by silhouette.
    ranked = sorted(
        cluster_results,
        key=lambda x: x[
            "silhouette"
        ],
        reverse=True,
    )

    best = ranked[0]

    best_count = best[
        "count"
    ]

    best_score = best[
        "silhouette"
    ]

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Very close scores should not automatically choose
    # a larger number of speakers.
    #
    # Prefer the smaller count if the score difference
    # is small.
    # --------------------------------------------------------

    tolerance = 0.015

    candidates = [
        result
        for result in ranked
        if (
            best_score
            - result["silhouette"]
            <= tolerance
        )
    ]

    if candidates:

        best_count = min(
            result["count"]
            for result in candidates
        )

    return best_count


# ============================================================
# PYANNOTE
# ============================================================

def run_pyannote(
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
# PROCESS ONE AUDIO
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

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        standard_wav = (
            temp_dir
            / f"{audio_file.stem}_16k.wav"
        )

        # ----------------------------------------------------
        # STANDARDIZE
        # ----------------------------------------------------

        print(
            "Converting to standard PCM WAV..."
        )

        create_standard_wav(
            audio_file,
            standard_wav,
        )

        # ----------------------------------------------------
        # LOAD
        # ----------------------------------------------------

        waveform = load_audio(
            standard_wav
        )

        duration = (
            waveform.shape[-1]
            / SAMPLE_RATE
        )

        print(
            f"Duration: "
            f"{duration:.2f} sec"
        )

        # ----------------------------------------------------
        # CONTEXTS
        # ----------------------------------------------------

        contexts = create_contexts(
            waveform,
            SAMPLE_RATE,
        )

        print(
            f"3-second speech contexts: "
            f"{len(contexts)}"
        )

        if len(contexts) < 5:

            return {
                "file": audio_file.name,
                "duration": round(
                    duration,
                    2,
                ),
                "contexts": len(
                    contexts
                ),
                "ecapa": "",
                "silhouette": "",
                "pyannote": "",
                "final": "",
                "confidence": "TOO_SHORT",
                "status": "OK",
            }

        # ----------------------------------------------------
        # EMBEDDINGS
        # ----------------------------------------------------

        embeddings = (
            create_embeddings(
                contexts,
                ecapa_model,
            )
        )

        # ----------------------------------------------------
        # CLUSTER TEST
        # ----------------------------------------------------

        print()
        print(
            "Testing multiple speaker counts..."
        )

        cluster_results = (
            test_cluster_counts(
                embeddings
            )
        )

        if not cluster_results:

            ecapa_count = None
            ecapa_score = None

        else:

            ecapa_count = (
                choose_stable_count(
                    cluster_results
                )
            )

            selected = next(
                (
                    item
                    for item
                    in cluster_results
                    if item[
                        "count"
                    ]
                    == ecapa_count
                ),
                None,
            )

            ecapa_score = (
                selected[
                    "silhouette"
                ]
                if selected
                else None
            )

        print()

        print(
            "Cluster results:"
        )

        for result in cluster_results:

            print(
                f"  "
                f"{result['count']} speakers"
                f" -> silhouette "
                f"{result['silhouette']:.4f}"
            )

        print()

        print(
            f"Stable ECAPA estimate: "
            f"{ecapa_count}"
        )

        if ecapa_score is not None:

            print(
                f"Selected silhouette: "
                f"{ecapa_score:.4f}"
            )

        # ----------------------------------------------------
        # PYANNOTE
        # ----------------------------------------------------

        print()
        print(
            "Running Pyannote cross-check..."
        )

        pyannote_count = (
            run_pyannote(
                diarizer,
                standard_wav,
            )
        )

        print(
            f"Pyannote estimate: "
            f"{pyannote_count}"
        )

        # ----------------------------------------------------
        # FINAL DECISION
        # ----------------------------------------------------

        if (
            ecapa_count is not None
            and ecapa_count
            == pyannote_count
        ):

            final_count = ecapa_count

            confidence = (
                "HIGHER"
            )

        else:

            # When methods disagree, do NOT pretend
            # the result is certain.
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
            "contexts": len(
                contexts
            ),
            "ecapa": (
                ecapa_count
                if ecapa_count
                is not None
                else ""
            ),
            "silhouette": (
                round(
                    ecapa_score,
                    4,
                )
                if ecapa_score
                is not None
                else ""
            ),
            "pyannote": (
                pyannote_count
            ),
            "final": (
                final_count
                if final_count
                is not None
                else ""
            ),
            "confidence": confidence,
            "status": "OK",
        }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "       ROBUST GLOBAL SPEAKER COUNT"
    )

    print("=" * 70)

    audio_files = (
        find_audio_files()
    )

    print()

    print(
        f"Raw audio files found: "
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
    # LOAD ECAPA
    # --------------------------------------------------------

    print()
    print(
        "Loading ECAPA model..."
    )

    ecapa_model = (
        load_ecapa_model()
    )

    # --------------------------------------------------------
    # LOAD PYANNOTE
    # --------------------------------------------------------

    print()
    print(
        "Loading Pyannote model..."
    )

    diarizer = (
        SpeakerDiarizer()
    )

    results = []

    # --------------------------------------------------------
    # PROCESS ALL FILES
    # --------------------------------------------------------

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
                "contexts": "",
                "ecapa": "",
                "silhouette": "",
                "pyannote": "",
                "final": "",
                "confidence": "ERROR",
                "status": str(exc),
            }

        results.append(
            result
        )

    # --------------------------------------------------------
    # SAVE CSV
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
                "contexts",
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
        f"Report saved to:"
    )

    print(
        REPORT_FILE
    )

    print("=" * 70)


if __name__ == "__main__":

    main()