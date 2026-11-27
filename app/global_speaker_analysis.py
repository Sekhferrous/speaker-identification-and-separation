from pathlib import Path
import csv
import json
import subprocess

import numpy as np
import soundfile as sf
import torch

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from app.speaker_encoder import load_audio, load_ecapa_model


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DIR = Path(r".\data\raw")

OUTPUT_DIR = Path(
    r".\data\processed\global_speaker_analysis"
)

WINDOW_SEC = 5
HOP_SEC = 1

# Minimum amount of speech-like signal inside a window.
MIN_SPEECH_RATIO = 0.25

# Candidate speaker counts
MIN_SPEAKERS = 2
MAX_SPEAKERS = 10


# ============================================================
# AUDIO DURATION
# ============================================================

def get_audio_duration(audio_path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )

    return float(result.stdout.strip())


# ============================================================
# SIMPLE SPEECH ACTIVITY ESTIMATION
# ============================================================

def calculate_speech_ratio(waveform, threshold=0.01):
    """
    Estimate how much of the window contains audible speech.

    This is NOT a speaker detector.
    It is only used to remove mostly-silent windows.
    """

    audio = waveform.squeeze().numpy()

    if len(audio) == 0:
        return 0.0

    frame_size = 1600       # 100 ms at 16 kHz
    hop_size = 800          # 50 ms

    energies = []

    for start in range(
        0,
        max(1, len(audio) - frame_size + 1),
        hop_size,
    ):
        frame = audio[
            start:start + frame_size
        ]

        if len(frame) == 0:
            continue

        rms = np.sqrt(
            np.mean(frame ** 2)
        )

        energies.append(rms)

    if not energies:
        return 0.0

    energies = np.asarray(
        energies,
        dtype=np.float32,
    )

    active = energies > threshold

    return float(
        np.mean(active)
    )


# ============================================================
# CREATE OVERLAPPING WINDOWS
# ============================================================

def create_windows(
    audio_path,
    waveform,
    output_dir,
):
    """
    Create 5-second windows with 1-second hop.

    Example:

    Window 1 = 0-5 sec
    Window 2 = 1-6 sec
    Window 3 = 2-7 sec
    ...
    """

    sample_rate = 16000

    audio = waveform.squeeze()

    total_samples = audio.shape[0]

    window_samples = (
        WINDOW_SEC * sample_rate
    )

    hop_samples = (
        HOP_SEC * sample_rate
    )

    windows = []

    start_sample = 0
    window_index = 0

    while (
        start_sample + window_samples
        <= total_samples
    ):

        end_sample = (
            start_sample + window_samples
        )

        window = audio[
            start_sample:end_sample
        ]

        speech_ratio = calculate_speech_ratio(
            window.unsqueeze(0)
        )

        start_time = (
            start_sample / sample_rate
        )

        end_time = (
            end_sample / sample_rate
        )

        window_file = (
            output_dir
            / f"window_{window_index:05d}.wav"
        )

        sf.write(
            window_file,
            window.numpy(),
            sample_rate,
        )

        windows.append(
            {
                "index": window_index,
                "file": window_file.name,
                "start": start_time,
                "end": end_time,
                "speech_ratio": speech_ratio,
            }
        )

        window_index += 1
        start_sample += hop_samples

    return windows


# ============================================================
# NORMALIZE EMBEDDINGS
# ============================================================

def normalize_embeddings(embeddings):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    norms = np.maximum(
        norms,
        1e-12,
    )

    return embeddings / norms


# ============================================================
# CLUSTERING
# ============================================================

def calculate_cluster_score(
    embeddings,
    labels,
):

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        return -1.0

    if len(unique_labels) >= len(
        embeddings
    ):
        return -1.0

    try:

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine",
        )

        return float(score)

    except Exception:

        return -1.0


def global_speaker_clustering(
    embeddings
):

    embeddings = normalize_embeddings(
        embeddings
    )

    number_of_windows = len(
        embeddings
    )

    if number_of_windows < MIN_SPEAKERS:
        raise RuntimeError(
            "Not enough speech windows for clustering."
        )

    max_clusters = min(
        MAX_SPEAKERS,
        number_of_windows - 1,
    )

    candidates = []

    print()
    print(
        "========================================"
    )
    print(
        "       TESTING SPEAKER COUNTS"
    )
    print(
        "========================================"
    )

    for number_of_clusters in range(
        MIN_SPEAKERS,
        max_clusters + 1,
    ):

        print(
            f"Testing {number_of_clusters} speakers..."
        )

        model = AgglomerativeClustering(
            n_clusters=number_of_clusters,
            metric="cosine",
            linkage="average",
        )

        labels = model.fit_predict(
            embeddings
        )

        score = calculate_cluster_score(
            embeddings,
            labels,
        )

        candidates.append(
            {
                "speakers": number_of_clusters,
                "silhouette": score,
                "labels": labels.tolist(),
            }
        )

        print(
            f"    silhouette = {score:.4f}"
        )

    best = max(
        candidates,
        key=lambda x: x["silhouette"],
    )

    print()
    print(
        "BEST ESTIMATE:"
    )
    print(
        f"    Speakers = {best['speakers']}"
    )
    print(
        f"    Silhouette = "
        f"{best['silhouette']:.4f}"
    )

    return best, candidates


# ============================================================
# SAVE TIMELINE
# ============================================================

def save_cluster_timeline(
    windows,
    labels,
    output_file,
):

    timeline = []

    for window, label in zip(
        windows,
        labels,
    ):

        timeline.append(
            {
                "window": window["index"],
                "start": window["start"],
                "end": window["end"],
                "speech_ratio": window[
                    "speech_ratio"
                ],
                "speaker_cluster": int(label),
            }
        )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            timeline,
            f,
            indent=4,
        )


# ============================================================
# SPEAKER SUMMARY
# ============================================================

def create_speaker_summary(
    windows,
    labels,
):

    summary = {}

    for window, label in zip(
        windows,
        labels,
    ):

        speaker = str(
            int(label)
        )

        if speaker not in summary:

            summary[speaker] = {
                "windows": 0,
                "speech_time": 0.0,
                "first_seen": window["start"],
                "last_seen": window["end"],
            }

        summary[speaker]["windows"] += 1

        summary[speaker]["speech_time"] += (
            window["end"]
            - window["start"]
        )

        summary[speaker]["last_seen"] = (
            window["end"]
        )

    return summary


# ============================================================
# PROCESS ONE AUDIO FILE
# ============================================================

def process_audio(
    audio_path,
    model,
):

    print()
    print("=" * 60)
    print(
        f"PROCESSING: {audio_path.name}"
    )
    print("=" * 60)

    file_output_dir = (
        OUTPUT_DIR
        / audio_path.stem
    )

    file_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    print()
    print("Loading audio with FFmpeg...")

    waveform = load_audio(
        audio_path
    )

    duration = (
        waveform.shape[-1]
        / 16000
    )

    print(
        f"Duration: {duration:.2f} seconds"
    )

    # --------------------------------------------------------
    # SAVE 16 kHz WAV
    # --------------------------------------------------------

    input_wav = (
        file_output_dir
        / "input_16k.wav"
    )

    sf.write(
        input_wav,
        waveform.squeeze().numpy(),
        16000,
    )

    # --------------------------------------------------------
    # CREATE WINDOWS
    # --------------------------------------------------------

    print()
    print(
        "Creating overlapping windows..."
    )

    windows_dir = (
        file_output_dir
        / "windows"
    )

    windows_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    windows = create_windows(
        audio_path,
        waveform,
        windows_dir,
    )

    print(
        f"Total windows created: "
        f"{len(windows)}"
    )

    # --------------------------------------------------------
    # FILTER WINDOWS
    # --------------------------------------------------------

    speech_windows = [
        window
        for window in windows
        if window["speech_ratio"]
        >= MIN_SPEECH_RATIO
    ]

    print(
        f"Speech-like windows: "
        f"{len(speech_windows)}"
    )

    if len(speech_windows) < MIN_SPEAKERS:

        raise RuntimeError(
            "Too few speech windows after filtering."
        )

    # --------------------------------------------------------
    # CREATE ECAPA EMBEDDINGS
    # --------------------------------------------------------

    print()
    print(
        "Creating ECAPA embeddings..."
    )

    embeddings = []

    for index, window in enumerate(
        speech_windows,
        start=1,
    ):

        window_path = (
            windows_dir
            / window["file"]
        )

        print(
            f"[{index}/{len(speech_windows)}] "
            f"{window['file']}"
        )

        window_waveform = load_audio(
            window_path
        )

        with torch.no_grad():

            embedding = model.encode_batch(
                window_waveform
            )

        embedding = (
            embedding
            .squeeze()
            .cpu()
            .numpy()
        )

        embeddings.append(
            embedding
        )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # SAVE EMBEDDINGS
    # --------------------------------------------------------

    embeddings_file = (
        file_output_dir
        / "embeddings.npy"
    )

    np.save(
        embeddings_file,
        embeddings,
    )

    # --------------------------------------------------------
    # GLOBAL CLUSTERING
    # --------------------------------------------------------

    best, candidates = (
        global_speaker_clustering(
            embeddings
        )
    )

    labels = best["labels"]

    # --------------------------------------------------------
    # SAVE TIMELINE
    # --------------------------------------------------------

    timeline_file = (
        file_output_dir
        / "cluster_timeline.json"
    )

    save_cluster_timeline(
        speech_windows,
        labels,
        timeline_file,
    )

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary = create_speaker_summary(
        speech_windows,
        labels,
    )

    summary_file = (
        file_output_dir
        / "speaker_summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # SAVE CANDIDATES
    # --------------------------------------------------------

    candidate_file = (
        file_output_dir
        / "candidate_scores.json"
    )

    candidate_output = []

    for candidate in candidates:

        candidate_output.append(
            {
                "speakers": candidate[
                    "speakers"
                ],
                "silhouette": candidate[
                    "silhouette"
                ],
            }
        )

    with open(
        candidate_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            candidate_output,
            f,
            indent=4,
        )

    print()
    print(
        "RESULT:"
    )
    print(
        f"    Estimated speakers: "
        f"{best['speakers']}"
    )
    print(
        f"    Silhouette score: "
        f"{best['silhouette']:.4f}"
    )

    return {
        "file": audio_path.name,
        "duration": duration,
        "windows": len(windows),
        "speech_windows": len(
            speech_windows
        ),
        "speakers": best["speakers"],
        "silhouette": best["silhouette"],
        "status": "OK",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "       GLOBAL SPEAKER ANALYSIS"
    )
    print("=" * 60)

    audio_files = []

    for extension in [
        "*.wav",
        "*.mp3",
        "*.m4a",
        "*.flac",
        "*.ogg",
    ]:

        audio_files.extend(
            RAW_DIR.glob(extension)
        )

    audio_files = sorted(
        audio_files
    )

    print()
    print(
        f"Audio files found: "
        f"{len(audio_files)}"
    )

    if not audio_files:

        raise FileNotFoundError(
            f"No audio files found in {RAW_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD ECAPA ONLY ONCE
    # --------------------------------------------------------

    print()
    print(
        "Loading ECAPA-TDNN model..."
    )

    model = load_ecapa_model()

    results = []

    # --------------------------------------------------------
    # PROCESS ALL RAW FILES
    # --------------------------------------------------------

    for index, audio_file in enumerate(
        audio_files,
        start=1,
    ):

        print()
        print(
            f"######## FILE "
            f"{index}/{len(audio_files)} ########"
        )

        try:

            result = process_audio(
                audio_file,
                model,
            )

            results.append(
                result
            )

        except Exception as exc:

            print()
            print(
                f"ERROR processing "
                f"{audio_file.name}"
            )

            print(
                str(exc)
            )

            results.append(
                {
                    "file": audio_file.name,
                    "duration": "",
                    "windows": "",
                    "speech_windows": "",
                    "speakers": "",
                    "silhouette": "",
                    "status": f"ERROR: {exc}",
                }
            )

    # --------------------------------------------------------
    # GLOBAL REPORT
    # --------------------------------------------------------

    report_file = (
        OUTPUT_DIR
        / "global_speaker_report.csv"
    )

    with open(
        report_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "duration",
                "windows",
                "speech_windows",
                "speakers",
                "silhouette",
                "status",
            ],
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "              FINAL RESULT"
    )
    print("=" * 60)

    for result in results:

        print(
            f"{result['file']:45} "
            f"-> "
            f"{result['speakers']} speakers"
        )

    print()
    print(
        f"Report saved to:"
    )
    print(
        report_file
    )

    print("=" * 60)


if __name__ == "__main__":
    main()