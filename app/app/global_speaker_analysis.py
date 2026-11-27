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


RAW_DIR = Path(r".\data\raw")
OUTPUT_DIR = Path(r".\data\processed\global_speaker_analysis")

WINDOW_SEC = 5
HOP_SEC = 1

MIN_SPEECH_RATIO = 0.25


def get_audio_duration(audio_file):
    """Get duration using FFprobe."""

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_file),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )

    return float(result.stdout.strip())


def calculate_speech_ratio(audio):
    """
    Simple energy-based speech activity estimate.

    This is only used to reject completely silent /
    very low-energy windows before speaker embedding.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) == 0:
        return 0.0

    frame_size = 320
    hop_size = 160

    if len(audio) < frame_size:
        return 0.0

    energies = []

    for start in range(
        0,
        len(audio) - frame_size + 1,
        hop_size,
    ):

        frame = audio[
            start:start + frame_size
        ]

        rms = np.sqrt(
            np.mean(
                frame * frame
            ) + 1e-12
        )

        energies.append(rms)

    energies = np.asarray(
        energies,
        dtype=np.float32
    )

    if len(energies) == 0:
        return 0.0

    max_energy = float(
        np.max(energies)
    )

    if max_energy <= 1e-8:
        return 0.0

    threshold = max(
        max_energy * 0.10,
        0.005
    )

    active = energies > threshold

    return float(
        np.mean(active)
    )


def create_windows(
    input_wav,
    windows_dir,
):

    windows_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    audio, sr = sf.read(
        input_wav
    )

    if audio.ndim > 1:
        audio = np.mean(
            audio,
            axis=1
        )

    window_samples = int(
        WINDOW_SEC * sr
    )

    hop_samples = int(
        HOP_SEC * sr
    )

    windows = []

    start = 0
    index = 0

    while start < len(audio):

        end = start + window_samples

        chunk = audio[start:end]

        actual_end = min(
            end,
            len(audio)
        )

        if len(chunk) < int(
            2 * sr
        ):
            break

        speech_ratio = calculate_speech_ratio(
            chunk
        )

        output_file = (
            windows_dir /
            (
                f"window_{index:04d}_"
                f"{start / sr:.1f}_"
                f"{actual_end / sr:.1f}.wav"
            )
        )

        sf.write(
            output_file,
            chunk,
            sr
        )

        windows.append(
            {
                "file": output_file,
                "start": float(
                    start / sr
                ),
                "end": float(
                    actual_end / sr
                ),
                "speech_ratio": speech_ratio,
            }
        )

        index += 1
        start += hop_samples

    return windows


def normalize_embeddings(X):

    norms = np.linalg.norm(
        X,
        axis=1,
        keepdims=True
    )

    return X / np.maximum(
        norms,
        1e-12
    )


def calculate_cluster_score(
    X,
    labels,
):

    unique_labels = np.unique(
        labels
    )

    if len(unique_labels) < 2:
        return -1.0

    if len(unique_labels) >= len(X):
        return -1.0

    try:

        return float(
            silhouette_score(
                X,
                labels,
                metric="cosine"
            )
        )

    except Exception:
        return -1.0


def global_speaker_clustering(
    embeddings,
):

    X = np.vstack(
        embeddings
    )

    X = normalize_embeddings(
        X
    )

    sample_count = len(X)

    if sample_count < 3:

        return {
            "speaker_count": 1,
            "score": 0.0,
            "labels": np.zeros(
                sample_count,
                dtype=int
            ),
        }

    max_clusters = min(
        10,
        sample_count - 1
    )

    candidate_results = []

    print()
    print(
        "Testing global speaker counts..."
    )

    for n_clusters in range(
        2,
        max_clusters + 1
    ):

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average"
        )

        labels = model.fit_predict(
            X
        )

        score = calculate_cluster_score(
            X,
            labels
        )

        candidate_results.append(
            {
                "clusters": n_clusters,
                "score": score,
            }
        )

        print(
            f"  {n_clusters} speakers "
            f"-> silhouette "
            f"{score:.4f}"
        )

    best = max(
        candidate_results,
        key=lambda item: item["score"]
    )

    best_count = best[
        "clusters"
    ]

    final_model = AgglomerativeClustering(
        n_clusters=best_count,
        metric="cosine",
        linkage="average"
    )

    final_labels = final_model.fit_predict(
        X
    )

    return {
        "speaker_count": best_count,
        "score": best["score"],
        "labels": final_labels,
        "candidates": candidate_results,
    }


def save_cluster_timeline(
    windows,
    labels,
    output_file,
):

    timeline = []

    for window, label in zip(
        windows,
        labels
    ):

        timeline.append(
            {
                "window": window["file"].name,
                "start": window["start"],
                "end": window["end"],
                "speech_ratio": window[
                    "speech_ratio"
                ],
                "speaker": (
                    f"Speaker_{int(label) + 1}"
                ),
            }
        )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            timeline,
            f,
            indent=4
        )

    return timeline


def create_speaker_summary(
    timeline,
):

    speakers = {}

    for item in timeline:

        speaker = item[
            "speaker"
        ]

        if speaker not in speakers:

            speakers[speaker] = {
                "windows": 0,
                "total_window_time": 0.0,
                "first_seen": item[
                    "start"
                ],
                "last_seen": item[
                    "end"
                ],
            }

        speakers[speaker][
            "windows"
        ] += 1

        speakers[speaker][
            "total_window_time"
        ] += (
            item["end"]
            - item["start"]
        )

        speakers[speaker][
            "first_seen"
        ] = min(
            speakers[speaker][
                "first_seen"
            ],
            item["start"]
        )

        speakers[speaker][
            "last_seen"
        ] = max(
            speakers[speaker][
                "last_seen"
            ],
            item["end"]
        )

    return speakers


def process_audio(
    audio_file,
    model,
):

    print()
    print("=" * 70)
    print(
        f"FILE: {audio_file.name}"
    )
    print("=" * 70)

    file_output = (
        OUTPUT_DIR /
        audio_file.stem
    )

    file_output.mkdir(
        parents=True,
        exist_ok=True
    )

    input_wav = (
        file_output /
        "input_16k.wav"
    )

    windows_dir = (
        file_output /
        "windows_5s"
    )

    embeddings_dir = (
        file_output /
        "embeddings"
    )

    embeddings_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Decode using existing FFmpeg loader
    # --------------------------------------------------------

    print(
        "Decoding audio to 16 kHz mono..."
    )

    waveform = load_audio(
        audio_file
    )

    waveform = (
        waveform
        .squeeze(0)
        .cpu()
        .numpy()
    )

    sf.write(
        input_wav,
        waveform,
        16000
    )

    duration = (
        len(waveform) / 16000
    )

    print(
        f"Duration: {duration:.2f} sec"
    )

    # --------------------------------------------------------
    # Create overlapping windows
    # --------------------------------------------------------

    print(
        "Creating 5-second windows "
        "with 1-second hop..."
    )

    windows = create_windows(
        input_wav,
        windows_dir
    )

    print(
        f"Total windows: {len(windows)}"
    )

    # --------------------------------------------------------
    # Keep speech-containing windows
    # --------------------------------------------------------

    speech_windows = [
        window
        for window in windows
        if window["speech_ratio"]
        >= MIN_SPEECH_RATIO
    ]

    print(
        f"Speech windows: "
        f"{len(speech_windows)}"
    )

    if len(speech_windows) < 3:

        return {
            "file": audio_file.name,
            "duration": round(
                duration,
                2
            ),
            "speakers": "",
            "silhouette": "",
            "status": "NOT ENOUGH SPEECH",
        }

    # --------------------------------------------------------
    # ECAPA embeddings
    # --------------------------------------------------------

    embeddings = []
    valid_windows = []

    print()
    print(
        "Creating ECAPA speaker embeddings..."
    )

    for index, window in enumerate(
        speech_windows,
        start=1
    ):

        print(
            f"  [{index}/{len(speech_windows)}] "
            f"{window['file'].name}"
        )

        waveform = load_audio(
            window["file"]
        )

        with torch.no_grad():

            embedding = model.encode_batch(
                waveform
            )

        embedding = (
            embedding
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        embeddings.append(
            embedding.reshape(-1)
        )

        valid_windows.append(
            window
        )

        torch.save(
            torch.from_numpy(
                embedding.reshape(-1)
            ),
            embeddings_dir /
            f"{window['file'].stem}.pt"
        )

    # --------------------------------------------------------
    # GLOBAL clustering
    # --------------------------------------------------------

    result = global_speaker_clustering(
        embeddings
    )

    speaker_count = result[
        "speaker_count"
    ]

    labels = result[
        "labels"
    ]

    score = result[
        "score"
    ]

    print()
    print(
        "=============================================="
    )
    print(
        f"GLOBAL ESTIMATED SPEAKERS: "
        f"{speaker_count}"
    )
    print(
        f"GLOBAL SILHOUETTE SCORE: "
        f"{score:.4f}"
    )
    print(
        "=============================================="
    )

    # --------------------------------------------------------
    # Timeline
    # --------------------------------------------------------

    timeline_file = (
        file_output /
        "speaker_timeline.json"
    )

    timeline = save_cluster_timeline(
        valid_windows,
        labels,
        timeline_file
    )

    summary = create_speaker_summary(
        timeline
    )

    summary_file = (
        file_output /
        "speaker_summary.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # Save clustering candidates
    candidates_file = (
        file_output /
        "cluster_candidates.json"
    )

    with candidates_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result.get(
                "candidates",
                []
            ),
            f,
            indent=4
        )

    return {
        "file": audio_file.name,
        "duration": round(
            duration,
            2
        ),
        "windows": len(windows),
        "speech_windows": len(
            speech_windows
        ),
        "speakers": speaker_count,
        "silhouette": round(
            score,
            4
        ),
        "status": "OK",
    }


def main():

    print("=" * 70)
    print(
        "        GLOBAL MULTI-SPEAKER AUDIO ANALYSIS"
    )
    print("=" * 70)

    audio_files = sorted(
        [
            *RAW_DIR.glob("*.wav"),
            *RAW_DIR.glob("*.mp3"),
            *RAW_DIR.glob("*.m4a"),
            *RAW_DIR.glob("*.flac"),
            *RAW_DIR.glob("*.ogg"),
        ]
    )

    print(
        f"Raw audio files found: "
        f"{len(audio_files)}"
    )

    if not audio_files:

        print(
            "No audio files found in data\\raw"
        )

        return

    print()
    print(
        "Loading ECAPA-TDNN model..."
    )

    model = load_ecapa_model()

    results = []

    for index, audio_file in enumerate(
        audio_files,
        start=1
    ):

        print()
        print(
            f"PROCESSING "
            f"{index}/{len(audio_files)}"
        )

        try:

            result = process_audio(
                audio_file,
                model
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

            print(exc)

            results.append(
                {
                    "file": audio_file.name,
                    "duration": "",
                    "windows": "",
                    "speech_windows": "",
                    "speakers": "",
                    "silhouette": "",
                    "status": (
                        f"ERROR: {exc}"
                    ),
                }
            )

    # --------------------------------------------------------
    # Final CSV
    # --------------------------------------------------------

    report_file = (
        OUTPUT_DIR /
        "global_speaker_report.csv"
    )

    with report_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        fieldnames = [
            "file",
            "duration",
            "windows",
            "speech_windows",
            "speakers",
            "silhouette",
            "status",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # Final screen result
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "                 FINAL RESULTS"
    )
    print("=" * 70)

    for result in results:

        print(
            f"{result['file']:40}"
            f" -> "
            f"{result['speakers']} speakers"
        )

    print()
    print(
        "Report:"
    )
    print(
        report_file
    )

    print("=" * 70)


if __name__ == "__main__":
    main()