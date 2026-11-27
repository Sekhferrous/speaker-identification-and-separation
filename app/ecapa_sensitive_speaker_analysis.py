import os
import sys
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = r"data\raw\new.mp3"

OUTPUT_DIR = r"data\processed\ecapa_sensitive_speaker_analysis"

SR = 16000

# Fine speaker analysis
WINDOW_SEC = 1.20
HOP_SEC = 0.20

# Very fine VAD
FRAME_SEC = 0.020
FRAME_HOP_SEC = 0.010

# Sensitive VAD
ABSOLUTE_RMS = 0.0035

# A window must contain at least this much voice
MIN_VOICE_RATIO = 0.35

# Speaker count
MIN_SPEAKERS = 2
MAX_SPEAKERS = 8


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    print("=" * 70)
    print("LOADING AUDIO")
    print("=" * 70)

    command = [
        "ffmpeg",
        "-y",
        "-i",
        path,
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-f",
        "s16le",
        "-"
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True
    )

    audio = np.frombuffer(
        result.stdout,
        dtype=np.int16
    ).astype(np.float32) / 32768.0

    print(
        f"Duration: {len(audio) / SR:.3f} sec"
    )

    return audio


# ============================================================
# RMS
# ============================================================

def calculate_rms(x):

    return float(
        np.sqrt(
            np.mean(x * x) + 1e-10
        )
    )


# ============================================================
# SENSITIVE VAD
# ============================================================

def calculate_sensitive_vad(audio):

    frame_size = int(
        FRAME_SEC * SR
    )

    hop_size = int(
        FRAME_HOP_SEC * SR
    )

    rms_values = []

    for start in range(
        0,
        len(audio) - frame_size + 1,
        hop_size
    ):

        frame = audio[
            start:start + frame_size
        ]

        rms_values.append(
            calculate_rms(frame)
        )

    rms_values = np.asarray(
        rms_values,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Adaptive threshold
    # --------------------------------------------------------

    p20 = np.percentile(
        rms_values,
        20
    )

    p50 = np.percentile(
        rms_values,
        50
    )

    p75 = np.percentile(
        rms_values,
        75
    )

    # Very sensitive threshold
    adaptive_threshold = max(
        ABSOLUTE_RMS,
        p20 * 1.35
    )

    # Keep threshold below a fraction of normal speech energy
    adaptive_threshold = min(
        adaptive_threshold,
        p75 * 0.45
    )

    voice = (
        rms_values >=
        adaptive_threshold
    )

    print()
    print("=" * 70)
    print("SENSITIVE VOICE ACTIVITY")
    print("=" * 70)

    print(
        f"Frames: {len(voice)}"
    )

    print(
        f"Voice frames: {np.sum(voice)}"
    )

    print(
        f"Voice ratio: "
        f"{100 * np.mean(voice):.2f}%"
    )

    print(
        f"RMS p20: {p20:.6f}"
    )

    print(
        f"RMS p50: {p50:.6f}"
    )

    print(
        f"RMS p75: {p75:.6f}"
    )

    print(
        f"Sensitive threshold: "
        f"{adaptive_threshold:.6f}"
    )

    return voice, rms_values


# ============================================================
# CREATE WINDOWS
# ============================================================

def create_windows(
    audio,
    voice,
    rms_values
):

    window_size = int(
        WINDOW_SEC * SR
    )

    hop_size = int(
        HOP_SEC * SR
    )

    frame_hop = int(
        FRAME_HOP_SEC * SR
    )

    windows = []

    for start in range(
        0,
        len(audio) - window_size + 1,
        hop_size
    ):

        end = start + window_size

        frame_start = int(
            start / frame_hop
        )

        frame_end = int(
            np.ceil(
                end / frame_hop
            )
        )

        frame_end = min(
            frame_end,
            len(voice)
        )

        local_voice = voice[
            frame_start:frame_end
        ]

        if len(local_voice) == 0:
            continue

        voice_ratio = float(
            np.mean(local_voice)
        )

        if voice_ratio < MIN_VOICE_RATIO:
            continue

        chunk = audio[
            start:end
        ]

        energy = calculate_rms(
            chunk
        )

        if energy < ABSOLUTE_RMS:
            continue

        windows.append({
            "start": start / SR,
            "end": end / SR,
            "audio": chunk,
            "voice_ratio": voice_ratio,
            "rms": energy
        })

    print()
    print("=" * 70)
    print("SENSITIVE SPEECH WINDOWS")
    print("=" * 70)

    print(
        f"Window size: "
        f"{WINDOW_SEC:.2f} sec"
    )

    print(
        f"Hop: "
        f"{HOP_SEC:.2f} sec"
    )

    print(
        f"Minimum voice ratio: "
        f"{MIN_VOICE_RATIO:.2f}"
    )

    print(
        f"Usable windows: "
        f"{len(windows)}"
    )

    return windows


# ============================================================
# LOAD ECAPA
# ============================================================

def load_ecapa():

    print()
    print("=" * 70)
    print("LOADING ECAPA-TDNN")
    print("=" * 70)

    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={
            "device": "cpu"
        }
    )

    print("ECAPA loaded.")

    return model


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

def create_embeddings(
    model,
    windows
):

    print()
    print("=" * 70)
    print("CREATING ECAPA EMBEDDINGS")
    print("=" * 70)

    embeddings = []

    total = len(windows)

    for i, item in enumerate(
        windows
    ):

        waveform = torch.tensor(
            item["audio"],
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():

            embedding = model.encode_batch(
                waveform
            )

        embedding = embedding.squeeze()

        embedding = F.normalize(
            embedding,
            p=2,
            dim=0
        )

        embeddings.append(
            embedding.cpu().numpy()
        )

        if (
            (i + 1) % 25 == 0
            or i + 1 == total
        ):

            print(
                f"{i + 1}/{total}"
            )

    return np.vstack(
        embeddings
    )


# ============================================================
# TEMPORAL SMOOTHING
# ============================================================

def smooth_labels(labels):

    labels = labels.copy()

    if len(labels) < 3:
        return labels

    # One-window noise removal
    for i in range(
        1,
        len(labels) - 1
    ):

        left = labels[i - 1]
        current = labels[i]
        right = labels[i + 1]

        if (
            left == right
            and current != left
        ):

            labels[i] = left

    return labels


# ============================================================
# CLUSTER TEST
# ============================================================

def test_clusters(
    embeddings
):

    print()
    print("=" * 70)
    print("TESTING SPEAKER COUNTS")
    print("=" * 70)

    results = []

    max_k = min(
        MAX_SPEAKERS,
        len(embeddings) - 1
    )

    for k in range(
        MIN_SPEAKERS,
        max_k + 1
    ):

        clustering = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average"
        )

        labels = clustering.fit_predict(
            embeddings
        )

        labels = smooth_labels(
            labels
        )

        unique, counts = np.unique(
            labels,
            return_counts=True
        )

        if len(unique) < 2:
            continue

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        # Tiny clusters are suspicious
        tiny_clusters = np.sum(
            counts < 3
        )

        adjusted_score = (
            score -
            tiny_clusters * 0.03
        )

        results.append({
            "k": k,
            "score": score,
            "adjusted": adjusted_score,
            "labels": labels,
            "counts": counts
        })

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted_score:.4f} | "
            f"clusters={counts.tolist()}"
        )

    if not results:

        raise RuntimeError(
            "No valid clustering result."
        )

    best = max(
        results,
        key=lambda x: x["adjusted"]
    )

    return best


# ============================================================
# BUILD CONTINUOUS SPEAKER REGIONS
# ============================================================

def build_regions(
    windows,
    labels
):

    if not windows:
        return []

    regions = []

    current_label = labels[0]

    start = windows[0]["start"]
    end = windows[0]["end"]

    for i in range(
        1,
        len(windows)
    ):

        label = labels[i]

        if label == current_label:

            end = windows[i]["end"]

        else:

            regions.append({
                "start": start,
                "end": end,
                "speaker": current_label
            })

            current_label = label
            start = windows[i]["start"]
            end = windows[i]["end"]

    regions.append({
        "start": start,
        "end": end,
        "speaker": current_label
    })

    return regions


# ============================================================
# SAVE CSV
# ============================================================

def save_results(
    windows,
    labels,
    regions
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    window_csv = os.path.join(
        OUTPUT_DIR,
        "speaker_windows.csv"
    )

    with open(
        window_csv,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "index,start_sec,end_sec,"
            "speaker,voice_ratio,rms\n"
        )

        for i, (
            item,
            label
        ) in enumerate(
            zip(windows, labels)
        ):

            f.write(
                f"{i},"
                f"{item['start']:.3f},"
                f"{item['end']:.3f},"
                f"SPEAKER_{label + 1:02d},"
                f"{item['voice_ratio']:.4f},"
                f"{item['rms']:.6f}\n"
            )

    region_csv = os.path.join(
        OUTPUT_DIR,
        "speaker_regions.csv"
    )

    with open(
        region_csv,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "start_sec,end_sec,speaker\n"
        )

        for region in regions:

            f.write(
                f"{region['start']:.3f},"
                f"{region['end']:.3f},"
                f"SPEAKER_"
                f"{region['speaker'] + 1:02d}\n"
            )

    print()
    print(
        "Window CSV:",
        window_csv
    )

    print(
        "Region CSV:",
        region_csv
    )


# ============================================================
# PRINT REGIONS
# ============================================================

def print_regions(
    regions
):

    print()
    print("=" * 70)
    print("SPEAKER TIMELINE")
    print("=" * 70)

    for region in regions:

        print(
            f"{region['start']:8.3f} - "
            f"{region['end']:8.3f}   "
            f"SPEAKER_{region['speaker'] + 1:02d}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("   SENSITIVE ECAPA SPEAKER ANALYSIS")
    print("=" * 70)

    if not os.path.exists(
        INPUT_FILE
    ):

        print(
            "ERROR: File not found:"
        )

        print(INPUT_FILE)

        sys.exit(1)

    audio = load_audio(
        INPUT_FILE
    )

    voice, rms_values = calculate_sensitive_vad(
        audio
    )

    windows = create_windows(
        audio,
        voice,
        rms_values
    )

    if len(windows) < 10:

        print(
            "ERROR: Too few speech windows."
        )

        sys.exit(1)

    model = load_ecapa()

    embeddings = create_embeddings(
        model,
        windows
    )

    print()
    print(
        "Embedding shape:",
        embeddings.shape
    )

    best = test_clusters(
        embeddings
    )

    labels = best["labels"]

    regions = build_regions(
        windows,
        labels
    )

    print()
    print("=" * 70)
    print("BEST RESULT")
    print("=" * 70)

    print(
        "Estimated speakers:",
        best["k"]
    )

    print(
        "Silhouette:",
        round(
            best["score"],
            4
        )
    )

    print(
        "Cluster sizes:",
        best["counts"].tolist()
    )

    print_regions(
        regions
    )

    save_results(
        windows,
        labels,
        regions
    )

    print()
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()