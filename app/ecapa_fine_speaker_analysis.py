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

OUTPUT_DIR = r"data\processed\ecapa_fine_speaker_analysis"

SR = 16000

# Fine analysis
WINDOW_SEC = 1.20
HOP_SEC = 0.20

# Voice activity
FRAME_SEC = 0.020
FRAME_HOP_SEC = 0.010

MIN_RMS = 0.008

# Only use windows having enough speech
MIN_VOICE_RATIO = 0.60

# Speaker count search
MIN_SPEAKERS = 2
MAX_SPEAKERS = 8


# ============================================================
# AUDIO
# ============================================================

def load_audio(path):

    print("=" * 70)
    print("LOADING AUDIO")
    print("=" * 70)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        path,
        "-ac", "1",
        "-ar", str(SR),
        "-f", "s16le",
        "-"
    ]

    result = subprocess.run(
        cmd,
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

def rms(x):

    return float(
        np.sqrt(
            np.mean(x * x) + 1e-10
        )
    )


# ============================================================
# FRAME-LEVEL VAD
# ============================================================

def calculate_vad(audio):

    frame = int(FRAME_SEC * SR)
    hop = int(FRAME_HOP_SEC * SR)

    rms_values = []

    for start in range(
        0,
        len(audio) - frame + 1,
        hop
    ):

        chunk = audio[start:start + frame]

        rms_values.append(
            rms(chunk)
        )

    rms_values = np.asarray(
        rms_values,
        dtype=np.float32
    )

    # Adaptive threshold
    median = np.median(rms_values)

    high = np.percentile(
        rms_values,
        75
    )

    threshold = max(
        MIN_RMS,
        median * 1.35
    )

    # Don't allow threshold to become too aggressive
    threshold = min(
        threshold,
        high * 0.75
    )

    voice = rms_values >= threshold

    print()
    print("=" * 70)
    print("VOICE ACTIVITY")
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
        f"RMS threshold: {threshold:.6f}"
    )

    return voice, rms_values


# ============================================================
# WINDOW CREATION
# ============================================================

def create_windows(
    audio,
    voice,
    rms_values
):

    window = int(
        WINDOW_SEC * SR
    )

    hop = int(
        HOP_SEC * SR
    )

    frame_hop = int(
        FRAME_HOP_SEC * SR
    )

    windows = []

    for start in range(
        0,
        len(audio) - window + 1,
        hop
    ):

        end = start + window

        frame_start = int(
            start / frame_hop
        )

        frame_end = int(
            np.ceil(end / frame_hop)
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

        chunk = audio[start:end]

        energy = rms(chunk)

        if energy < MIN_RMS:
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
    print("FINE WINDOWS")
    print("=" * 70)

    print(
        f"Window: {WINDOW_SEC:.2f} sec"
    )

    print(
        f"Hop: {HOP_SEC:.2f} sec"
    )

    print(
        f"Usable windows: {len(windows)}"
    )

    return windows


# ============================================================
# ECAPA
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
# EMBEDDINGS
# ============================================================

def create_embeddings(
    model,
    windows
):

    print()
    print("=" * 70)
    print("CREATING FINE ECAPA EMBEDDINGS")
    print("=" * 70)

    embeddings = []

    total = len(windows)

    for i, item in enumerate(windows):

        waveform = torch.tensor(
            item["audio"],
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():

            emb = model.encode_batch(
                waveform
            )

        emb = emb.squeeze()

        emb = F.normalize(
            emb,
            p=2,
            dim=0
        )

        embeddings.append(
            emb.cpu().numpy()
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

    # Remove isolated one-window labels
    for i in range(
        1,
        len(labels) - 1
    ):

        if (
            labels[i - 1] ==
            labels[i + 1]
            and
            labels[i] !=
            labels[i - 1]
        ):

            labels[i] = labels[i - 1]

    return labels


# ============================================================
# CLUSTERING
# ============================================================

def test_clusters(
    embeddings
):

    print()
    print("=" * 70)
    print("TESTING SPEAKER CLUSTERS")
    print("=" * 70)

    results = []

    for k in range(
        MIN_SPEAKERS,
        min(
            MAX_SPEAKERS,
            len(embeddings) - 1
        ) + 1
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

        if len(set(labels)) < 2:
            continue

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        counts = np.bincount(
            labels
        )

        # Penalize tiny clusters.
        tiny = np.sum(
            counts < 3
        )

        adjusted_score = (
            score - tiny * 0.03
        )

        results.append({
            "k": k,
            "score": score,
            "adjusted": adjusted_score,
            "counts": counts,
            "labels": labels
        })

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted_score:.4f} | "
            f"clusters={counts.tolist()}"
        )

    if not results:
        raise RuntimeError(
            "No valid clustering found."
        )

    best = max(
        results,
        key=lambda x: x["adjusted"]
    )

    return best, results


# ============================================================
# SAVE CSV
# ============================================================

def save_timeline(
    windows,
    labels
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    path = os.path.join(
        OUTPUT_DIR,
        "speaker_windows.csv"
    )

    with open(
        path,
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

    print()
    print(
        "CSV saved:",
        path
    )


# ============================================================
# CONVERT WINDOW LABELS TO REGIONS
# ============================================================

def print_regions(
    windows,
    labels
):

    print()
    print("=" * 70)
    print("SPEAKER REGIONS")
    print("=" * 70)

    if not windows:
        return

    current = labels[0]
    start = windows[0]["start"]
    end = windows[0]["end"]

    for i in range(
        1,
        len(windows)
    ):

        label = labels[i]

        # Same speaker and overlapping/adjacent window
        if label == current:

            end = windows[i]["end"]

        else:

            print(
                f"{start:8.3f} - "
                f"{end:8.3f}   "
                f"SPEAKER_{current + 1:02d}"
            )

            current = label
            start = windows[i]["start"]
            end = windows[i]["end"]

    print(
        f"{start:8.3f} - "
        f"{end:8.3f}   "
        f"SPEAKER_{current + 1:02d}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       ECAPA FINE SPEAKER ANALYSIS")
    print("=" * 70)

    if not os.path.exists(
        INPUT_FILE
    ):

        print(
            "ERROR: Input not found:"
        )

        print(INPUT_FILE)

        sys.exit(1)

    audio = load_audio(
        INPUT_FILE
    )

    voice, rms_values = calculate_vad(
        audio
    )

    windows = create_windows(
        audio,
        voice,
        rms_values
    )

    if len(windows) < 10:

        print(
            "ERROR: Too few usable windows."
        )

        sys.exit(1)

    model = load_ecapa()

    embeddings = create_embeddings(
        model,
        windows
    )

    print()
    print(
        "Embedding matrix:",
        embeddings.shape
    )

    best, results = test_clusters(
        embeddings
    )

    print()
    print("=" * 70)
    print("BEST CLUSTERING")
    print("=" * 70)

    print(
        "Estimated speakers:",
        best["k"]
    )

    print(
        "Silhouette:",
        round(best["score"], 4)
    )

    print(
        "Cluster sizes:",
        best["counts"].tolist()
    )

    print_regions(
        windows,
        best["labels"]
    )

    save_timeline(
        windows,
        best["labels"]
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()