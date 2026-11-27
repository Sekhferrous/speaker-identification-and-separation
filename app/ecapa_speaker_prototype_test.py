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

OUTPUT_DIR = r"data\processed\ecapa_speaker_prototype_test"

SR = 16000

# Fine windows
WINDOW_SEC = 1.20
HOP_SEC = 0.20

# VAD
FRAME_SEC = 0.020
FRAME_HOP_SEC = 0.010

ABSOLUTE_RMS = 0.0035

# A window must contain enough speech
MIN_VOICE_RATIO = 0.35

# Prototype formation
PROTOTYPE_MIN_DISTANCE = 0.25

# Expected search range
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
# VAD
# ============================================================

def calculate_vad(audio):

    frame = int(
        FRAME_SEC * SR
    )

    hop = int(
        FRAME_HOP_SEC * SR
    )

    rms_values = []

    for start in range(
        0,
        len(audio) - frame + 1,
        hop
    ):

        chunk = audio[
            start:start + frame
        ]

        rms_values.append(
            rms(chunk)
        )

    rms_values = np.asarray(
        rms_values,
        dtype=np.float32
    )

    p20 = np.percentile(
        rms_values,
        20
    )

    p75 = np.percentile(
        rms_values,
        75
    )

    threshold = max(
        ABSOLUTE_RMS,
        p20 * 1.35
    )

    threshold = min(
        threshold,
        p75 * 0.45
    )

    voice = (
        rms_values >= threshold
    )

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
        f"Threshold: {threshold:.6f}"
    )

    return voice


# ============================================================
# WINDOWS
# ============================================================

def create_windows(
    audio,
    voice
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

        fs = int(
            start / frame_hop
        )

        fe = int(
            np.ceil(
                end / frame_hop
            )
        )

        fe = min(
            fe,
            len(voice)
        )

        local_voice = voice[
            fs:fe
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

        energy = rms(chunk)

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
    print("SPEECH WINDOWS")
    print("=" * 70)

    print(
        f"Windows: {len(windows)}"
    )

    return windows


# ============================================================
# ECAPA
# ============================================================

def load_model():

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
    print("CREATING ECAPA EMBEDDINGS")
    print("=" * 70)

    embeddings = []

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
            or i + 1 == len(windows)
        ):

            print(
                f"{i + 1}/{len(windows)}"
            )

    return np.vstack(
        embeddings
    )


# ============================================================
# FIND NATURAL SPEAKER CLUSTERS
# ============================================================

def find_speaker_clusters(
    embeddings
):

    print()
    print("=" * 70)
    print("SEARCHING SPEAKER STRUCTURE")
    print("=" * 70)

    results = []

    for k in range(
        MIN_SPEAKERS,
        MAX_SPEAKERS + 1
    ):

        clustering = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average"
        )

        labels = clustering.fit_predict(
            embeddings
        )

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        counts = np.bincount(
            labels
        )

        # Reject extremely tiny clusters
        tiny = np.sum(
            counts < 5
        )

        adjusted = (
            score -
            tiny * 0.05
        )

        results.append({
            "k": k,
            "labels": labels,
            "score": score,
            "adjusted": adjusted,
            "counts": counts
        })

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted:.4f} | "
            f"clusters={counts.tolist()}"
        )

    best = max(
        results,
        key=lambda x: x["adjusted"]
    )

    return best


# ============================================================
# CREATE SPEAKER PROTOTYPES
# ============================================================

def create_prototypes(
    embeddings,
    labels,
    k
):

    print()
    print("=" * 70)
    print("CREATING SPEAKER PROTOTYPES")
    print("=" * 70)

    prototypes = []

    for speaker in range(k):

        indices = np.where(
            labels == speaker
        )[0]

        if len(indices) == 0:
            continue

        speaker_embeddings = (
            embeddings[indices]
        )

        # Mean embedding
        prototype = np.mean(
            speaker_embeddings,
            axis=0
        )

        norm = np.linalg.norm(
            prototype
        )

        if norm > 0:

            prototype = (
                prototype / norm
            )

        prototypes.append(
            prototype
        )

        print(
            f"Speaker {speaker + 1}: "
            f"{len(indices)} windows"
        )

    return np.vstack(
        prototypes
    )


# ============================================================
# MATCH WINDOWS TO PROTOTYPES
# ============================================================

def match_to_prototypes(
    embeddings,
    prototypes
):

    print()
    print("=" * 70)
    print("MATCHING WINDOWS TO SPEAKER PROTOTYPES")
    print("=" * 70)

    similarity = (
        embeddings @ prototypes.T
    )

    labels = np.argmax(
        similarity,
        axis=1
    )

    best_scores = np.max(
        similarity,
        axis=1
    )

    return labels, best_scores, similarity


# ============================================================
# TEMPORAL SMOOTHING
# ============================================================

def smooth_labels(
    labels,
    scores
):

    result = labels.copy()

    for i in range(
        1,
        len(result) - 1
    ):

        if (
            result[i - 1] ==
            result[i + 1]
            and
            result[i] !=
            result[i - 1]
            and
            scores[i] < 0.70
        ):

            result[i] = (
                result[i - 1]
            )

    return result


# ============================================================
# BUILD REGIONS
# ============================================================

def build_regions(
    windows,
    labels
):

    regions = []

    if not windows:
        return regions

    current = labels[0]

    start = windows[0]["start"]

    end = windows[0]["end"]

    for i in range(
        1,
        len(windows)
    ):

        if labels[i] == current:

            end = windows[i]["end"]

        else:

            regions.append({
                "start": start,
                "end": end,
                "speaker": current
            })

            current = labels[i]

            start = windows[i]["start"]

            end = windows[i]["end"]

    regions.append({
        "start": start,
        "end": end,
        "speaker": current
    })

    return regions


# ============================================================
# SAVE
# ============================================================

def save_results(
    windows,
    labels,
    scores,
    regions
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    window_file = os.path.join(
        OUTPUT_DIR,
        "speaker_windows.csv"
    )

    with open(
        window_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "index,start,end,speaker,"
            "similarity,voice_ratio,rms\n"
        )

        for i, (
            item,
            label,
            score
        ) in enumerate(
            zip(
                windows,
                labels,
                scores
            )
        ):

            f.write(
                f"{i},"
                f"{item['start']:.3f},"
                f"{item['end']:.3f},"
                f"SPEAKER_{label + 1:02d},"
                f"{score:.5f},"
                f"{item['voice_ratio']:.4f},"
                f"{item['rms']:.6f}\n"
            )

    region_file = os.path.join(
        OUTPUT_DIR,
        "speaker_regions.csv"
    )

    with open(
        region_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "start,end,speaker\n"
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
        "Saved:",
        window_file
    )

    print(
        "Saved:",
        region_file
    )


# ============================================================
# PRINT
# ============================================================

def print_regions(
    regions
):

    print()
    print("=" * 70)
    print("FINAL SPEAKER TIMELINE")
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
    print("      ECAPA SPEAKER PROTOTYPE TEST")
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

    voice = calculate_vad(
        audio
    )

    windows = create_windows(
        audio,
        voice
    )

    if len(windows) < 20:

        print(
            "ERROR: Too few windows."
        )

        sys.exit(1)

    model = load_model()

    embeddings = create_embeddings(
        model,
        windows
    )

    print()
    print(
        "Embedding shape:",
        embeddings.shape
    )

    best = find_speaker_clusters(
        embeddings
    )

    print()
    print("=" * 70)
    print("INITIAL SPEAKER STRUCTURE")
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

    prototypes = create_prototypes(
        embeddings,
        best["labels"],
        best["k"]
    )

    labels, scores, similarity = (
        match_to_prototypes(
            embeddings,
            prototypes
        )
    )

    labels = smooth_labels(
        labels,
        scores
    )

    regions = build_regions(
        windows,
        labels
    )

    print_regions(
        regions
    )

    print()
    print("=" * 70)
    print("MATCH QUALITY")
    print("=" * 70)

    print(
        f"Mean similarity: "
        f"{np.mean(scores):.4f}"
    )

    print(
        f"Minimum similarity: "
        f"{np.min(scores):.4f}"
    )

    print(
        f"Maximum similarity: "
        f"{np.max(scores):.4f}"
    )

    save_results(
        windows,
        labels,
        scores,
        regions
    )

    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()