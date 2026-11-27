import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf

from scipy.io import wavfile
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = r"data\raw\new.mp3"

OUTPUT_DIR = r"data\processed\ecapa_speaker_grouping_test"

SAMPLE_RATE = 16000

WINDOW_SEC = 1.5
HOP_SEC = 0.5

MIN_RMS = 0.008

MIN_SPEAKERS = 2
MAX_SPEAKERS = 10


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    print()
    print("=" * 70)
    print("LOADING AUDIO")
    print("=" * 70)

    import subprocess

    cmd = [
        "ffmpeg",
        "-y",
        "-i", path,
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "wav",
        "-"
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True
    )

    audio_bytes = result.stdout

    temp = np.frombuffer(
        audio_bytes[44:],
        dtype=np.int16
    )

    audio = temp.astype(np.float32) / 32768.0

    print("Audio duration:", round(len(audio) / SAMPLE_RATE, 3), "sec")
    print("Sample rate:", SAMPLE_RATE)

    return audio


# ============================================================
# RMS
# ============================================================

def rms(x):

    return float(np.sqrt(np.mean(x * x) + 1e-10))


# ============================================================
# CREATE SPEECH WINDOWS
# ============================================================

def create_windows(audio):

    window = int(WINDOW_SEC * SAMPLE_RATE)
    hop = int(HOP_SEC * SAMPLE_RATE)

    windows = []

    for start in range(0, len(audio) - window + 1, hop):

        end = start + window

        chunk = audio[start:end]

        energy = rms(chunk)

        if energy < MIN_RMS:
            continue

        windows.append({
            "start": start / SAMPLE_RATE,
            "end": end / SAMPLE_RATE,
            "audio": chunk,
            "rms": energy
        })

    return windows


# ============================================================
# LOAD ECAPA
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("LOADING ECAPA-TDNN")
    print("=" * 70)

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"}
    )

    print("ECAPA model loaded.")

    return classifier


# ============================================================
# EMBEDDINGS
# ============================================================

def create_embeddings(model, windows):

    print()
    print("=" * 70)
    print("CREATING ECAPA EMBEDDINGS")
    print("=" * 70)

    embeddings = []

    total = len(windows)

    for i, item in enumerate(windows):

        audio = item["audio"]

        waveform = torch.tensor(
            audio,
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

        if (i + 1) % 20 == 0 or i + 1 == total:

            print(
                f"Embedding {i + 1}/{total}"
            )

    return np.vstack(embeddings)


# ============================================================
# CLUSTER TEST
# ============================================================

def find_best_clustering(embeddings):

    print()
    print("=" * 70)
    print("TESTING SPEAKER COUNTS")
    print("=" * 70)

    results = []

    for k in range(
        MIN_SPEAKERS,
        min(MAX_SPEAKERS, len(embeddings) - 1) + 1
    ):

        clustering = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average"
        )

        labels = clustering.fit_predict(
            embeddings
        )

        if len(set(labels)) < 2:
            continue

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        counts = np.bincount(labels)

        results.append(
            (
                k,
                score,
                counts.tolist(),
                labels
            )
        )

        print(
            f"K={k:2d} | "
            f"Silhouette={score:.4f} | "
            f"Clusters={counts.tolist()}"
        )

    if not results:
        raise RuntimeError(
            "Could not create valid clusters."
        )

    # Highest silhouette
    best = max(
        results,
        key=lambda x: x[1]
    )

    return best, results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(windows, labels):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    csv_path = os.path.join(
        OUTPUT_DIR,
        "speaker_timeline.csv"
    )

    with open(
        csv_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "window,start_sec,end_sec,speaker,rms\n"
        )

        for i, (item, label) in enumerate(
            zip(windows, labels)
        ):

            f.write(
                f"{i},"
                f"{item['start']:.3f},"
                f"{item['end']:.3f},"
                f"SPEAKER_{label + 1:02d},"
                f"{item['rms']:.6f}\n"
            )

    print()
    print("Timeline saved:")
    print(csv_path)


# ============================================================
# PRINT TIMELINE
# ============================================================

def print_timeline(windows, labels):

    print()
    print("=" * 70)
    print("SPEAKER TIMELINE")
    print("=" * 70)

    previous = None
    start_time = None
    end_time = None

    for item, label in zip(
        windows,
        labels
    ):

        speaker = f"SPEAKER_{label + 1:02d}"

        if previous is None:

            previous = speaker
            start_time = item["start"]
            end_time = item["end"]

        elif speaker == previous:

            end_time = item["end"]

        else:

            print(
                f"{start_time:8.3f} - "
                f"{end_time:8.3f}  "
                f"{previous}"
            )

            previous = speaker
            start_time = item["start"]
            end_time = item["end"]

    if previous is not None:

        print(
            f"{start_time:8.3f} - "
            f"{end_time:8.3f}  "
            f"{previous}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       ECAPA SPEAKER GROUPING TEST")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):

        print()
        print("ERROR: Input file not found:")
        print(INPUT_FILE)

        sys.exit(1)

    audio = load_audio(
        INPUT_FILE
    )

    windows = create_windows(
        audio
    )

    print()
    print("Speech windows:", len(windows))
    print(
        "Window size:",
        WINDOW_SEC,
        "sec"
    )
    print(
        "Hop:",
        HOP_SEC,
        "sec"
    )

    if len(windows) < 5:

        print(
            "ERROR: Too few usable windows."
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

    best, results = find_best_clustering(
        embeddings
    )

    best_k, best_score, counts, labels = best

    print()
    print("=" * 70)
    print("BEST RESULT")
    print("=" * 70)

    print(
        "Estimated speakers:",
        best_k
    )

    print(
        "Silhouette score:",
        round(best_score, 4)
    )

    print(
        "Cluster sizes:",
        counts
    )

    print_timeline(
        windows,
        labels
    )

    save_results(
        windows,
        labels
    )

    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()