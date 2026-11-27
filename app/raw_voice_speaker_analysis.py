import os
import subprocess
import tempfile
import numpy as np
import torch

from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


# ============================================================
# CONFIG
# ============================================================

RAW_DIR = r"data\raw"

SAMPLE_RATE = 16000

# Voice detection
FRAME_MS = 20
HOP_MS = 10

# Speaker analysis window
WINDOW_SEC = 1.2
HOP_SEC = 0.2

MIN_VOICE_RATIO = 0.35

MIN_SPEAKERS = 2
MAX_SPEAKERS = 10


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    print(f"\nLoading: {os.path.basename(path)}")

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as tmp:

        wav_path = tmp.name

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        path,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        wav_path,
    ]

    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    raw = np.fromfile(wav_path, dtype=np.int16)

    os.remove(wav_path)

    audio = raw.astype(np.float32) / 32768.0

    return audio


# ============================================================
# RMS VOICE DETECTION
# ============================================================

def calculate_rms(audio):

    frame_len = int(SAMPLE_RATE * FRAME_MS / 1000)
    hop_len = int(SAMPLE_RATE * HOP_MS / 1000)

    if len(audio) < frame_len:
        return np.array([])

    values = []

    for start in range(
        0,
        len(audio) - frame_len + 1,
        hop_len
    ):

        frame = audio[start:start + frame_len]

        rms = np.sqrt(
            np.mean(frame ** 2) + 1e-10
        )

        values.append(rms)

    return np.array(values)


def create_voice_mask(rms):

    if len(rms) == 0:
        return np.array([], dtype=bool), 0

    # Adaptive threshold
    percentile = np.percentile(rms, 25)

    threshold = max(
        percentile * 1.8,
        0.003
    )

    mask = rms > threshold

    return mask, threshold


# ============================================================
# VOICE WINDOWS
# ============================================================

def create_windows(audio, voice_mask):

    window_samples = int(
        WINDOW_SEC * SAMPLE_RATE
    )

    hop_samples = int(
        HOP_SEC * SAMPLE_RATE
    )

    frame_hop = int(
        SAMPLE_RATE * HOP_MS / 1000
    )

    windows = []

    total_samples = len(audio)

    for start in range(
        0,
        total_samples - window_samples + 1,
        hop_samples
    ):

        end = start + window_samples

        frame_start = int(
            start / frame_hop
        )

        frame_end = int(
            np.ceil(end / frame_hop)
        )

        frame_end = min(
            frame_end,
            len(voice_mask)
        )

        if frame_end <= frame_start:
            continue

        ratio = np.mean(
            voice_mask[frame_start:frame_end]
        )

        if ratio < MIN_VOICE_RATIO:
            continue

        segment = audio[start:end]

        windows.append(
            (
                start / SAMPLE_RATE,
                end / SAMPLE_RATE,
                segment
            )
        )

    return windows


# ============================================================
# ECAPA
# ============================================================

def load_model():

    print("\n" + "=" * 70)
    print("LOADING ECAPA-TDNN")
    print("=" * 70)

    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/ecapa",
        run_opts={
            "device": "cpu"
        },
    )

    print("ECAPA loaded.")

    return model


def get_embedding(model, segment):

    waveform = torch.tensor(
        segment,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        embedding = model.encode_batch(
            waveform
        )

    embedding = embedding.squeeze().cpu().numpy()

    norm = np.linalg.norm(embedding)

    if norm > 0:
        embedding = embedding / norm

    return embedding


# ============================================================
# EMBEDDINGS
# ============================================================

def create_embeddings(model, windows):

    embeddings = []

    print(
        f"\nCreating embeddings for "
        f"{len(windows)} voice windows..."
    )

    for i, (_, _, segment) in enumerate(windows):

        emb = get_embedding(
            model,
            segment
        )

        embeddings.append(emb)

        if (i + 1) % 25 == 0:
            print(
                f"  {i + 1}/{len(windows)}"
            )

    return np.asarray(embeddings)


# ============================================================
# CLUSTER TEST
# ============================================================

def test_clusters(embeddings):

    print("\n" + "=" * 70)
    print("TESTING SPEAKER COUNTS")
    print("=" * 70)

    if len(embeddings) < 4:

        print(
            "Not enough voice windows."
        )

        return None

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

        unique, counts = np.unique(
            labels,
            return_counts=True
        )

        # Ignore extremely tiny clusters
        tiny = np.sum(counts <= 2)

        try:

            score = silhouette_score(
                embeddings,
                labels,
                metric="cosine"
            )

        except Exception:

            score = -1

        # Penalize tiny clusters
        adjusted = score - (
            tiny * 0.05
        )

        results.append(
            (
                k,
                score,
                adjusted,
                counts
            )
        )

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted:.4f} | "
            f"sizes={counts.tolist()}"
        )

    best = max(
        results,
        key=lambda x: x[2]
    )

    print("\n" + "-" * 70)

    print(
        f"BEST ESTIMATE: {best[0]} SPEAKERS"
    )

    print(
        f"Silhouette: {best[1]:.4f}"
    )

    print(
        f"Adjusted:   {best[2]:.4f}"
    )

    print(
        f"Cluster sizes: {best[3].tolist()}"
    )

    return best[0]


# ============================================================
# TIMELINE
# ============================================================

def create_timeline(
    embeddings,
    windows,
    speaker_count
):

    clustering = AgglomerativeClustering(
        n_clusters=speaker_count,
        metric="cosine",
        linkage="average"
    )

    labels = clustering.fit_predict(
        embeddings
    )

    print("\n" + "=" * 70)
    print("SPEAKER TIMELINE")
    print("=" * 70)

    current = None
    start_time = None
    end_time = None

    for i, label in enumerate(labels):

        start, end, _ = windows[i]

        speaker = int(label) + 1

        if current is None:

            current = speaker
            start_time = start
            end_time = end

        elif speaker == current:

            end_time = end

        else:

            print(
                f"{start_time:8.2f} - "
                f"{end_time:8.2f}  "
                f"Speaker {current}"
            )

            current = speaker
            start_time = start
            end_time = end

    if current is not None:

        print(
            f"{start_time:8.2f} - "
            f"{end_time:8.2f}  "
            f"Speaker {current}"
        )

    return labels


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(model, path):

    print("\n")
    print("#" * 70)
    print(
        f"FILE: {os.path.basename(path)}"
    )
    print("#" * 70)

    audio = load_audio(path)

    duration = len(audio) / SAMPLE_RATE

    print(
        f"Duration: {duration:.3f} sec"
    )

    rms = calculate_rms(audio)

    voice_mask, threshold = create_voice_mask(
        rms
    )

    voice_percentage = (
        np.mean(voice_mask) * 100
        if len(voice_mask)
        else 0
    )

    print(
        f"RMS threshold: {threshold:.6f}"
    )

    print(
        f"Voice activity: "
        f"{voice_percentage:.2f}%"
    )

    windows = create_windows(
        audio,
        voice_mask
    )

    print(
        f"Usable speaker windows: "
        f"{len(windows)}"
    )

    if len(windows) < 4:

        print(
            "Not enough windows for speaker analysis."
        )

        return None

    embeddings = create_embeddings(
        model,
        windows
    )

    print(
        f"Embedding shape: "
        f"{embeddings.shape}"
    )

    speaker_count = test_clusters(
        embeddings
    )

    if speaker_count is not None:

        create_timeline(
            embeddings,
            windows,
            speaker_count
        )

    return speaker_count


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       RAW VOICE → SPEAKER ANALYSIS")
    print("=" * 70)

    files = []

    for name in os.listdir(RAW_DIR):

        path = os.path.join(
            RAW_DIR,
            name
        )

        if not os.path.isfile(path):
            continue

        if name.lower().endswith(
            (".wav", ".mp3", ".m4a", ".flac", ".ogg")
        ):

            files.append(path)

    files.sort()

    print(
        f"\nRaw audio files found: "
        f"{len(files)}"
    )

    for path in files:

        print(
            "  -",
            os.path.basename(path)
        )

    if not files:

        print(
            "\nNo audio files found."
        )

        return

    model = load_model()

    results = []

    for path in files:

        try:

            count = process_file(
                model,
                path
            )

            results.append(
                (
                    os.path.basename(path),
                    count
                )
            )

        except Exception as e:

            print(
                "\nERROR:",
                str(e)
            )

            results.append(
                (
                    os.path.basename(path),
                    "ERROR"
                )
            )

    print("\n")
    print("=" * 70)
    print("FINAL SPEAKER COUNT SUMMARY")
    print("=" * 70)

    for name, count in results:

        print(
            f"{name:55s} -> "
            f"{count}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()