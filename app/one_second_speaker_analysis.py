import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torchaudio

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# প্রথমে শুধু এই file test হবে
INPUT_FILE = RAW_DIR / "new.mp3"

SAMPLE_RATE = 16000

# 1 second analysis unit
SEGMENT_SECONDS = 1.0

# Voice detection
FRAME_MS = 20
HOP_MS = 10

# Minimum amount of voice required inside 1-second segment
MIN_VOICE_RATIO = 0.35

# Speaker embedding
EMBEDDING_MIN_SECONDS = 0.8

# Number of speakers to test
MIN_SPEAKERS = 2
MAX_SPEAKERS = 10


# ============================================================
# LOAD AUDIO WITH FFMPEG
# ============================================================

def load_audio_ffmpeg(path):

    print("\nLoading:", path.name)

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as tmp:

        temp_wav = tmp.name

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        temp_wav,
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if result.returncode != 0:
        raise RuntimeError("FFmpeg audio conversion failed.")

    waveform, sr = torchaudio.load(temp_wav)

    os.remove(temp_wav)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE
        )

    return waveform.squeeze(0).float()


# ============================================================
# RMS
# ============================================================

def calculate_rms(x):

    return float(torch.sqrt(torch.mean(x * x) + 1e-10))


# ============================================================
# FIND VOICE FRAMES
# ============================================================

def detect_voice_frames(audio):

    frame_size = int(SAMPLE_RATE * FRAME_MS / 1000)
    hop_size = int(SAMPLE_RATE * HOP_MS / 1000)

    frames = []

    rms_values = []

    for start in range(
        0,
        max(1, len(audio) - frame_size + 1),
        hop_size
    ):

        frame = audio[start:start + frame_size]

        if len(frame) < frame_size:
            continue

        rms = calculate_rms(frame)

        rms_values.append(rms)

        frames.append(
            (
                start / SAMPLE_RATE,
                (start + frame_size) / SAMPLE_RATE,
                rms
            )
        )

    rms_array = np.asarray(rms_values)

    if len(rms_array) == 0:
        return [], 0.0

    # Adaptive threshold
    median = np.median(rms_array)

    low = np.percentile(rms_array, 20)
    high = np.percentile(rms_array, 70)

    threshold = max(
        median * 0.55,
        low * 1.25
    )

    threshold = min(
        threshold,
        high * 0.80
    )

    voice_frames = []

    for start, end, rms in frames:

        if rms >= threshold:
            voice_frames.append(
                (
                    start,
                    end,
                    rms
                )
            )

    return voice_frames, threshold


# ============================================================
# BUILD 1 SECOND VOICE SEGMENTS
# ============================================================

def build_one_second_segments(
    audio,
    voice_frames
):

    total_duration = len(audio) / SAMPLE_RATE

    segments = []

    segment_count = int(np.floor(total_duration))

    for i in range(segment_count):

        start = float(i)
        end = float(i + SEGMENT_SECONDS)

        # Find voice frames inside this 1-sec area
        inside = [
            f for f in voice_frames
            if f[0] < end and f[1] > start
        ]

        if not inside:
            continue

        # Calculate voice ratio
        voice_time = 0.0

        for frame_start, frame_end, _ in inside:

            overlap_start = max(start, frame_start)
            overlap_end = min(end, frame_end)

            if overlap_end > overlap_start:
                voice_time += (
                    overlap_end - overlap_start
                )

        voice_ratio = voice_time / SEGMENT_SECONDS

        if voice_ratio < MIN_VOICE_RATIO:
            continue

        segment_audio = audio[
            int(start * SAMPLE_RATE):
            int(end * SAMPLE_RATE)
        ]

        if len(segment_audio) < int(
            EMBEDDING_MIN_SECONDS * SAMPLE_RATE
        ):
            continue

        rms = calculate_rms(segment_audio)

        segments.append(
            {
                "index": i,
                "start": start,
                "end": end,
                "voice_ratio": voice_ratio,
                "rms": rms,
                "audio": segment_audio
            }
        )

    return segments


# ============================================================
# LOAD ECAPA
# ============================================================

def load_ecapa():

    print("\n" + "=" * 70)
    print("LOADING ECAPA-TDNN")
    print("=" * 70)

    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb"
    )

    print("ECAPA loaded.")

    return model


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

def create_embeddings(
    model,
    segments
):

    embeddings = []

    print("\nCreating speaker embeddings...")

    total = len(segments)

    with torch.no_grad():

        for i, segment in enumerate(segments, 1):

            audio = segment["audio"]

            x = audio.unsqueeze(0)

            embedding = model.encode_batch(x)

            embedding = embedding.squeeze()

            embedding = embedding.cpu().numpy()

            embeddings.append(embedding)

            if i % 10 == 0 or i == total:
                print(
                    f"  Processed {i}/{total}"
                )

    embeddings = np.asarray(embeddings)

    return embeddings


# ============================================================
# CLUSTER TEST
# ============================================================

def test_speaker_counts(embeddings):

    print("\n" + "=" * 70)
    print("TESTING SPEAKER COUNTS")
    print("=" * 70)

    X = normalize(
        embeddings,
        norm="l2"
    )

    n = len(X)

    max_k = min(
        MAX_SPEAKERS,
        n - 1
    )

    results = []

    for k in range(
        MIN_SPEAKERS,
        max_k + 1
    ):

        clustering = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average"
        )

        labels = clustering.fit_predict(X)

        counts = np.bincount(labels)

        # Avoid selecting solutions with tiny accidental clusters
        tiny_clusters = int(
            np.sum(counts < 2)
        )

        try:
            score = silhouette_score(
                X,
                labels,
                metric="cosine"
            )
        except Exception:
            score = -1.0

        adjusted_score = (
            score
            - tiny_clusters * 0.05
        )

        results.append(
            {
                "k": k,
                "score": score,
                "adjusted": adjusted_score,
                "counts": counts
            }
        )

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted_score:.4f} | "
            f"groups={counts.tolist()}"
        )

    best = max(
        results,
        key=lambda x: x["adjusted"]
    )

    return best, X


# ============================================================
# SHOW GROUPS
# ============================================================

def show_groups(
    segments,
    embeddings,
    best
):

    k = best["k"]

    X = normalize(
        embeddings,
        norm="l2"
    )

    clustering = AgglomerativeClustering(
        n_clusters=k,
        metric="cosine",
        linkage="average"
    )

    labels = clustering.fit_predict(X)

    print("\n" + "=" * 70)
    print("FINAL SPEAKER GROUPING")
    print("=" * 70)

    print(
        f"\nEstimated speakers: {k}"
    )

    for speaker_id in range(k):

        indexes = np.where(
            labels == speaker_id
        )[0]

        print(
            f"\nSPEAKER GROUP {speaker_id + 1}"
        )

        print(
            f"Segments: {len(indexes)}"
        )

        for idx in indexes:

            s = segments[idx]

            print(
                f"  "
                f"{s['start']:7.2f} - "
                f"{s['end']:7.2f} sec | "
                f"voice={s['voice_ratio']:.2f} | "
                f"RMS={s['rms']:.5f}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ONE SECOND VOICE SPEAKER ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nInput file not found:\n{INPUT_FILE}"
        )

    # --------------------------------------------------------
    # LOAD RAW
    # --------------------------------------------------------

    audio = load_audio_ffmpeg(INPUT_FILE)

    duration = len(audio) / SAMPLE_RATE

    print(
        f"\nDuration: {duration:.3f} sec"
    )

    # --------------------------------------------------------
    # VOICE DETECTION
    # --------------------------------------------------------

    print("\nDetecting voice...")

    voice_frames, threshold = detect_voice_frames(
        audio
    )

    print(
        f"Voice frames: {len(voice_frames)}"
    )

    print(
        f"RMS threshold: {threshold:.6f}"
    )

    # --------------------------------------------------------
    # 1 SECOND SEGMENTS
    # --------------------------------------------------------

    print(
        "\nCreating 1-second voice segments..."
    )

    segments = build_one_second_segments(
        audio,
        voice_frames
    )

    print(
        f"Usable 1-second voice segments: "
        f"{len(segments)}"
    )

    if len(segments) < 4:

        raise RuntimeError(
            "Not enough usable voice segments."
        )

    # --------------------------------------------------------
    # ECAPA
    # --------------------------------------------------------

    model = load_ecapa()

    # --------------------------------------------------------
    # EMBEDDINGS
    # --------------------------------------------------------

    embeddings = create_embeddings(
        model,
        segments
    )

    print(
        f"\nEmbedding shape: "
        f"{embeddings.shape}"
    )

    # --------------------------------------------------------
    # SPEAKER COUNT
    # --------------------------------------------------------

    best, X = test_speaker_counts(
        embeddings
    )

    print("\n" + "=" * 70)
    print("BEST RESULT")
    print("=" * 70)

    print(
        f"Estimated speaker count: "
        f"{best['k']}"
    )

    print(
        f"Silhouette score: "
        f"{best['score']:.4f}"
    )

    print(
        f"Adjusted score: "
        f"{best['adjusted']:.4f}"
    )

    print(
        f"Group sizes: "
        f"{best['counts'].tolist()}"
    )

    # --------------------------------------------------------
    # GROUP DETAILS
    # --------------------------------------------------------

    show_groups(
        segments,
        embeddings,
        best
    )

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()