import argparse
from pathlib import Path

import numpy as np
import torch
import torchaudio

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# CONFIG
# ============================================================

RAW_DIR = Path("data/raw")

SAMPLE_RATE = 16000

FRAME_MS = 20
HOP_MS = 10

# 1-second analysis points
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

# Speaker embedding context
# Each 1-second point gets approximately 5 seconds of audio
CONTEXT_SECONDS = 5.0
CONTEXT_SAMPLES = int(SAMPLE_RATE * CONTEXT_SECONDS)

MIN_VOICE_RATIO = 0.35

TOP_MATCHES = 5


# ============================================================
# FILE SELECTION
# ============================================================

def select_file(file_argument):

    if not file_argument:
        raise ValueError(
            "Please provide --file.\n"
            "Example:\n"
            'python -m app.one_second_voice_to_speaker_count --file "data\\raw\\new(2).mp3"'
        )

    requested = Path(file_argument)

    if requested.exists():
        return requested

    raw_path = RAW_DIR / requested.name

    if raw_path.exists():
        return raw_path

    raise FileNotFoundError(
        f"Audio file not found:\n{file_argument}"
    )


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(path):

    print("\nLoading audio...")

    waveform, sr = torchaudio.load(str(path))

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE
        )

    waveform = waveform.squeeze(0)

    duration = waveform.numel() / SAMPLE_RATE

    print(f"Sample rate : {SAMPLE_RATE} Hz")
    print(f"Duration    : {duration:.3f} sec")
    print(f"Samples     : {waveform.numel():,}")

    return waveform


# ============================================================
# RMS VAD
# ============================================================

def calculate_vad(waveform):

    frame_size = int(
        SAMPLE_RATE * FRAME_MS / 1000
    )

    hop_size = int(
        SAMPLE_RATE * HOP_MS / 1000
    )

    if waveform.numel() < frame_size:
        return np.array([], dtype=bool), 0.0

    num_frames = (
        1
        + (waveform.numel() - frame_size)
        // hop_size
    )

    rms_values = []

    for i in range(num_frames):

        start = i * hop_size
        end = start + frame_size

        frame = waveform[start:end]

        rms = torch.sqrt(
            torch.mean(frame ** 2)
            + 1e-10
        ).item()

        rms_values.append(rms)

    rms_values = np.asarray(
        rms_values,
        dtype=np.float32
    )

    noise_floor = np.percentile(
        rms_values,
        25
    )

    high_level = np.percentile(
        rms_values,
        75
    )

    threshold = noise_floor + 0.18 * (
        high_level - noise_floor
    )

    threshold = max(
        threshold,
        1e-5
    )

    voice = rms_values > threshold

    return voice, threshold


# ============================================================
# CHECK VOICE RATIO FOR 1 SECOND
# ============================================================

def get_voice_ratio(
    voice_frames,
    start_sample,
    end_sample
):

    hop_size = int(
        SAMPLE_RATE * HOP_MS / 1000
    )

    start_frame = int(
        start_sample / hop_size
    )

    end_frame = int(
        (end_sample - 1) / hop_size
    ) + 1

    start_frame = max(
        0,
        start_frame
    )

    end_frame = min(
        len(voice_frames),
        end_frame
    )

    if end_frame <= start_frame:
        return 0.0

    return float(
        np.mean(
            voice_frames[
                start_frame:end_frame
            ]
        )
    )


# ============================================================
# CREATE 1-SECOND ANALYSIS POINTS
# ============================================================

def create_analysis_points(
    waveform,
    voice_frames
):

    duration = waveform.numel() / SAMPLE_RATE

    total_seconds = int(
        duration
    )

    points = []

    print("\nCreating 1-second analysis points...")

    for second in range(total_seconds):

        start = second * SAMPLE_RATE
        end = start + WINDOW_SAMPLES

        if end > waveform.numel():
            break

        ratio = get_voice_ratio(
            voice_frames,
            start,
            end
        )

        if ratio < MIN_VOICE_RATIO:
            continue

        points.append({
            "second": second,
            "voice_ratio": ratio
        })

    print(
        f"Total 1-second points : "
        f"{total_seconds}"
    )

    print(
        f"Usable voice points   : "
        f"{len(points)}"
    )

    return points


# ============================================================
# EXTRACT 5-SECOND CONTEXT
# ============================================================

def get_context_audio(
    waveform,
    second
):

    center = second * SAMPLE_RATE

    half_context = CONTEXT_SAMPLES // 2

    start = center - half_context
    end = start + CONTEXT_SAMPLES

    # Shift window if it goes before beginning
    if start < 0:
        end -= start
        start = 0

    # Shift window if it goes beyond end
    if end > waveform.numel():
        shift = end - waveform.numel()

        start -= shift
        end -= shift

        start = max(
            0,
            start
        )

    audio = waveform[
        start:end
    ]

    # Pad if necessary
    if audio.numel() < CONTEXT_SAMPLES:

        padding = CONTEXT_SAMPLES - audio.numel()

        audio = torch.nn.functional.pad(
            audio,
            (0, padding)
        )

    return audio


# ============================================================
# LOAD ECAPA
# ============================================================

def load_model():

    print("\nLoading ECAPA-TDNN...")

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/ecapa"
    )

    print("ECAPA loaded.")

    return classifier


# ============================================================
# EXTRACT CONTEXT EMBEDDINGS
# ============================================================

def extract_embeddings(
    waveform,
    points,
    classifier
):

    print("\n")
    print("=" * 78)
    print("EXTRACTING 5-SECOND CONTEXT EMBEDDINGS")
    print("=" * 78)

    embeddings = []

    with torch.no_grad():

        for i, point in enumerate(points):

            second = point["second"]

            audio = get_context_audio(
                waveform,
                second
            )

            audio = audio.unsqueeze(0)

            embedding = classifier.encode_batch(
                audio
            )

            embedding = embedding.squeeze()

            embedding = embedding.cpu().numpy()

            norm = np.linalg.norm(
                embedding
            )

            if norm > 0:
                embedding = embedding / norm

            embeddings.append(
                embedding
            )

            print(
                f"[{i + 1:03d}/{len(points):03d}] "
                f"Point={second:5.1f}s "
                f"Context="
                f"{max(0, second - 2.0):5.1f}s-"
                f"{second + 3.0:5.1f}s"
            )

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


# ============================================================
# SIMILARITY MATRIX
# ============================================================

def cosine_similarity_matrix(
    embeddings
):

    normalized = embeddings / (
        np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        ) + 1e-10
    )

    return normalized @ normalized.T


# ============================================================
# SHOW TOP MATCHES
# ============================================================

def show_top_matches(
    points,
    similarity
):

    print("\n")
    print("=" * 78)
    print("GLOBAL SPEAKER SIMILARITY")
    print("=" * 78)

    limit = min(
        25,
        len(points)
    )

    for i in range(limit):

        scores = similarity[i].copy()

        scores[i] = -1

        order = np.argsort(
            scores
        )[::-1]

        print(
            f"\nPoint {points[i]['second']}s"
        )

        for rank, j in enumerate(
            order[:TOP_MATCHES],
            start=1
        ):

            print(
                f"  Match {rank}: "
                f"{points[j]['second']}s "
                f"similarity="
                f"{scores[j]:.4f}"
            )


# ============================================================
# TEST MULTIPLE K
# ============================================================

def speaker_count_test(
    points,
    embeddings
):

    if len(points) < 3:

        print(
            "\nNot enough points."
        )

        return None

    print("\n")
    print("=" * 78)
    print("SPEAKER COUNT TEST")
    print("=" * 78)

    best_k = None
    best_score = -999

    max_k = min(
        10,
        len(points) - 1
    )

    for k in range(
        2,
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

        if len(unique) < 2:
            score = -1
        else:
            score = silhouette_score(
                embeddings,
                labels,
                metric="cosine"
            )

        tiny = np.sum(
            counts <= 1
        )

        adjusted = (
            score -
            0.05 * tiny
        )

        print(
            f"K={k:2d} | "
            f"silhouette={score:.4f} | "
            f"adjusted={adjusted:.4f} | "
            f"groups={counts.tolist()}"
        )

        if adjusted > best_score:

            best_score = adjusted
            best_k = k

    print("\n")
    print("-" * 78)

    print(
        f"Estimated speaker count: "
        f"{best_k}"
    )

    print("-" * 78)

    clustering = AgglomerativeClustering(
        n_clusters=best_k,
        metric="cosine",
        linkage="average"
    )

    labels = clustering.fit_predict(
        embeddings
    )

    for speaker in range(best_k):

        indices = np.where(
            labels == speaker
        )[0]

        print(
            f"\nSpeaker {speaker + 1} "
            f"({len(indices)} points)"
        )

        print(
            "  "
            + ", ".join(
                f"{points[i]['second']}s"
                for i in indices
            )
        )

    return labels


# ============================================================
# PROCESS
# ============================================================

def process_file(
    path,
    classifier
):

    print("\n")
    print("#" * 78)
    print("PROCESSING")
    print("#" * 78)

    print(
        f"\nInput: {path}"
    )

    waveform = load_audio(
        path
    )

    voice_frames, threshold = calculate_vad(
        waveform
    )

    print(
        f"\nVAD threshold: "
        f"{threshold:.6f}"
    )

    if len(voice_frames) > 0:

        print(
            f"Voice frames: "
            f"{voice_frames.sum()}/"
            f"{len(voice_frames)} "
            f"("
            f"{100 * voice_frames.mean():.2f}%"
            f")"
        )

    points = create_analysis_points(
        waveform,
        voice_frames
    )

    if len(points) < 3:

        print(
            "\nNot enough voice points."
        )

        return

    embeddings = extract_embeddings(
        waveform,
        points,
        classifier
    )

    print(
        f"\nEmbedding matrix: "
        f"{embeddings.shape}"
    )

    similarity = cosine_similarity_matrix(
        embeddings
    )

    show_top_matches(
        points,
        similarity
    )

    speaker_count_test(
        points,
        embeddings
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        required=True,
        type=str
    )

    args = parser.parse_args()

    path = select_file(
        args.file
    )

    print("\n")
    print("=" * 78)
    print("1-SECOND POINT + 5-SECOND CONTEXT SPEAKER TEST")
    print("=" * 78)

    print(
        f"\nSelected file: {path}"
    )

    classifier = load_model()

    process_file(
        path,
        classifier
    )

    print("\n")
    print("=" * 78)
    print("DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()