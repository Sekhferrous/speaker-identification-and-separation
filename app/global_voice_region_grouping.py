from pathlib import Path
import csv
import json
import subprocess

import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


# ============================================================
# SETTINGS
# ============================================================

# CHANGE ONLY THIS FILE WHEN TESTING ANOTHER AUDIO
INPUT_FILE = Path(
    r".\data\raw\WhatsApp Audio 2026-10-06 at 3.04.25 PM.mp3"
)

SAMPLE_RATE = 16000

FRAME_MS = 20
HOP_MS = 10

# Multiple context lengths.
WINDOW_LENGTHS = [
    2.0,
    3.0,
    4.0,
]

WINDOW_HOP = 1.0

MIN_VOICE_RATIO = 0.45

MIN_SPEAKERS = 2
MAX_SPEAKERS = 10

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_DIR = "models/speaker_encoder"

OUTPUT_DIR = Path(
    r".\data\processed\improved_global_grouping"
)


# ============================================================
# AUDIO
# ============================================================

def load_audio(audio_path):

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    return np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()


# ============================================================
# 20 ms VOICE DETECTION
# ============================================================

def detect_voice_frames(audio):

    frame_samples = int(
        SAMPLE_RATE * FRAME_MS / 1000
    )

    hop_samples = int(
        SAMPLE_RATE * HOP_MS / 1000
    )

    frames = []

    position = 0

    while position + frame_samples <= len(audio):

        frame = audio[
            position:
            position + frame_samples
        ]

        rms = float(
            np.sqrt(
                np.mean(frame * frame)
            )
        )

        peak = float(
            np.max(np.abs(frame))
        )

        voice = (
            rms >= 0.008
            or peak >= 0.05
        )

        frames.append(
            {
                "start": position / SAMPLE_RATE,
                "end": (
                    position + frame_samples
                ) / SAMPLE_RATE,
                "voice": voice,
            }
        )

        position += hop_samples

    return frames


# ============================================================
# BUILD WINDOWS
# ============================================================

def build_windows(
    frames,
    duration,
    window_length,
):

    windows = []

    start = 0.0

    while start < duration:

        end = min(
            start + window_length,
            duration,
        )

        if end - start < 1.5:
            break

        selected = [
            frame
            for frame in frames
            if (
                frame["start"] < end
                and frame["end"] > start
            )
        ]

        if not selected:
            start += WINDOW_HOP
            continue

        voice_count = sum(
            frame["voice"]
            for frame in selected
        )

        voice_ratio = (
            voice_count / len(selected)
        )

        if voice_ratio >= MIN_VOICE_RATIO:

            windows.append(
                {
                    "start": start,
                    "end": end,
                    "length": window_length,
                    "voice_ratio": voice_ratio,
                }
            )

        start += WINDOW_HOP

    return windows


# ============================================================
# EMBEDDINGS
# ============================================================

def create_embeddings(
    model,
    audio,
    windows,
):

    embeddings = []

    for index, window in enumerate(
        windows,
        1,
    ):

        start_sample = int(
            window["start"]
            * SAMPLE_RATE
        )

        end_sample = int(
            window["end"]
            * SAMPLE_RATE
        )

        segment = audio[
            start_sample:end_sample
        ]

        waveform = torch.from_numpy(
            segment
        ).float().unsqueeze(0)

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

        norm = np.linalg.norm(
            embedding
        )

        if norm > 0:
            embedding /= norm

        embeddings.append(
            embedding
        )

        print(
            f"  [{index:03d}/{len(windows):03d}] "
            f"{window['start']:.2f}s -> "
            f"{window['end']:.2f}s "
            f"({window['length']:.1f}s) "
            f"voice={window['voice_ratio']:.2f}"
        )

    return np.asarray(
        embeddings,
        dtype=np.float32,
    )


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity_matrix(
    embeddings,
):

    matrix = (
        embeddings
        @ embeddings.T
    )

    return matrix


# ============================================================
# CLUSTERING
# ============================================================

def evaluate_clustering(
    embeddings,
):

    total = len(embeddings)

    if total < 5:

        raise RuntimeError(
            "Too few analysis windows."
        )

    max_k = min(
        MAX_SPEAKERS,
        total - 1,
    )

    results = []

    print()
    print(
        "========================================"
    )
    print(
        "       CLUSTER STABILITY TEST"
    )
    print(
        "========================================"
    )

    for k in range(
        MIN_SPEAKERS,
        max_k + 1,
    ):

        clustering = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average",
        )

        labels = clustering.fit_predict(
            embeddings
        )

        unique = np.unique(
            labels
        )

        if len(unique) < 2:
            continue

        silhouette = silhouette_score(
            embeddings,
            labels,
            metric="cosine",
        )

        sizes = [
            int(
                np.sum(labels == label)
            )
            for label in unique
        ]

        # Average similarity inside clusters.
        intra_scores = []

        for label in unique:

            indices = np.where(
                labels == label
            )[0]

            if len(indices) >= 2:

                cluster_vectors = (
                    embeddings[indices]
                )

                similarities = (
                    cluster_vectors
                    @ cluster_vectors.T
                )

                mask = ~np.eye(
                    len(indices),
                    dtype=bool,
                )

                values = similarities[
                    mask
                ]

                if len(values):

                    intra_scores.append(
                        float(
                            np.mean(values)
                        )
                    )

        if intra_scores:

            intra_similarity = float(
                np.mean(intra_scores)
            )

        else:

            intra_similarity = 0.0

        # Penalize clusters with only one window.
        singleton_count = sum(
            1
            for size in sizes
            if size == 1
        )

        singleton_penalty = (
            singleton_count / k
        )

        # Composite score.
        #
        # Silhouette alone tends to prefer
        # unnecessarily high speaker counts.
        #
        score = (
            0.50 * silhouette
            + 0.50 * intra_similarity
            - 0.12 * singleton_penalty
        )

        result = {
            "k": k,
            "silhouette": float(
                silhouette
            ),
            "intra_similarity": float(
                intra_similarity
            ),
            "sizes": sizes,
            "singleton_count": singleton_count,
            "composite": float(score),
            "labels": labels,
        }

        results.append(result)

        print(
            f"{k:2d} speakers | "
            f"silhouette={silhouette:.4f} | "
            f"intra={intra_similarity:.4f} | "
            f"singletons={singleton_count} | "
            f"score={score:.4f} | "
            f"sizes={sizes}"
        )

    # --------------------------------------------------------
    # Find highest composite score.
    # --------------------------------------------------------

    best = max(
        results,
        key=lambda x: x["composite"],
    )

    # --------------------------------------------------------
    # Stability rule:
    #
    # If a smaller k is within 90% of the best score,
    # prefer the smaller k.
    # --------------------------------------------------------

    threshold = (
        best["composite"] * 0.90
    )

    stable_candidates = [
        result
        for result in results
        if result["composite"]
        >= threshold
    ]

    selected = min(
        stable_candidates,
        key=lambda x: x["k"],
    )

    print()
    print(
        f"Best composite k: "
        f"{best['k']}"
    )

    print(
        f"Selected stable k: "
        f"{selected['k']}"
    )

    return selected, results


# ============================================================
# CROSS-WINDOW CONSISTENCY
# ============================================================

def calculate_temporal_consistency(
    windows,
    labels,
):

    if len(labels) < 2:
        return 0.0

    same = 0
    total = 0

    order = sorted(
        range(len(windows)),
        key=lambda i: windows[i]["start"],
    )

    for a, b in zip(
        order,
        order[1:],
    ):

        # Only compare nearby windows.
        distance = (
            windows[b]["start"]
            - windows[a]["start"]
        )

        if distance <= 2.0:

            total += 1

            if labels[a] == labels[b]:

                same += 1

    if total == 0:
        return 0.0

    return same / total


# ============================================================
# SAVE
# ============================================================

def save_outputs(
    all_windows,
    selected_labels,
    model_results,
    frame_count,
    voice_frame_count,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Window report
    # --------------------------------------------------------

    window_file = (
        OUTPUT_DIR
        / "speaker_windows.csv"
    )

    with window_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "window_id",
                "start_ms",
                "end_ms",
                "duration_sec",
                "voice_ratio",
                "speaker",
            ]
        )

        for index, (
            window,
            label,
        ) in enumerate(
            zip(
                all_windows,
                selected_labels,
            ),
            1,
        ):

            writer.writerow(
                [
                    index,
                    round(
                        window["start"]
                        * 1000,
                        2,
                    ),
                    round(
                        window["end"]
                        * 1000,
                        2,
                    ),
                    round(
                        window["length"],
                        3,
                    ),
                    round(
                        window["voice_ratio"],
                        4,
                    ),
                    f"SPEAKER_{int(label) + 1:02d}",
                ]
            )

    # --------------------------------------------------------
    # Speaker ranges
    # --------------------------------------------------------

    speaker_ranges = {}

    for index, (
        window,
        label,
    ) in enumerate(
        zip(
            all_windows,
            selected_labels,
        )
    ):

        speaker = (
            f"SPEAKER_{int(label) + 1:02d}"
        )

        speaker_ranges.setdefault(
            speaker,
            [],
        ).append(
            {
                "start_ms": round(
                    window["start"]
                    * 1000,
                    2,
                ),
                "end_ms": round(
                    window["end"]
                    * 1000,
                    2,
                ),
            }
        )

    summary_file = (
        OUTPUT_DIR
        / "speaker_summary.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "estimated_speakers": int(
                    len(
                        np.unique(
                            selected_labels
                        )
                    )
                ),
                "speaker_ranges": speaker_ranges,
                "frame_count": frame_count,
                "voice_frame_count": (
                    voice_frame_count
                ),
            },
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Cluster report
    # --------------------------------------------------------

    cluster_file = (
        OUTPUT_DIR
        / "cluster_evaluation.csv"
    )

    with cluster_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "speakers",
                "silhouette",
                "intra_similarity",
                "singletons",
                "composite_score",
                "cluster_sizes",
            ]
        )

        for result in model_results:

            writer.writerow(
                [
                    result["k"],
                    round(
                        result["silhouette"],
                        5,
                    ),
                    round(
                        result[
                            "intra_similarity"
                        ],
                        5,
                    ),
                    result[
                        "singleton_count"
                    ],
                    round(
                        result["composite"],
                        5,
                    ),
                    str(
                        result["sizes"]
                    ),
                ]
            )

    return (
        window_file,
        summary_file,
        cluster_file,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "       IMPROVED GLOBAL SPEAKER GROUPING"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Input: {INPUT_FILE}"
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Audio not found: {INPUT_FILE}"
        )

    print()
    print(
        "Loading audio..."
    )

    audio = load_audio(
        INPUT_FILE
    )

    duration = (
        len(audio)
        / SAMPLE_RATE
    )

    print(
        f"Duration: "
        f"{duration:.3f} seconds"
    )

    # --------------------------------------------------------
    # 20 ms frames
    # --------------------------------------------------------

    print()
    print(
        "Running 20 ms voice analysis..."
    )

    frames = detect_voice_frames(
        audio
    )

    voice_frame_count = sum(
        frame["voice"]
        for frame in frames
    )

    print(
        f"20 ms frames: "
        f"{len(frames)}"
    )

    print(
        f"Voice frames: "
        f"{voice_frame_count}"
    )

    print(
        f"Voice activity: "
        f"{voice_frame_count / len(frames) * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Load ECAPA
    # --------------------------------------------------------

    print()
    print(
        "========================================"
    )

    print(
        "       LOADING ECAPA-TDNN"
    )

    print(
        "========================================"
    )

    model = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        savedir=MODEL_DIR,
        run_opts={
            "device": "cpu"
        },
    )

    print(
        "ECAPA model loaded."
    )

    # --------------------------------------------------------
    # Multiple window lengths
    # --------------------------------------------------------

    all_results = []

    for window_length in WINDOW_LENGTHS:

        print()
        print(
            "=" * 70
        )

        print(
            f"ANALYSIS WINDOW: "
            f"{window_length:.1f} seconds"
        )

        print(
            "=" * 70
        )

        windows = build_windows(
            frames,
            duration,
            window_length,
        )

        print(
            f"Usable windows: "
            f"{len(windows)}"
        )

        if len(windows) < 5:

            print(
                "Too few windows. Skipping."
            )

            continue

        embeddings = create_embeddings(
            model,
            audio,
            windows,
        )

        selected, cluster_results = (
            evaluate_clustering(
                embeddings
            )
        )

        consistency = (
            calculate_temporal_consistency(
                windows,
                selected["labels"],
            )
        )

        print(
            f"Temporal consistency: "
            f"{consistency:.4f}"
        )

        all_results.append(
            {
                "length": window_length,
                "windows": windows,
                "embeddings": embeddings,
                "selected": selected,
                "cluster_results": (
                    cluster_results
                ),
                "consistency": consistency,
            }
        )

    if not all_results:

        raise RuntimeError(
            "No usable analysis results."
        )

    # --------------------------------------------------------
    # Cross-length voting
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "       CROSS-LENGTH SPEAKER ESTIMATE"
    )

    print(
        "=" * 70
    )

    for result in all_results:

        selected = result["selected"]

        print(
            f"{result['length']:.1f}s -> "
            f"{selected['k']} speakers | "
            f"score={selected['composite']:.4f} | "
            f"consistency="
            f"{result['consistency']:.4f}"
        )

    # --------------------------------------------------------
    # Weighted voting.
    #
    # Shorter and longer windows must agree.
    # We prefer estimates appearing across
    # multiple context lengths.
    # --------------------------------------------------------

    vote_scores = {}

    for result in all_results:

        k = result["selected"]["k"]

        quality = (
            result["selected"]["composite"]
            * (
                0.5
                + 0.5
                * result["consistency"]
            )
        )

        vote_scores[k] = (
            vote_scores.get(k, 0.0)
            + quality
        )

    selected_k = max(
        vote_scores,
        key=vote_scores.get,
    )

    print()

    print(
        "Cross-length vote scores:"
    )

    for k in sorted(
        vote_scores
    ):

        print(
            f"  {k} speakers -> "
            f"{vote_scores[k]:.4f}"
        )

    print()

    print(
        f"FINAL ESTIMATE: "
        f"{selected_k} speakers"
    )

    # --------------------------------------------------------
    # Choose the result closest to final estimate.
    # --------------------------------------------------------

    matching = [
        result
        for result in all_results
        if result["selected"]["k"]
        == selected_k
    ]

    if matching:

        chosen = max(
            matching,
            key=lambda x: (
                x["consistency"],
                x["selected"]["composite"],
            ),
        )

    else:

        chosen = max(
            all_results,
            key=lambda x: (
                x["consistency"],
                x["selected"]["composite"],
            ),
        )

    final_windows = chosen[
        "windows"
    ]

    final_labels = chosen[
        "selected"
    ]["labels"]

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    (
        window_file,
        summary_file,
        cluster_file,
    ) = save_outputs(
        final_windows,
        final_labels,
        chosen["cluster_results"],
        len(frames),
        voice_frame_count,
    )

    print()
    print(
        "=" * 70
    )

    print(
        "                 FINAL RESULT"
    )

    print(
        "=" * 70
    )

    print()

    print(
        f"Estimated speakers: "
        f"{selected_k}"
    )

    print(
        f"Selected context: "
        f"{chosen['length']:.1f} seconds"
    )

    print()

    unique_labels = sorted(
        set(
            int(x)
            for x in final_labels
        )
    )

    for label in unique_labels:

        count = int(
            np.sum(
                final_labels == label
            )
        )

        print(
            f"SPEAKER_{label + 1:02d}: "
            f"{count} windows"
        )

    print()
    print(
        "Window report:"
    )

    print(
        window_file
    )

    print()
    print(
        "Speaker summary:"
    )

    print(
        summary_file
    )

    print()
    print(
        "Cluster evaluation:"
    )

    print(
        cluster_file
    )

    print()
    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()