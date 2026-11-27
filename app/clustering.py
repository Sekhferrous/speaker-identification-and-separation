from pathlib import Path
import json

import numpy as np
import torch
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import normalize

from app.config import EMBEDDINGS_DIR


CLUSTERS_DIR = Path("data/processed/clusters")
CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)


def load_embeddings():
    """Load all ECAPA-TDNN embeddings."""

    files = sorted(
        EMBEDDINGS_DIR.glob("segment_*.pt")
    )

    if not files:
        raise FileNotFoundError(
            f"No embeddings found in: {EMBEDDINGS_DIR}"
        )

    embeddings = []

    for file in files:
        embedding = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        )

        embeddings.append(
            embedding.numpy()
        )

    return files, embeddings


def cluster_embeddings(
    embeddings,
    min_cluster_size=2
):
    """Run HDBSCAN on speaker embeddings."""

    if len(embeddings) == 0:
        return np.array([], dtype=int)

    vectors = normalize(
        np.asarray(
            embeddings,
            dtype=np.float32
        )
    )

    if len(vectors) < min_cluster_size:
        return np.zeros(
            len(vectors),
            dtype=int
        )

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    return clusterer.fit_predict(vectors)


def count_clusters(labels):
    """Count actual speaker clusters."""

    return len({
        int(label)
        for label in labels
        if int(label) != -1
    })


def save_cluster_results(files, labels):
    """Save HDBSCAN results to JSON files."""

    speaker_clusters = {}

    for file, label in zip(files, labels):

        label = int(label)

        if label == -1:
            speaker = "noise"
        else:
            speaker = f"speaker_{label + 1}"

        speaker_clusters[file.stem] = {
            "segment": file.name,
            "cluster": label,
            "speaker": speaker
        }

    cluster_file = (
        CLUSTERS_DIR /
        "speaker_clusters.json"
    )

    with open(
        cluster_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            speaker_clusters,
            f,
            indent=4
        )

    number_of_speakers = count_clusters(labels)

    summary = {
        "number_of_speakers": number_of_speakers,
        "total_segments": len(files),
        "noise_segments": int(
            np.sum(labels == -1)
        )
    }

    summary_file = (
        CLUSTERS_DIR /
        "cluster_summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            indent=4
        )

    return cluster_file, summary_file


def main():

    print("=" * 40)
    print("       SPEAKER CLUSTERING")
    print("=" * 40)

    print("Loading ECAPA embeddings...")

    files, embeddings = load_embeddings()

    print(
        f"Embeddings found: {len(files)}"
    )

    print("Running HDBSCAN...")

    labels = cluster_embeddings(
        embeddings,
        min_cluster_size=2
    )

    number_of_speakers = count_clusters(
        labels
    )

    print("-" * 40)

    for file, label in zip(
        files,
        labels
    ):

        if label == -1:
            speaker = "NOISE"
        else:
            speaker = (
                f"Speaker {int(label) + 1}"
            )

        print(
            f"{file.name} -> {speaker}"
        )

    print("-" * 40)

    print(
        f"Number of speakers: "
        f"{number_of_speakers}"
    )

    cluster_file, summary_file = (
        save_cluster_results(
            files,
            labels
        )
    )

    print("-" * 40)

    print(
        f"Cluster results saved:"
    )

    print(cluster_file)

    print(
        f"Cluster summary saved:"
    )

    print(summary_file)

    print("=" * 40)


if __name__ == "__main__":
    main()