from pathlib import Path
import json
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# PATHS
# ============================================================

EMBEDDINGS_DIR = Path(
    "data/processed/embeddings"
)

CLUSTERS_FILE = Path(
    "data/processed/clusters/speaker_clusters.json"
)

SEGMENTS_DIR = Path(
    "data/processed/segments"
)

SEPARATED_DIR = Path(
    "data/processed/overlap/separated"
)

OUTPUT_DIR = Path(
    "data/processed/overlap/matching"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "overlap_speaker_matching.json"
)

MODEL_SOURCE = (
    "speechbrain/spkrec-ecapa-voxceleb"
)

MODEL_DIR = Path(
    "models/speaker_encoder/ecapa"
)

SAMPLE_RATE = 16000


# ============================================================
# CREATE DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD AUDIO USING FFMPEG
# ============================================================

def load_audio_with_ffmpeg(
    audio_path
):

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

    audio = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if len(audio) == 0:

        raise ValueError(
            f"Audio is empty: {audio_path}"
        )

    waveform = torch.from_numpy(
        audio
    )

    return waveform.unsqueeze(0)


# ============================================================
# LOAD CLUSTER INFORMATION
# ============================================================

def load_cluster_information():

    if not CLUSTERS_FILE.exists():

        raise FileNotFoundError(
            f"Cluster file not found: "
            f"{CLUSTERS_FILE}"
        )

    with open(
        CLUSTERS_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    speaker_segments = {
        "speaker_1": [],
        "speaker_2": [],
    }

    for segment_name, information in (
        data.items()
    ):

        speaker = information.get(
            "speaker"
        )

        if speaker == "speaker_1":

            speaker_segments[
                "speaker_1"
            ].append(segment_name)

        elif speaker == "speaker_2":

            speaker_segments[
                "speaker_2"
            ].append(segment_name)

    return speaker_segments


# ============================================================
# LOAD ECAPA MODEL
# ============================================================

def load_encoder():

    print("-" * 60)

    print(
        "Loading ECAPA-TDNN model..."
    )

    print(
        "Device: CPU"
    )

    encoder = (
        EncoderClassifier.from_hparams(
            source=MODEL_SOURCE,
            savedir=str(MODEL_DIR),
            run_opts={
                "device": "cpu"
            },
        )
    )

    print(
        "ECAPA model loaded successfully."
    )

    return encoder


# ============================================================
# GET ECAPA EMBEDDING
# ============================================================

def get_embedding(
    encoder,
    audio_path,
):

    waveform = (
        load_audio_with_ffmpeg(
            audio_path
        )
    )

    with torch.no_grad():

        embedding = (
            encoder.encode_batch(
                waveform
            )
        )

    embedding = embedding.squeeze()

    embedding = F.normalize(
        embedding,
        p=2,
        dim=0,
    )

    return embedding


# ============================================================
# BUILD SPEAKER REFERENCE CENTROIDS
# ============================================================

def build_speaker_centroids(
    encoder,
    speaker_segments,
):

    centroids = {}

    for (
        speaker_name,
        segments
    ) in speaker_segments.items():

        print("-" * 60)

        print(
            f"Building reference for "
            f"{speaker_name}"
        )

        embeddings = []

        for segment_name in segments:

            segment_path = (
                SEGMENTS_DIR
                / f"{segment_name}.wav"
            )

            if not segment_path.exists():

                print(
                    f"WARNING: Missing segment: "
                    f"{segment_path}"
                )

                continue

            try:

                embedding = (
                    get_embedding(
                        encoder,
                        segment_path,
                    )
                )

                embeddings.append(
                    embedding
                )

                print(
                    f"  Added: "
                    f"{segment_path.name}"
                )

            except Exception as error:

                print(
                    f"  ERROR: "
                    f"{segment_path.name}"
                )

                print(
                    f"  {error}"
                )

        if not embeddings:

            raise RuntimeError(
                f"No reference embeddings "
                f"found for {speaker_name}"
            )

        stacked = torch.stack(
            embeddings
        )

        centroid = stacked.mean(
            dim=0
        )

        centroid = F.normalize(
            centroid,
            p=2,
            dim=0,
        )

        centroids[
            speaker_name
        ] = centroid

        print(
            f"Reference embeddings: "
            f"{len(embeddings)}"
        )

    return centroids


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    embedding_1,
    embedding_2,
):

    return float(
        torch.dot(
            embedding_1,
            embedding_2,
        )
    )


# ============================================================
# MATCH OVERLAP
# ============================================================

def match_overlap(
    encoder,
    centroids,
    overlap_number,
):

    source_embeddings = {}

    # --------------------------------------------------------
    # Get Source 1 and Source 2 embeddings
    # --------------------------------------------------------

    for source_number in [1, 2]:

        source_file = (
            SEPARATED_DIR
            / (
                f"overlap_{overlap_number:03d}"
                f"_speaker_{source_number}.wav"
            )
        )

        if not source_file.exists():

            print(
                f"WARNING: Missing source: "
                f"{source_file}"
            )

            continue

        print(
            f"Processing: "
            f"{source_file.name}"
        )

        embedding = get_embedding(
            encoder,
            source_file,
        )

        source_embeddings[
            source_number
        ] = {
            "file": source_file,
            "embedding": embedding,
        }

    if len(source_embeddings) != 2:

        print(
            "WARNING: Two separated sources "
            "are required."
        )

        return []

    # --------------------------------------------------------
    # Source embeddings
    # --------------------------------------------------------

    source_1 = (
        source_embeddings[1][
            "embedding"
        ]
    )

    source_2 = (
        source_embeddings[2][
            "embedding"
        ]
    )

    # --------------------------------------------------------
    # Similarities
    # --------------------------------------------------------

    source_1_to_speaker_1 = (
        cosine_similarity(
            source_1,
            centroids["speaker_1"],
        )
    )

    source_1_to_speaker_2 = (
        cosine_similarity(
            source_1,
            centroids["speaker_2"],
        )
    )

    source_2_to_speaker_1 = (
        cosine_similarity(
            source_2,
            centroids["speaker_1"],
        )
    )

    source_2_to_speaker_2 = (
        cosine_similarity(
            source_2,
            centroids["speaker_2"],
        )
    )

    # --------------------------------------------------------
    # OPTION A
    #
    # Source 1 -> Speaker 1
    # Source 2 -> Speaker 2
    # --------------------------------------------------------

    option_a = (
        source_1_to_speaker_1
        +
        source_2_to_speaker_2
    )

    # --------------------------------------------------------
    # OPTION B
    #
    # Source 1 -> Speaker 2
    # Source 2 -> Speaker 1
    # --------------------------------------------------------

    option_b = (
        source_1_to_speaker_2
        +
        source_2_to_speaker_1
    )

    # --------------------------------------------------------
    # SELECT ONE-TO-ONE MATCH
    # --------------------------------------------------------

    if option_a >= option_b:

        source_1_match = (
            "speaker_1"
        )

        source_2_match = (
            "speaker_2"
        )

        selected_option = "A"

        total_score = option_a

    else:

        source_1_match = (
            "speaker_2"
        )

        source_2_match = (
            "speaker_1"
        )

        selected_option = "B"

        total_score = option_b

    # --------------------------------------------------------
    # PRINT SIMILARITY MATRIX
    # --------------------------------------------------------

    print()

    print(
        "Similarity matrix:"
    )

    print(
        f"  Source 1 -> Speaker 1: "
        f"{source_1_to_speaker_1:.4f}"
    )

    print(
        f"  Source 1 -> Speaker 2: "
        f"{source_1_to_speaker_2:.4f}"
    )

    print(
        f"  Source 2 -> Speaker 1: "
        f"{source_2_to_speaker_1:.4f}"
    )

    print(
        f"  Source 2 -> Speaker 2: "
        f"{source_2_to_speaker_2:.4f}"
    )

    print()

    print(
        f"Option A total: "
        f"{option_a:.4f}"
    )

    print(
        f"Option B total: "
        f"{option_b:.4f}"
    )

    print()

    print(
        f"Selected option: "
        f"{selected_option}"
    )

    print(
        f"Source 1 -> "
        f"{source_1_match}"
    )

    print(
        f"Source 2 -> "
        f"{source_2_match}"
    )

    print(
        f"Total matching score: "
        f"{total_score:.4f}"
    )

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    results = [

        {
            "source": "source_1",
            "file": (
                source_embeddings[1][
                    "file"
                ].name
            ),
            "speaker_1_similarity": round(
                source_1_to_speaker_1,
                4,
            ),
            "speaker_2_similarity": round(
                source_1_to_speaker_2,
                4,
            ),
            "matched_speaker": (
                source_1_match
            ),
        },

        {
            "source": "source_2",
            "file": (
                source_embeddings[2][
                    "file"
                ].name
            ),
            "speaker_1_similarity": round(
                source_2_to_speaker_1,
                4,
            ),
            "speaker_2_similarity": round(
                source_2_to_speaker_2,
                4,
            ),
            "matched_speaker": (
                source_2_match
            ),
        },
    ]

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "          OVERLAP SPEAKER MATCHING"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Load cluster information
    # --------------------------------------------------------

    print(
        "Loading cluster information..."
    )

    speaker_segments = (
        load_cluster_information()
    )

    print(
        f"Speaker 1 reference segments: "
        f"{len(speaker_segments['speaker_1'])}"
    )

    print(
        f"Speaker 2 reference segments: "
        f"{len(speaker_segments['speaker_2'])}"
    )

    # --------------------------------------------------------
    # Load ECAPA
    # --------------------------------------------------------

    encoder = load_encoder()

    # --------------------------------------------------------
    # Build references
    # --------------------------------------------------------

    print("-" * 60)

    print(
        "Creating speaker reference embeddings..."
    )

    centroids = (
        build_speaker_centroids(
            encoder,
            speaker_segments,
        )
    )

    print("-" * 60)

    print(
        "Speaker reference profiles ready."
    )

    # --------------------------------------------------------
    # Find separated files
    # --------------------------------------------------------

    overlap_files = sorted(
        SEPARATED_DIR.glob(
            "overlap_*_speaker_*.wav"
        )
    )

    if not overlap_files:

        raise FileNotFoundError(
            "No separated overlap files found."
        )

    overlap_numbers = sorted(
        {
            int(
                file.stem.split("_")[1]
            )
            for file in overlap_files
        }
    )

    print(
        f"Overlap clips found: "
        f"{len(overlap_numbers)}"
    )

    # --------------------------------------------------------
    # Match overlaps
    # --------------------------------------------------------

    all_results = {}

    for overlap_number in (
        overlap_numbers
    ):

        print("-" * 60)

        print(
            f"Processing overlap_"
            f"{overlap_number:03d}"
        )

        matches = match_overlap(
            encoder,
            centroids,
            overlap_number,
        )

        all_results[
            f"overlap_{overlap_number:03d}"
        ] = {
            "sources": matches
        }

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("-" * 60)

    print(
        "MATCHING SUMMARY"
    )

    for (
        overlap_name,
        data
    ) in all_results.items():

        print(
            overlap_name
        )

        for source in (
            data["sources"]
        ):

            print(
                f"  "
                f"{source['source']} "
                f"-> "
                f"{source['matched_speaker']}"
            )

    print("-" * 60)

    print(
        "Matching results saved:"
    )

    print(
        OUTPUT_FILE
    )

    print("=" * 60)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()