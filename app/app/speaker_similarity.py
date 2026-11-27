from pathlib import Path
import json

import torch
import torch.nn.functional as F


EMBEDDINGS_DIR = Path("data/processed/embeddings")
RESULTS_DIR = Path("data/processed/similarity")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_embeddings():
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
            weights_only=True,
        )

        embedding = embedding.float().flatten()

        embeddings.append(embedding)

    return files, embeddings


def calculate_similarity(embedding_a, embedding_b):
    return F.cosine_similarity(
        embedding_a.unsqueeze(0),
        embedding_b.unsqueeze(0),
    ).item()


def main():

    print("=" * 55)
    print("             SPEAKER SIMILARITY")
    print("=" * 55)

    files, embeddings = load_embeddings()

    print(f"Embeddings found: {len(files)}")
    print()

    # --------------------------------------------------------
    # Calculate pairwise similarity
    # --------------------------------------------------------

    matrix = []

    for i in range(len(embeddings)):

        row = []

        for j in range(len(embeddings)):

            similarity = calculate_similarity(
                embeddings[i],
                embeddings[j],
            )

            row.append(similarity)

        matrix.append(row)

    # --------------------------------------------------------
    # Print similarity matrix
    # --------------------------------------------------------

    print("COSINE SIMILARITY MATRIX")
    print()

    header = "             "

    for file in files:
        number = file.stem.replace(
            "segment_",
            "",
        )

        header += f"S{number:>7}"

    print(header)

    for i, file in enumerate(files):

        number = file.stem.replace(
            "segment_",
            "",
        )

        line = f"S{number:>5}      "

        for similarity in matrix[i]:

            line += f"{similarity:7.3f}"

        print(line)

    # --------------------------------------------------------
    # Find strongest matches
    # --------------------------------------------------------

    print()
    print("-" * 55)
    print("STRONGEST DIFFERENT-SEGMENT MATCHES")
    print("-" * 55)

    pairs = []

    for i in range(len(files)):

        for j in range(i + 1, len(files)):

            similarity = matrix[i][j]

            pairs.append(
                (
                    similarity,
                    files[i].name,
                    files[j].name,
                )
            )

    pairs.sort(
        reverse=True
    )

    for similarity, file_a, file_b in pairs:

        print(
            f"{file_a} <-> {file_b}"
            f"    similarity = {similarity:.4f}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    result = {
        "segments": [
            file.name
            for file in files
        ],
        "similarity_matrix": matrix,
        "strongest_matches": [
            {
                "segment_a": file_a,
                "segment_b": file_b,
                "similarity": similarity,
            }
            for similarity, file_a, file_b in pairs
        ],
    }

    output_file = (
        RESULTS_DIR /
        "speaker_similarity.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
        )

    print()
    print("-" * 55)
    print(
        f"Results saved to: {output_file}"
    )
    print("=" * 55)


if __name__ == "__main__":
    main()