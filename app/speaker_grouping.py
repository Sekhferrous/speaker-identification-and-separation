from pathlib import Path
import json

import torch
import torch.nn.functional as F


EMBEDDINGS_DIR = Path("data/processed/embeddings")
OUTPUT_DIR = Path("data/processed/speaker_groups")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Similarity threshold.
# Pairs above this value are considered possible same-speaker pairs.
SIMILARITY_THRESHOLD = 0.45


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


def similarity(a, b):

    return F.cosine_similarity(
        a.unsqueeze(0),
        b.unsqueeze(0),
    ).item()


def build_groups(files, embeddings):

    number_of_segments = len(files)

    # Initially every segment is its own group.
    groups = [
        {index}
        for index in range(number_of_segments)
    ]

    # Compare every pair.
    for i in range(number_of_segments):

        for j in range(i + 1, number_of_segments):

            score = similarity(
                embeddings[i],
                embeddings[j],
            )

            if score >= SIMILARITY_THRESHOLD:

                group_i = None
                group_j = None

                for group in groups:

                    if i in group:
                        group_i = group

                    if j in group:
                        group_j = group

                if group_i is not group_j:

                    group_i.update(group_j)
                    groups.remove(group_j)

    return groups


def main():

    print("=" * 60)
    print("              SPEAKER GROUPING")
    print("=" * 60)

    files, embeddings = load_embeddings()

    print(
        f"Embeddings found: {len(files)}"
    )

    print(
        f"Similarity threshold: "
        f"{SIMILARITY_THRESHOLD}"
    )

    print()

    groups = build_groups(
        files,
        embeddings,
    )

    print(
        f"Speaker groups found: {len(groups)}"
    )

    print()

    result = {}

    for speaker_number, group in enumerate(
        groups,
        start=1,
    ):

        speaker_name = (
            f"speaker_{speaker_number}"
        )

        print(
            f"{speaker_name}:"
        )

        segments = []

        for index in sorted(group):

            segment_name = files[index].name

            segments.append(
                segment_name
            )

            print(
                f"    {segment_name}"
            )

        print()

        result[speaker_name] = {
            "segments": segments,
            "number_of_segments": len(
                segments
            ),
        }

    output_file = (
        OUTPUT_DIR /
        "speaker_groups.json"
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

    print("-" * 60)

    print(
        f"Results saved to:"
    )

    print(output_file)

    print("=" * 60)


if __name__ == "__main__":
    main()
