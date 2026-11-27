from pathlib import Path
import json


DIARIZATION_FILE = Path(
    "data/processed/vad/diarization_result.json"
)

OUTPUT_FILE = Path(
    "data/processed/overlap/overlap_regions.json"
)


def detect_overlap(segments):

    overlap_regions = []

    for i in range(len(segments)):

        first = segments[i]

        for j in range(i + 1, len(segments)):

            second = segments[j]

            # Same speaker হলে overlap না
            if first["speaker"] == second["speaker"]:
                continue

            start = max(
                first["start"],
                second["start"]
            )

            end = min(
                first["end"],
                second["end"]
            )

            if end > start:

                overlap_regions.append(
                    {
                        "start": start,
                        "end": end,
                        "duration": end - start,
                        "speakers": [
                            first["speaker"],
                            second["speaker"]
                        ]
                    }
                )

    return overlap_regions


def main():

    print("=" * 60)
    print("              OVERLAP DETECTION")
    print("=" * 60)

    if not DIARIZATION_FILE.exists():
        raise FileNotFoundError(
            f"Diarization file not found: "
            f"{DIARIZATION_FILE}"
        )

    with open(
        DIARIZATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    segments = data["segments"]

    overlap_regions = detect_overlap(
        segments
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "audio": data["audio"],
        "overlap_count": len(overlap_regions),
        "overlap_regions": overlap_regions
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print()
    print(
        f"Overlap regions found: "
        f"{len(overlap_regions)}"
    )

    print()

    for index, region in enumerate(
        overlap_regions,
        start=1
    ):

        print(
            f"{index:02d}. "
            f"{region['start']:.3f}s → "
            f"{region['end']:.3f}s "
            f"({region['duration']:.3f}s) "
            f"{region['speakers']}"
        )

    print()
    print("=" * 60)
    print("OVERLAP RESULT SAVED")
    print("=" * 60)
    print(
        f"File: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()