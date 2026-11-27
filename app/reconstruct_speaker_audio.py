from pathlib import Path
import json
import subprocess


SEGMENTS_DIR = Path("data/processed/segments")
GROUPS_FILE = Path(
    "data/processed/speaker_groups/speaker_groups.json"
)
OUTPUT_DIR = Path(
    "data/processed/speaker_groups/audio"
)


def create_speaker_audio(speaker_name, segment_names):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    concat_file = (
        OUTPUT_DIR /
        f"{speaker_name}_concat.txt"
    )

    output_file = (
        OUTPUT_DIR /
        f"{speaker_name}.wav"
    )

    # Create FFmpeg concat list
    with open(
        concat_file,
        "w",
        encoding="utf-8",
    ) as file:

        for segment_name in segment_names:

            segment_path = (
                SEGMENTS_DIR /
                segment_name.replace(
                    ".pt",
                    ".wav",
                )
            )

            if not segment_path.exists():
                raise FileNotFoundError(
                    f"Segment not found: {segment_path}"
                )

            # FFmpeg concat format
            file.write(
                f"file '{segment_path.resolve()}'\n"
            )

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    subprocess.run(
        command,
        check=True,
    )

    concat_file.unlink()

    return output_file


def main():

    print("=" * 60)
    print("        RECONSTRUCT SPEAKER AUDIO")
    print("=" * 60)

    if not GROUPS_FILE.exists():
        raise FileNotFoundError(
            f"Speaker groups not found: {GROUPS_FILE}"
        )

    with open(
        GROUPS_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        groups = json.load(file)

    print(
        f"Speaker groups found: {len(groups)}"
    )

    print()

    created_files = []

    for speaker_name, info in groups.items():

        segments = info["segments"]

        print(
            f"{speaker_name}: "
            f"{len(segments)} segments"
        )

        output_file = create_speaker_audio(
            speaker_name,
            segments,
        )

        created_files.append(output_file)

        print(
            f"    Created: {output_file}"
        )

    print()
    print("-" * 60)
    print("AUDIO CREATION COMPLETE")
    print("-" * 60)

    for file in created_files:
        print(file)

    print("=" * 60)


if __name__ == "__main__":
    main()
