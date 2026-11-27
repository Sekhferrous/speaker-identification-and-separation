from pathlib import Path
import json
import subprocess


BASE_DIR = Path("data/processed")

SEGMENTS_DIR = BASE_DIR / "segments"
CLUSTERS_DIR = BASE_DIR / "clusters"
SEPARATED_DIR = BASE_DIR / "separated"

CLUSTER_FILE = CLUSTERS_DIR / "speaker_clusters.json"


def load_clusters():
    """Load speaker cluster assignments."""

    if not CLUSTER_FILE.exists():
        raise FileNotFoundError(
            f"Cluster file not found: {CLUSTER_FILE}"
        )

    with open(
        CLUSTER_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def create_speaker_audio(
    speaker_name,
    segment_files
):
    """Combine all audio segments belonging to one speaker."""

    SEPARATED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Temporary FFmpeg concat list
    list_file = (
        SEPARATED_DIR /
        f"{speaker_name}_list.txt"
    )

    output_file = (
        SEPARATED_DIR /
        f"{speaker_name}.wav"
    )

    valid_segments = []

    # Create concat list
    with open(
        list_file,
        "w",
        encoding="utf-8"
    ) as f:

        for segment in segment_files:

            # Cluster JSON contains .pt,
            # but actual audio is .wav
            audio_name = (
                Path(segment).stem + ".wav"
            )

            audio_path = (
                SEGMENTS_DIR /
                audio_name
            )

            if not audio_path.exists():
                print(
                    f"Warning: missing {audio_path}"
                )
                continue

            valid_segments.append(audio_path)

            # FFmpeg concat format
            safe_path = (
                str(audio_path.resolve())
                .replace("\\", "/")
                .replace("'", "'\\''")
            )

            f.write(
                f"file '{safe_path}'\n"
            )

    if not valid_segments:
        list_file.unlink(missing_ok=True)

        raise RuntimeError(
            f"No valid audio segments found "
            f"for {speaker_name}"
        )

    print(
        f"Creating {speaker_name}.wav..."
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
        str(list_file),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    subprocess.run(
        command,
        check=True
    )

    # Remove temporary concat file
    list_file.unlink(
        missing_ok=True
    )

    return output_file


def main():

    print("=" * 40)
    print("       SPEAKER SEPARATION")
    print("=" * 40)

    clusters = load_clusters()

    speakers = {}

    # Group audio segments by speaker
    for segment_id, info in clusters.items():

        speaker = info["speaker"]

        # Ignore HDBSCAN noise
        if speaker == "noise":
            continue

        if speaker not in speakers:
            speakers[speaker] = []

        speakers[speaker].append(
            info["segment"]
        )

    print(
        f"Speakers found: {len(speakers)}"
    )

    print("-" * 40)

    for speaker, segments in speakers.items():

        print(
            f"{speaker}: "
            f"{len(segments)} segments"
        )

        output = create_speaker_audio(
            speaker,
            segments
        )

        print(
            f"Created: {output}"
        )

        print()

    print("=" * 40)
    print("       SEPARATION COMPLETE")
    print("=" * 40)

    print(
        f"Output folder: {SEPARATED_DIR}"
    )


if __name__ == "__main__":
    main()