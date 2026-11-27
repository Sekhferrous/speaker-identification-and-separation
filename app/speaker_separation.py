from pathlib import Path
import json
import subprocess


AUDIO_FILE = Path(
    "data/processed/cleaned/cleaned_audio.wav"
)

DIARIZATION_FILE = Path(
    "data/processed/vad/diarization_result.json"
)

OUTPUT_DIR = Path(
    "data/processed/separated"
)


def cut_audio(
    input_file,
    output_file,
    start,
    end,
):
    duration = end - start

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-ss",
        str(start),
        "-t",
        str(duration),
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def main():

    print("=" * 60)
    print("          SPEAKER AUDIO EXTRACTION")
    print("=" * 60)

    if not AUDIO_FILE.exists():
        raise FileNotFoundError(
            f"Audio not found: {AUDIO_FILE}"
        )

    if not DIARIZATION_FILE.exists():
        raise FileNotFoundError(
            f"Diarization file not found: "
            f"{DIARIZATION_FILE}"
        )

    with open(
        DIARIZATION_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    segments = data["segments"]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    speakers = sorted(
        {
            segment["speaker"]
            for segment in segments
        }
    )

    for speaker in speakers:

        print()
        print(f"Processing {speaker}...")

        speaker_segments = [
            segment
            for segment in segments
            if segment["speaker"] == speaker
        ]

        temp_files = []

        for index, segment in enumerate(
            speaker_segments,
            start=1,
        ):

            temp_file = (
                OUTPUT_DIR
                / f"{speaker}_part_{index:02d}.wav"
            )

            print(
                f"  Part {index}: "
                f"{segment['start']:.3f}s → "
                f"{segment['end']:.3f}s"
            )

            cut_audio(
                AUDIO_FILE,
                temp_file,
                segment["start"],
                segment["end"],
            )

            temp_files.append(temp_file)

        # Create concat list for FFmpeg
        concat_file = (
            OUTPUT_DIR
            / f"{speaker}_concat.txt"
        )

        with open(
            concat_file,
            "w",
            encoding="utf-8",
        ) as file:

            for temp_file in temp_files:
                file.write(
                    f"file '{temp_file.resolve()}'\n"
                )

        output_file = (
            OUTPUT_DIR
            / f"{speaker}.wav"
        )

        command = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ]

        subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        print(
            f"  Created: {output_file}"
        )

        # Remove temporary parts
        for temp_file in temp_files:
            temp_file.unlink(
                missing_ok=True
            )

        concat_file.unlink(
            missing_ok=True
        )

    print()
    print("=" * 60)
    print("SPEAKER AUDIO EXTRACTION COMPLETE")
    print("=" * 60)
    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()