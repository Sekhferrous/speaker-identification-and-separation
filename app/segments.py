from pathlib import Path
import json
import subprocess

from app.config import (
    CLEANED_DIR,
    VAD_DIR,
    SEGMENTS_DIR,
    SAMPLE_RATE,
)


# ============================================================
# SETTINGS
# ============================================================

# Each speech region will be divided into small chunks.
CHUNK_DURATION = 2.0

# Do not create extremely short chunks.
MIN_CHUNK_DURATION = 0.8


def load_vad_results():
    vad_file = VAD_DIR / "speech_regions.json"

    if not vad_file.exists():
        raise FileNotFoundError(
            f"VAD result not found: {vad_file}"
        )

    with open(vad_file, "r", encoding="utf-8") as file:
        return json.load(file)


def create_segment(
    input_audio,
    output_audio,
    start_time,
    duration,
):
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        str(start_time),
        "-i",
        str(input_audio),
        "-t",
        str(duration),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_audio),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg was not found in PATH."
        )

    except subprocess.CalledProcessError as error:
        error_message = error.stderr.decode(
            "utf-8",
            errors="ignore",
        )

        raise RuntimeError(
            f"FFmpeg failed:\n{error_message}"
        )


def create_speech_segments():

    input_audio = CLEANED_DIR / "cleaned_audio.wav"

    if not input_audio.exists():
        raise FileNotFoundError(
            f"Cleaned audio not found: {input_audio}"
        )

    vad_results = load_vad_results()

    SEGMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old segment files
    for old_file in SEGMENTS_DIR.glob("segment_*.wav"):
        old_file.unlink()

    print("========================================")
    print("        SPEECH SEGMENTATION")
    print("========================================")

    print(f"Input audio : {input_audio}")
    print(f"VAD regions: {len(vad_results)}")
    print(f"Chunk size  : {CHUNK_DURATION:.1f} seconds")
    print()

    created_segments = []

    segment_number = 1

    # ========================================================
    # PROCESS EACH VAD SPEECH REGION
    # ========================================================

    for item in vad_results:

        region_start = float(item["start"])
        region_end = float(item["end"])

        current_time = region_start

        while current_time < region_end:

            remaining = region_end - current_time

            # Normal chunk
            duration = min(
                CHUNK_DURATION,
                remaining,
            )

            # Ignore extremely short final pieces
            if duration < MIN_CHUNK_DURATION:
                break

            output_file = (
                SEGMENTS_DIR
                / f"segment_{segment_number:03d}.wav"
            )

            create_segment(
                input_audio=input_audio,
                output_audio=output_file,
                start_time=current_time,
                duration=duration,
            )

            created_segments.append(output_file)

            print(
                f"[{segment_number:03d}] "
                f"{current_time:.3f}s → "
                f"{current_time + duration:.3f}s "
                f"({duration:.3f}s) "
                f"→ {output_file.name}"
            )

            segment_number += 1
            current_time += duration

    print()
    print(
        f"Speech segments created: "
        f"{len(created_segments)}"
    )

    print()
    print("Output directory:")
    print(SEGMENTS_DIR)

    print("========================================")

    return created_segments


if __name__ == "__main__":
    create_speech_segments()