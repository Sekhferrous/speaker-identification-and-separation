from pathlib import Path
import json
import subprocess

import torch

from app.config import (
    CLEANED_DIR,
    VAD_DIR,
    SAMPLE_RATE,
    MIN_SPEECH_DURATION,
    MIN_SILENCE_DURATION,
)


def load_audio(audio_path):
    """
    Load WAV audio using FFmpeg.

    Output:
        PyTorch tensor
        Mono
        16 kHz
        Float32
    """

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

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

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg was not found in PATH."
        )

    except subprocess.CalledProcessError as error:
        error_message = error.stderr.decode(
            "utf-8",
            errors="ignore"
        )

        raise RuntimeError(
            f"FFmpeg could not read the audio:\n"
            f"{error_message}"
        )

    audio_bytes = result.stdout

    if not audio_bytes:
        raise RuntimeError(
            "FFmpeg returned empty audio data."
        )

    waveform = torch.frombuffer(
        audio_bytes,
        dtype=torch.float32,
    ).clone()

    waveform = waveform.unsqueeze(0)

    return waveform, SAMPLE_RATE


def detect_speech(audio_path):
    """
    Detect speech regions using Silero VAD.
    """

    audio_path = Path(audio_path)

    print("Loading audio...")

    waveform, sample_rate = load_audio(
        audio_path
    )

    duration = waveform.shape[1] / sample_rate

    print(f"Sample rate : {sample_rate}")
    print(f"Channels    : 1")
    print(f"Duration    : {duration:.2f} seconds")

    print("\nLoading Silero VAD model...")

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )

    (
        get_speech_timestamps,
        _,
        _,
        _,
        _,
    ) = utils

    print("Detecting speech...")

    speech_timestamps = get_speech_timestamps(
        waveform,
        model,
        sampling_rate=sample_rate,
        min_speech_duration_ms=int(
            MIN_SPEECH_DURATION * 1000
        ),
        min_silence_duration_ms=int(
            MIN_SILENCE_DURATION * 1000
        ),
    )

    return speech_timestamps, sample_rate


def save_vad_results(
    speech_timestamps,
    sample_rate,
    output_file,
):
    """
    Save detected speech regions as JSON.
    """

    results = []

    for index, segment in enumerate(
        speech_timestamps,
        start=1,
    ):

        start_sample = segment["start"]
        end_sample = segment["end"]

        start_time = start_sample / sample_rate
        end_time = end_sample / sample_rate

        duration = end_time - start_time

        results.append(
            {
                "segment_id": index,
                "start": round(start_time, 3),
                "end": round(end_time, 3),
                "duration": round(duration, 3),
            }
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    return results


def run_vad():
    """
    Complete VAD pipeline.
    """

    input_file = CLEANED_DIR / "cleaned_audio.wav"

    output_file = VAD_DIR / "speech_regions.json"

    print("========================================")
    print("       VOICE ACTIVITY DETECTION")
    print("========================================")

    speech_timestamps, sample_rate = detect_speech(
        input_file
    )

    results = save_vad_results(
        speech_timestamps,
        sample_rate,
        output_file,
    )

    print()
    print(f"Speech regions detected: {len(results)}")
    print(f"Results saved to: {output_file}")

    print("========================================")

    return results


if __name__ == "__main__":
    run_vad()