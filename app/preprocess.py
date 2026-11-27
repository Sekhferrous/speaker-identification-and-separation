from pathlib import Path
import subprocess

from app.config import (
    RAW_DIR,
    CLEANED_DIR,
    SAMPLE_RATE,
    CHANNELS,
)


def find_input_audio():
    """
    Find the first supported audio file inside data/raw.
    """

    supported_formats = {
        ".mp3",
        ".wav",
        ".m4a",
        ".flac",
        ".ogg",
        ".aac",
    }

    audio_files = [
        file
        for file in RAW_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_formats
    ]

    if not audio_files:
        raise FileNotFoundError(
            f"No supported audio file found in: {RAW_DIR}"
        )

    if len(audio_files) > 1:
        print("Multiple audio files found:")
        for file in audio_files:
            print(f"  - {file.name}")

        print(f"\nUsing: {audio_files[0].name}")

    return audio_files[0]


def convert_to_wav(input_file, output_file):
    """
    Convert input audio to:
        WAV
        16 kHz
        Mono
        PCM 16-bit
    """

    input_file = Path(input_file)
    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-vn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    print("\nConverting audio...")
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg was not found. "
            "Please make sure FFmpeg is installed "
            "and available in PATH."
        )

    except subprocess.CalledProcessError as error:
        print(error.stderr)

        raise RuntimeError(
            "FFmpeg failed to convert the audio."
        )

    if not output_file.exists():
        raise RuntimeError(
            "WAV file was not created."
        )

    print("\nAudio conversion completed successfully.")

    return output_file


def preprocess_audio():
    """
    Main preprocessing function.

    Finds the input audio and converts it
    to standardized WAV format.
    """

    input_file = find_input_audio()

    output_file = CLEANED_DIR / "cleaned_audio.wav"

    print("========================================")
    print("       AUDIO PREPROCESSING")
    print("========================================")

    print(f"Input audio : {input_file.name}")

    convert_to_wav(
        input_file,
        output_file
    )

    print(f"Cleaned WAV : {output_file}")

    print("========================================")

    return output_file


if __name__ == "__main__":

    output = preprocess_audio()

    print("\nFinal output:")
    print(output)