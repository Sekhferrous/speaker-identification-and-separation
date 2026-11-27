from pathlib import Path
import wave


SUPPORTED_AUDIO_FORMATS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
}


def check_audio_file(audio_path):
    """
    Check whether an audio file exists
    and has a supported format.
    """

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    if not audio_path.is_file():
        raise ValueError(
            f"Path is not a file: {audio_path}"
        )

    extension = audio_path.suffix.lower()

    if extension not in SUPPORTED_AUDIO_FORMATS:
        raise ValueError(
            f"Unsupported audio format: {extension}"
        )

    return True


def get_wav_info(audio_path):
    """
    Read basic information from a WAV file.
    """

    audio_path = Path(audio_path)

    check_audio_file(audio_path)

    if audio_path.suffix.lower() != ".wav":
        raise ValueError(
            "get_wav_info() supports WAV files only."
        )

    with wave.open(str(audio_path), "rb") as wav_file:

        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()

        duration = frame_count / sample_rate

    return {
        "path": str(audio_path),
        "channels": channels,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "frame_count": frame_count,
        "duration": duration,
    }


def print_wav_info(audio_path):
    """
    Print WAV audio information.
    """

    info = get_wav_info(audio_path)

    print()
    print("========================================")
    print("          AUDIO INFORMATION")
    print("========================================")

    print(f"File         : {info['path']}")
    print(f"Channels     : {info['channels']}")
    print(f"Sample Width : {info['sample_width']} bytes")
    print(f"Sample Rate  : {info['sample_rate']} Hz")
    print(f"Frames       : {info['frame_count']}")
    print(f"Duration     : {info['duration']:.2f} seconds")

    print("========================================")
    print()


if __name__ == "__main__":

    from app.config import INPUT_WAV

    if INPUT_WAV.exists():

        print_wav_info(INPUT_WAV)

    else:

        print(f"WAV file not found: {INPUT_WAV}")