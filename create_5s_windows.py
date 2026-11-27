from pathlib import Path
import soundfile as sf

INPUT = Path(r".\data\processed\new2_test\input_16k.wav")
OUTPUT = Path(r".\data\processed\new2_test\windows_5s")

WINDOW_SEC = 5
HOP_SEC = 1

OUTPUT.mkdir(parents=True, exist_ok=True)

audio, sr = sf.read(INPUT)

window_samples = int(WINDOW_SEC * sr)
hop_samples = int(HOP_SEC * sr)

total_samples = len(audio)

index = 0
start = 0

while start < total_samples:

    end = start + window_samples
    chunk = audio[start:end]

    if len(chunk) < int(2 * sr):
        break

    output_file = OUTPUT / (
        f"window_{index:03d}_"
        f"{start/sr:.1f}_"
        f"{min(end,total_samples)/sr:.1f}.wav"
    )

    sf.write(output_file, chunk, sr)

    index += 1
    start += hop_samples

print("=" * 60)
print("5-SECOND OVERLAPPING WINDOWS")
print("=" * 60)
print(f"Input duration : {total_samples / sr:.2f} sec")
print(f"Sample rate    : {sr} Hz")
print(f"Window length  : {WINDOW_SEC} sec")
print(f"Hop length     : {HOP_SEC} sec")
print(f"Windows created: {index}")
print(f"Output folder  : {OUTPUT}")
print("=" * 60)
