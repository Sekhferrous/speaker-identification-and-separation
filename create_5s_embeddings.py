from pathlib import Path
import json
import torch

from app.speaker_encoder import load_audio, load_ecapa_model


WINDOWS = Path(r".\data\processed\new2_test\windows_5s")
OUTPUT = Path(r".\data\processed\new2_test\embeddings_5s")

OUTPUT.mkdir(parents=True, exist_ok=True)

files = sorted(WINDOWS.glob("window_*.wav"))

print("=" * 60)
print("5-SECOND WINDOW SPEAKER EMBEDDINGS")
print("=" * 60)
print(f"Windows found: {len(files)}")
print()

if not files:
    raise FileNotFoundError(
        f"No windows found in: {WINDOWS}"
    )

model = load_ecapa_model()

metadata = []

print()
print("=" * 60)
print("CREATING ECAPA EMBEDDINGS")
print("=" * 60)

for index, audio_file in enumerate(files, start=1):

    print(
        f"[{index:02d}/{len(files):02d}] "
        f"Processing {audio_file.name}"
    )

    waveform = load_audio(audio_file)

    with torch.no_grad():
        embedding = model.encode_batch(waveform)

    embedding = embedding.squeeze().cpu()

    output_file = OUTPUT / f"{audio_file.stem}.pt"

    torch.save(
        embedding,
        output_file
    )

    metadata.append({
        "window": audio_file.name,
        "embedding": output_file.name,
        "dimensions": int(embedding.numel())
    })

    print(
        f"       Embedding saved: "
        f"{output_file.name}"
    )

metadata_file = OUTPUT / "metadata.json"

with metadata_file.open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metadata,
        f,
        indent=4
    )

print()
print("=" * 60)
print("EMBEDDING COMPLETE")
print("=" * 60)
print(f"Embeddings created: {len(metadata)}")
print(f"Output directory: {OUTPUT}")
print(f"Metadata: {metadata_file}")
print("=" * 60)
