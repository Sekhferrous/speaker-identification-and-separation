from pathlib import Path
import json
import subprocess

import torch
from speechbrain.inference.speaker import EncoderClassifier

from app.config import SEGMENTS_DIR, EMBEDDINGS_DIR


MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


def load_audio(audio_path):
    """Load WAV audio using FFmpeg instead of torchaudio."""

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
        "16000",
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    audio_bytes = result.stdout

    waveform = torch.frombuffer(
        audio_bytes,
        dtype=torch.float32,
    ).clone()

    waveform = waveform.unsqueeze(0)

    return waveform


def load_ecapa_model():
    print("========================================")
    print("       LOADING ECAPA-TDNN MODEL")
    print("========================================")

    model = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        savedir="models/speaker_encoder",
        run_opts={"device": "cpu"},
    )

    print("ECAPA-TDNN model loaded successfully.")

    return model


def create_embeddings():
    EMBEDDINGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    segment_files = sorted(
        SEGMENTS_DIR.glob("segment_*.wav")
    )

    if not segment_files:
        raise FileNotFoundError(
            f"No speech segments found in: {SEGMENTS_DIR}"
        )

    print()
    print(f"Speech segments found: {len(segment_files)}")

    model = load_ecapa_model()

    results = []

    print()
    print("========================================")
    print("       CREATING SPEAKER EMBEDDINGS")
    print("========================================")

    for index, segment_file in enumerate(
        segment_files,
        start=1,
    ):
        print(
            f"[{index:02d}/{len(segment_files):02d}] "
            f"Processing {segment_file.name}"
        )

        waveform = load_audio(segment_file)

        with torch.no_grad():
            embedding = model.encode_batch(
                waveform
            )

        embedding = embedding.squeeze().cpu()

        output_file = (
            EMBEDDINGS_DIR
            / f"{segment_file.stem}.pt"
        )

        torch.save(
            embedding,
            output_file,
        )

        results.append(
            {
                "segment": segment_file.name,
                "embedding": output_file.name,
                "dimensions": int(embedding.numel()),
            }
        )

        print(
            f"       Embedding saved: "
            f"{output_file.name}"
        )

    metadata_file = (
        EMBEDDINGS_DIR / "embedding_metadata.json"
    )

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    print()
    print("========================================")
    print("       EMBEDDING COMPLETE")
    print("========================================")
    print(
        f"Embeddings created: {len(results)}"
    )
    print(
        f"Output directory: {EMBEDDINGS_DIR}"
    )
    print(
        f"Metadata: {metadata_file}"
    )
    print("========================================")


if __name__ == "__main__":
    create_embeddings()