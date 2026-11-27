import os
import subprocess
import tempfile
import numpy as np
import torch

from speechbrain.inference.speaker import EncoderClassifier


RAW_DIR = r"data\raw"
SAMPLE_RATE = 16000

SEGMENT_SEC = 1.0


def load_audio(path):

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as tmp:
        wav_path = tmp.name

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        path,
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-sample_fmt", "s16",
        wav_path
    ]

    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    audio = np.fromfile(
        wav_path,
        dtype=np.int16
    ).astype(np.float32) / 32768.0

    os.remove(wav_path)

    return audio


def rms(audio):

    return float(
        np.sqrt(
            np.mean(audio ** 2) + 1e-10
        )
    )


def load_ecapa():

    print("\nLoading ECAPA...")

    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/ecapa",
        run_opts={"device": "cpu"}
    )

    print("ECAPA loaded.")

    return model


def embedding(model, audio):

    waveform = torch.tensor(
        audio,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        emb = model.encode_batch(
            waveform
        )

    emb = emb.squeeze().cpu().numpy()

    norm = np.linalg.norm(emb)

    if norm > 0:
        emb = emb / norm

    return emb


def cosine(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def analyze_file(model, path):

    name = os.path.basename(path)

    print("\n")
    print("=" * 80)
    print(f"FILE: {name}")
    print("=" * 80)

    audio = load_audio(path)

    duration = len(audio) / SAMPLE_RATE

    total_segments = int(
        np.ceil(duration / SEGMENT_SEC)
    )

    print(f"Duration: {duration:.3f} sec")
    print(f"1-second segments: {total_segments}")

    segments = []
    embeddings = []

    for i in range(total_segments):

        start = int(
            i * SEGMENT_SEC * SAMPLE_RATE
        )

        end = int(
            min(
                (i + 1) * SEGMENT_SEC * SAMPLE_RATE,
                len(audio)
            )
        )

        segment = audio[start:end]

        if len(segment) < SAMPLE_RATE * 0.5:
            continue

        start_sec = start / SAMPLE_RATE
        end_sec = end / SAMPLE_RATE

        energy = rms(segment)

        emb = embedding(
            model,
            segment
        )

        segments.append(
            (
                start_sec,
                end_sec,
                energy
            )
        )

        embeddings.append(emb)

        print(
            f"{start_sec:7.2f} - "
            f"{end_sec:7.2f} sec | "
            f"RMS={energy:.6f}"
        )

    embeddings = np.asarray(embeddings)

    print("\n" + "-" * 80)
    print("CONSECUTIVE 1-SECOND SIMILARITY")
    print("-" * 80)

    for i in range(1, len(embeddings)):

        sim = cosine(
            embeddings[i - 1],
            embeddings[i]
        )

        t1 = segments[i - 1][0]
        t2 = segments[i][0]

        print(
            f"{t1:7.2f} -> {t2:7.2f} sec | "
            f"similarity={sim:.4f}"
        )

    print("\n" + "-" * 80)
    print("SEGMENT SUMMARY")
    print("-" * 80)

    print(
        f"Total analyzed segments: "
        f"{len(segments)}"
    )

    print(
        f"Embedding shape: "
        f"{embeddings.shape}"
    )

    return segments, embeddings


def main():

    print("=" * 80)
    print("       1-SECOND RAW VOICE ANALYSIS")
    print("=" * 80)

    files = []

    for name in os.listdir(RAW_DIR):

        path = os.path.join(
            RAW_DIR,
            name
        )

        if os.path.isfile(path) and name.lower().endswith(
            (".wav", ".mp3", ".m4a", ".flac", ".ogg")
        ):
            files.append(path)

    files.sort()

    print(
        f"\nRaw files found: {len(files)}"
    )

    for path in files:
        print(
            " -",
            os.path.basename(path)
        )

    model = load_ecapa()

    for path in files:

        try:

            analyze_file(
                model,
                path
            )

        except Exception as e:

            print(
                f"\nERROR in {os.path.basename(path)}:"
            )

            print(e)

    print("\n")
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()