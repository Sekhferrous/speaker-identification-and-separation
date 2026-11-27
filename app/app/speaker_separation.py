from pathlib import Path

from speechbrain.inference.separation import SepformerSeparation


INPUT_DIR = Path("data/processed/overlap/clips")
OUTPUT_DIR = Path("data/processed/overlap/separated")

MODEL_SOURCE = "speechbrain/sepformer-wham"
MODEL_DIR = Path("models/separator/sepformer-wham")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 60)
    print("          SPEAKER SEPARATION")
    print("=" * 60)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Overlap clips folder not found: {INPUT_DIR}"
        )

    files = sorted(INPUT_DIR.glob("overlap_*.wav"))

    if not files:
        raise FileNotFoundError(
            f"No overlap WAV files found in: {INPUT_DIR}"
        )

    print(f"Overlap clips found: {len(files)}")

    print("-" * 60)
    print("Loading SepFormer model...")
    print("Device: CPU")
    print("First run may download the model.")

    separator = SepformerSeparation.from_hparams(
        source=MODEL_SOURCE,
        savedir=str(MODEL_DIR),
        run_opts={"device": "cpu"},
    )

    print("Model loaded successfully.")

    for input_file in files:

        print("-" * 60)
        print(f"Processing: {input_file.name}")

        try:

            estimated_sources = separator.separate_file(
                path=str(input_file)
            )

            print(
                "Output shape:",
                tuple(estimated_sources.shape)
            )

            number_of_sources = estimated_sources.shape[-1]

            print(
                f"Separated sources: {number_of_sources}"
            )

            for source_index in range(number_of_sources):

                source_audio = estimated_sources[:, source_index]

                output_file = (
                    OUTPUT_DIR
                    / f"{input_file.stem}_speaker_{source_index + 1}.wav"
                )

                separator.save_audio(
                    str(output_file),
                    source_audio.unsqueeze(1),
                )

                print(
                    f"Saved: {output_file}"
                )

        except Exception as error:

            print(
                f"ERROR: {input_file.name}"
            )

            print(error)

    print("-" * 60)
    print("Speaker separation completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()