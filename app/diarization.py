import torch
from pyannote.audio import Pipeline

from app.config import DIARIZATION_MODEL, HF_TOKEN


class SpeakerDiarizer:

    def __init__(self):

        if not HF_TOKEN:
            raise RuntimeError(
                "HF_TOKEN is missing. Add it to the project .env file."
            )

        print("Loading pyannote diarization model...")

        self.pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            token=HF_TOKEN,
        )

        if self.pipeline is None:
            raise RuntimeError(
                "Could not load the pyannote diarization pipeline."
            )

        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))

        print("Diarization model loaded.")

    def diarize(self, audio_path):

        audio_path = str(audio_path)

        # More sensitive settings for multi-speaker recordings.
        # We intentionally do not force the number of speakers.
        result = self.pipeline(
            audio_path,
            min_speakers=2,
            max_speakers=10,
        )

        annotation = getattr(
            result,
            "speaker_diarization",
            result,
        )

        segments = []

        for turn, _, speaker in annotation.itertracks(
            yield_label=True
        ):

            start = float(turn.start)
            end = float(turn.end)

            if end > start:

                segments.append(
                    {
                        "start": start,
                        "end": end,
                        "speaker": str(speaker),
                    }
                )

        return segments
