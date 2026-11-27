
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.pipeline import run_pipeline

app = FastAPI(title="Speaker Identification API")


@app.get("/")
def home():
    return {
        "message": "Speaker Identification API is running",
        "upload_endpoint": "/analyze",
    }


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix.lower()

    if suffix not in {".wav", ".flac", ".ogg"}:
        raise HTTPException(
            status_code=400,
            detail="Upload WAV, FLAC, or OGG. Convert MP3/MP4 to WAV first.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            shutil.copyfileobj(file.file, temp_file)

        result = run_pipeline(temp_path)

        return {
            "estimated_speaker_count": result["estimated_speaker_count"],
            "diarization_segment_count": result["diarization_segment_count"],
            "embedded_segment_count": result["embedded_segment_count"],
            "overlaps": result["overlaps"],
            "segments": result["segments"],
            "note": result["note"],
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()