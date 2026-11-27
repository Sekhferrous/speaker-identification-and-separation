
import json
from pathlib import Path

from app.config import MEMORY_FILE


def load_memory():
    path = Path(MEMORY_FILE)

    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError:
        raise ValueError(
            f"{path} contains invalid JSON. Back it up before fixing it."
        )

    if not isinstance(data, dict):
        raise ValueError("Speaker memory must contain a JSON object.")

    return data


def save_memory(memory):
    path = Path(MEMORY_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(memory, file, indent=2)


def remember_speaker(name, embedding):
    memory = load_memory()
    memory[name] = [float(value) for value in embedding]
    save_memory(memory)
    return memory