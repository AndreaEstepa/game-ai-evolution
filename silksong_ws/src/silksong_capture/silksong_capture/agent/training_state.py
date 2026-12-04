from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile


CHECKPOINT_SCHEMA_VERSION = 1


def load_training_state(path):
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return None
    try:
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"No se pudo leer el checkpoint {checkpoint_path}: {error}"
        ) from error
    if not isinstance(state, dict):
        raise ValueError("El checkpoint debe ser un objeto JSON")
    if state.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Versión de checkpoint incompatible: "
            f"{state.get('schema_version')!r}"
        )
    return state


def save_training_state(path, state):
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **state,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
    }
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_path.parent,
            prefix=f".{checkpoint_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def archive_file(path):
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}.archive-{timestamp}{checkpoint_path.suffix}"
    )
    counter = 1
    while archive_path.exists():
        archive_path = checkpoint_path.with_name(
            f"{checkpoint_path.stem}.archive-{timestamp}-{counter}"
            f"{checkpoint_path.suffix}"
        )
        counter += 1
    shutil.copy2(checkpoint_path, archive_path)
    return archive_path
