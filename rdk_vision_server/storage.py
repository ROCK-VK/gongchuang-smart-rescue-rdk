from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path


def storage_status(path: Path) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "free_gb": round(usage.free / (1024**3), 2),
        "total_gb": round(usage.total / (1024**3), 2),
    }


def new_recording_dir(root: Path) -> tuple[str, Path, Path]:
    now = datetime.now().astimezone()
    day = root / now.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        session_id = f"session_{index:03d}"
        session_dir = day / session_id
        try:
            session_dir.mkdir()
            return session_id, session_dir, now
        except FileExistsError:
            index += 1


def write_metadata(path: Path, metadata: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def list_recordings(root: Path, limit: int = 100) -> list[dict]:
    result = []
    if not root.exists():
        return result
    sessions = sorted(root.glob("*/session_*/metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for metadata_path in sessions[:limit]:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            file_path = metadata.get("file_path")
            if isinstance(file_path, str) and file_path:
                candidate = Path(file_path).resolve(strict=False)
                resolved_root = root.resolve(strict=False)
                if candidate != resolved_root and resolved_root in candidate.parents:
                    relative = candidate.relative_to(resolved_root)
                    if candidate.suffix.lower() == ".mp4" and len(relative.parts) == 4:
                        metadata["recording_id"] = relative.as_posix()
                        if candidate.is_file():
                            metadata["size_bytes"] = candidate.stat().st_size
            result.append(metadata)
        except (OSError, ValueError):
            continue
    return result


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
