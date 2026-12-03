"""Tiny persistent long-term memory: lessons the agent chose to keep across runs."""
import json
from datetime import datetime
from pathlib import Path


class Memory:
    def __init__(self, path: Path, limit: int = 200):
        self.path = Path(path)
        self.limit = limit
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def add(self, note: str) -> None:
        note = (note or "").strip()
        if not note:
            return
        items = self._load()
        items.append({"ts": datetime.now().isoformat(timespec="seconds"), "note": note})
        self.path.write_text(json.dumps(items[-self.limit :], indent=2), encoding="utf-8")

    def recent(self, n: int = 8) -> list[str]:
        return [item["note"] for item in self._load()[-n:]]
