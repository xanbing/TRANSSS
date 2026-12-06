import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CaptionSnapshot:
    key: str
    original: str
    translated: str


_MAX_LEGACY_BYTES = 512 * 1024
_SCHEMA_VERSION = 1
_INSERT = """
    INSERT INTO captions (key, original, translated) VALUES (?, ?, ?)
    ON CONFLICT(key) DO UPDATE SET original=excluded.original, translated=excluded.translated
"""


def clean_text(value: str) -> str:
    # Keep supplementary Unicode characters and make invalid provider surrogates safe for SQLite and Qt.
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _legacy_rows(path: Path) -> Iterable[tuple[str, str, str]]:
    try:
        with path.open("rb") as stream:
            data = stream.read(_MAX_LEGACY_BYTES + 1)
    except FileNotFoundError:
        return
    if len(data) > _MAX_LEGACY_BYTES:
        return
    try:
        loaded = json.loads(data)
    except (ValueError, RecursionError):
        return
    if not isinstance(loaded, dict) or loaded.get("version") != 1 or not isinstance(loaded.get("captions"), list):
        return
    for caption in loaded["captions"]:
        if not isinstance(caption, dict):
            continue
        key, original, translated = (caption.get(name) for name in ("key", "original", "translated"))
        if isinstance(key, str) and 0 < len(key) <= 256 and isinstance(original, str) and original.strip():
            yield clean_text(key), clean_text(original), clean_text(translated) if isinstance(translated, str) else ""


class HistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path.with_suffix(".sqlite3")
        self.legacy = path.with_suffix(".json")

    @contextmanager
    def _connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(sqlite3.connect(self.path, timeout=0.25)) as db:
                if db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
                    self._initialize(db)
                yield db
        except sqlite3.Error as error:
            raise OSError("无法读取或写入字幕历史数据库。") from error

    def _initialize(self, db: sqlite3.Connection) -> None:
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == _SCHEMA_VERSION:
                return
            if version != 0:
                raise OSError("字幕历史数据库版本不受支持。")
            db.execute("""
                CREATE TABLE captions (
                    id INTEGER PRIMARY KEY,
                    key TEXT UNIQUE NOT NULL,
                    original TEXT NOT NULL,
                    translated TEXT NOT NULL
                )
            """)
            db.executemany(_INSERT, _legacy_rows(self.legacy))
            db.execute("PRAGMA user_version = 1")

    def find(self, key: str) -> CaptionSnapshot | None:
        with self._connection() as db:
            row = db.execute("SELECT key, original, translated FROM captions WHERE key=?", (key,)).fetchone()
        return CaptionSnapshot(*row) if row else None

    def recent(self, count: int) -> list[CaptionSnapshot]:
        with self._connection() as db:
            rows = db.execute("SELECT key, original, translated FROM captions ORDER BY id DESC LIMIT ?", (count,))
            return list(reversed([CaptionSnapshot(*row) for row in rows]))

    def originals(self, pending: dict[str, CaptionSnapshot]) -> list[str]:
        with self._connection() as db:
            rows = db.execute("SELECT key, original FROM captions ORDER BY id")
            originals = []
            for key, original in rows:
                edited = pending.pop(key, None)
                originals.append(edited.original if edited else original)
        originals.extend(caption.original for caption in pending.values())
        return originals

    def save(self, captions: Iterable[CaptionSnapshot], *, clear: bool = False) -> None:
        with self._connection() as db, db:
            if clear:
                # Keep the old file available until the upgrade has committed. A clear removes both copies.
                db.execute("PRAGMA secure_delete = ON")
                db.execute("DELETE FROM captions")
                self.legacy.unlink(missing_ok=True)
            db.executemany(_INSERT, ((caption.key, caption.original, caption.translated) for caption in captions))
