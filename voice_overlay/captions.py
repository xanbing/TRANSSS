from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Signal

from .history_store import CaptionSnapshot, HistoryStore, clean_text


_MAX_RECENT = 32
_MAX_DISPLAY_TEXT = 1200
_MAX_KEY = 256


class CaptionHistory(QObject):
    changed = Signal()
    history_changed = Signal()
    storage_error = Signal(str)
    MAX_AGE = 8.5

    def __init__(self, parent=None, *, storage_path: Path | None = None) -> None:
        super().__init__(parent)
        self._store = HistoryStore(Path(storage_path)) if storage_path is not None else None
        self._recent: dict[str, CaptionSnapshot] = {}
        self._pending_writes: dict[str, CaptionSnapshot] = {}
        self._pending_clear = False
        self._restored = self._store is None
        self._drafts: dict[str, tuple[str, float]] = {}
        self._seen: set[str] = set()
        self._segment_order: dict[str, tuple[int, int]] = {}
        self._retired: set[str] = set()
        self._write_failed = False
        self._expires = QTimer(self, singleShot=True)
        self._expires.timeout.connect(self._expire_partial)
        self._save = QTimer(self, singleShot=True)
        self._save.setInterval(250)
        self._save.timeout.connect(self.flush)
        if self._store is not None:
            try:
                self._restore_recent()
            except OSError:
                QTimer.singleShot(0, self._report_storage_error)

    def begin_session(self) -> None:
        self._recent = {caption.key: caption for caption in self._ordered(list(self._recent.values()))}
        self._segment_order.clear()
        self._seen.clear()
        self._retired.clear()
        if self._drop_live():
            self.changed.emit()

    def finish_session(self) -> bool:
        if self._drop_live():
            self.changed.emit()
        return self.flush()

    def _drop_live(self) -> bool:
        has_captions = bool(self._drafts)
        self._expires.stop()
        self._drafts.clear()
        return has_captions

    def clear(self) -> bool:
        self._retired.update(self._seen)
        self._seen.clear()
        self._recent.clear()
        self._pending_writes.clear()
        self._drop_live()
        self._pending_clear = self._store is not None
        saved = self.flush()
        self.history_changed.emit()
        self.changed.emit()
        return saved

    def completed(self) -> list[CaptionSnapshot]:
        return self._ordered([caption for caption in self._recent.values() if caption.original])

    def note_segment(self, key: str) -> None:
        predecessor, marker, index = key.rpartition(".recovered.")
        order = self._segment_order.get(predecessor) if marker else None
        position = (order[0], int(index)) if order and index.isdecimal() else (len(self._segment_order) + 1, 0)
        self._segment_order.setdefault(key, position)

    def original_history(self) -> list[str]:
        """Return every finalized original in recognition order, including unsaved updates."""
        if self._store is None or self._pending_clear:
            return [caption.original for caption in self._pending_writes.values()]
        return self._store.originals(self._pending_writes.copy())

    def flush(self) -> bool:
        self._save.stop()
        if self._store is None or (not self._pending_writes and not self._pending_clear):
            return True
        try:
            self._store.save(self._pending_writes.values(), clear=self._pending_clear)
        except OSError:
            self._report_storage_error()
            return False
        self._pending_writes.clear()
        self._pending_clear = False
        self._write_failed = False
        if not self._restored:
            try:
                self._restore_recent()
                self.changed.emit()
            except OSError:
                self._report_storage_error()
        return True

    def _restore_recent(self) -> None:
        self._recent = {caption.key: caption for caption in self._store.recent(_MAX_RECENT)}
        self._restored = True

    def _report_storage_error(self) -> None:
        if not self._write_failed:
            self._write_failed = True
            self.storage_error.emit("暂时无法访问本机字幕历史。本次未保存的记录仍在当前窗口。")

    def update_source(self, key: str, text: str, final: bool = False) -> None:
        if not self._valid_key(key):
            return
        if final:
            self._finalize(key, text)
        elif key not in self._recent and text.strip():
            self._update_draft(key, clean_text(text[:_MAX_DISPLAY_TEXT]))

    def discard_source(self, key: str) -> None:
        if key in self._recent:
            return
        self._retired.add(key)
        if self._drafts.pop(key, None) is not None:
            self._schedule_expiry()
            self.changed.emit()

    def update_translation(self, key: str, original: str, translation: str) -> None:
        if not self._valid_key(key):
            return
        translated = clean_text(translation[:_MAX_DISPLAY_TEXT])
        if original.strip():
            self._finalize(key, original, translated)
            return
        previous = self._recent.get(key) or self._archived_caption(key)
        if previous is not None and previous.original:
            self._finalize(key, previous.original, translated)
        elif translated.strip() and key not in self._drafts:
            caption = CaptionSnapshot(key, "", translated)
            if caption != previous:
                self._seen.add(key)
                self._remember_recent(caption)
                self.changed.emit()

    def _valid_key(self, key: str) -> bool:
        return 0 < len(key) <= _MAX_KEY and key not in self._retired

    def _update_draft(self, key: str, text: str) -> None:
        self._seen.add(key)
        previous = self._drafts.get(key)
        if previous is None and len(self._drafts) >= _MAX_RECENT * 2:
            del self._drafts[next(iter(self._drafts))]
        self._drafts[key] = (text, monotonic())
        self._schedule_expiry()
        if previous is None or previous[0] != text:
            self.changed.emit()

    def _finalize(self, key: str, text: str, translation: str | None = None) -> None:
        previous = self._recent.get(key)
        if previous is None and key not in self._drafts:
            previous = self._archived_caption(key)
        if translation is not None and not text.strip() and previous is not None:
            text = previous.original
        if not text.strip():
            return
        text = clean_text(text)
        self._seen.add(key)
        translated = previous.translated if previous and previous.original == text else ""
        if translation is not None:
            translated = translation
        caption = CaptionSnapshot(key, text, translated)
        is_changed = caption != previous
        if is_changed:
            self._pending_writes[key] = caption
            self._schedule_save()

        # A result arriving out of order can update its archived row without promoting it to the overlay.
        recent = previous is None or key in self._recent
        was_provisional = self._drafts.pop(key, None) is not None
        if was_provisional:
            self._schedule_expiry()
        if recent:
            self._remember_recent(caption)
        if (recent and is_changed) or was_provisional:
            self.changed.emit()
        if previous is None or previous.original != text:
            self.history_changed.emit()

    def _remember_recent(self, caption: CaptionSnapshot) -> None:
        self._recent[caption.key] = caption
        if len(self._recent) > _MAX_RECENT:
            oldest = self._ordered(list(self._recent.values()))[0]
            del self._recent[oldest.key]

    def _archived_caption(self, key: str) -> CaptionSnapshot | None:
        pending = self._pending_writes.get(key)
        if pending is not None or self._store is None or self._pending_clear:
            return pending
        try:
            return self._store.find(key)
        except OSError:
            self._report_storage_error()
            return None

    def _schedule_save(self) -> None:
        if self._store is not None and not self._save.isActive():
            self._save.start()

    def snapshots(self) -> list[CaptionSnapshot]:
        return self._ordered([
            CaptionSnapshot(key, caption.original[:_MAX_DISPLAY_TEXT], caption.translated)
            for key, caption in self._recent.items()
        ] + [CaptionSnapshot(key, text, "") for key, (text, _) in self._drafts.items()])

    def _ordered(self, captions: list[CaptionSnapshot]) -> list[CaptionSnapshot]:
        ordered = iter(sorted(
            (caption for caption in captions if caption.key in self._segment_order),
            key=lambda caption: self._segment_order[caption.key],
        ))
        return [next(ordered) if caption.key in self._segment_order else caption for caption in captions]

    def _schedule_expiry(self) -> None:
        oldest = min((updated for _, updated in self._drafts.values()), default=None)
        if oldest is None:
            self._expires.stop()
        else:
            delay_ms = int((oldest + self.MAX_AGE - monotonic()) * 1000) + 1
            self._expires.start(max(1, delay_ms))

    def _expire_partial(self) -> None:
        cutoff = monotonic() - self.MAX_AGE
        expired = [key for key, (_, updated) in self._drafts.items() if updated <= cutoff]
        for key in expired:
            del self._drafts[key]
        self._schedule_expiry()
        if expired:
            self.changed.emit()
