"""Bounded second-pass audio for consecutive DeepSeek gaps."""

from collections import deque
from dataclasses import dataclass
from io import BytesIO
from itertools import islice
import re
from threading import Condition, Event
from time import monotonic
import wave

from .capture import _FRAME_MS, _OUTPUT_RATE, _to_wav


_FRAME_BYTES = _OUTPUT_RATE * _FRAME_MS // 1000 * 2
_WINDOW = 450  # 9 seconds
_EXTENDED_WINDOW = 700  # 14 seconds
_ALTERNATE_WINDOW = 800  # 16 seconds
_ANCHOR_LEAD = 25
_LOOK_BACK = 42
_TRAILING = 50
_MAX_GAP = 60
_QUIET_SECONDS = _TRAILING * _FRAME_MS / 1000
_SENTENCE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]|[^\W_]+(?:['’][^\W_]+)*")


@dataclass
class _AudioPeriod:
    start: int
    end: int | None = None


@dataclass
class _Segment:
    key: str
    period: _AudioPeriod
    start: int
    end: int
    submitted: float
    source: str | None = None


@dataclass
class _Gap:
    first: _Segment
    last: _Segment
    start: int
    anchor: _Segment | None
    count: int = 1


@dataclass(frozen=True)
class _Recognized:
    period: _AudioPeriod
    start: int
    end: int
    texts: tuple[str, ...]


@dataclass(frozen=True)
class RecoveryRequest:
    key: str
    wav: bytes
    anchor_key: str | None
    anchor: str
    next_source: str
    period: _AudioPeriod
    start: int
    end: int
    coverage_end: int
    extended_wav: bytes | None = None
    extended_anchors: tuple[str, ...] = ()
    alternate_wav: bytes | None = None


class ContextRecovery:
    def __init__(self) -> None:
        self._condition = Condition()
        self._frames: deque[bytes] = deque(maxlen=3 * _WINDOW)
        self._position = 0
        self._period = _AudioPeriod(0)
        self._active = False
        self._segments: dict[str, _Segment] = {}
        self._anchor: _Segment | None = None
        self._gap: _Gap | None = None
        self._recognized: deque[_Recognized] = deque(maxlen=32)

    def feed(self, frame: bytes, active: bool) -> None:
        with self._condition:
            self._frames.append(frame)
            self._position += 1
            self._active = active

    def reset_audio(self) -> None:
        with self._condition:
            self._period.end = self._position
            self._period = _AudioPeriod(self._position)
            self._active = False
            self._condition.notify()

    def note(self, key: str, wav: bytes) -> None:
        with wave.open(BytesIO(wav), "rb") as audio:
            frames = audio.getnframes() * 2 // _FRAME_BYTES
        with self._condition:
            if self._position <= self._period.start:
                return
            # Include the tail trimmed by the fast path and never cross an audio discontinuity.
            start = max(self._period.start, self._position - frames - 3)
            if len(self._segments) == 64:
                del self._segments[next(iter(self._segments))]
            self._segments[key] = _Segment(key, self._period, start, self._position, monotonic())
            self._condition.notify()

    def complete(self, key: str, source: str) -> None:
        with self._condition:
            segment = self._segments.get(key)
            if segment is not None:
                segment.source = source
                self._condition.notify()

    def wake(self) -> None:
        with self._condition:
            self._condition.notify()

    def remember(self, request: RecoveryRequest, texts: tuple[str, ...]) -> None:
        if texts:
            with self._condition:
                self._recognized.append(_Recognized(request.period, request.start, request.coverage_end, texts))

    def take(self, stop: Event) -> RecoveryRequest | None:
        with self._condition:
            while not stop.is_set():
                request = self._next_request(monotonic())
                if request is not None:
                    return request
                self._condition.wait(0.05)
        return None

    def _next_request(self, now: float) -> RecoveryRequest | None:
        while True:
            upcoming = next(iter(self._segments.values()), None)
            gap = self._gap
            if gap is not None:
                if upcoming is not None:
                    adjacent = (
                        upcoming.period is gap.last.period and upcoming.start - gap.last.end <= _MAX_GAP
                        and upcoming.end - gap.start <= _WINDOW
                    )
                    if not adjacent or upcoming.source:
                        request = self._close(upcoming)
                    elif upcoming.source is None:
                        if now - gap.last.submitted < 2.2:
                            return None
                        request = self._close(upcoming)
                    else:
                        gap.last = upcoming
                        gap.count += 1
                        del self._segments[upcoming.key]
                        continue
                elif gap.last.period.end is not None or self._position >= gap.start + _WINDOW:
                    request = self._close()
                elif not self._active and now - gap.last.submitted >= _QUIET_SECONDS:
                    request = self._close()
                else:
                    return None
                if request is not None:
                    return request
                continue
            if upcoming is None or upcoming.source is None:
                return None
            del self._segments[upcoming.key]
            if upcoming.source:
                self._anchor = upcoming
                self._recognized.append(_Recognized(
                    upcoming.period, upcoming.start, upcoming.end, (upcoming.source,),
                ))
            else:
                self._begin_gap(upcoming)

    def _begin_gap(self, segment: _Segment) -> None:
        anchor = self._anchor
        if anchor is not None and (
            anchor.period is not segment.period or segment.start - anchor.end > 28
            or segment.end - anchor.start > _WINDOW
        ):
            anchor = None
        start = anchor.start if anchor else max(segment.period.start, segment.start - _LOOK_BACK)
        self._gap = _Gap(segment, segment, start, anchor)
        self._anchor = None

    def _close(self, upcoming: _Segment | None = None) -> RecoveryRequest | None:
        gap, self._gap = self._gap, None
        period = gap.last.period
        start = max(gap.start, self._position - len(self._frames))
        end = min(period.end if period.end is not None else self._position,
                  gap.start + _WINDOW, gap.last.end + _TRAILING)
        next_source = ""
        if upcoming is not None and upcoming.period is period:
            end = min(end, max(gap.last.end, upcoming.start + 3))
            next_source = upcoming.source or ""
        if end <= start or start >= gap.last.end:
            return None
        extended_wav = None
        alternate_wav = None
        extended_anchors = ()
        span = gap.last.end - gap.first.start
        if gap.count >= 2 or span >= 27:
            oldest = max(period.start, self._position - len(self._frames))
            anchors = [
                prior for prior in self._recognized
                if prior.period is period and max(oldest, end - _EXTENDED_WINDOW) <= prior.start
                and prior.end <= gap.first.start + 3 and any(len(_words(text)) >= 3 for text in prior.texts)
            ]
            if anchors:
                extended_start = max(oldest, end - _EXTENDED_WINDOW,
                                     min(prior.start for prior in anchors) - _ANCHOR_LEAD)
                if start - extended_start >= 60:
                    extended_wav = self._audio(extended_start, end)
                    extended_anchors = tuple(text for prior in anchors for text in prior.texts)
                    alternate_start = max(oldest, end - _ALTERNATE_WINDOW)
                    if extended_start - alternate_start >= _ANCHOR_LEAD:
                        alternate_wav = self._audio(alternate_start, end)
        if extended_wav is None and gap.count == 1 and span < (27 if gap.anchor else 45):
            return None
        return RecoveryRequest(
            gap.first.key, self._audio(start, end), gap.anchor.key if gap.anchor else None,
            (gap.anchor.source or "") if gap.anchor else "", next_source, period, start, end,
            gap.last.end, extended_wav, extended_anchors, alternate_wav,
        )

    def _audio(self, start: int, end: int) -> bytes:
        origin = self._position - len(self._frames)
        return _to_wav(b"".join(islice(self._frames, start - origin, end - origin)))


def _words(text: str) -> list[str]:
    return [word.group().casefold().replace("’", "'") for word in _WORD.finditer(text)]


def _sentences(text: str) -> list[str]:
    return [line.strip() for line in _SENTENCE.split(text.strip()) if _words(line)]


def _trim_following(lines: list[str], following: list[str]) -> None:
    if lines and following:
        last = _words(lines[-1])
        if last == following or len(last) >= 2 and following[:len(last)] == last:
            lines.pop()


def new_after_context(request: RecoveryRequest, text: str) -> list[str]:
    if not text:
        return []
    encoded = _alignment_words(text)
    words = [word for word, _ in encoded]
    matched_end = 0
    for prior in request.extended_anchors:
        for line in _sentences(prior):
            anchor = [word for word, _ in _alignment_words(line)]
            if len(anchor) < 3:
                continue
            for index in range(len(words) - len(anchor) + 1):
                if words[index:index + len(anchor)] == anchor:
                    matched_end = max(matched_end, encoded[index + len(anchor) - 1][1])
                    break
    if not matched_end:
        return []
    suffix = text[matched_end:].lstrip()
    if suffix and suffix[0].isalnum():
        # The previous pass ended mid-sentence. Skip the remaining words of that anchor.
        boundary = _SENTENCE.search(text, matched_end)
        suffix = text[boundary.end():] if boundary else ""
    lines = _sentences(suffix.lstrip(".,;:!?，。；：！？、–— \"“”"))
    _trim_following(lines, _words(request.next_source))
    return lines


def _alignment_words(text: str) -> list[tuple[str, int]]:
    words = []
    for match in _WORD.finditer(text):
        word = match.group().casefold().replace("’", "'")
        if word in {"one's", "that's", "what's", "there's", "it's"}:
            words.extend(((word[:-2], match.end()), ("is", match.end())))
        else:
            words.append((word, match.end()))
    return words


def reconcile(request: RecoveryRequest, text: str) -> tuple[str | None, list[str]]:
    """Extend a recognized prefix in place and return freshly recovered sentences."""
    lines = _sentences(text)
    anchor = _words(request.anchor)
    _trim_following(lines, _words(request.next_source))
    if not lines or not anchor:
        return None, lines

    prefix: list[str] = []
    for index, line in enumerate(lines):
        prefix.extend(_words(line))
        if prefix[:len(anchor)] == anchor:
            correction = " ".join(lines[:index + 1]) if len(prefix) > len(anchor) else None
            return correction, lines[index + 1:]
        if anchor[:len(prefix)] != prefix:
            break
    else:
        if len(prefix) >= 2:
            return None, []

    first = _words(lines[0])
    # A noisy first syllable can make the wider pass start midway through the anchor.
    for count in range(min(len(anchor), len(first)), 0, -1):
        if anchor[-count:] == first[:count] and (count >= 2 or len(first[0]) >= 4):
            if count == len(first):
                return None, lines[1:]
            matches = list(_WORD.finditer(request.anchor))
            prefix = request.anchor[:matches[-count].start()]
            return prefix + lines[0], lines[1:]
    return None, lines
