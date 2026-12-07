"""Volcengine Simultaneous Interpretation 2.0, speech to text over WebSocket."""

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from enum import IntEnum
from threading import Event, Lock
from time import monotonic
from uuid import uuid4

try:
    import websocket
except ImportError:
    websocket = None

from .providers import ProviderError, _http_message
from .volc_languages import valid_pair


ENDPOINT = "wss://openspeech.bytedance.com/api/v4/ast/v2/translate"
RESOURCE_ID = "volc.service_type.10053"
SAMPLE_RATE = 16_000
_PACKET_SECONDS = 0.08
_PACKET_BYTES = 2_560
_MAX_PENDING_BYTES = _PACKET_BYTES * 16
_MAX_RESPONSE_BYTES = 1_048_576
_CONNECT_TIMEOUT = 5.0
_FINISH_TIMEOUT = 1.0
_PAIR_WAIT = 0.16
_MAX_WAITING_TRANSLATIONS = 32
_STAGE = "火山引擎同声传译"


class _Kind(IntEnum):
    START = 100
    FINISH = 102
    STARTED = 150
    CANCELED = 151
    FINISHED = 152
    FAILED = 153
    AUDIO = 200
    SOURCE_START = 650
    SOURCE_TEXT = 651
    SOURCE_END = 652
    TARGET_START = 653
    TARGET_TEXT = 654
    TARGET_END = 655


class _Reconnect(RuntimeError):
    pass


def _varint(value: int) -> bytes:
    data = bytearray()
    while value >= 128:
        data.append((value & 127) | 128)
        value >>= 7
    data.append(value)
    return bytes(data)


def _number(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _message(field: int, value: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(value)) + value


def _string(field: int, value: str) -> bytes:
    return _message(field, value.encode("utf-8"))


def _request(session_id: str, kind: _Kind) -> bytes:
    # TranslateRequest { request_meta: RequestMeta { SessionID = 6 }, event = 2 }
    return _message(1, _string(6, session_id)) + _number(2, kind)


def _start_request(session_id: str, source: str, target: str) -> bytes:
    # Audio declaration and ReqParams from the published AST 2.0 protobuf definitions.
    audio = _string(4, "wav") + _string(5, "raw") + _number(7, SAMPLE_RATE) + _number(8, 16) + _number(9, 1)
    params = _string(1, "s2t") + _string(2, source) + _string(3, target)
    return _request(session_id, _Kind.START) + _message(4, audio) + _message(6, params)


def _audio_request(session_id: str, pcm: bytes) -> bytes:
    # Audio.binary_data is the bytes field, independent from the legacy Audio.data string.
    return _request(session_id, _Kind.AUDIO) + _message(4, _message(14, pcm))


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            break
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("invalid protobuf varint")


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    offset = 0
    while offset < len(data):
        tag, offset = _read_varint(data, offset)
        field, wire = divmod(tag, 8)
        if not field:
            raise ValueError("invalid protobuf field")
        if wire == 0:
            value, offset = _read_varint(data, offset)
            yield field, value
            continue
        if wire == 2:
            width, offset = _read_varint(data, offset)
        elif wire == 1:
            width = 8
        elif wire == 5:
            width = 4
        else:
            raise ValueError("unsupported protobuf field")
        end = offset + width
        if end > len(data):
            raise ValueError("incomplete protobuf field")
        if wire == 2:
            yield field, data[offset:end]
        offset = end


@dataclass(frozen=True, slots=True)
class _Response:
    kind: int
    text: str = ""
    start: int | None = None
    end: int | None = None
    status: int = 0
    session_id: str = ""


def _parse_response(data: bytes) -> _Response:
    if len(data) > _MAX_RESPONSE_BYTES:
        raise ValueError("oversized protobuf response")
    fields = dict(_fields(data))
    meta = dict(_fields(fields.get(1, b"")))
    return _Response(
        fields.get(2, 0), fields.get(4, b"").decode("utf-8"), fields.get(5), fields.get(6),
        meta.get(3, 0), meta.get(1, b"").decode("utf-8"),
    )


@dataclass(slots=True)
class _Sentence:
    key: str
    start: int | None
    end: int | None = None
    text: str = ""
    snapshots: bool = False

    @property
    def span(self) -> tuple[int, int] | None:
        if self.start is not None and self.end is not None and self.start < self.end:
            return self.start, self.end
        return None

    def update_text(self, fragment: str) -> None:
        if fragment:
            if self.text and fragment.startswith(self.text) and len(fragment) > len(self.text):
                self.snapshots = True
            if self.snapshots:
                self.text = fragment
            elif fragment != self.text:
                self.text += fragment


class _Subtitles:
    def __init__(self, session_id: str, on_source, on_result, on_discard) -> None:
        self._prefix = session_id
        self._on_source = on_source
        self._on_result = on_result
        self._on_discard = on_discard
        self._source: _Sentence | None = None
        self._target: _Sentence | None = None
        self._sequence = 0
        self._sources: deque[_Sentence] = deque(maxlen=64)
        self._targets: deque[tuple[_Sentence, float]] = deque()
        self._last_source: _Sentence | None = None
        self._last_target: _Sentence | None = None

    def discard_partial(self) -> None:
        if self._source is not None and self._source.text and self._on_discard is not None:
            self._on_discard(self._source.key)
        self._source = None

    def _new_sentence(self, start: int | None) -> _Sentence:
        self._sequence += 1
        return _Sentence(f"{self._prefix}:{self._sequence}", start)

    def handle(self, event: _Response, *, draining: bool = False) -> None:
        kind = event.kind
        if kind == _Kind.SOURCE_START:
            self.discard_partial()
            self._source = self._new_sentence(event.start)
        elif kind == _Kind.SOURCE_TEXT:
            if self._source is None:
                self._source = self._new_sentence(event.start)
            previous = self._source.text
            self._source.update_text(event.text)
            if self._source.text != previous and not draining:
                self._on_source(self._source.key, self._source.text, False)
        elif kind == _Kind.SOURCE_END:
            self._complete_source(event)
        elif kind == _Kind.TARGET_START:
            self._target = self._new_sentence(event.start)
        elif kind == _Kind.TARGET_TEXT:
            if self._target is None:
                self._target = self._new_sentence(event.start)
            self._target.update_text(event.text)
        elif kind == _Kind.TARGET_END:
            self._complete_target(event)

    @staticmethod
    def _active_for_end(active: _Sentence | None, event: _Response) -> _Sentence | None:
        if active is not None and (
            active.start is None or event.start is None or active.start == event.start
        ):
            return active
        return None

    def _finish_sentence(
        self, active: _Sentence | None, event: _Response, previous: _Sentence | None,
    ) -> _Sentence | None:
        sentence = active or self._new_sentence(event.start)
        if event.start is not None:
            sentence.start = event.start
        elif sentence.start is None and event.end is not None and (
            previous is None or (active is None and previous.start == 0 and previous.end == event.end)
        ):
            # Proto3 omits a zero start timestamp, typically on the first span.
            sentence.start = 0
        sentence.end = event.end
        sentence.text = (event.text or sentence.text).strip()
        if not sentence.text:
            return None
        if (
            active is None and previous is not None and sentence.span is not None
            and sentence.span == previous.span and sentence.text == previous.text
        ):
            # An immediate replay without a new Start/Response must repeat both the interval and text.
            return None
        return sentence

    def _complete_source(self, event: _Response) -> None:
        active = self._active_for_end(self._source, event)
        sentence = self._finish_sentence(active, event, self._last_source)
        if active is not None:
            self._source = None
            if sentence is None and self._on_discard is not None:
                self._on_discard(active.key)
        if sentence is not None:
            self._last_source = sentence
            self._sources.append(sentence)
            self._on_source(sentence.key, sentence.text, True)
            self.flush_translations()

    def _complete_target(self, event: _Response) -> None:
        active = self._active_for_end(self._target, event)
        sentence = self._finish_sentence(active, event, self._last_target)
        if active is not None:
            self._target = None
        if sentence is not None:
            self._last_target = sentence
            self._targets.append((sentence, monotonic() + _PAIR_WAIT))
            self.flush_translations()

    def flush_translations(self, *, force: bool = False) -> None:
        now = monotonic()
        while self._targets:
            target, deadline = self._targets[0]
            span = target.span
            matching = [source for source in self._sources if source.span == span] if span is not None else []
            source = matching[0] if len(matching) == 1 else None
            if source is None and span is not None and not force and now < deadline and (
                len(self._targets) <= _MAX_WAITING_TRANSLATIONS
            ):
                break
            self._targets.popleft()
            if source is None:
                self._on_result(target.key, "", target.text)
            else:
                self._sources.remove(source)
                self._on_result(source.key, source.text, target.text)


def _check_response(event: _Response) -> None:
    if event.status in {0, 20_000_000} and event.kind not in {_Kind.FAILED, _Kind.CANCELED}:
        return
    detail = f"（{event.status}）" if event.status else ""
    if event.status == 45_000_001:
        raise ProviderError(f"{_STAGE}请求参数无效{detail}，请检查语种与服务权限。", 400)
    if event.status in {45_000_002, 45_000_151}:
        raise ProviderError(f"{_STAGE}拒绝接收音频{detail}，请检查音频输入。", 400)
    raise _Reconnect(f"{_STAGE}会话中断{detail}，正在重新连接。")


class VolcInterpreter:
    def __init__(
        self, api_key: str, source_language: str, target_language: str, *,
        on_source: Callable[[str, str, bool], None],
        on_result: Callable[[str, str, str], None],
        on_status: Callable[[str], None],
        on_discard: Callable[[str], None] | None = None,
    ) -> None:
        self._key = api_key.strip()
        if not self._key or any(not 33 <= ord(character) <= 126 for character in self._key):
            raise ProviderError("请填写豆包语音控制台的有效 API Key。", 401)
        if not valid_pair(source_language, target_language):
            raise ProviderError("豆包同声传译不支持该语言组合，请重新选择源语言和目标语言。", 400)
        self._source_language = source_language
        self._target_language = target_language
        self._on_source = on_source
        self._on_result = on_result
        self._on_status = on_status
        self._on_discard = on_discard
        self._lock = Lock()
        self._device_lost = Event()
        self._pending = bytearray()
        self._overflowed = False

    def feed(self, pcm: bytes) -> None:
        """Queue raw signed 16-bit mono 16 kHz audio from the capture thread."""
        if not pcm or len(pcm) % 2:
            return
        with self._lock:
            if self._overflowed or self._device_lost.is_set():
                return
            if len(self._pending) + len(pcm) > _MAX_PENDING_BYTES:
                self._pending.clear()
                self._overflowed = True
            else:
                self._pending.extend(pcm)

    def disconnect_audio(self) -> None:
        """Finish this audio stream and start a fresh provider session after device loss."""
        self._device_lost.set()

    def _clear_audio(self) -> None:
        with self._lock:
            self._pending.clear()
            self._overflowed = False
            self._device_lost.clear()

    def _next_packet(self, *, tail: bool = False) -> bytes:
        with self._lock:
            if self._overflowed:
                if tail:
                    return b""
                raise _Reconnect("火山引擎音频发送积压，正在恢复后续字幕。")
            if len(self._pending) < _PACKET_BYTES and not tail:
                return b""
            result = bytes(self._pending[:_PACKET_BYTES])
            del self._pending[:_PACKET_BYTES]
            return result

    def run(self, stop_event: Event) -> None:
        if websocket is None:
            raise ProviderError("缺少 websocket-client 依赖，请重新安装。", 400)
        retry_delay = 1.0
        while not stop_event.is_set():
            connection = None
            session_id = str(uuid4())
            subtitles = _Subtitles(session_id, self._on_source, self._on_result, self._on_discard)
            try:
                connection = websocket.create_connection(
                    ENDPOINT,
                    header={
                        "X-Api-Key": self._key, "X-Api-Resource-Id": RESOURCE_ID,
                        "X-Api-Connect-Id": session_id,
                    },
                    timeout=_CONNECT_TIMEOUT, redirect_limit=0, suppress_origin=True,
                )
                if connection.getstatus() != 101:
                    raise ProviderError("火山引擎同声传译地址没有完成 WebSocket 握手。", 400)
                if not self._start(connection, session_id, stop_event):
                    return
                self._clear_audio()
                retry_delay = 1.0
                self._on_status("")
                next_send = self._process(connection, session_id, subtitles, stop_event)
                self._finish(connection, session_id, subtitles, next_send)
                if stop_event.is_set():
                    return
                continue
            except websocket.WebSocketBadStatusException as error:
                status = error.status_code
                message = _http_message(_STAGE, status)
                if status not in {408, 425, 429, 500, 502, 503, 504}:
                    raise ProviderError(message, status) from None
                if status == 429:
                    retry_delay = max(retry_delay, 4.0)
            except _Reconnect as error:
                message = str(error)
            except (OSError, websocket.WebSocketException):
                message = "火山引擎同声传译连接中断，正在重新连接。"
            finally:
                subtitles.flush_translations(force=True)
                subtitles.discard_partial()
                self._clear_audio()
                if connection is not None:
                    with suppress(OSError, websocket.WebSocketException):
                        connection.close(timeout=0.2)

            if not stop_event.is_set():
                self._on_status(message)
                stop_event.wait(retry_delay)
                retry_delay = min(retry_delay * 2, 12.0)

    def _start(self, connection, session_id: str, stop_event: Event) -> bool:
        connection.settimeout(0.5)
        connection.send_binary(_start_request(session_id, self._source_language, self._target_language))
        deadline = monotonic() + _CONNECT_TIMEOUT
        while not stop_event.is_set():
            if monotonic() >= deadline:
                raise _Reconnect("火山引擎同声传译初始化超时，正在重新连接。")
            event = self._receive(connection, session_id, 0.1)
            if event is not None:
                _check_response(event)
                if event.kind == _Kind.STARTED:
                    return True
        return False

    def _process(self, connection, session_id: str, subtitles: _Subtitles, stop_event: Event) -> float:
        next_send = monotonic()
        while not stop_event.is_set() and not self._device_lost.is_set():
            now = monotonic()
            if now >= next_send:
                packet = self._next_packet()
                if packet:
                    connection.settimeout(0.8)
                    connection.send_binary(_audio_request(session_id, packet))
                    # Keep the packet clock stable across small scheduler overshoots, without sending in bursts.
                    next_send += _PACKET_SECONDS
                    if next_send <= now:
                        next_send = now + _PACKET_SECONDS
                else:
                    next_send = now
            remaining = next_send - monotonic()
            wait = min(0.02, remaining) if remaining > 0 else 0.02
            if self._receive_subtitles(connection, session_id, subtitles, wait):
                raise _Reconnect("火山引擎同声传译会话已结束，正在重新连接。")
        return next_send

    def _receive_subtitles(
        self, connection, session_id: str, subtitles: _Subtitles, timeout: float, *, draining: bool = False,
    ) -> bool:
        event = self._receive(connection, session_id, timeout)
        if event is not None:
            _check_response(event)
            if event.kind == _Kind.FINISHED:
                return True
            subtitles.handle(event, draining=draining)
        subtitles.flush_translations()
        return False

    def _finish(self, connection, session_id: str, subtitles: _Subtitles, next_send: float) -> None:
        with suppress(_Reconnect, ProviderError, OSError, websocket.WebSocketException):
            audio_deadline = monotonic() + _MAX_PENDING_BYTES * _PACKET_SECONDS / _PACKET_BYTES
            while monotonic() < audio_deadline and (packet := self._next_packet(tail=True)):
                while (until_send := next_send - monotonic()) > 0:
                    if self._receive_subtitles(connection, session_id, subtitles, until_send, draining=True):
                        return
                connection.settimeout(0.2)
                connection.send_binary(_audio_request(session_id, packet))
                next_send = monotonic() + _PACKET_SECONDS
            connection.settimeout(0.2)
            connection.send_binary(_request(session_id, _Kind.FINISH))
            deadline = monotonic() + _FINISH_TIMEOUT
            while (remaining := deadline - monotonic()) > 0:
                if self._receive_subtitles(connection, session_id, subtitles, min(0.1, remaining), draining=True):
                    return

    @staticmethod
    def _receive(connection, session_id: str, timeout: float) -> _Response | None:
        connection.settimeout(max(0.001, timeout))
        try:
            opcode, data = connection.recv_data()
        except websocket.WebSocketTimeoutException:
            return None
        if opcode == websocket.ABNF.OPCODE_CLOSE:
            raise _Reconnect("火山引擎同声传译连接已关闭，正在重新连接。")
        if opcode != websocket.ABNF.OPCODE_BINARY:
            raise _Reconnect("火山引擎同声传译返回了异常消息，正在重新连接。")
        try:
            event = _parse_response(data)
        except (ValueError, TypeError, AttributeError):
            raise _Reconnect("火山引擎同声传译返回了损坏的消息，正在重新连接。") from None
        return event if event.session_id in {"", session_id} else None
