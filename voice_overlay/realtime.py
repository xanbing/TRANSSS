"""Continuous OpenAI Realtime ASR over a single WebSocket connection."""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
from contextlib import suppress
import json
from threading import Event, Lock
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

try:
    import websocket
except ImportError:
    websocket = None

from .capture import STREAM_SAMPLE_RATE
from .providers import ApiSettings, ProviderError, _http_message, _prepare


_STAGE = "OpenAI 实时语音识别"
_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
_POLL_SECONDS = 0.045
_AUDIO_POLL_SECONDS = 0.020
_CONNECT_TIMEOUT = 6.0
_PING_INTERVAL = 18.0
_PING_TIMEOUT = 10.0
_TRANSCRIPT_TIMEOUT = 25.0
_ROTATE_SECONDS = 55 * 60
_MAX_PENDING_BYTES = STREAM_SAMPLE_RATE * 2 * 3
_MAX_APPEND_BYTES = STREAM_SAMPLE_RATE * 2 // 5
_MAX_ITEMS = 24
_MAX_TEXT = 8_192
_RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


class _Reconnect(RuntimeError):
    """The audio buffer cannot safely continue on this socket."""


class RealtimeTranscriber:
    def __init__(
        self,
        settings: ApiSettings,
        on_source: Callable[[str, str], None],
        on_complete: Callable[[str, str], None],
        on_status: Callable[[str], None],
        *,
        source_language: str = "",
        model: str = "gpt-live-transcribe",
    ) -> None:
        api = _prepare(settings, _STAGE, require_model=False)
        url = urlsplit(api.base_url)
        if url.scheme != "https" or url.hostname != "api.openai.com" or (
            url.port not in (None, 443) or url.path not in ("", "/v1")
        ):
            raise ProviderError("实时识别需要 OpenAI 官方 API 地址 https://api.openai.com/v1。", 400)
        self._key = api.api_key
        self._model = model
        self._language = source_language.strip().lower().replace("_", "-")
        self._on_source = on_source
        self._on_complete = on_complete
        self._on_status = on_status
        self._lock = Lock()
        self._packets: deque[bytes | None] = deque()
        self._pending_bytes = 0
        self._capture_open = False
        self._drop_current = False
        self._overflowed = False

    def feed(self, pcm24k: bytes) -> None:
        """Queue signed little-endian mono PCM. Called by the capture worker."""
        if not pcm24k:
            return
        with self._lock:
            self._capture_open = True
            if self._drop_current:
                return
            if self._pending_bytes + len(pcm24k) > _MAX_PENDING_BYTES:
                self._packets.clear()
                self._pending_bytes = 0
                self._drop_current = True
                self._overflowed = True
                return
            self._packets.append(pcm24k)
            self._pending_bytes += len(pcm24k)

    def commit(self) -> None:
        """Mark the end of one spoken turn without blocking capture."""
        with self._lock:
            if not self._capture_open:
                return
            self._capture_open = False
            if self._drop_current:
                self._drop_current = False
            else:
                self._packets.append(None)

    def _next_batch(self) -> tuple[bytes, bool]:
        pcm = bytearray()
        with self._lock:
            if self._overflowed:
                raise _Reconnect("实时识别连接过慢，正在恢复后续字幕。")
            while self._packets and len(pcm) < _MAX_APPEND_BYTES:
                frame = self._packets.popleft()
                if frame is None:
                    return bytes(pcm), True
                self._pending_bytes -= len(frame)
                pcm.extend(frame)
        return bytes(pcm), False

    def _discard_audio(self) -> None:
        with self._lock:
            self._packets.clear()
            self._pending_bytes = 0
            self._overflowed = False
            self._drop_current = self._capture_open

    def _idle(self) -> bool:
        with self._lock:
            return not self._capture_open and not self._packets

    def run(self, stop_event: Event) -> None:
        """Run the send/receive loop. Only this worker touches the socket."""
        if websocket is None:
            raise ProviderError("缺少 websocket-client 依赖，请重新运行安装脚本。", 400)
        retry_delay = 1.0
        while not stop_event.is_set():
            connection = None
            try:
                connection = websocket.create_connection(
                    _URL,
                    header={"Authorization": f"Bearer {self._key}"},
                    timeout=_CONNECT_TIMEOUT,
                    redirect_limit=0,
                    suppress_origin=True,
                )
                if connection.getstatus() != 101:
                    raise ProviderError("OpenAI 实时识别地址没有完成 WebSocket 握手。", 400)
                self._configure(connection, stop_event)
                if not stop_event.is_set():
                    retry_delay = 1.0
                    self._on_status("")
                    self._process(connection, stop_event)
                continue
            except websocket.WebSocketBadStatusException as error:
                status = error.status_code
                if status not in _RETRYABLE_HTTP:
                    raise ProviderError(_http_message(_STAGE, status), status) from None
                message = _http_message(_STAGE, status)
                if status == 429:
                    retry_delay = max(retry_delay, 4.0)
            except ProviderError as error:
                if error.status not in _RETRYABLE_HTTP:
                    raise
                message = str(error)
                if error.status == 429:
                    retry_delay = max(retry_delay, 4.0)
            except _Reconnect as error:
                message = str(error)
            except (OSError, websocket.WebSocketException):
                message = "OpenAI 实时识别连接中断，正在重新连接。"
            finally:
                if connection is not None:
                    with suppress(OSError, websocket.WebSocketException):
                        connection.close(timeout=0.2)

            if not stop_event.is_set():
                self._on_status(message)
                stop_event.wait(retry_delay)
                self._discard_audio()
                retry_delay = min(retry_delay * 2, 12.0)

    def _configure(self, connection, stop_event: Event) -> None:
        transcription = {"model": self._model, "delay": "low"}
        if self._language and self._language != "auto":
            transcription["languages"] = [self._language]
        self._send(connection, {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": STREAM_SAMPLE_RATE},
                    "transcription": transcription,
                    "turn_detection": None,
                }},
            },
        })
        deadline = monotonic() + _CONNECT_TIMEOUT
        while not stop_event.is_set():
            if monotonic() >= deadline:
                raise _Reconnect("OpenAI 实时识别配置超时，正在重新连接。")
            event, _ = self._receive(connection)
            if event is not None:
                if event.get("type") == "session.updated":
                    return
                if event.get("type") == "error":
                    self._raise_service_error(event, configuring=True)

    def _process(self, connection, stop_event: Event) -> None:
        # Nothing has been sent on this socket yet, so pre-connection overflow can be discarded here.
        with self._lock:
            overflowed_during_connect = self._overflowed
        if overflowed_during_connect:
            self._discard_audio()
        session_prefix = uuid4().hex
        partials: dict[str, str] = {}
        finished: deque[str] = deque(maxlen=_MAX_ITEMS)
        waiting = 0
        next_ping = monotonic() + _PING_INTERVAL
        pong_deadline = None
        rotate_at = monotonic() + _ROTATE_SECONDS
        transcript_activity = monotonic()
        while not stop_event.is_set():
            now = monotonic()
            if now >= rotate_at and waiting == 0 and not partials and self._idle():
                return
            if now >= rotate_at + 4 * 60:
                raise _Reconnect("正在更新 OpenAI 实时识别会话。")
            if waiting and now - transcript_activity >= _TRANSCRIPT_TIMEOUT:
                raise _Reconnect("OpenAI 实时识别迟迟未完成字幕，正在恢复连接。")
            if pong_deadline is not None and now >= pong_deadline:
                raise _Reconnect("OpenAI 实时识别没有响应，正在重新连接。")
            if now >= next_ping:
                connection.settimeout(1.0)
                connection.ping()
                next_ping = now + _PING_INTERVAL
                pong_deadline = now + _PING_TIMEOUT

            pcm, commit = self._next_batch()
            if stop_event.is_set():
                return
            if pcm:
                self._send(connection, {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                })
            if commit and not stop_event.is_set():
                self._send(connection, {"type": "input_audio_buffer.commit"})
                if waiting == 0:
                    transcript_activity = now
                waiting += 1
                if waiting > _MAX_ITEMS:
                    raise _Reconnect("OpenAI 实时识别处理较慢，正在恢复后续字幕。")

            # While a turn is open, pick up newly captured 20 ms frames promptly.
            timeout = _POLL_SECONDS if self._idle() else _AUDIO_POLL_SECONDS
            event, pong = self._receive(connection, timeout)
            if pong:
                pong_deadline = None
            if event is None or stop_event.is_set():
                continue
            kind = event.get("type")
            if kind == "error":
                self._raise_service_error(event, configuring=False)
            item = event.get("item_id")
            if not isinstance(item, str) or not item or len(item) > 120 or item in finished:
                continue
            key = f"{session_prefix}:{item}"
            if kind == "conversation.item.input_audio_transcription.delta":
                delta = event.get("delta")
                if isinstance(delta, str) and delta:
                    transcript_activity = now
                    text = (partials.get(item, "") + delta)[:_MAX_TEXT]
                    partials[item] = text
                    if len(partials) > _MAX_ITEMS:
                        raise _Reconnect("OpenAI 实时识别暂未完成多条字幕，正在恢复连接。")
                    self._on_source(key, text)
            elif kind == "conversation.item.input_audio_transcription.completed":
                partials.pop(item, None)
                finished.append(item)
                waiting = max(0, waiting - 1)
                transcript_activity = now
                text = event.get("transcript")
                if isinstance(text, str) and text.strip():
                    self._on_status("")
                    self._on_complete(key, text.strip())
            elif kind == "conversation.item.input_audio_transcription.failed":
                partials.pop(item, None)
                finished.append(item)
                waiting = max(0, waiting - 1)
                transcript_activity = now
                self._on_status("当前一句语音识别失败，正在继续识别。")

    @staticmethod
    def _send(connection, event: dict) -> None:
        connection.settimeout(1.0)
        connection.send(json.dumps(event, ensure_ascii=True, separators=(",", ":")))

    @staticmethod
    def _receive(connection, timeout: float = _POLL_SECONDS) -> tuple[dict | None, bool]:
        connection.settimeout(timeout)
        try:
            opcode, payload = connection.recv_data(control_frame=True)
        except websocket.WebSocketTimeoutException:
            return None, False
        if opcode == websocket.ABNF.OPCODE_PONG:
            return None, True
        if opcode == websocket.ABNF.OPCODE_CLOSE:
            raise _Reconnect("OpenAI 实时识别连接已断开，正在重新连接。")
        if opcode != websocket.ABNF.OPCODE_TEXT or len(payload) > 256_000:
            return None, False
        try:
            event = json.loads(payload)
        except (ValueError, UnicodeError):
            raise _Reconnect("OpenAI 实时识别返回了无法读取的消息，正在重新连接。") from None
        return (event if isinstance(event, dict) else None), False

    @staticmethod
    def _raise_service_error(event: dict, *, configuring: bool) -> None:
        error = event.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if code in ("rate_limit_exceeded", "insufficient_quota"):
            if code == "insufficient_quota":
                raise ProviderError("OpenAI 实时识别额度不足，请检查 API 账户余额。", 402)
            raise ProviderError("OpenAI 实时识别触发速率限制，正在稍后重试。", 429)
        if code in ("server_error", "session_expired"):
            raise _Reconnect("OpenAI 实时识别服务暂时不可用，正在重新连接。")
        if configuring or code in ("invalid_api_key", "model_not_found"):
            raise ProviderError("OpenAI 拒绝实时识别配置，请检查 API Key、模型权限及语言设置。", 400)
        raise _Reconnect("OpenAI 实时识别无法处理当前语音，正在恢复后续字幕。")
