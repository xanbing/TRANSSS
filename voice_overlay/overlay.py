import ctypes
from ctypes import wintypes
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import zip_longest
from math import ceil

from PySide6.QtCore import QAbstractNativeEventFilter, QPoint, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor, QFontMetricsF, QGuiApplication, QMouseEvent, QPainter, QPen, QTextLayout, QTextLine, QTextOption,
)
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from .caption_style import CaptionStyle, TrackStyle
from .captions import CaptionSnapshot


_TEXT_INSET = 21
_BACKGROUND_X = 3
_BACKGROUND_Y = 1
_TOPMOST = wintypes.HWND(-1)
_KEEP_GEOMETRY_WITHOUT_ACTIVATION = 0x0001 | 0x0002 | 0x0010 | 0x0200


def _topmost_function():
    if QGuiApplication.platformName() != "windows":
        return None
    call = ctypes.windll.user32.SetWindowPos
    call.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT)
    call.restype = wintypes.BOOL
    return call


@dataclass
class _Row:
    style: TrackStyle
    height: int
    baseline: float
    layout: QTextLayout | None = None
    line: QTextLine | None = None
    gap: int = 0

    @cached_property
    def ink(self) -> QRectF:
        bounds = QRectF()
        for run in self.line.glyphRuns():
            font = run.rawFont()
            for index, position in zip(run.glyphIndexes(), run.positions()):
                glyph = font.boundingRect(index)
                if not glyph.isEmpty():
                    bounds = bounds.united(glyph.translated(position))
        return self.line.naturalTextRect() if bounds.isEmpty() else bounds


def _blank_row(style: TrackStyle) -> _Row:
    metrics = QFontMetricsF(style.font())
    return _Row(style, max(1, ceil(metrics.height())) + 2 * _BACKGROUND_Y, metrics.ascent() + _BACKGROUND_Y)


def _safe_spacing(spacing: int, source: _Row, translation: _Row) -> int:
    min_height = min(source.height, translation.height)
    min_ascent = min(source.baseline, translation.baseline)
    min_descent = min(source.height - source.baseline, translation.height - translation.baseline)
    # Bound the overlap by the font slots, even when alternating text reorders the tracks.
    min_advance = max(3, min_height // 2)
    return max(spacing, 1 - min_height, min(0, ceil(min_advance - min_ascent - min_descent)))


def _wrap(text: str, width: int, blank: _Row) -> list[_Row]:
    rows = []
    font = blank.style.font()
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        layout = QTextLayout(paragraph, font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        option.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute)
        layout.setTextOption(option)
        layout.beginLayout()
        while (line := layout.createLine()).isValid():
            line.setLineWidth(width)
            rows.append(replace(blank, layout=layout, line=line))
        layout.endLayout()
    return rows


def _track_rows(captions: list[CaptionSnapshot], blank: _Row, width: int, field: str) -> dict[str, list[_Row]]:
    remaining = blank.style.lines
    rows = {}
    for caption in reversed(captions):
        text = getattr(caption, field)
        if text:
            available = _wrap(text, width, blank)
            rows[caption.key] = available[-remaining:]
            remaining -= len(rows[caption.key])
        if remaining == 0:
            break
    return rows


def caption_text_width(width: int) -> int:
    return max(1, width - 2 * _TEXT_INSET)


def layout_caption_rows(captions: list[CaptionSnapshot], style: CaptionStyle, text_width: int) -> list[_Row]:
    original_slot = _blank_row(style.original)
    translation_slot = _blank_row(style.translation)
    source = _track_rows(captions, original_slot, text_width, "original")
    translated = _track_rows(captions, translation_slot, text_width, "translated")
    original_empty = style.original.lines - sum(map(len, source.values()))
    translation_empty = style.translation.lines - sum(map(len, translated.values()))
    if style.layout == "blocks":
        originals = [row for item in captions for row in source.get(item.key, ())]
        translations = [row for item in captions for row in translated.get(item.key, ())]
        rows = [original_slot] * original_empty + originals + [translation_slot] * translation_empty + translations
    else:
        rows = []
        for item in reversed(captions):
            pairs = zip_longest(source.get(item.key, ()), translated.get(item.key, ()))
            for original, translation in reversed(list(pairs)):
                if translation is not None:
                    rows.append(translation)
                elif translation_empty:
                    rows.append(translation_slot)
                    translation_empty -= 1
                if original is not None:
                    rows.append(original)
                elif original_empty:
                    rows.append(original_slot)
                    original_empty -= 1
        for translation, original in zip_longest([translation_slot] * translation_empty, [original_slot] * original_empty):
            rows.extend(row for row in (translation, original) if row is not None)
        rows.reverse()
    gap = _safe_spacing(style.line_spacing, original_slot, translation_slot)
    return [replace(row, gap=gap if index else 0) for index, row in enumerate(rows)]


def caption_rows_height(rows: list[_Row]) -> int:
    return sum(row.height + row.gap for row in rows)


def paint_caption_rows(painter: QPainter, rows: list[_Row], width: float, *, top: float = 0.0) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    text_positions = []
    y = top
    for row in rows:
        y += row.gap
        if row.line is None:
            y += row.height
            continue
        text_rect = row.line.naturalTextRect()
        text_width = text_rect.width()
        if row.style.alignment == "left":
            x = _TEXT_INSET
        elif row.style.alignment == "right":
            x = width - _TEXT_INSET - text_width
        else:
            x = (width - text_width) / 2
        origin = QPointF(x - text_rect.x(), y + row.baseline - row.line.ascent())
        slot = QRectF(0, y, width, row.height)
        if row.style.background:
            background = row.ink.translated(origin)
            background.adjust(-_BACKGROUND_X, -_BACKGROUND_Y, _BACKGROUND_X, _BACKGROUND_Y)
            painter.fillRect(background.intersected(slot), QColor(row.style.background_color))
        text_positions.append((row, origin, slot))
        y += row.height

    for row, origin, slot in text_positions:
        painter.save()
        painter.setClipRect(slot, Qt.ClipOperation.IntersectClip)
        painter.setPen(QColor(row.style.color))
        row.line.draw(painter, origin)
        painter.restore()
    painter.restore()


class SubtitleOverlay(QWidget):
    position_changed = Signal()

    def __init__(self, position, style: CaptionStyle) -> None:
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        super().__init__(None, flags)
        self.setWindowTitle("TRANSSS · 字幕")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._enabled = True
        self._moving = False
        self._style = style
        self._captions: list[CaptionSnapshot] = []
        self._rows: list[_Row] = []
        self._logical_width = 1
        self._scale = 1.0
        self._drag_offset = None
        self._screen_name = ""
        self._anchor = None
        self._screen_area = None
        self._topmost = _topmost_function()
        self._maintenance = QTimer(self, interval=400)
        self._maintenance.timeout.connect(self._keep_above)
        self._status = QLabel("待机", None, flags)
        self._status.setWindowTitle("TRANSSS · 状态")
        self._status.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._status.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._status.setStyleSheet("QLabel {color: white; background: #202020; padding: 4px 8px;}")
        self._microphone = QLabel("", None, flags)
        self._microphone.setWindowTitle("TRANSSS · 麦克风")
        self._microphone.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._microphone.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._microphone.setTextFormat(Qt.TextFormat.PlainText)
        self._microphone.setWordWrap(True)
        self._microphone.setStyleSheet("QLabel {color: #fff5c9; background: #242424; padding: 6px 10px; font-size: 20px;}")
        self._microphone_timeout = QTimer(self, singleShot=True, interval=12_000)
        self._microphone_timeout.timeout.connect(self._microphone.hide)
        if isinstance(position, dict):
            name = position.get("screen")
            x, bottom = position.get("x"), position.get("bottom")
            if isinstance(name, str):
                self._screen_name = name
            if type(x) is int and type(bottom) is int:
                self._anchor = QPoint(x, bottom)

        self._render()

    def set_appearance(self, style: CaptionStyle) -> None:
        self._style = style
        self._render()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.set_moving(False)
        self._render()

    def set_status(self, text: str) -> None:
        self._status.setText(text)
        if self._enabled:
            self._status.adjustSize()
            self._keep_above()

    def set_microphone_caption(self, text: str, finished: bool) -> None:
        self._microphone_timeout.stop()
        if not text:
            self._microphone.hide()
            return
        self._microphone.setText(f"我的麦克风 · {text[:800]}")
        self._position_microphone()
        self._microphone.show()
        self._keep_above()
        self._maintenance.start()
        if finished:
            self._microphone_timeout.start()

    def _position_microphone(self) -> None:
        screen = self._screen_for_overlay()
        if screen is None:
            return
        area = screen.availableGeometry()
        self._microphone.setFixedWidth(min(820, max(1, area.width() - 24)))
        self._microphone.adjustSize()
        below = self.geometry().bottom() + 8
        bottom = area.bottom() - self._microphone.height() - 20
        y = below if self.isVisible() and below <= bottom else bottom
        if self.isVisible() and below > bottom:
            y = max(area.top() + 48, self.y() - self._microphone.height() - 8)
        x = area.center().x() - self._microphone.width() // 2
        self._microphone.move(x, max(area.top(), y))

    def set_moving(self, moving: bool) -> None:
        if moving == self._moving:
            return
        self._moving = moving
        self._drag_offset = None
        flags = self.windowFlags()
        transparent = Qt.WindowType.WindowTransparentForInput
        flags = flags & ~transparent if moving else flags | transparent
        self.winId()
        self.overrideWindowFlags(flags)
        self.windowHandle().setFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not moving)
        self.setCursor(Qt.CursorShape.SizeAllCursor if moving else Qt.CursorShape.ArrowCursor)
        self._render()

    def set_captions(self, captions: list[CaptionSnapshot]) -> None:
        self._captions = captions
        self._render()

    def clear_caption(self) -> None:
        self.set_captions([])

    def reset_position(self, screen) -> None:
        self._screen_name = screen.name() if screen else ""
        self._anchor = None
        self._render()
        self.position_changed.emit()

    def position(self) -> dict:
        value = {"screen": self._screen_name}
        if self._anchor is not None:
            value.update(x=self._anchor.x(), bottom=self._anchor.y())
        return value

    def _screen_for_overlay(self):
        screen = next((screen for screen in QGuiApplication.screens() if screen.name() == self._screen_name), None)
        return screen or QGuiApplication.primaryScreen()

    def _render(self) -> None:
        screen = self._screen_for_overlay()
        if screen is None:
            return

        area = screen.availableGeometry()
        screen_changed = self._screen_area != area
        self._screen_area = area
        width = min(1180, max(1, area.width() - 36), max(420, round(area.width() * 0.72)))
        self._rows = self._layout_rows(caption_text_width(width))
        total_height = caption_rows_height(self._rows)
        self._logical_width = width
        self._scale = min(1.0, max(1, area.height()) / max(1, total_height))
        frame_width = max(1, ceil(width * self._scale))
        frame_height = min(max(1, area.height()), max(1, ceil(total_height * self._scale)))
        if self.width() != frame_width or self.height() != frame_height:
            self.setFixedSize(frame_width, frame_height)
        if self._drag_offset is None:
            if self._anchor is None:
                x = area.center().x() - self.width() // 2
                bottom = area.bottom() - round(area.height() * 0.13)
            else:
                x, bottom = self._anchor.x(), self._anchor.y()
            x = min(max(x, area.left()), max(area.left(), area.right() - self.width() + 1))
            y = min(max(bottom - self.height(), area.top()), max(area.top(), area.bottom() - self.height() + 1))
            self.move(x, y)
        if self._enabled:
            self.update()
            showing = not self.isVisible()
            if showing:
                self.show()
            if screen_changed or not self._status.isVisible():
                self._status.adjustSize()
                self._status.move(area.topLeft() + QPoint(12, 12))
            if not self._status.isVisible():
                self._status.show()
            if showing or screen_changed:
                self._keep_above()
            if not self._maintenance.isActive():
                self._maintenance.start()
        else:
            self.hide()
            self._status.hide()
            if not self._microphone.isVisible():
                self._maintenance.stop()
        if self._microphone.isVisible():
            self._position_microphone()

    def _keep_above(self) -> None:
        if not self._enabled and not self._microphone.isVisible():
            self._maintenance.stop()
            return
        screen = self._screen_for_overlay()
        if screen is not None and screen.availableGeometry() != self._screen_area:
            self._render()
            return
        if self._topmost is not None:
            for window in (self, self._status, self._microphone):
                if window.isVisible():
                    self._topmost(int(window.winId()), _TOPMOST, 0, 0, 0, 0, _KEEP_GEOMETRY_WITHOUT_ACTIVATION)

    def _layout_rows(self, text_width: int) -> list[_Row]:
        captions = self._captions
        if not captions:
            originals = self._style.original.lines
            translations = self._style.translation.lines
            captions = [
                CaptionSnapshot(
                    f"preview:{index}", "test test" if index < originals else "", "测试测试" if index < translations else ""
                )
                for index in range(max(originals, translations))
            ]
        return layout_caption_rows(captions, self._style, text_width)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if self._moving and QGuiApplication.platformName() == "windows":
            # A layered Windows window needs nonzero alpha to receive mouse hits.
            painter.fillRect(self.rect(), QColor(0, 0, 0, 1))
        painter.save()
        painter.scale(self._scale, self._scale)
        paint_caption_rows(painter, self._rows, self._logical_width)
        painter.restore()
        if self._moving:
            pen = QPen(QColor("#8c8c8c"), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._moving and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.pos()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            point = self.geometry().center()
            screen = QGuiApplication.screenAt(point) or QGuiApplication.screenAt(event.globalPosition().toPoint())
            if screen is not None:
                self._screen_name = screen.name()
                self._anchor = QPoint(self.x(), self.y() + self.height())
                self._render()
                self.position_changed.emit()
            event.accept()

    def closeEvent(self, event) -> None:
        self._maintenance.stop()
        self._status.close()
        self._microphone_timeout.stop()
        self._microphone.close()
        super().closeEvent(event)


class SubtitleHotkey(QAbstractNativeEventFilter):
    ID = 0x4920
    WM_HOTKEY = 0x0312

    def __init__(self, callback, *, identifier: int = ID, key: int = ord("S"), modifiers: int = 0x0003) -> None:
        super().__init__()
        self._callback = callback
        self._identifier = identifier
        self.registered = bool(ctypes.windll.user32.RegisterHotKey(None, identifier, modifiers | 0x4000, key))
        if self.registered:
            QApplication.instance().installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            record = wintypes.MSG.from_address(int(message))
            if record.message == self.WM_HOTKEY and record.wParam == self._identifier:
                self._callback()
                return True, 0
        return False, 0

    def release(self) -> None:
        if self.registered:
            ctypes.windll.user32.UnregisterHotKey(None, self._identifier)
            QApplication.instance().removeNativeEventFilter(self)
            self.registered = False
