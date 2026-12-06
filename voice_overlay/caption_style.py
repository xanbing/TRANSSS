from dataclasses import asdict, dataclass, field, replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QFontComboBox, QFormLayout, QGroupBox,
    QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

MIN_LINE_SPACING = -16
MAX_LINE_SPACING = 32


@dataclass(frozen=True)
class TrackStyle:
    family: str = "Microsoft YaHei UI"
    face: str = "regular"
    size: int = 26
    color: str = "#ffffff"
    background: bool = True
    background_color: str = "#b2192531"
    lines: int = 2
    alignment: str = "left"

    def font(self) -> QFont:
        font = QFont(self.family)
        font.setPixelSize(self.size)
        font.setBold(self.face in {"bold", "bold_italic"})
        font.setItalic(self.face in {"italic", "bold_italic"})
        return font

    def from_data(self, values) -> "TrackStyle":
        values = values if isinstance(values, dict) else {}
        family, face, size, lines = (values.get(key) for key in ("family", "face", "size", "lines"))
        background = values.get("background")
        alignment = values.get("alignment")
        colors = []
        for key in ("color", "background_color"):
            value = values.get(key)
            colors.append(value if isinstance(value, str) and QColor(value).isValid() else getattr(self, key))
        return TrackStyle(
            family if isinstance(family, str) and family.strip() else self.family,
            face if face in ("regular", "bold", "italic", "bold_italic") else self.face,
            size if type(size) is int and 12 <= size <= 64 else self.size,
            colors[0], background if type(background) is bool else self.background,
            colors[1], lines if type(lines) is int and 1 <= lines <= 8 else self.lines,
            alignment if alignment in ("left", "center", "right") else self.alignment,
        )


def translation_style() -> TrackStyle:
    return TrackStyle(family="新宋体", size=16, color="#f5fafc", background_color="#b20a111a", lines=6)


@dataclass(frozen=True)
class CaptionStyle:
    layout: str = "alternating"
    original: TrackStyle = field(default_factory=TrackStyle)
    translation: TrackStyle = field(default_factory=translation_style)
    line_spacing: int = 0

    @classmethod
    def from_data(cls, data: dict) -> "CaptionStyle":
        values = data.get("caption_style")
        if not isinstance(values, dict):
            size = data.get("font_size")
            if type(size) is int:
                return cls(
                    original=replace(TrackStyle(), alignment="center"),
                    translation=replace(translation_style(), alignment="center").from_data({"size": size}),
                )
            return cls()
        layout = values.get("layout")
        spacing = values.get("line_spacing")
        original = replace(TrackStyle(), alignment="center")
        translation = replace(translation_style(), alignment="center")
        return cls(
            "blocks" if layout == "blocks" else "alternating",
            original.from_data(values.get("original")),
            translation.from_data(values.get("translation")),
            spacing if type(spacing) is int and MIN_LINE_SPACING <= spacing <= MAX_LINE_SPACING else 1,
        )

    def to_data(self) -> dict:
        return asdict(self)


class ColorButton(QPushButton):
    changed = Signal()

    def __init__(self, value: str, title: str) -> None:
        super().__init__()
        self.value = QColor(value)
        self.value.setAlpha(255)
        self._title = title
        self._update_swatch()
        self.clicked.connect(self._pick)

    def _pick(self) -> None:
        value = QColorDialog.getColor(self.value, self, self._title)
        if value.isValid():
            self.value = value
            self._update_swatch()
            self.changed.emit()

    def _update_swatch(self) -> None:
        swatch = QPixmap(18, 12)
        swatch.fill(Qt.GlobalColor.transparent)
        painter = QPainter(swatch)
        painter.fillRect(swatch.rect().adjusted(1, 1, -1, -1), self.value)
        painter.setPen(self.palette().color(QPalette.ColorRole.Mid))
        painter.drawRect(swatch.rect().adjusted(0, 0, -1, -1))
        painter.end()
        self.setIcon(QIcon(swatch))
        self.setIconSize(swatch.size())
        self.setText(self.value.name().upper())

    def hex_value(self) -> str:
        return self.value.name()


class TrackEditor(QGroupBox):
    changed = Signal()

    def __init__(self, title: str, style: TrackStyle) -> None:
        super().__init__(title)
        self.setObjectName("trackEditor")
        layout = QFormLayout(self)
        layout.setHorizontalSpacing(11)
        layout.setVerticalSpacing(6)
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(style.family))
        self.face = QComboBox()
        for name, value in (("常规", "regular"), ("粗体", "bold"), ("斜体", "italic"), ("粗斜体", "bold_italic")):
            self.face.addItem(name, value)
        self.face.setCurrentIndex(self.face.findData(style.face))
        self.size = QSpinBox()
        self.size.setRange(12, 64)
        self.size.setValue(style.size)
        self.size.setSuffix(" px")
        self.alignment = QComboBox()
        for name, value in (("左对齐", "left"), ("居中", "center"), ("右对齐", "right")):
            self.alignment.addItem(name, value)
        self.alignment.setCurrentIndex(self.alignment.findData(style.alignment))
        self.color = ColorButton(style.color, "选择文字颜色")
        self.background = QCheckBox("开启")
        self.background.setChecked(style.background)
        self.background_color = ColorButton(style.background_color, "选择背景颜色")
        self.background_color.setEnabled(style.background)
        self._initial_alpha = QColor(style.background_color).alpha()
        self._initial_transparency = round((255 - self._initial_alpha) * 100 / 255)
        self.background_transparency = QSpinBox()
        self.background_transparency.setRange(0, 100)
        self.background_transparency.setSuffix("%")
        self.background_transparency.setValue(self._initial_transparency)
        self.background_transparency.setEnabled(style.background)
        self.background_transparency.setToolTip("0% 为不透明，100% 为全透明。")
        self.lines = QSpinBox()
        self.lines.setRange(1, 8)
        self.lines.setValue(style.lines)
        self.lines.setSuffix(" 行")
        background = QHBoxLayout()
        background.addWidget(self.background)
        background.addWidget(self.background_color, 1)
        layout.addRow("字体", self.family)
        layout.addRow("字形", self.face)
        layout.addRow("字号", self.size)
        layout.addRow("对齐方式", self.alignment)
        layout.addRow("文字颜色", self.color)
        layout.addRow("字幕背景", background)
        layout.addRow("背景透明度", self.background_transparency)
        layout.addRow("显示行数", self.lines)

        self.family.currentFontChanged.connect(self.changed)
        self.face.currentIndexChanged.connect(self.changed)
        self.size.valueChanged.connect(self.changed)
        self.alignment.currentIndexChanged.connect(self.changed)
        self.color.changed.connect(self.changed)
        self.background.toggled.connect(self.background_color.setEnabled)
        self.background.toggled.connect(self.background_transparency.setEnabled)
        self.background.toggled.connect(self.changed)
        self.background_color.changed.connect(self.changed)
        self.background_transparency.valueChanged.connect(self.changed)
        self.lines.valueChanged.connect(self.changed)

    def value(self) -> TrackStyle:
        background_color = QColor(self.background_color.value)
        transparency = self.background_transparency.value()
        alpha = self._initial_alpha if transparency == self._initial_transparency else round(255 * (100 - transparency) / 100)
        background_color.setAlpha(alpha)
        return TrackStyle(
            self.family.currentFont().family(), self.face.currentData(), self.size.value(), self.color.hex_value(),
            self.background.isChecked(), background_color.name(QColor.NameFormat.HexArgb), self.lines.value(),
            self.alignment.currentData(),
        )


class CaptionStyleEditor(QWidget):
    changed = Signal()

    def __init__(self, style: CaptionStyle) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        self.layout_mode = QComboBox()
        self.layout_mode.addItem("原文、译文交替", "alternating")
        self.layout_mode.addItem("原文、译文分块", "blocks")
        self.layout_mode.setCurrentIndex(self.layout_mode.findData(style.layout))
        self.line_spacing = QSpinBox()
        self.line_spacing.setRange(MIN_LINE_SPACING, MAX_LINE_SPACING)
        self.line_spacing.setValue(style.line_spacing)
        self.line_spacing.setSuffix(" px")
        self.line_spacing.setToolTip("负值可以继续收紧行距。极小字号会限制最小距离。")
        layout_group = QGroupBox("字幕排列")
        settings = QHBoxLayout(layout_group)
        mode = QFormLayout()
        mode.addRow("双语排列", self.layout_mode)
        spacing = QFormLayout()
        spacing.addRow("行间距", self.line_spacing)
        settings.addLayout(mode, 1)
        settings.addLayout(spacing, 1)
        root.addWidget(layout_group)

        tracks = QHBoxLayout()
        self.original = TrackEditor("原文", style.original)
        self.translation = TrackEditor("译文", style.translation)
        tracks.addWidget(self.original, 1)
        tracks.addWidget(self.translation, 1)
        root.addLayout(tracks)
        self.layout_mode.currentIndexChanged.connect(self.changed)
        self.line_spacing.valueChanged.connect(self.changed)
        self.original.changed.connect(self.changed)
        self.translation.changed.connect(self.changed)

    def value(self) -> CaptionStyle:
        return CaptionStyle(
            self.layout_mode.currentData(), self.original.value(), self.translation.value(), self.line_spacing.value()
        )
