#!/usr/bin/env python3
"""Strive Input Logger — aplicativo desktop (PySide6) baseado no design do Figma.

Executar:   python app.py
Empacotar:  build_exe.bat  (PyInstaller)
"""
from __future__ import annotations

import copy
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetrics, QIcon, QImage, QKeySequence,
                           QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton,
                               QPlainTextEdit, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

import health_ui
from session_writer import next_session_number
from config import (ACTIONS, APP_DIR, BUTTONS, CHAR_DISPLAY, CHAR_NAMES, CHARACTERS, DIRECTIONS, ICON_DIR,
                    MOVEMENTS, SAMPLE_HZ, SLOT_NAME, SLOTS, all_profiles, apply_profile, binding_label,
                    default_profile_name, is_xbox, load_config, norm_key, save_config, slug_file)

# --------------------------------------------------------------------------- #
# Escala e tema
# --------------------------------------------------------------------------- #
SC = 1.0  # o design do Figma foi feito em ~2540 px de largura; a escala é calculada na inicialização


def px(v: float) -> int:
    return max(1, int(round(v * SC)))


BG, PANEL, HEAD = "#0b0d10", "#12151a", "#14181d"
BORDER, BORDER2 = "#22262d", "#2c313a"
KEY, KEY_BORDER = "#1c2026", "#2a2f37"
TEXT, MUTED, DIM = "#e6e8eb", "#8a919b", "#59606a"
INPUT_BG = "#0f1216"
GREEN = "#3ecf8e"
P_COL = {"p1": "#f0606b", "p2": "#60a5fa"}

HEAD_FONTS = ["Barlow Condensed", "Oswald", "Bahnschrift SemiCondensed", "Bahnschrift Condensed",
              "Arial Narrow", "Segoe UI", "Arial"]
BODY_FONTS = ["Inter", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial"]
MONO_FONTS = ["JetBrains Mono", "Cascadia Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono",
              "Courier New"]

AL = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
AR = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
AC = Qt.AlignmentFlag.AlignCenter
ARROW = {7: "↖", 8: "↑", 9: "↗", 4: "←", 6: "→", 1: "↙", 2: "↓", 3: "↘"}
VEC = {7: (-1, -1), 8: (0, -1), 9: (1, -1), 4: (-1, 0), 6: (1, 0), 1: (-1, 1), 2: (0, 1), 3: (1, 1)}


def font(families, size, bold=False, spacing=0.0) -> QFont:
    f = QFont()
    f.setFamilies(families)
    f.setPixelSize(px(size))
    f.setBold(bold)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing * SC)
    return f


def lbl(text="", size=17, color=TEXT, fam=None, bold=False, spacing=0.0, rich=False) -> QLabel:
    w = QLabel(text)
    if rich:
        w.setTextFormat(Qt.TextFormat.RichText)
    w.setFont(font(fam or BODY_FONTS, size, bold, spacing))
    w.setStyleSheet(f"color:{color};")
    return w


def mix(a: str, b: str, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    return QColor(int(ca.red() + (cb.red() - ca.red()) * t), int(ca.green() + (cb.green() - ca.green()) * t),
                  int(ca.blue() + (cb.blue() - ca.blue()) * t))


def make_icon(kind: str, color: str = MUTED, size: int = 20) -> QPixmap:
    s = px(size)
    pm = QPixmap(s, s)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), max(1.4, s / 11))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    u = s / 20.0
    if kind == "folder":
        path = QPainterPath()
        path.moveTo(2 * u, 5 * u); path.lineTo(8 * u, 5 * u); path.lineTo(10 * u, 7.5 * u)
        path.lineTo(18 * u, 7.5 * u); path.lineTo(18 * u, 16 * u); path.lineTo(2 * u, 16 * u); path.closeSubpath()
        p.drawPath(path)
    elif kind == "search":
        p.drawEllipse(QRectF(3 * u, 3 * u, 10 * u, 10 * u))
        p.drawLine(QPointF(12 * u, 12 * u), QPointF(17 * u, 17 * u))
    elif kind == "info":
        p.drawEllipse(QRectF(2.5 * u, 2.5 * u, 15 * u, 15 * u))
        p.drawLine(QPointF(10 * u, 9 * u), QPointF(10 * u, 14 * u))
        p.drawPoint(QPointF(10 * u, 6.2 * u))
    elif kind == "shield":
        path = QPainterPath()
        path.moveTo(10 * u, 2 * u); path.lineTo(17 * u, 5 * u); path.lineTo(17 * u, 10 * u)
        path.cubicTo(17 * u, 14 * u, 13 * u, 17 * u, 10 * u, 18.5 * u)
        path.cubicTo(7 * u, 17 * u, 3 * u, 14 * u, 3 * u, 10 * u); path.lineTo(3 * u, 5 * u); path.closeSubpath()
        p.drawPath(path)
        p.drawPolyline([QPointF(7 * u, 10 * u), QPointF(9.2 * u, 12.2 * u), QPointF(13 * u, 8 * u)])
    elif kind == "sliders":
        for i, (y, kx) in enumerate(((5, 7), (10, 13), (15, 5))):
            p.drawLine(QPointF(2 * u, y * u), QPointF(18 * u, y * u))
            p.setBrush(QColor(PANEL))
            p.drawEllipse(QPointF(kx * u, y * u), 2.2 * u, 2.2 * u)
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "scan":
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            cx, cy = (3 if sx > 0 else 17) * u, (3 if sy > 0 else 17) * u
            p.drawPolyline([QPointF(cx, cy + 4 * u * sy), QPointF(cx, cy), QPointF(cx + 4 * u * sx, cy)])
        p.drawLine(QPointF(5 * u, 10 * u), QPointF(15 * u, 10 * u))
    p.end()
    return pm


_asset_dir = Path(tempfile.gettempdir()) / "strive_logger_assets"


def write_assets() -> tuple[str, str]:
    _asset_dir.mkdir(parents=True, exist_ok=True)
    chev = _asset_dir / "chevron.svg"
    chev.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
                    '<path d="M2 5l5 5 5-5" fill="none" stroke="#8a919b" stroke-width="1.7" '
                    'stroke-linecap="round" stroke-linejoin="round"/></svg>', encoding="utf-8")
    check = _asset_dir / "check.svg"
    check.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
                     '<path d="M2.5 7.5l3 3 6-7" fill="none" stroke="#0b0d10" stroke-width="2" '
                     'stroke-linecap="round" stroke-linejoin="round"/></svg>', encoding="utf-8")
    return chev.as_posix(), check.as_posix()


def build_qss() -> str:
    chev, check = write_assets()
    return f"""
    #root {{ background: {BG}; }}
    QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER2}; padding: 4px; }}
    #panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: {px(4)}px; }}
    #panelHead {{ background: {HEAD}; border: none; border-bottom: 1px solid {BORDER}; }}
    #footer {{ background: {HEAD}; border: none; border-top: 1px solid {BORDER}; }}
    #hline {{ background: {BORDER}; border: none; }}
    #vline {{ background: {BORDER}; border: none; }}
    QComboBox {{ background: {INPUT_BG}; border: 1px solid {BORDER2}; border-radius: {px(4)}px;
                 padding: 0 {px(16)}px; font-size: {px(21)}px; color: {TEXT}; }}
    QComboBox:hover {{ border-color: #3a414c; }}
    QComboBox::drop-down {{ border: none; width: {px(36)}px; }}
    QComboBox::down-arrow {{ image: url({chev}); width: {px(14)}px; height: {px(14)}px; }}
    QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER2}; color: {TEXT};
                 selection-background-color: #222833; outline: 0; font-size: {px(19)}px; }}
    QComboBox#flat {{ background: transparent; border: none; padding: 0; font-size: {px(18)}px; }}
    QPushButton {{ background: #171a1f; border: 1px solid {KEY_BORDER}; border-radius: {px(4)}px;
                   color: {TEXT}; font-size: {px(19)}px; font-weight: 600; padding: 0 {px(18)}px; }}
    QPushButton:hover {{ background: #1d2127; border-color: #3a414c; }}
    QPushButton:checked {{ background: #232932; border-color: #566070; }}
    QPushButton#link {{ background: transparent; border: none; color: {MUTED}; font-size: {px(18)}px;
                        font-weight: 400; padding: 0; }}
    QPushButton#link:hover {{ color: {TEXT}; }}
    QPushButton#rec {{ font-size: {px(17)}px; }}
    QPushButton#chip {{ background: #161a20; font-size: {px(19)}px; padding: 0 {px(18)}px; }}
    QLineEdit {{ background: {INPUT_BG}; border: 1px solid {BORDER2}; border-radius: {px(4)}px;
                 padding: 0 {px(12)}px; font-size: {px(18)}px; color: {TEXT}; }}
    QLineEdit:focus {{ border-color: #566070; }}
    QCheckBox {{ spacing: {px(14)}px; font-size: {px(20)}px; color: {TEXT}; }}
    QCheckBox::indicator {{ width: {px(24)}px; height: {px(24)}px; border-radius: {px(4)}px;
                 border: 1px solid #3a414c; background: {INPUT_BG}; }}
    QCheckBox::indicator:checked {{ background: {TEXT}; border-color: {TEXT}; image: url({check}); }}
    QSlider::groove:horizontal {{ height: {px(4)}px; background: #2a2f37; border-radius: {px(2)}px; }}
    QSlider::sub-page:horizontal {{ background: #566070; border-radius: {px(2)}px; }}
    QSlider::handle:horizontal {{ background: {TEXT}; width: {px(14)}px; margin: -{px(6)}px 0;
                 border-radius: {px(7)}px; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ background: transparent; width: {px(10)}px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: #2a2f37; border-radius: {px(5)}px; min-height: {px(30)}px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QDialog {{ background: {PANEL}; }}
    QMessageBox {{ background: {PANEL}; }}
    """


# --------------------------------------------------------------------------- #
# Blocos básicos
# --------------------------------------------------------------------------- #
class Panel(QFrame):
    def __init__(self, idx: str, title: str, right=None):
        super().__init__()
        self.setObjectName("panel")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = QFrame()
        head.setObjectName("panelHead")
        head.setFixedHeight(px(72))
        h = QHBoxLayout(head)
        h.setContentsMargins(px(26), 0, px(26), 0)
        h.setSpacing(px(16))
        h.addWidget(lbl(idx, 16, DIM, MONO_FONTS))
        h.addWidget(lbl(title.upper(), 32, TEXT, HEAD_FONTS, True, 0.4))
        h.addStretch(1)
        if isinstance(right, QWidget):
            h.addWidget(right)
        elif right:
            h.addWidget(lbl(right, 18, MUTED))
        v.addWidget(head)
        self.content = QVBoxLayout()
        self.content.setContentsMargins(0, 0, 0, 0)
        self.content.setSpacing(0)
        v.addLayout(self.content, 1)


class Footer(QFrame):
    def __init__(self, left: str, right=None, size=17):
        super().__init__()
        self.setObjectName("footer")
        h = QHBoxLayout(self)
        h.setContentsMargins(px(26), px(12), px(26), px(12))
        self.left = lbl(left, size, MUTED)
        h.addWidget(self.left)
        h.addStretch(1)
        if isinstance(right, QWidget):
            h.addWidget(right)
        elif right is not None:
            self.right = lbl(right, size, GREEN, MONO_FONTS)
            h.addWidget(self.right)


class HLine(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("hline")
        self.setFixedHeight(1)


class VLine(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("vline")
        self.setFixedWidth(1)


class ElidedLabel(QLabel):
    def __init__(self, text="", size=17, color=TEXT, fam=None):
        super().__init__()
        self.full = text
        self.setFont(font(fam or MONO_FONTS, size))
        self.setStyleSheet(f"color:{color};")
        self.setMinimumWidth(10)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full(self, text: str) -> None:
        self.full = text
        self.setToolTip(text)
        self._elide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def _elide(self):
        fm = QFontMetrics(self.font())
        self.setText(fm.elidedText(self.full, Qt.TextElideMode.ElideMiddle, max(10, self.width() - 4)))


# --------------------------------------------------------------------------- #
# 01 — Live inputs
# --------------------------------------------------------------------------- #
def draw_arrow(p: QPainter, rect: QRectF, vec: tuple[int, int], color: QColor) -> None:
    dx, dy = vec
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    c = rect.center()
    half = rect.height() * 0.24
    a = QPointF(c.x() - ux * half, c.y() - uy * half)
    b = QPointF(c.x() + ux * half, c.y() + uy * half)
    pen = QPen(color, max(1.5, px(2.2)))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawLine(a, b)
    head = rect.height() * 0.16
    for ang in (0.75, -0.75):
        import math
        ca, sa = math.cos(ang), math.sin(ang)
        hx = -(ux * ca - uy * sa) * head
        hy = -(ux * sa + uy * ca) * head
        p.drawLine(b, QPointF(b.x() + hx, b.y() + hy))


class InputPad(QWidget):
    ROWS = [["P", "K", "S", "HS"], ["D", "RC", "FD", "DASH"]]

    def __init__(self, slot: str):
        super().__init__()
        self.slot = slot
        self.col = QColor(P_COL[slot])
        self.dir = 5
        self.btns: set[str] = set()
        self.cell, self.gap = px(42), px(4)
        self.kw, self.kh, self.kgap, self.sep = px(62), px(60), px(8), px(27)
        gw = 3 * self.cell + 2 * self.gap
        self.setFixedSize(gw + self.sep + 4 * self.kw + 3 * self.kgap, gw)

    def set_state(self, d: int, btns: set[str]) -> None:
        if d != self.dir or btns != self.btns:
            self.dir, self.btns = d, set(btns)
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = px(4)
        idle_bg, idle_bd = QColor(KEY), QColor(KEY_BORDER)
        dark = QColor("#14080a") if self.slot == "p1" else QColor("#06101d")
        n = 7
        for row in range(3):
            for col in range(3):
                num = [[7, 8, 9], [4, 5, 6], [1, 2, 3]][row][col]
                rect = QRectF(col * (self.cell + self.gap), row * (self.cell + self.gap), self.cell, self.cell)
                on = num == self.dir
                p.setPen(QPen(self.col if on else idle_bd, 1))
                p.setBrush(self.col if on else idle_bg)
                p.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), r, r)
                if num == 5:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(dark if on else QColor(MUTED))
                    p.drawEllipse(rect.center(), px(2.5), px(2.5))
                else:
                    draw_arrow(p, rect, VEC[num], dark if on else QColor("#9aa1ab"))
        x0 = 3 * self.cell + 2 * self.gap + self.sep
        y0 = (self.height() - (2 * self.kh + self.kgap)) / 2
        for ri, names in enumerate(self.ROWS):
            for ci, name in enumerate(names):
                rect = QRectF(x0 + ci * (self.kw + self.kgap), y0 + ri * (self.kh + self.kgap), self.kw, self.kh)
                on = name in self.btns
                p.setPen(QPen(self.col if on else idle_bd, 1))
                p.setBrush(self.col if on else idle_bg)
                p.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), r, r)
                size = 28 if len(name) <= 2 else 21
                p.setFont(font(HEAD_FONTS, size, True))
                p.setPen(dark if on else QColor("#cfd3d9"))
                p.drawText(rect, AC, name)
        del n


class LiveCard(QWidget):
    def __init__(self, slot: str):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(px(24))
        h = QHBoxLayout()
        h.setSpacing(px(14))
        h.addWidget(lbl(slot.upper(), 17, P_COL[slot], MONO_FONTS, True))
        self.name = lbl("", 34, TEXT, HEAD_FONTS, True, 0.3)
        h.addWidget(self.name)
        h.addStretch(1)
        self.live = lbl("", 17, MUTED, MONO_FONTS, rich=True)
        h.addWidget(self.live)
        v.addLayout(h)
        self.pad = InputPad(slot)
        v.addWidget(self.pad)

    def set_name(self, name: str) -> None:
        self.name.setText(CHAR_DISPLAY.get(name, name).upper())

    def set_live(self, live: bool) -> None:
        self.live.setText(f"<span style='color:{GREEN}'>●</span> LIVE" if live
                          else f"<span style='color:{DIM}'>○</span> OFFLINE")


class Timeline(QWidget):
    CELLS = 48
    WINDOW_NS = 3_000_000_000

    def __init__(self):
        super().__init__()
        self.setFixedHeight(px(82))
        self.now = 0
        self.acts = {"p1": [], "p2": []}

    def set_data(self, snap: dict) -> None:
        self.now = snap["now"]
        self.acts = {s: snap[s]["activity"] for s in SLOTS}
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0e1115"))
        p.setPen(QPen(QColor(BORDER), 1))
        p.drawLine(0, 0, self.width(), 0)
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        m = px(27)
        w = self.width() - 2 * m
        p.setFont(font(MONO_FONTS, 14))
        p.setPen(QColor(DIM))
        for i, text in enumerate(("-3s", "-2s", "-1s")):
            p.drawText(QRectF(m + w * i / 3.0, px(8), px(60), px(20)), AL, text)
        p.drawText(QRectF(m + w - px(60), px(8), px(60), px(20)), AR, "NOW")
        pitch = w / self.CELLS
        sw, sh = max(2.0, pitch - px(5)), px(12)
        start = self.now - self.WINDOW_NS
        slice_ns = self.WINDOW_NS / self.CELLS
        for ri, slot in enumerate(SLOTS):
            lit = set()
            for t, on in self.acts[slot]:
                if on and t >= start:
                    lit.add(min(self.CELLS - 1, int((t - start) / slice_ns)))
            col = QColor(P_COL[slot])
            dim = mix(PANEL, P_COL[slot], 0.30)
            y = px(34) + ri * px(20)
            p.setPen(Qt.PenStyle.NoPen)
            for c in range(self.CELLS):
                p.setBrush(col if c in lit else dim)
                p.drawRect(QRectF(m + c * pitch, y, sw, sh))


class InputLog(QWidget):
    HEAD_H, ROW_H = 40, 38

    def __init__(self, slot: str):
        super().__init__()
        self.slot = slot
        self.entries: list[dict] = []
        self.now = self.t0 = 0
        self.setFixedHeight(px(self.HEAD_H) + 3 * px(self.ROW_H) + px(6))

    def set_data(self, entries, now, t0) -> None:
        self.entries, self.now, self.t0 = entries, now, t0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, hh = self.width(), px(self.HEAD_H)
        p.setFont(font(MONO_FONTS, 14))
        p.setPen(QColor(DIM))
        p.drawText(QRect(0, 0, w, hh), AL, "TIMESTAMP")
        p.drawText(QRect(0, 0, w, hh), AR, "INPUT / FRAMES")
        rows = []
        for i, e in enumerate(self.entries):
            end = self.entries[i + 1]["start"] if i + 1 < len(self.entries) else self.now
            if e["dir"] != 5 or e["btns"]:
                rows.append((e, max(1, round((end - e["start"]) / 1e9 * 60))))
        rows = rows[-3:][::-1]
        col = QColor(P_COL[self.slot])
        for i, (e, frames) in enumerate(rows):
            y = hh + i * px(self.ROW_H)
            rect = QRect(0, y, w, px(self.ROW_H))
            p.setPen(QPen(QColor(BORDER), 1))
            p.drawLine(0, y, w, y)
            t = max(0.0, (e["start"] - self.t0) / 1e9)
            ts = f"{int(t // 60):02d}:{int(t % 60):02d}.{int((t % 1) * 1000):03d}"
            p.setFont(font(MONO_FONTS, 17))
            p.setPen(QColor("#9aa1ab"))
            p.drawText(rect, AL, ts)
            p.drawText(rect, AR, f"{frames}f")
            parts = []
            if e["dir"] != 5:
                parts.append((ARROW[e["dir"]], col))
            for b in e["btns"]:
                if parts:
                    parts.append(("+", QColor(MUTED)))
                parts.append((b, col))
            p.setFont(font(BODY_FONTS, 19, True))
            fm = QFontMetrics(p.font())
            gap = px(10)
            total = sum(fm.horizontalAdvance(s) for s, _c in parts) + gap * (len(parts) - 1)
            x = w * 0.58 - total / 2
            for s, c in parts:
                p.setPen(c)
                adv = fm.horizontalAdvance(s)
                p.drawText(QRectF(x, y, adv + 2, px(self.ROW_H)), AL, s)
                x += adv + gap


class LivePanel(Panel):
    def __init__(self):
        head = QWidget()
        hh = QHBoxLayout(head)
        hh.setContentsMargins(0, 0, 0, 0)
        hh.setSpacing(px(18))
        self.hp = lbl("", 16, MUTED, MONO_FONTS, True, rich=True)     # barras de vida (captura de tela ativa)
        self.hp.setToolTip("Health bar state read from the screen. P1/P2 are the HUD slots, not the character side.")
        self.hp.hide()
        hh.addWidget(self.hp)
        hh.addWidget(lbl("60 FPS · frame-aligned", 18, MUTED))
        super().__init__("01", "Live inputs", head)
        top = QWidget()
        th = QHBoxLayout(top)
        th.setContentsMargins(px(26), px(26), px(26), px(26))
        th.setSpacing(px(26))
        self.cards = {s: LiveCard(s) for s in SLOTS}
        th.addWidget(self.cards["p1"])
        th.addWidget(VLine())
        th.addWidget(self.cards["p2"])
        self.content.addWidget(top)
        self.timeline = Timeline()
        self.content.addWidget(self.timeline)
        logs = QWidget()
        lh = QHBoxLayout(logs)
        lh.setContentsMargins(px(26), px(8), px(26), px(8))
        lh.setSpacing(px(44))
        self.logs = {s: InputLog(s) for s in SLOTS}
        lh.addWidget(self.logs["p1"])
        lh.addWidget(self.logs["p2"])
        self.content.addWidget(logs)
        self.content.addStretch(1)
        self.footer = Footer("Filled keys = held input · newest event first", "")
        self.content.addWidget(self.footer)

    def set_health(self, states: dict | None) -> None:
        """states = {"p1": estado, "p2": estado} enquanto a captura de tela está ativa; None esconde."""
        if not states:
            if not self.hp.isHidden():
                self.hp.hide()
            return
        text = "&nbsp;&nbsp;".join(
            f"<span style='color:{P_COL[s]}'>{s.upper()}</span> "
            f"<span style='color:{health_ui.STATE_COLOR.get(states.get(s), DIM)}'>"
            f"HP {health_ui.STATE_SHORT.get(states.get(s), '?')}</span>" for s in SLOTS)
        if text != self.hp.text() or self.hp.isHidden():
            self.hp.setText(text)
            self.hp.show()

    def update_live(self, snap: dict) -> None:
        for s in SLOTS:
            d = snap[s]
            self.cards[s].pad.set_state(d["dir"], {b for b in BUTTONS if d["state"].get(b)})
            self.cards[s].set_live(d["connected"])
            self.logs[s].set_data(d["log"], snap["now"], snap["t0"])
        self.timeline.set_data(snap)
        self.footer.right.setText(f"POLL {SAMPLE_HZ} Hz · JITTER {snap['jitter_ms']:.1f} ms")


# --------------------------------------------------------------------------- #
# 02 — Match files
# --------------------------------------------------------------------------- #
class FilesPanel(Panel):
    change_dir = Signal()
    record_toggled = Signal(bool)

    def __init__(self):
        self.count = lbl("0 saved", 18, MUTED)
        self.rec_btn = QPushButton("● Start capture")
        self.rec_btn.setObjectName("rec")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setFixedHeight(px(44))
        self.rec_btn.setMinimumWidth(px(210))
        self.count.setMinimumWidth(px(190))
        holder = QWidget()
        hh = QHBoxLayout(holder)
        hh.setContentsMargins(0, 0, 0, 0)
        hh.setSpacing(px(18))
        hh.addWidget(self.count)
        hh.addWidget(self.rec_btn)
        super().__init__("02", "Match files", holder)
        self.rec_btn.clicked.connect(lambda on: self.record_toggled.emit(on))

        path_row = QFrame()
        pr = QHBoxLayout(path_row)
        pr.setContentsMargins(px(26), px(14), px(26), px(14))
        pr.setSpacing(px(12))
        icon = QLabel()
        icon.setPixmap(make_icon("folder", MUTED, 22))
        pr.addWidget(icon)
        self.path = ElidedLabel("", 17, "#c3c8cf")
        pr.addWidget(self.path, 1)
        change = QPushButton("Change")
        change.setObjectName("link")
        change.setCursor(Qt.CursorShape.PointingHandCursor)
        change.clicked.connect(self.change_dir)
        pr.addWidget(change)
        self.content.addWidget(path_row)
        self.content.addWidget(HLine())

        self.table = QWidget()
        self.grid = QGridLayout(self.table)
        self.grid.setContentsMargins(px(26), px(14), px(26), px(6))
        self.grid.setHorizontalSpacing(px(14))
        self.grid.setVerticalSpacing(0)
        self.grid.setColumnStretch(0, 1)
        for col, width in ((1, 96), (2, 110), (3, 150)):
            self.grid.setColumnMinimumWidth(col, px(width))
        self.content.addWidget(self.table)
        self.content.addStretch(1)

        shield = QLabel()
        shield.setPixmap(make_icon("shield", GREEN, 22))
        self.content.addWidget(Footer("Both players in one row · 1 commands CSV + 1 metadata JSON", shield))

    def set_recording(self, on: bool) -> None:
        self.rec_btn.blockSignals(True)
        self.rec_btn.setChecked(on)
        self.rec_btn.blockSignals(False)
        if on:
            self.rec_btn.setText("■ Stop capture")
            self.rec_btn.setStyleSheet(f"color:{P_COL['p1']}; border-color:{P_COL['p1']};"
                                       f"background:{mix(PANEL, P_COL['p1'], 0.14).name()};")
        else:
            self.rec_btn.setText("● Start capture")
            self.rec_btn.setStyleSheet("")

    def set_files(self, files: list[dict], writing_name: str) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for c, text in enumerate(("MATCH / FILE", "TIME", "SIZE", "STATUS")):
            self.grid.addWidget(lbl(text, 14, DIM, MONO_FONTS), 0, c)
        saved = sum(1 for f in files if f["name"] != writing_name)
        self.count.setText(f"{saved} saved" + (" / 1 writing" if writing_name else ""))
        for r, f in enumerate(files[:4], start=1):
            writing = f["name"] == writing_name
            numcol = P_COL["p1"] if writing else DIM
            sep = HLine()
            self.grid.addWidget(sep, 2 * r - 1, 0, 1, 4) if r > 0 else None
            row = 2 * r
            badge = (f"&nbsp;&nbsp;<span style='color:{DIM}'>· {f['rounds']} rounds</span>"
                     if f.get("rounds", 0) >= 2 else "")
            name = lbl(f"<span style='color:{numcol}'>{f['no']:03d}</span>&nbsp;&nbsp;{f['name']}{badge}", 18, TEXT,
                       MONO_FONTS, rich=True)
            name.setMinimumHeight(px(46))
            self.grid.addWidget(name, row, 0)
            self.grid.addWidget(lbl(f["dur"], 17, "#9aa1ab", MONO_FONTS), row, 1)
            self.grid.addWidget(lbl(f["size"], 17, "#9aa1ab", MONO_FONTS), row, 2)
            dot = P_COL["p1"] if writing else GREEN
            self.grid.addWidget(lbl(f"<span style='color:{dot}'>●</span> {'Writing' if writing else 'Saved'}", 17,
                                    P_COL["p1"] if writing else "#9aa1ab", MONO_FONTS, rich=True), row, 3)


# --------------------------------------------------------------------------- #
# 03 — Rematch / split shortcut
# --------------------------------------------------------------------------- #
class KeyCap(QLabel):
    def __init__(self, text=""):
        super().__init__(text)
        self.setAlignment(AC)
        self.setFont(font(BODY_FONTS, 20, True))
        self.setMinimumSize(px(52), px(48))
        self.setStyleSheet(f"background:{KEY}; border:1px solid #333944; border-radius:{px(4)}px;"
                           f"color:{TEXT}; padding:0 {px(12)}px;")


class RematchPanel(Panel):
    rebind_key = Signal()
    change_combo = Signal()
    split_now = Signal()
    background_toggled = Signal(bool)
    audio_toggled = Signal(bool)
    audio_device_changed = Signal(str)

    def __init__(self):
        super().__init__("03", "Rematch / split shortcut", "Always available")
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(px(26), px(22), px(26), px(14))
        h.setSpacing(px(18))
        h.addWidget(lbl("Global keyboard", 19, MUTED))
        self.key = KeyCap("F8")
        h.addWidget(self.key)
        self.key_btn = QPushButton("Rebind")
        self.key_btn.setObjectName("link")
        self.key_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.key_btn.clicked.connect(self.rebind_key)
        h.addWidget(self.key_btn)
        h.addSpacing(px(20))
        h.addWidget(VLine())
        h.addSpacing(px(20))
        self.hold = lbl("Either controller", 19, MUTED)
        h.addWidget(self.hold)
        self.hold_ms = lbl("HOLD 500 ms", 14, DIM, MONO_FONTS)
        h.addWidget(self.hold_ms)
        self.c1, self.c2 = KeyCap("L3"), KeyCap("R3")
        h.addWidget(self.c1)
        h.addWidget(lbl("+", 17, DIM))
        h.addWidget(self.c2)
        self.combo_btn = QPushButton("Change")
        self.combo_btn.setObjectName("link")
        self.combo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.combo_btn.clicked.connect(self.change_combo)
        h.addWidget(self.combo_btn)
        h.addStretch(1)
        self.content.addWidget(row)

        row2 = QWidget()
        h2 = QHBoxLayout(row2)
        h2.setContentsMargins(px(26), px(8), px(26), px(18))
        self.bg = QCheckBox("Listen when the game is focused")
        self.bg.toggled.connect(self.background_toggled)
        h2.addWidget(self.bg)
        h2.addStretch(1)
        h2.addWidget(lbl("1 TRIGGER = 1 FILE", 14, DIM, MONO_FONTS))
        self.content.addWidget(row2)

        row3 = QWidget()
        h3 = QHBoxLayout(row3)
        h3.setContentsMargins(px(26), px(0), px(26), px(6))
        h3.setSpacing(px(16))
        self.audio_box = QCheckBox("Split rounds by game audio")
        self.audio_box.toggled.connect(self.audio_toggled)
        h3.addWidget(self.audio_box)
        self.audio_dev = QComboBox()
        self.audio_dev.setFixedHeight(px(42))
        self.audio_dev.setMinimumWidth(px(300))
        self.audio_dev.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.audio_dev.setMinimumContentsLength(18)
        self.audio_dev.activated.connect(lambda i: self.audio_device_changed.emit(self.audio_dev.itemData(i) or ""))
        h3.addWidget(self.audio_dev, 1)
        self.content.addWidget(row3)
        self.audio_status = lbl("", 16, MUTED)
        self.audio_status.setWordWrap(True)
        self.audio_status.setContentsMargins(px(26), 0, px(26), 0)
        self.content.addWidget(self.audio_status)
        self.audio_last = lbl("", 16, TEXT, MONO_FONTS)
        self.audio_last.setContentsMargins(px(26), px(2), px(26), px(10))
        self.content.addWidget(self.audio_last)
        self.health_row = health_ui.HealthRow(sys.modules[__name__])     # telemetria de vida: modo, estado, ações
        self.content.addWidget(self.health_row)
        self.content.addStretch(1)

        strip = QFrame()
        strip.setObjectName("footer")
        sv = QHBoxLayout(strip)
        sv.setContentsMargins(px(26), px(18), px(26), px(18))
        sv.setSpacing(px(16))
        txt = QVBoxLayout()
        txt.setSpacing(px(10))
        top = QHBoxLayout()
        top.setSpacing(px(12))
        top.addWidget(lbl("✂", 20, MUTED))
        self.flow = lbl("", 18, TEXT, MONO_FONTS)
        top.addWidget(self.flow)
        top.addStretch(1)
        txt.addLayout(top)
        note = lbl("No recording gap. One file per match. This marks the recording only; start the actual "
                   "rematch in Guilty Gear Strive.", 17, MUTED)
        note.setWordWrap(True)
        txt.addWidget(note)
        sv.addLayout(txt, 1)
        self.split_btn = QPushButton("Split now")
        self.split_btn.setFixedHeight(px(46))
        self.split_btn.clicked.connect(self.split_now)
        sv.addWidget(self.split_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.content.addWidget(strip)

    def set_audio_devices(self, names: list[str], current: str) -> None:
        self.audio_dev.blockSignals(True)
        self.audio_dev.clear()
        self.audio_dev.addItem("Default output (loopback)", "")
        sel = 0
        for n in names:
            self.audio_dev.addItem(n, n)
            if n == current:
                sel = self.audio_dev.count() - 1
        self.audio_dev.setCurrentIndex(sel)
        self.audio_dev.blockSignals(False)

    def set_audio_status(self, text: str, ok: bool) -> None:
        self.audio_status.setText(text)
        self.audio_status.setStyleSheet(f"color:{GREEN if ok and text.startswith('●') else (MUTED if ok else '#e0a34a')};")

    def set_flow(self, recording: bool, no: int, nxt: int) -> None:
        self.flow.setText(f"Save match_{no:03d} → start match_{nxt:03d} immediately" if recording
                          else f"Start match_{nxt:03d} now")


# --------------------------------------------------------------------------- #
# 04 — Controllers & mappings
# --------------------------------------------------------------------------- #
class ActionTile(QWidget):
    clicked = Signal(str)

    def __init__(self, slot: str, action: str, subtitle: str):
        super().__init__()
        self.slot, self.action, self.subtitle = slot, action, subtitle
        self.label = "—"
        self.active = self.capturing = self.test = self.hover = False
        self.setMinimumHeight(px(92))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_label(self, text: str) -> None:
        if text != self.label:
            self.label = text
            self.update()

    def set_active(self, active: bool, test: bool) -> None:
        if (active, test) != (self.active, self.test):
            self.active, self.test = active, test
            self.update()

    def set_capturing(self, on: bool) -> None:
        self.capturing = on
        self.update()

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(self.action)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = QColor(P_COL[self.slot])
        bg, border = QColor("#15181d"), QColor("#262b32")
        if self.capturing:
            bg, border = QColor("#1c2027"), QColor(TEXT)
        elif self.active and self.test:
            bg, border = mix("#15181d", P_COL[self.slot], 0.22), col
        elif self.hover:
            border = QColor("#3a404a")
        r = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        p.setBrush(bg)
        p.setPen(QPen(border, 1))
        p.drawRoundedRect(r, px(4), px(4))
        p.setFont(font(HEAD_FONTS, 34 if len(self.action) <= 2 else 27, True))
        p.setPen(col)
        p.drawText(QRectF(px(14), px(6), r.width() - px(70), px(46)), AL, self.action)
        p.setFont(font(BODY_FONTS, 17))
        p.setPen(QColor(MUTED))
        fm = QFontMetrics(p.font())
        p.drawText(QRectF(px(14), r.height() - px(36), r.width() - px(20), px(26)), AL,
                   fm.elidedText(self.subtitle, Qt.TextElideMode.ElideRight, int(r.width() - px(24))))
        text = "…" if self.capturing else self.label
        p.setFont(font(BODY_FONTS, 18, True))
        bw = max(px(38), QFontMetrics(p.font()).horizontalAdvance(text) + px(20))
        badge = QRectF(r.width() - px(12) - bw, px(12), bw, px(36))
        p.setBrush(QColor("#20242b"))
        p.setPen(QPen(QColor("#323843"), 1))
        p.drawRoundedRect(badge, px(4), px(4))
        p.setPen(QColor(TEXT))
        p.drawText(badge, AC, text)


class PlayerPanel(QWidget):
    device_chosen = Signal(str, int)
    profile_chosen = Signal(str, str)
    save_profile = Signal(str)
    tile_clicked = Signal(str, str)
    movement_changed = Signal(str, str)
    deadzone_changed = Signal(str, int)
    configure = Signal(str)
    reset = Signal(str)

    def __init__(self, slot: str, cfg: dict, main_cfg: dict):
        super().__init__()
        self.slot, self.cfg, self.main_cfg = slot, cfg, main_cfg
        self.devices: list = []
        self.assigned = -1
        col = P_COL[slot]
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(px(16))

        h = QHBoxLayout()
        bar = QFrame()
        bar.setFixedSize(px(5), px(34))
        bar.setStyleSheet(f"background:{col}; border:none;")
        h.addWidget(bar)
        h.addSpacing(px(8))
        h.addWidget(lbl(SLOT_NAME[slot].upper(), 38, col, HEAD_FONTS, True, 0.3))
        h.addStretch(1)
        self.status = lbl("", 17, MUTED, rich=True)
        h.addWidget(self.status)
        v.addLayout(h)

        self.device = QComboBox()
        self.device.setFixedHeight(px(54))
        self.device.activated.connect(self._device_activated)
        v.addWidget(self.device)

        ph = QHBoxLayout()
        ph.addWidget(lbl("Profile", 18, MUTED))
        ph.addSpacing(px(10))
        self.profile = QComboBox()
        self.profile.setObjectName("flat")
        self.profile.setCursor(Qt.CursorShape.PointingHandCursor)
        self.profile.activated.connect(self._profile_activated)
        ph.addWidget(self.profile, 1)
        sv = QPushButton("Save as…")
        sv.setObjectName("link")
        sv.setCursor(Qt.CursorShape.PointingHandCursor)
        sv.clicked.connect(lambda: self.save_profile.emit(self.slot))
        ph.addWidget(sv)
        v.addLayout(ph)

        sh = QHBoxLayout()
        sh.addWidget(lbl("GAME ACTION → CONTROLLER BUTTON", 14, DIM, MONO_FONTS))
        sh.addStretch(1)
        sh.addWidget(lbl("Click to rebind", 15, DIM))
        v.addLayout(sh)

        grid = QGridLayout()
        grid.setSpacing(px(10))
        self.tiles: dict[str, ActionTile] = {}
        for i, (key, name) in enumerate(ACTIONS):
            t = ActionTile(slot, key, name)
            t.clicked.connect(lambda k, s=slot: self.tile_clicked.emit(s, k))
            self.tiles[key] = t
            grid.addWidget(t, i // 4, i % 4)
        for c in range(4):
            grid.setColumnStretch(c, 1)
        v.addLayout(grid)
        self.hint = lbl("No buttons mapped for this controller. Pick a profile above or click "
                        "'Configure controller'.", 16, "#e0a34a")
        self.hint.setWordWrap(True)
        v.addWidget(self.hint)

        mh = QHBoxLayout()
        mh.addWidget(lbl("Movement", 18, MUTED))
        mh.addSpacing(px(8))
        self.movement = QComboBox()
        self.movement.addItems(MOVEMENTS)
        self.movement.setFixedSize(px(240), px(44))
        self.movement.activated.connect(lambda i: self.movement_changed.emit(self.slot, MOVEMENTS[i]))
        mh.addWidget(self.movement)
        mh.addStretch(1)
        mh.addWidget(lbl("Deadzone", 17, MUTED))
        self.dz_label = lbl("15%", 17, TEXT, MONO_FONTS)
        mh.addWidget(self.dz_label)
        self.dz = QSlider(Qt.Orientation.Horizontal)
        self.dz.setRange(0, 60)
        self.dz.setFixedWidth(px(110))
        self.dz.valueChanged.connect(self._dz_changed)
        mh.addWidget(self.dz)
        v.addLayout(mh)

        bh = QHBoxLayout()
        self.conf = QPushButton("  Configure controller")
        self.conf.setIcon(QIcon(make_icon("sliders", TEXT, 22)))
        self.conf.setFixedHeight(px(46))
        self.conf.clicked.connect(lambda: self.configure.emit(self.slot))
        bh.addWidget(self.conf)
        self.test = QPushButton("  Test inputs")
        self.test.setIcon(QIcon(make_icon("scan", TEXT, 22)))
        self.test.setCheckable(True)
        self.test.setFixedHeight(px(46))
        bh.addWidget(self.test)
        bh.addStretch(1)
        rs = QPushButton("Reset mappings")
        rs.setObjectName("link")
        rs.setCursor(Qt.CursorShape.PointingHandCursor)
        rs.clicked.connect(lambda: self.reset.emit(self.slot))
        bh.addWidget(rs)
        v.addLayout(bh)
        v.addStretch(1)

    # --- eventos internos ---
    def _device_activated(self, i: int) -> None:
        data = self.device.itemData(i)
        self.device_chosen.emit(self.slot, -1 if data is None else int(data))

    def _profile_activated(self, i: int) -> None:
        name = self.profile.itemData(i)
        if name:
            self.profile_chosen.emit(self.slot, name)

    def _dz_changed(self, val: int) -> None:
        self.dz_label.setText(f"{val}%")
        self.deadzone_changed.emit(self.slot, val)

    # --- atualização ---
    def set_devices(self, devices: list, assigned: int) -> None:
        self.devices, self.assigned = devices, assigned
        self.refresh()

    def refresh(self) -> None:
        for w in (self.device, self.profile, self.movement, self.dz):
            w.blockSignals(True)
        self.device.clear()
        self.device.addItem("— No controller —", None)
        sel = 0
        for i, name, _guid in self.devices:
            self.device.addItem(f"{name}  ·  #{i + 1:02d}", i)
            if i == self.assigned:
                sel = self.device.count() - 1
        self.device.setCurrentIndex(sel)

        self.profile.clear()
        self.profile.addItem("Custom", "")
        cur = 0
        for name in all_profiles(self.main_cfg):
            self.profile.addItem(name, name)
            if name == self.cfg["profile"]:
                cur = self.profile.count() - 1
        self.profile.setCurrentIndex(cur)

        self.movement.setCurrentIndex(MOVEMENTS.index(self.cfg["movement"]))
        self.dz.setValue(self.cfg["deadzone"])
        self.dz_label.setText(f"{self.cfg['deadzone']}%")
        xbox = is_xbox(self.cfg["controller_name"])
        for key, tile in self.tiles.items():
            tile.set_label(binding_label(self.cfg["mapping"].get(key), xbox))
        self.hint.setVisible(bool(self.cfg["controller_name"]) and
                             not any(k in self.cfg["mapping"] for k in BUTTONS))
        for w in (self.device, self.profile, self.movement, self.dz):
            w.blockSignals(False)

    def set_connected(self, connected: bool) -> None:
        if connected:
            self.status.setText(f"<span style='color:{GREEN}'>●</span> Connected")
        elif self.cfg["controller_name"]:
            self.status.setText(f"<span style='color:{P_COL['p1']}'>●</span> Disconnected")
        else:
            self.status.setText(f"<span style='color:{DIM}'>●</span> Not set")

    def set_live(self, state: dict) -> None:
        test = self.test.isChecked()
        for key, tile in self.tiles.items():
            tile.set_active(bool(state.get(key)), test)


class ControllersPanel(Panel):
    diagnostics = Signal()

    def __init__(self, cfg: dict):
        super().__init__("04", "Controllers & mappings", "Setup stays unlocked during capture")
        body = QWidget()
        h = QHBoxLayout(body)
        h.setContentsMargins(px(26), px(26), px(26), px(14))
        h.setSpacing(px(26))
        self.players = {s: PlayerPanel(s, cfg["players"][s], cfg) for s in SLOTS}
        h.addWidget(self.players["p1"])
        h.addWidget(VLine())
        h.addWidget(self.players["p2"])
        self.content.addWidget(body, 1)
        diag = QPushButton("Diagnostics (Ctrl+D)")
        diag.setObjectName("link")
        diag.setCursor(Qt.CursorShape.PointingHandCursor)
        diag.clicked.connect(self.diagnostics)
        foot = Footer("Mapping edits apply live and are timestamped in the current match file.", diag)
        foot.layout().insertWidget(0, self._info_icon())
        self.content.addWidget(foot)

    @staticmethod
    def _info_icon() -> QLabel:
        i = QLabel()
        i.setPixmap(make_icon("info", MUTED, 20))
        return i


# --------------------------------------------------------------------------- #
# 05 — Character select (com ícones customizáveis)
# --------------------------------------------------------------------------- #
ICON_W, ICON_H = 332, 208
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def icon_path(name: str) -> Path:
    return ICON_DIR / f"{slug_file(name)}.png"


def store_icon(name: str, src: str) -> bool:
    """Recorta/escala a imagem (cover) para o tamanho do card e salva em icons/<slug>.png."""
    img = QImage(src)
    if img.isNull():
        return False
    scaled = img.scaled(ICON_W, ICON_H, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation)
    x, y = (scaled.width() - ICON_W) // 2, (scaled.height() - ICON_H) // 2
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    return scaled.copy(x, y, ICON_W, ICON_H).save(str(icon_path(name)), "PNG")


class CharTile(QWidget):
    clicked = Signal(str)
    icon_changed = Signal(str)

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.display = CHAR_DISPLAY[name]
        self.marks: list[str] = []
        self.hover = False
        self.pix: QPixmap | None = None
        self.setMinimumHeight(px(104))
        self.setMinimumWidth(px(60))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAcceptDrops(True)
        self.setToolTip(f"{name}\nBotão direito: trocar ícone · ou arraste uma imagem aqui")
        self.reload()

    def reload(self) -> None:
        path = icon_path(self.name)
        self.pix = QPixmap(str(path)) if path.exists() else None
        if self.pix is not None and self.pix.isNull():
            self.pix = None
        self.update()

    def set_marks(self, marks: list[str]) -> None:
        if marks != self.marks:
            self.marks = marks
            self.update()

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(self.name)

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        a_set = menu.addAction("Set icon…")
        a_clear = menu.addAction("Remove custom icon")
        a_clear.setEnabled(self.pix is not None)
        chosen = menu.exec(e.globalPos())
        if chosen == a_set:
            path, _ = QFileDialog.getOpenFileName(self, f"Icon for {self.name}", "",
                                                  "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
            if path:
                self._apply(path)
        elif chosen == a_clear:
            try:
                icon_path(self.name).unlink()
            except OSError:
                pass
            self.reload()
            self.icon_changed.emit(self.name)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in IMAGE_EXT:
                self._apply(url.toLocalFile())
                break

    def _apply(self, path: str) -> None:
        if store_icon(self.name, path):
            self.reload()
            self.icon_changed.emit(self.name)
        else:
            QMessageBox.warning(self, "Icon", "Não foi possível ler essa imagem.")

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(r, px(3), px(3))
        p.setClipPath(clip)
        if self.pix:
            scaled = self.pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                     Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap(int((self.width() - scaled.width()) / 2), int((self.height() - scaled.height()) / 2),
                         scaled)
        else:
            hue = sum(ord(c) for c in self.name) % 360
            top = QColor.fromHsv(hue, 70, 70)
            bottom = QColor.fromHsv(hue, 90, 30)
            g = QLinearGradient(0, 0, 0, r.height())
            g.setColorAt(0, top)
            g.setColorAt(1, bottom)
            p.fillRect(r, g)
            initials = "".join(w[0] for w in self.display.replace("-", " ").split()[:2]).upper() or "?"
            p.setFont(font(HEAD_FONTS, 46, True))
            p.setPen(QColor(255, 255, 255, 90))
            p.drawText(QRectF(0, 0, r.width(), r.height() - px(18)), AC, initials)
        strip = QLinearGradient(0, r.height() - px(40), 0, r.height())
        strip.setColorAt(0, QColor(8, 10, 13, 0))
        strip.setColorAt(0.45, QColor(8, 10, 13, 190))
        strip.setColorAt(1, QColor(8, 10, 13, 235))
        p.fillRect(QRectF(0, r.height() - px(40), r.width(), px(40)), strip)
        fm_font = font(BODY_FONTS, 17)
        p.setFont(fm_font)
        fm = QFontMetrics(fm_font)
        txt = fm.elidedText(self.display, Qt.TextElideMode.ElideRight, int(r.width() - px(16)))
        col = QColor(P_COL[self.marks[0]]) if len(self.marks) == 1 else QColor(TEXT)
        p.setPen(col)
        p.drawText(QRectF(px(8), r.height() - px(30), r.width() - px(12), px(26)), AL, txt)
        p.setClipping(False)
        # borda (P1 por fora, P2 por dentro se ambos)
        for i, slot in enumerate(self.marks):
            pen = QPen(QColor(P_COL[slot]), max(2, px(3)))
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            off = px(1.5) + i * px(3)
            p.drawRoundedRect(r.adjusted(off, off, -off, -off), px(3), px(3))
        if not self.marks:
            p.setPen(QPen(QColor("#4a525e") if self.hover else QColor("#252a31"), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(.5, .5, -.5, -.5), px(3), px(3))
        x = px(8)
        p.setFont(font(MONO_FONTS, 14, True))
        for slot in self.marks:
            badge = QRectF(x, px(8), px(34), px(22))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(P_COL[slot]))
            p.drawRoundedRect(badge, px(2), px(2))
            p.setPen(QColor("#14080a") if slot == "p1" else QColor("#06101d"))
            p.drawText(badge, AC, slot.upper())
            x += px(38)


class CharacterPanel(Panel):
    character_chosen = Signal(str, str)   # slot, nome
    target_changed = Signal(str)

    COLS = 8

    def __init__(self, chars: dict):
        super().__init__("05", "Character select", f"GUILTY GEAR -STRIVE- / {len(CHARACTERS)} FIGHTERS")
        self.chars = dict(chars)
        self.target = "p1"
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(px(26), px(20), px(26), px(8))
        v.setSpacing(px(14))

        ah = QHBoxLayout()
        ah.setSpacing(px(14))
        ah.addWidget(lbl("ASSIGN TO", 14, DIM, MONO_FONTS))
        self.chips: dict[str, QPushButton] = {}
        for s in SLOTS:
            b = QPushButton()
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setFixedHeight(px(50))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, sl=s: self.set_target(sl))
            self.chips[s] = b
            ah.addWidget(b)
        ah.addStretch(1)
        self.edit_hint = lbl("", 17, MUTED)
        ah.addWidget(self.edit_hint)
        v.addLayout(ah)

        fh = QHBoxLayout()
        fh.setSpacing(px(14))
        fh.addWidget(lbl("ALL FIGHTERS", 15, TEXT, MONO_FONTS, True))
        fh.addWidget(lbl("Base roster + DLC", 15, DIM))
        self.import_btn = QPushButton("Import icons folder…")
        self.import_btn.setObjectName("link")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self.import_icons)
        fh.addSpacing(px(18))
        fh.addWidget(self.import_btn)
        fh.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a character…      /")
        self.search.setFixedSize(px(300), px(46))
        self.search.textChanged.connect(self.apply_filter)
        fh.addWidget(self.search)
        v.addLayout(fh)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        host.setStyleSheet("background: transparent;")
        self.scroll.viewport().setStyleSheet("background: transparent;")
        self.grid = QGridLayout(host)
        self.grid.setContentsMargins(0, 0, px(4), 0)
        self.grid.setSpacing(px(10))
        for c in range(self.COLS):
            self.grid.setColumnStretch(c, 1)
        self.tiles: dict[str, CharTile] = {}
        for name in CHAR_NAMES:
            t = CharTile(name)
            t.clicked.connect(self._tile_clicked)
            self.tiles[name] = t
        self.scroll.setWidget(host)
        v.addWidget(self.scroll, 1)
        self.content.addWidget(body, 1)
        self.content.addWidget(Footer("Selections are saved to match metadata. Character changes are logged live.",
                                      size=16))
        self.apply_filter("")
        self.refresh()

        QShortcut(QKeySequence("/"), self, activated=self.search.setFocus)

    def apply_filter(self, text: str) -> None:
        q = norm_key(text)
        while self.grid.count():
            self.grid.takeAt(0)
        i = 0
        for name, tile in self.tiles.items():
            ok = not q or q in norm_key(name) or q in norm_key(CHAR_DISPLAY[name])
            tile.setVisible(ok)
            if ok:
                self.grid.addWidget(tile, i // self.COLS, i % self.COLS)
                i += 1
        self.grid.setRowStretch(i // self.COLS + 1, 1)

    def set_target(self, slot: str) -> None:
        self.target = slot
        self.refresh()
        self.target_changed.emit(slot)

    def _tile_clicked(self, name: str) -> None:
        self.chars[self.target] = name
        self.refresh()
        self.character_chosen.emit(self.target, name)

    def refresh(self) -> None:
        for s in SLOTS:
            b = self.chips[s]
            col = P_COL[s]
            on = self.target == s
            b.setChecked(on)
            b.setText(f"{s.upper()}   {CHAR_DISPLAY[self.chars[s]]}" + ("   ✎" if on else ""))
            tint = mix(PANEL, col, 0.16).name() if on else "#161a20"
            b.setStyleSheet(f"color:{col}; border:1px solid {col if on else '#2a2f37'}; background:{tint};")
        self.edit_hint.setText(f"Editing {self.target.upper()} · select a portrait below")
        for name, tile in self.tiles.items():
            tile.set_marks([s for s in SLOTS if self.chars[s] == name])

    def import_icons(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder with character images")
        if not folder:
            return
        lookup: dict[str, str | None] = {}
        for name in CHAR_NAMES:
            for key in {norm_key(name), norm_key(CHAR_DISPLAY[name]), norm_key(name.split()[0])}:
                lookup[key] = name if key not in lookup else None   # None = ambíguo
        done, skipped = 0, []
        for f in sorted(Path(folder).iterdir()):
            if f.suffix.lower() not in IMAGE_EXT:
                continue
            name = lookup.get(norm_key(f.stem))
            if name and store_icon(name, str(f)):
                self.tiles[name].reload()
                done += 1
            else:
                skipped.append(f.name)
        msg = f"{done} icon(s) imported."
        if skipped:
            msg += "\n\nNo match for: " + ", ".join(skipped[:12]) + ("…" if len(skipped) > 12 else "")
            msg += "\n\nName the files after the character (e.g. sol-badguy.png, ky.png, i-no.png)."
        QMessageBox.information(self, "Import icons", msg)


# --------------------------------------------------------------------------- #
# Janela principal
# --------------------------------------------------------------------------- #
def format_duration(sec: float | None) -> str:
    if sec is None:
        return "—"
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def read_meta(commands_csv: Path) -> dict:
    """Metadados da sessão (<sessao>_metadados.json) ao lado do CSV de comandos; {} se não existir/for inválido."""
    import json
    meta = commands_csv.with_name(commands_csv.name.replace("_comandos.csv", "_metadados.json"))
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def human_size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


class CaptureDialog(QDialog):
    skip = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Configure controller")
        self.setModal(True)
        v = QVBoxLayout(self)
        v.setContentsMargins(px(30), px(26), px(30), px(24))
        v.setSpacing(px(16))
        self.step = lbl("", 15, DIM, MONO_FONTS)
        self.prompt = lbl("", 30, TEXT, HEAD_FONTS, True)
        self.hint = lbl("Press the controller input to assign. Esc cancels.", 17, MUTED)
        v.addWidget(self.step)
        v.addWidget(self.prompt)
        v.addWidget(self.hint)
        h = QHBoxLayout()
        h.addStretch(1)
        skip = QPushButton("Skip")
        skip.setFixedHeight(px(42))
        skip.clicked.connect(self.skip)
        cancel = QPushButton("Cancel")
        cancel.setFixedHeight(px(42))
        cancel.clicked.connect(self.reject)
        h.addWidget(skip)
        h.addWidget(cancel)
        v.addLayout(h)
        self.setMinimumWidth(px(620))

    def set_step(self, i: int, n: int, who: str, what: str) -> None:
        self.step.setText(f"{who.upper()}  ·  STEP {i}/{n}")
        self.prompt.setText(what.upper())


def format_diag(snap: dict, assigned: dict) -> str:
    out = [snap.get("info") or "(worker not started)", ""]
    raw = snap.get("raw") or []
    out.append(f"Controllers detected by pygame: {len(raw)}")
    for d in raw:
        who = [SLOT_NAME[s] for s in SLOTS if assigned.get(s, -1) == d["index"]]
        out.append(f"[{d['index']}] {d['name']}   ({', '.join(who) if who else 'not assigned'})")
        out.append(f"     guid: {d['guid'] or '-'}   buttons: {d['nb']}")
        out.append(f"     pressed buttons: {d['buttons']}")
        out.append(f"     axes: {d['axes']}")
        out.append(f"     hats: {d['hats']}")
    ev = snap.get("events", {})
    out += ["", "SDL joystick events since this window opened:",
            f"     buttons={ev.get('button', 0)}  axes={ev.get('axis', 0)}  hats={ev.get('hat', 0)}  "
            f"added={ev.get('added', 0)}  removed={ev.get('removed', 0)}", ""]
    if not raw:
        out.append("No controller reached pygame. Check Windows (joy.cpl) and the cable/Bluetooth pairing.")
    else:
        out.append("Press buttons now: 'pressed buttons' / axes / hats should change.")
        out.append("If they never change (and the event counters stay at 0), the input is not reaching")
        out.append("SDL — copy this text and send it; see config.json > advanced for driver options.")
    return "\n".join(out)


class DiagDialog(QDialog):
    def __init__(self, parent, worker, get_assigned):
        super().__init__(parent)
        self.setWindowTitle("Input diagnostics")
        self.worker, self.get_assigned = worker, get_assigned
        v = QVBoxLayout(self)
        v.setContentsMargins(px(24), px(22), px(24), px(20))
        v.setSpacing(px(14))
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(font(MONO_FONTS, 16))
        self.text.setStyleSheet(f"background:{INPUT_BG}; border:1px solid {BORDER2}; color:{TEXT};")
        v.addWidget(self.text, 1)
        h = QHBoxLayout()
        h.addStretch(1)
        copy_btn = QPushButton("Copy text")
        copy_btn.setFixedHeight(px(42))
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.text.toPlainText()))
        close = QPushButton("Close")
        close.setFixedHeight(px(42))
        close.clicked.connect(self.close)
        h.addWidget(copy_btn)
        h.addWidget(close)
        v.addLayout(h)
        self.resize(px(1100), px(760))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, e):
        self.worker.cmd("diag", True)
        self.timer.start(100)
        super().showEvent(e)

    def closeEvent(self, e):
        self.timer.stop()
        self.worker.cmd("diag", False)
        super().closeEvent(e)

    def refresh(self) -> None:
        self.text.setPlainText(format_diag(self.worker.snapshot(), self.get_assigned()))


class MainWindow(QWidget):
    def __init__(self, cfg: dict, worker, audio=None):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Strive Input Logger")
        self.cfg, self.worker, self.audio = cfg, worker, audio
        self.devices: list = []
        self.cap: dict | None = None
        self.wizard: dict | None = None
        self.wizard_dlg: CaptureDialog | None = None
        self.rebinding_key = False
        self.files_cache: list[dict] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(px(26), px(26), px(26), px(26))
        root.setSpacing(px(31))
        left, right = QVBoxLayout(), QVBoxLayout()
        left.setSpacing(px(26))
        right.setSpacing(px(26))
        self.live = LivePanel()
        self.files = FilesPanel()
        self.rematch = RematchPanel()
        self.ctrl = ControllersPanel(cfg)
        self.chars = CharacterPanel(cfg["characters"])
        left.addWidget(self.live, 640)
        left.addWidget(self.files, 400)
        left.addWidget(self.rematch, 470)
        right.addWidget(self.ctrl, 710)
        right.addWidget(self.chars, 684)
        root.addLayout(left, 983)
        root.addLayout(right, 1455)

        # estado inicial dos controles da interface
        self.files.path.set_full(cfg["output_dir"])
        self.rematch.bg.setChecked(cfg["split"]["background"])
        self.rematch.key.setText(cfg["split"]["key_name"])
        self.rematch.hold_ms.setText(f"HOLD {cfg['split']['hold_ms']} ms")
        self._refresh_combo_label()
        for s in SLOTS:
            self.live.cards[s].set_name(cfg["characters"][s])
            self.ctrl.players[s].refresh()
            self.ctrl.players[s].set_connected(False)

        # sinais
        for s, pp in self.ctrl.players.items():
            pp.device_chosen.connect(self.on_device_chosen)
            pp.profile_chosen.connect(self.on_profile_chosen)
            pp.save_profile.connect(self.on_save_profile)
            pp.tile_clicked.connect(self.on_tile_clicked)
            pp.movement_changed.connect(self.on_movement)
            pp.deadzone_changed.connect(self.on_deadzone)
            pp.configure.connect(self.on_configure)
            pp.reset.connect(self.on_reset)
        self.ctrl.diagnostics.connect(self.open_diag)
        QShortcut(QKeySequence("Ctrl+D"), self, activated=self.open_diag)
        self.diag_dlg: DiagDialog | None = None
        self.chars.character_chosen.connect(self.on_character)
        self.files.change_dir.connect(self.on_change_dir)
        self.health = health_ui.HealthController(self, sys.modules[__name__], cfg, worker,
                                                 self.rematch.health_row, self.live)
        self.files.record_toggled.connect(self.on_record_toggled)
        self.rematch.rebind_key.connect(self.on_rebind_key)
        self.rematch.change_combo.connect(self.on_change_combo)
        self.rematch.split_now.connect(lambda: worker.cmd("split", "ui"))
        self.rematch.background_toggled.connect(self.on_background)
        self.rematch.audio_box.setChecked(cfg["audio"]["enabled"])
        self.rematch.set_audio_devices([], cfg["audio"]["device"])
        self.rematch.audio_toggled.connect(self.on_audio_toggled)
        self.rematch.audio_device_changed.connect(self.on_audio_device)
        if audio is not None:
            audio.status.connect(self.rematch.set_audio_status)
            audio.devices_ready.connect(lambda names: self.rematch.set_audio_devices(names, cfg["audio"]["device"]))
            audio.round_event.connect(self.on_round_event)
            worker.recording_changed.connect(lambda on, _p: audio.cmd("reset") if on else None)   # F8 = nova partida
        else:
            self.rematch.set_audio_status("Audio capture unavailable", False)
        worker.devices_changed.connect(self.on_devices)
        worker.capture_done.connect(self.on_capture_done)
        worker.capture_failed.connect(self.on_capture_failed)
        worker.recording_changed.connect(lambda on, _p: self.files.set_recording(on))
        worker.files_changed.connect(self.scan_files)
        worker.failed.connect(lambda m: QMessageBox.warning(self, "Strive Input Logger", m))

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.tick)
        self.ui_timer.start(16)
        self.files_timer = QTimer(self)
        self.files_timer.timeout.connect(self.scan_files)
        self.files_timer.start(1000)
        self.scan_files()

    # --- helpers -----------------------------------------------------------
    def player_cfg(self, slot: str) -> dict:
        return self.cfg["players"][slot]

    def push_player(self, slot: str, refresh=True) -> None:
        p = self.player_cfg(slot)
        self.worker.cmd("config", slot, {"mapping": copy.deepcopy(p["mapping"]), "movement": p["movement"],
                                         "deadzone": p["deadzone"]})
        save_config(self.cfg)
        if refresh:
            self.ctrl.players[slot].refresh()

    def _xbox_hint(self) -> bool:
        for s in SLOTS:
            if is_xbox(self.player_cfg(s)["controller_name"]):
                return True
        return False

    def _refresh_combo_label(self) -> None:
        xbox = self._xbox_hint()
        combo = self.cfg["split"]["combo"]
        self.rematch.c1.setText(binding_label({"type": "button", "index": combo[0]}, xbox))
        self.rematch.c2.setText(binding_label({"type": "button", "index": combo[1]}, xbox))

    # --- loop de interface -----------------------------------------------
    def tick(self) -> None:
        snap = self.worker.snapshot()
        self.live.update_live(snap)
        for s in SLOTS:
            pp = self.ctrl.players[s]
            pp.set_connected(snap[s]["connected"])
            pp.set_live(snap[s]["state"])
        self.files.set_recording(snap["recording"]) if self.files.rec_btn.isChecked() != snap["recording"] else None
        self._snap_name = snap["match_name"]
        self._snap_no = snap["match_no"]

    def scan_files(self) -> None:
        out = Path(self.cfg["output_dir"])
        files = []
        if out.is_dir():
            for p in out.glob("match_*_comandos.csv"):
                m = re.match(r"^match_(\d{3,})_", p.name)
                if not m:
                    continue
                meta = read_meta(p)
                files.append({"no": int(m.group(1)), "name": p.name, "path": p, "size": human_size(p.stat().st_size),
                              "dur": format_duration(meta.get("duration_s")),
                              "rounds": len(meta.get("rounds", []))})
        files.sort(key=lambda f: f["no"], reverse=True)
        writing = getattr(self, "_snap_name", "")
        if writing:
            for f in files:
                if f["name"] == writing:
                    f["dur"] = "…"
        self.files_cache = files
        self.files.set_files(files, writing)
        nxt = next_session_number(out) if out.is_dir() else 1
        self.rematch.set_flow(bool(writing), getattr(self, "_snap_no", 0), nxt)

    # --- dispositivos / perfis ----------------------------------------------
    def on_devices(self, devices: list, assign: dict) -> None:
        self.devices = devices
        for s in SLOTS:
            self.ctrl.players[s].set_devices(devices, assign.get(s, -1))
        self._refresh_combo_label()
        if devices and not self.cfg.get("first_run_done"):
            # Primeira execução: atribui automaticamente os controles encontrados a P1 e P2.
            self.cfg["first_run_done"] = True
            for s, (idx, _name, _guid) in zip(SLOTS, devices[:2]):
                if not self.player_cfg(s)["controller_name"]:
                    self.on_device_chosen(s, idx)
            save_config(self.cfg)

    def open_diag(self) -> None:
        if self.diag_dlg is None:
            self.diag_dlg = DiagDialog(self, self.worker,
                                       lambda: {s: self.ctrl.players[s].assigned for s in SLOTS})
        self.diag_dlg.show()
        self.diag_dlg.raise_()

    def on_device_chosen(self, slot: str, index: int) -> None:
        p = self.player_cfg(slot)
        other = "p2" if slot == "p1" else "p1"
        if index < 0:
            p["controller_name"], p["controller_guid"] = "", ""
            self.worker.cmd("assign", slot, -1, "", "")
        else:
            name, guid = next((n, g) for i, n, g in self.devices if i == index)
            q = self.player_cfg(other)
            if q["controller_name"] == name and q["controller_guid"] == guid and \
                    self.ctrl.players[other].assigned == index:
                q["controller_name"], q["controller_guid"] = "", ""   # o outro jogador perde esse controle
                self.worker.cmd("assign", other, -1, "", "")
            p["controller_name"], p["controller_guid"] = name, guid
            if not p["mapping"]:
                pname = default_profile_name(name)
                apply_profile(p, pname, all_profiles(self.cfg)[pname])
                self.push_player(slot, refresh=False)
            self.worker.cmd("assign", slot, index, name, guid)
        save_config(self.cfg)
        self.ctrl.players[slot].refresh()

    def on_profile_chosen(self, slot: str, name: str) -> None:
        apply_profile(self.player_cfg(slot), name, copy.deepcopy(all_profiles(self.cfg)[name]))
        self.push_player(slot)

    def on_save_profile(self, slot: str) -> None:
        name, ok = QInputDialog.getText(self, "Save profile", "Profile name:")
        name = name.strip()
        if not ok or not name:
            return
        p = self.player_cfg(slot)
        self.cfg["profiles"][name] = {"movement": p["movement"], "deadzone": p["deadzone"],
                                      "mapping": copy.deepcopy(p["mapping"])}
        p["profile"] = name
        save_config(self.cfg)
        for s in SLOTS:
            self.ctrl.players[s].refresh()

    def on_movement(self, slot: str, movement: str) -> None:
        p = self.player_cfg(slot)
        p["movement"], p["profile"] = movement, ""
        self.push_player(slot)

    def on_deadzone(self, slot: str, value: int) -> None:
        p = self.player_cfg(slot)
        if p["deadzone"] != value:
            p["deadzone"], p["profile"] = value, ""
            self.push_player(slot, refresh=False)
            self.ctrl.players[slot].profile.blockSignals(True)
            self.ctrl.players[slot].profile.setCurrentIndex(0)
            self.ctrl.players[slot].profile.blockSignals(False)

    def on_reset(self, slot: str) -> None:
        p = self.player_cfg(slot)
        pname = default_profile_name(p["controller_name"])
        apply_profile(p, pname, copy.deepcopy(all_profiles(self.cfg)[pname]))
        self.push_player(slot)

    # --- captura (rebind) ----------------------------------------------------
    def on_tile_clicked(self, slot: str, action: str) -> None:
        if self.wizard:
            return
        self.start_capture(slot, action)

    def start_capture(self, slot: str, target: str) -> None:
        self.cancel_capture()
        self.cap = {"slot": slot, "target": target}
        if target in self.ctrl.players[slot].tiles:
            self.ctrl.players[slot].tiles[target].set_capturing(True)
        self.worker.cmd("capture", slot, target)

    def cancel_capture(self) -> None:
        if self.cap:
            self.worker.cmd("capture_cancel")
            self._clear_capture_ui()

    def _clear_capture_ui(self) -> None:
        if self.cap:
            for pp in self.ctrl.players.values():
                for t in pp.tiles.values():
                    t.set_capturing(False)
        self.cap = None
        self.rematch.combo_btn.setText("Change")

    def on_capture_failed(self, slot: str, target: str) -> None:
        self._clear_capture_ui()
        if self.wizard:
            self.end_wizard()

    def on_capture_done(self, slot: str, target: str, result) -> None:
        self._clear_capture_ui()
        if target == "combo":
            self.cfg["split"]["combo"] = list(result)
            self.worker.cmd("split_combo", list(result))
            save_config(self.cfg)
            self._refresh_combo_label()
            return
        p = self.player_cfg(slot)
        for k, v in list(p["mapping"].items()):      # um botão físico = uma ação
            if k != target and v == result:
                del p["mapping"][k]
        p["mapping"][target] = result
        p["profile"] = ""
        self.push_player(slot)
        if self.wizard:
            self.wizard_next()

    # --- assistente "Configure controller" ----------------------------------
    def on_configure(self, slot: str) -> None:
        if not self.player_cfg(slot)["controller_name"]:
            QMessageBox.information(self, "Configure controller", "Select a controller first.")
            return
        targets = list(BUTTONS)
        if self.player_cfg(slot)["movement"] == "Custom":
            targets = list(DIRECTIONS) + targets
        names = {a: n for a, n in ACTIONS}
        names.update({"LEFT": "Left", "RIGHT": "Right", "UP": "Up", "DOWN": "Down"})
        self.wizard = {"slot": slot, "targets": targets, "i": 0, "names": names}
        self.wizard_dlg = CaptureDialog(self)
        self.wizard_dlg.skip.connect(self.wizard_skip)
        self.wizard_dlg.rejected.connect(self.wizard_cancelled)
        self.wizard_dlg.show()
        self.wizard_step()

    def wizard_step(self) -> None:
        w = self.wizard
        target = w["targets"][w["i"]]
        self.wizard_dlg.set_step(w["i"] + 1, len(w["targets"]), SLOT_NAME[w["slot"]], w["names"][target])
        self.start_capture(w["slot"], target)

    def wizard_next(self) -> None:
        self.wizard["i"] += 1
        if self.wizard["i"] >= len(self.wizard["targets"]):
            self.end_wizard()
        else:
            self.wizard_step()

    def wizard_skip(self) -> None:
        self.cancel_capture()
        self.wizard_next()

    def wizard_cancelled(self) -> None:
        if self.wizard:
            self.wizard = None
            self.cancel_capture()

    def end_wizard(self) -> None:
        dlg, self.wizard, self.wizard_dlg = self.wizard_dlg, None, None
        if dlg:
            dlg.rejected.disconnect()
            dlg.close()

    # --- outros painéis --------------------------------------------------------
    def on_character(self, slot: str, name: str) -> None:
        self.cfg["characters"][slot] = name
        save_config(self.cfg)
        self.live.cards[slot].set_name(name)
        self.worker.cmd("characters", dict(self.cfg["characters"]))

    def on_change_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Output folder", self.cfg["output_dir"])
        if folder:
            self.cfg["output_dir"] = folder
            self.files.path.set_full(folder)
            self.worker.cmd("output_dir", folder)
            save_config(self.cfg)
            self.scan_files()

    def on_background(self, flag: bool) -> None:
        self.cfg["split"]["background"] = flag
        self.worker.cmd("background", flag)
        save_config(self.cfg)

    def on_audio_toggled(self, flag: bool) -> None:
        self.cfg["audio"]["enabled"] = flag
        save_config(self.cfg)
        if self.audio is not None:
            self.audio.cmd("enable", flag)

    def on_audio_device(self, name: str) -> None:
        self.cfg["audio"]["device"] = name
        save_config(self.cfg)
        if self.audio is not None:
            self.audio.cmd("device", name)

    def on_record_toggled(self, on: bool) -> None:
        if on and not (self.health.ensure_mode_chosen() and self.health.confirm_start()):   # escolha explícita do modo
            self.files.set_recording(False)
            return
        self.worker.cmd("record", on)

    def on_round_event(self, ev: dict) -> None:
        self.worker.cmd("round_event", ev)                 # grava no arquivo da partida (horário já é do relógio dos inputs)
        self.health.on_round_event(ev)
        label = (f"Round {ev['round']} started (Duel)" if ev["kind"] == "round_start"
                 else f"Round {ev['round']} ended")
        self.rematch.audio_last.setText(f"{time.strftime('%H:%M:%S')}  {label}")

    def on_change_combo(self) -> None:
        slot = next((s for s in SLOTS if self.ctrl.players[s].assigned >= 0), None)
        if slot is None:
            QMessageBox.information(self, "Split shortcut", "Connect a controller first.")
            return
        self.cancel_capture()
        self.cap = {"slot": slot, "target": "combo"}
        self.rematch.combo_btn.setText("Hold 2 buttons…")
        self.worker.cmd("capture", slot, "combo")

    def on_rebind_key(self) -> None:
        self.rebinding_key = True
        self.rematch.key.setText("…")
        self.worker.cmd("hotkey_suspend", True)
        self.setFocus()

    def keyPressEvent(self, e):
        key = e.key()
        if self.rebinding_key:
            if key in (Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
                return
            self.rebinding_key = False
            self.worker.cmd("hotkey_suspend", False)
            if key == Qt.Key.Key_Escape:
                self.rematch.key.setText(self.cfg["split"]["key_name"])
                return
            name = QKeySequence(key).toString() or e.text().upper() or "?"
            sp = self.cfg["split"]
            sp["key_name"], sp["vk"], sp["qt_key"] = name, int(e.nativeVirtualKey()), int(key)
            self.rematch.key.setText(name)
            self.worker.cmd("split_key", sp["vk"])
            save_config(self.cfg)
            return
        if key == Qt.Key.Key_Escape:
            if self.cap:
                self.cancel_capture()
                if self.wizard:
                    self.end_wizard()
                return
        if sys.platform != "win32" and key == self.cfg["split"].get("qt_key"):
            self.worker.cmd("split", "key")   # atalho global só no Windows; nas outras plataformas, com foco
            return
        super().keyPressEvent(e)

    def closeEvent(self, e):
        self.ui_timer.stop()
        self.files_timer.stop()
        if self.audio is not None:
            self.audio.cmd("quit")
            self.audio.wait(3000)
        self.worker.cmd("quit")
        self.worker.wait(5000)          # dá tempo de fechar a partida e cortar os rounds
        self.health.shutdown()          # depois do motor: resultados de vida em trânsito já foram drenados
        save_config(self.cfg)
        super().closeEvent(e)


# --------------------------------------------------------------------------- #
def load_custom_fonts() -> None:
    folder = APP_DIR / "assets" / "fonts"
    if folder.is_dir():
        for f in folder.glob("*.[to]tf"):
            QFontDatabase.addApplicationFont(str(f))


def health_selftest() -> int:
    """`StriveInputLogger --health-selftest`: carrega o modelo empacotado e classifica um frame sintético.
    Serve para conferir o executável gerado pelo builder; o resultado vai para health_selftest.log ao lado dele."""
    import json
    try:
        import numpy as np
        from health_service import HealthService
        svc = HealthService(device="auto").start()
        frame = np.full((1080, 1920, 3), 114, dtype=np.uint8)
        sample = svc.process(frame, 0.0)
        out = {"ok": True, "device": svc.device, "model_sha256": svc.model_sha256,
               "p1_raw": sample.p1.raw, "p2_raw": sample.p2.raw, "inference_ms": round(sample.inference_ms, 2)}
        svc.close()
    except Exception as exc:
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(out, ensure_ascii=False)
    try:
        (APP_DIR / "health_selftest.log").write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass
    if sys.stdout is not None:
        print(text)
    return 0 if out["ok"] else 1


def main() -> None:
    global SC
    if "--health-selftest" in sys.argv:
        sys.exit(health_selftest())
    from engine import InputWorker
    app = QApplication(sys.argv)
    cfg = load_config()
    screen = app.primaryScreen().availableGeometry()
    SC = cfg["ui_scale"] or max(0.4, min(1.0, min(screen.width() / 2600.0, screen.height() / 1640.0)))
    load_custom_fonts()
    base = QFont()
    base.setFamilies(BODY_FONTS)
    base.setPixelSize(px(17))
    app.setFont(base)
    app.setStyleSheet(build_qss())
    worker = InputWorker(cfg)
    audio = None
    try:
        from audio_capture import AudioWorker
        audio = AudioWorker(cfg)
    except Exception:                      # dependências de áudio ausentes: o app continua sem essa função
        audio = None
    win = MainWindow(cfg, worker, audio)
    win.resize(px(2590), px(1620))
    win.show()
    worker.start()
    if audio is not None:
        audio.start()
    win.health.start()
    code = app.exec()
    worker.cmd("quit")
    worker.wait(5000)
    sys.exit(code)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (APP_DIR / "crash.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
