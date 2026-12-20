"""Interface da telemetria de vida, encaixada na janela existente (sem redesenho):

    painel 03  uma linha "Health bars": escolha do modo ANTES da sessão, estado do serviço, Setup… e Import…
    painel 01  estado P1/P2 no cabeçalho "Live inputs" (só enquanto a captura de tela está ativa)
    diálogos   Setup (modelo, dispositivo, monitor/região, frequência, filtro avançado, teste de calibração)
               Import recording (vídeo -> game -> round, qualidade do alinhamento, correção manual, progresso,
               cancelamento)

`ui` é o módulo app (tema, px, lbl...). Nada aqui roda na thread de captura de inputs.
"""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from config import HEALTH_DEVICES, HEALTH_MODES, default_health, save_config
from health_filter import DEFAULT_TEMPORAL

STATE_COLOR = {"full": "#3ecf8e", "medium": "#e0c34a", "low": "#e08a4a", "empty": "#f0606b", "unknown": "#59606a"}
STATE_SHORT = {"full": "FULL", "medium": "MED", "low": "LOW", "empty": "EMPTY", "unknown": "?"}
VIDEO_FILTER = "Video (*.mkv *.mp4 *.mov *.avi *.webm *.flv *.ts);;All files (*)"
MODE_CHOICE_TEXT = ("How should the health bars be recorded for this session?\n\n"
                    "• Import recording later: only inputs and audio markers are captured now. Afterwards you "
                    "pick the video of the matches and the health states are added to the same files.\n\n"
                    "• Capture screen simultaneously: the health bars are read from the screen while the inputs "
                    "are captured (needs the game visible on the selected monitor/region).")


def dialog_qss(ui) -> str:
    """Rótulos e campos numéricos legíveis no tema escuro (o padrão do Qt é texto preto e campo branco)."""
    return (f"QLabel {{ color:{ui.TEXT}; }} "
            f"QSpinBox, QDoubleSpinBox {{ background:{ui.INPUT_BG}; color:{ui.TEXT}; border:1px solid {ui.BORDER2}; "
            f"border-radius:{ui.px(4)}px; padding:0 {ui.px(10)}px; min-height:{ui.px(38)}px; "
            f"font-size:{ui.px(18)}px; }} "
            f"QProgressBar {{ background:{ui.INPUT_BG}; border:none; }} "
            f"QProgressBar::chunk {{ background:{ui.GREEN}; }}")


def _ask(parent, ui, title: str, text: str) -> bool:
    box = QMessageBox(QMessageBox.Icon.Question, title, text,
                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, parent)
    box.setStyleSheet(dialog_qss(ui))
    return box.exec() == QMessageBox.StandardButton.Yes


def _link(ui, text: str) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("link")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


# --------------------------------------------------------------------------- #
# Linha do painel 03
# --------------------------------------------------------------------------- #
class HealthRow(QWidget):
    mode_changed = Signal(str)
    setup = Signal()
    import_video = Signal()

    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        h = QHBoxLayout(self)
        h.setContentsMargins(ui.px(26), 0, ui.px(26), ui.px(8))
        h.setSpacing(ui.px(14))
        h.addWidget(ui.lbl("Health bars", 19, ui.MUTED))
        self.mode = QComboBox()
        self.mode.setFixedHeight(ui.px(42))
        self.mode.setMinimumWidth(ui.px(318))
        for key, text in HEALTH_MODES:
            self.mode.addItem(text, key)
        self.mode.setToolTip("Chosen before the session starts. It cannot change while a match is being captured.")
        self.mode.activated.connect(lambda i: self.mode_changed.emit(self.mode.itemData(i)))
        h.addWidget(self.mode)
        self.status = ui.ElidedLabel("", 15, ui.MUTED)
        h.addWidget(self.status, 1)
        self.setup_btn = _link(ui, "Setup…")
        self.setup_btn.clicked.connect(self.setup)
        h.addWidget(self.setup_btn)
        self.import_btn = _link(ui, "Import recording…")
        self.import_btn.clicked.connect(self.import_video)
        h.addWidget(self.import_btn)

    def set_mode(self, mode: str) -> None:
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(max(0, self.mode.findData(mode)))
        self.mode.blockSignals(False)

    def set_status(self, text: str, level: str = "muted", tip: str = "") -> None:
        """Texto curto (o espaço é pequeno); o detalhe completo fica na dica ao passar o mouse."""
        ui = self.ui
        color = {"ok": ui.GREEN, "warn": "#e0a34a"}.get(level, ui.MUTED)
        if text != self.status.full:
            self.status.set_full(text)
            self.status.setStyleSheet(f"color:{color};")
        if (tip or text) != self.status.toolTip():
            self.status.setToolTip(tip or text)


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
class HealthSetupDialog(QDialog):
    test_requested = Signal(dict)

    def __init__(self, parent, ui, hcfg: dict, monitors: list[dict]):
        super().__init__(parent)
        self.ui = ui
        self.setWindowTitle("Health bars setup")
        self.setModal(True)
        self.setStyleSheet(dialog_qss(ui))
        self.hcfg = copy.deepcopy(hcfg)
        v = QVBoxLayout(self)
        v.setContentsMargins(ui.px(28), ui.px(24), ui.px(28), ui.px(22))
        v.setSpacing(ui.px(14))
        form = QFormLayout()
        form.setSpacing(ui.px(10))

        self.device = QComboBox()
        for key, text in zip(HEALTH_DEVICES, ("Auto (GPU if CUDA is available)", "GPU (CUDA)", "CPU")):
            self.device.addItem(text, key)
        self.device.setCurrentIndex(max(0, self.device.findData(hcfg.get("device", "auto"))))
        form.addRow("Device", self.device)

        self.model = self._path_row(form, "Model weights", hcfg.get("model_path", ""),
                                    "bundled health_model/best.pt", "Weights (*.pt)")
        self.config = self._path_row(form, "ROI / preprocessing", hcfg.get("config_path", ""),
                                     "bundled health_model/tracking.json", "Config (*.json)")

        self.monitor = QComboBox()
        for m in monitors or [{"index": 1, "width": 0, "height": 0, "left": 0, "top": 0}]:
            self.monitor.addItem(f"Monitor {m['index']}  ·  {m['width']}x{m['height']} at ({m['left']}, {m['top']})",
                                 m["index"])
        self.monitor.setCurrentIndex(max(0, self.monitor.findData(int(hcfg.get("monitor") or 1))))
        form.addRow("Monitor (borderless game)", self.monitor)
        reg = hcfg.get("region")
        self.region = QLineEdit(", ".join(str(x) for x in reg) if reg else "")
        self.region.setPlaceholderText("optional calibrated game area: left, top, width, height (pixels)")
        form.addRow("Region", self.region)

        self.fps = QSpinBox()
        self.fps.setRange(1, 240)
        self.fps.setValue(int(hcfg.get("fps", 30)))
        self.fps.setSuffix(" Hz")
        form.addRow("Screen sampling", self.fps)
        self.import_fps = QSpinBox()
        self.import_fps.setRange(1, 240)
        self.import_fps.setValue(int(hcfg.get("import_fps", 30)))
        self.import_fps.setSuffix(" Hz")
        form.addRow("Video analysis", self.import_fps)
        self.max_age = QSpinBox()
        self.max_age.setRange(20, 5000)
        self.max_age.setValue(int(hcfg.get("max_sample_age_ms", 200)))
        self.max_age.setSuffix(" ms")
        form.addRow("Max sample age", self.max_age)
        v.addLayout(form)

        self.advanced = QCheckBox("Advanced: override temporal filter (leave off to keep the calibrated values)")
        self.advanced.setChecked(bool(hcfg.get("temporal")))
        v.addWidget(self.advanced)
        self.adv_box = QWidget()
        af = QFormLayout(self.adv_box)
        af.setSpacing(ui.px(6))
        self.temporal: dict[str, QDoubleSpinBox] = {}
        current = {**DEFAULT_TEMPORAL, **(hcfg.get("temporal") or {})}
        for key, default in DEFAULT_TEMPORAL.items():
            sp = QDoubleSpinBox()
            if key == "min_confidence":
                sp.setRange(0.0, 1.0)
                sp.setDecimals(2)
                sp.setSingleStep(0.05)
            else:
                sp.setRange(0, 5000)
                sp.setDecimals(0)
                sp.setSuffix(" ms")
            sp.setValue(float(current[key]))
            sp.setToolTip(f"default: {default}")
            self.temporal[key] = sp
            af.addRow(key, sp)
        self.adv_box.setVisible(self.advanced.isChecked())
        self.advanced.toggled.connect(self.adv_box.setVisible)
        v.addWidget(self.adv_box)

        self.preview = QLabel("Test calibration grabs ONE frame of the selected area and shows the bar regions "
                              "and the raw prediction. Have the game on screen during a round.")
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet(f"color:{ui.MUTED};")
        self.preview.setMinimumWidth(ui.px(900))
        v.addWidget(self.preview)
        self.result = ui.lbl("", 16, ui.TEXT, ui.MONO_FONTS)
        self.result.setWordWrap(True)
        v.addWidget(self.result)

        row = QHBoxLayout()
        self.test_btn = QPushButton("Test calibration")
        self.test_btn.setFixedHeight(ui.px(42))
        self.test_btn.clicked.connect(self._test)
        row.addWidget(self.test_btn)
        row.addStretch(1)
        ok = QPushButton("Save")
        ok.setFixedHeight(ui.px(42))
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.setFixedHeight(ui.px(42))
        cancel.clicked.connect(self.reject)
        row.addWidget(ok)
        row.addWidget(cancel)
        v.addLayout(row)

    def _path_row(self, form, label: str, value: str, placeholder: str, filt: str) -> QLineEdit:
        ui = self.ui
        edit = QLineEdit(value)
        edit.setPlaceholderText(placeholder)
        edit.setFixedHeight(ui.px(40))
        edit.setMinimumWidth(ui.px(560))
        btn = _link(ui, "Browse…")
        box = QHBoxLayout()
        box.addWidget(edit, 1)
        box.addWidget(btn)

        def pick():
            path, _ = QFileDialog.getOpenFileName(self, label, edit.text(), filt)
            if path:
                edit.setText(path)
        btn.clicked.connect(pick)
        holder = QWidget()
        holder.setLayout(box)
        box.setContentsMargins(0, 0, 0, 0)
        form.addRow(label, holder)
        return edit

    def values(self) -> dict:
        from health_live import parse_region
        h = copy.deepcopy(self.hcfg)
        region = parse_region(self.region.text())
        h.update({"device": self.device.currentData(), "model_path": self.model.text().strip(),
                  "config_path": self.config.text().strip(), "monitor": int(self.monitor.currentData() or 1),
                  "region": [region[k] for k in ("left", "top", "width", "height")] if region else None,
                  "fps": self.fps.value(), "import_fps": self.import_fps.value(),
                  "max_sample_age_ms": self.max_age.value(),
                  "temporal": ({k: (sp.value() if k == "min_confidence" else int(sp.value()))
                                for k, sp in self.temporal.items()} if self.advanced.isChecked() else {})})
        return h

    def _test(self) -> None:
        self.test_btn.setEnabled(False)
        self.result.setText("Grabbing one frame and running the model…")
        self.test_requested.emit(self.values())

    def show_test(self, res: dict) -> None:
        ui = self.ui
        self.test_btn.setEnabled(True)
        if not res.get("ok"):
            self.result.setText(f"Test failed: {res.get('error', 'unknown error')}")
            self.result.setStyleSheet("color:#e0a34a;")
            return
        frame = res["frame"]
        h, w = frame.shape[:2]
        img = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        painter = QPainter(img)
        for slot, (x1, y1, x2, y2) in res["boxes"].items():
            painter.setPen(QPen(QColor(ui.P_COL[slot]), max(2, h // 300)))
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
        painter.end()
        crop_h = min(h, max(int(h * 0.22), 1))                     # as barras ficam no topo da área de jogo
        pm = QPixmap.fromImage(img.copy(0, 0, w, crop_h)).scaledToWidth(
            ui.px(900), Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pm)
        parts = []
        for slot in ("p1", "p2"):
            p = res["preds"][slot]
            conf = p["confidence"]
            parts.append(f"{slot.upper()}: {p['raw']} {conf:.0%}" if conf is not None else f"{slot.upper()}: -")
        a = res["area"]
        self.result.setStyleSheet(f"color:{ui.TEXT};")
        self.result.setText(f"{'   '.join(parts)}   ·   inference {res['inference_ms']} ms on "
                            f"{'GPU' if res['device'] != 'cpu' else 'CPU'}   ·   area {a['width']}x{a['height']} "
                            f"at ({a['left']}, {a['top']})")


# --------------------------------------------------------------------------- #
# Importar gravação
# --------------------------------------------------------------------------- #
class ImportThread(QThread):
    progress = Signal(float, str)
    analyzed = Signal(object)
    applied = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, job):
        super().__init__()
        self.job = job
        self.plan = None
        self.accepted: list | None = None
        self.phase = "analyze"
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        import health_store as store
        self._cancel = False
        try:
            cb = lambda f, t: self.progress.emit(float(f), str(t))
            if self.phase == "analyze":
                self.plan = self.job.analyze(cb, lambda: self._cancel)
                self.analyzed.emit(self.plan)
            else:
                self.applied.emit(self.job.apply(self.plan, self.accepted, cb, lambda: self._cancel))
        except store.Cancelled:
            self.cancelled.emit()
        except Exception as exc:                       # mídia inválida, modelo indisponível, disco...
            self.failed.emit(str(exc) or type(exc).__name__)


class ImportDialog(QDialog):
    COLS = ["", "Game", "Status", "Video", "Video range", "Anchors", "Residual", "Game starts at (s)", "Notes"]

    def __init__(self, parent, ui, out_dir: str, hcfg: dict, exclude: tuple, on_done=None):
        super().__init__(parent)
        self.ui, self.out_dir, self.hcfg, self.exclude, self.on_done = ui, out_dir, hcfg, exclude, on_done
        self.setWindowTitle("Import recording")
        self.setModal(True)
        self.setStyleSheet(dialog_qss(ui))
        self.thread: ImportThread | None = None
        self.plan = None
        self.videos: list[str] = []
        v = QVBoxLayout(self)
        v.setContentsMargins(ui.px(28), ui.px(24), ui.px(28), ui.px(22))
        v.setSpacing(ui.px(12))
        intro = ui.lbl("Pick the recording(s) of the matches in this output folder. The video's own audio track is "
                       "run through the round detector and matched to the markers saved during capture; nothing "
                       "is written until you press Apply.", 16, ui.MUTED)
        intro.setWordWrap(True)
        v.addWidget(intro)
        top = QHBoxLayout()
        self.files = ui.ElidedLabel("No video selected", 16, ui.TEXT)
        top.addWidget(self.files, 1)
        self.pick_btn = QPushButton("Choose video(s)…")
        self.pick_btn.setFixedHeight(ui.px(42))
        self.pick_btn.clicked.connect(self.pick)
        top.addWidget(self.pick_btn)
        v.addLayout(top)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setStyleSheet(
            f"QTableWidget {{ background:{ui.INPUT_BG}; color:{ui.TEXT}; gridline-color:{ui.BORDER}; "
            f"border:1px solid {ui.BORDER2}; font-size:{ui.px(16)}px; }}"
            f"QHeaderView::section {{ background:{ui.HEAD}; color:{ui.MUTED}; border:none; "
            f"border-bottom:1px solid {ui.BORDER}; padding:{ui.px(6)}px; font-size:{ui.px(14)}px; }}")
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(len(self.COLS) - 1, QHeaderView.ResizeMode.Stretch)
        v.addWidget(self.table, 1)

        self.messages = ui.lbl("", 15, "#e0a34a")
        self.messages.setWordWrap(True)
        v.addWidget(self.messages)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(ui.px(8))
        v.addWidget(self.bar)
        self.status = ui.lbl("", 15, ui.MUTED, ui.MONO_FONTS)
        v.addWidget(self.status)
        row = QHBoxLayout()
        row.addStretch(1)
        self.apply_btn = QPushButton("Apply to checked games")
        self.apply_btn.setFixedHeight(ui.px(42))
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.apply)
        self.cancel_btn = QPushButton("Close")
        self.cancel_btn.setFixedHeight(ui.px(42))
        self.cancel_btn.clicked.connect(self.cancel_or_close)
        row.addWidget(self.apply_btn)
        row.addWidget(self.cancel_btn)
        v.addLayout(row)
        self.resize(ui.px(1700), ui.px(900))

    # ---- análise ---------------------------------------------------------------
    def pick(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Recording of the matches",
                                                self.hcfg.get("last_video_dir", ""), VIDEO_FILTER)
        if paths:
            self.hcfg["last_video_dir"] = str(Path(paths[0]).parent)
            self.start_analysis(paths)

    def start_analysis(self, paths: list[str]) -> None:
        from health_import import ImportJob
        self.videos = list(paths)
        self.files.set_full("   ".join(Path(p).name for p in paths))
        self.table.setRowCount(0)
        self.messages.setText("")
        job = ImportJob(self.out_dir, paths, self.hcfg, self.exclude)
        self._run(job, "analyze")

    def _run(self, job, phase: str, accepted=None) -> None:
        t = self.thread = ImportThread(job)
        t.phase, t.plan, t.accepted = phase, self.plan, accepted
        t.progress.connect(self.on_progress)
        t.analyzed.connect(self.on_analyzed)
        t.applied.connect(self.on_applied)
        t.failed.connect(self.on_failed)
        t.cancelled.connect(self.on_cancelled)
        t.finished.connect(self._idle)
        self.pick_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)
        self.cancel_btn.setText("Cancel")
        self.status.setText("Reading the audio track…" if phase == "analyze" else "Loading model…")
        t.start()

    def _busy(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def _idle(self) -> None:
        self.pick_btn.setEnabled(True)
        self.cancel_btn.setText("Close")
        self.apply_btn.setEnabled(self.plan is not None and self.table.rowCount() > 0)

    def on_progress(self, frac: float, text: str) -> None:
        self.bar.setValue(int(frac * 1000))
        self.status.setText(text)

    def on_failed(self, text: str) -> None:
        self.bar.setValue(0)
        self.status.setText("")
        self.messages.setText(f"Failed: {text}. No file was changed.")

    def on_cancelled(self) -> None:
        self.bar.setValue(0)
        self.status.setText("Cancelled. No file was changed.")

    def on_analyzed(self, plan) -> None:
        ui = self.ui
        self.plan = plan
        self.bar.setValue(0)
        n_ev = sum(len(e) for e in plan.events.values())
        self.status.setText(f"{n_ev} audio marker(s) found in the video · {len(plan.mappings)} game(s) in the folder")
        self.messages.setText("\n".join(plan.messages))
        self.table.setRowCount(len(plan.mappings))
        colors = {"ok": ui.GREEN, "ambiguous": "#e0a34a", "derived": "#e0a34a", "manual": ui.TEXT,
                  "unmapped": ui.MUTED}
        for r, m in enumerate(plan.mappings):
            box = QCheckBox()
            box.setChecked(m.auto_ok and m.session.health_status != "complete")
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(ui.px(8), 0, ui.px(4), 0)
            hl.addWidget(box)
            self.table.setCellWidget(r, 0, holder)
            holder.box = box
            rng = "-" if m.video_start is None else f"{m.video_start:.1f} - {m.video_end:.1f} s ({m.coverage:.0%})"
            res = "-" if m.residual_max is None else f"max {m.residual_max:.2f} s"
            note = m.note
            if m.session.health_status == "complete":
                note = f"already has health data ({m.session.health_mode}); checking it replaces them. {note}"
            cells = [m.session.stem, m.status.upper(), Path(m.video).name if m.video else "-", rng,
                     f"{m.matched}/{m.anchors}", res, None, note]
            for c, text in enumerate(cells, start=1):
                if text is None:
                    edit = QLineEdit()
                    edit.setPlaceholderText("auto" if m.b is not None else "seconds")
                    edit.setToolTip("Manual correction: time in the video (seconds) where THIS game's capture "
                                    "started. Leave empty to use the automatic alignment.")
                    edit.setFixedWidth(ui.px(150))
                    self.table.setCellWidget(r, c, edit)
                    continue
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                if c == 2:
                    item.setForeground(QColor(colors.get(m.status, ui.TEXT)))
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()

    # ---- gravação -----------------------------------------------------------------
    def apply(self) -> None:
        from health_import import ImportJob, manual_mapping
        if self.plan is None:
            return
        durations = {v.path: v.duration for v in self.plan.videos}
        accepted, risky = [], []
        for r, m in enumerate(self.plan.mappings):
            if not self.table.cellWidget(r, 0).box.isChecked():
                continue
            text = self.table.cellWidget(r, 7).text().strip().replace(",", ".")
            if text:
                try:
                    manual_mapping(m, float(text), durations.get(m.video, 0.0))
                except ValueError:
                    self.messages.setText(f"{m.session.stem}: '{text}' is not a number of seconds.")
                    return
            elif m.b is None:
                self.messages.setText(f"{m.session.stem}: no alignment. Type where the game starts in the video.")
                return
            elif not m.auto_ok:
                risky.append(m.session.stem)
            accepted.append(m)
        if not accepted:
            self.messages.setText("No game is checked.")
            return
        if risky and not _ask(
                self, self.ui, "Import recording",
                "The alignment of these games is NOT unambiguous:\n\n" + "\n".join(risky) +
                "\n\nWriting them means you confirm the video range shown in the table is the right one. "
                "Continue?"):
            return
        for m in accepted:
            if not m.auto_ok:
                m.confirmed = True
        job = ImportJob(self.out_dir, self.videos, self.hcfg, self.exclude)
        self._run(job, "apply", accepted)

    def on_applied(self, report: dict) -> None:
        self.bar.setValue(1000)
        lines = [f"{w['session']}: {w['samples']} samples, {w['transitions']} transitions, "
                 f"row coverage {0 if w.get('row_coverage') is None else w['row_coverage']:.0%}"
                 for w in report["written"]]
        self.status.setText(f"Done: {len(report['written'])} game(s) updated in place, no new files.")
        self.messages.setStyleSheet(f"color:{self.ui.TEXT};")
        self.messages.setText("\n".join(lines))
        self.plan = None
        self.table.setRowCount(0)
        if self.on_done:
            self.on_done()

    def cancel_or_close(self) -> None:
        if self._busy():
            self.status.setText("Cancelling…")
            self.thread.cancel()
        else:
            self.accept()

    def reject(self) -> None:                           # Esc / fechar a janela
        if self._busy():
            self.thread.cancel()
            self.thread.wait(15000)
        super().reject()


# --------------------------------------------------------------------------- #
# Controlador (liga interface, worker de tela e motor de captura)
# --------------------------------------------------------------------------- #
class HealthController(QObject):
    def __init__(self, win, ui, cfg: dict, engine, row: HealthRow, live_panel):
        super().__init__(win)
        self.win, self.ui, self.cfg, self.engine, self.row, self.live_panel = win, ui, cfg, engine, row, live_panel
        self.hcfg = cfg.setdefault("health", default_health())
        self.worker = None
        self.setup_dlg: HealthSetupDialog | None = None
        self._service_text, self._service_ok = "", True
        self._recording = False
        try:
            from health_live import ScreenHealthWorker
            self.worker = ScreenHealthWorker(cfg, sink=lambda *a: engine.cmd("health_obs", *a))
            self.worker.status.connect(self.on_service_status)
            self.worker.test_ready.connect(self.on_test_ready)
            engine.health = self.worker
        except Exception as exc:                        # numpy/Qt ausentes: o app segue sem a captura de tela
            self._service_text, self._service_ok = f"Health unavailable: {exc}", False
        row.set_mode(self.hcfg["mode"])
        row.mode_changed.connect(self.on_mode)
        row.setup.connect(self.open_setup)
        row.import_video.connect(self.open_import)
        engine.recording_changed.connect(self.on_recording)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(250)
        QTimer.singleShot(0, self.recover)

    def start(self) -> None:
        if self.worker is not None:
            self.worker.start()

    def shutdown(self) -> None:
        self.timer.stop()
        if self.worker is not None:
            self.worker.cmd("quit")
            self.worker.stop()
            self.worker.wait(5000)

    def recover(self) -> None:
        """Conclui uma gravação de importação interrompida (queda de energia, app fechado no meio)."""
        try:
            import health_store
            msgs = [m for m in health_store.recover(Path(self.cfg["output_dir"])) if "temporário" not in m]
        except Exception:
            return
        if msgs:
            QMessageBox.information(self.win, "Strive Input Logger", "Health import recovery:\n\n" + "\n".join(msgs))

    # ---- escolha do modo ------------------------------------------------------------
    def on_mode(self, mode: str) -> None:
        if self._recording:                             # o cabeçalho do CSV deste game já foi escrito
            self.row.set_mode(self.hcfg["mode"])
            return
        self.hcfg["mode"], self.hcfg["mode_chosen"] = mode, True
        self.push()

    def push(self) -> None:
        save_config(self.cfg)
        self.engine.cmd("health_mode", self.hcfg["mode"])
        if self.worker is not None:
            self.worker.cmd("config", copy.deepcopy(self.hcfg))
        self.row.set_mode(self.hcfg["mode"])

    def ensure_mode_chosen(self) -> bool:
        """Escolha explícita antes da primeira sessão iniciada pela interface. False = usuário desistiu."""
        if self.hcfg.get("mode_chosen"):
            return True
        box = QMessageBox(self.win)
        box.setWindowTitle("Health bars")
        box.setStyleSheet(dialog_qss(self.ui))
        box.setText(MODE_CHOICE_TEXT)
        later = box.addButton("Import recording later", QMessageBox.ButtonRole.AcceptRole)
        screen = box.addButton("Capture screen simultaneously", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (later, screen):
            return False
        self.on_mode("screen" if clicked is screen else "import_later")
        return True

    def on_recording(self, on: bool, _path: str) -> None:
        self._recording = on
        self.row.mode.setEnabled(not on)           # modo e modelo não mudam no meio de um game
        self.row.setup_btn.setEnabled(not on)

    def confirm_start(self) -> bool:
        """Início pela interface no modo de tela com o modelo ainda não pronto: avisa antes de gravar sem vida."""
        if self.hcfg["mode"] != "screen":
            return True
        snap = self.worker.snapshot() if self.worker is not None else {}
        if snap.get("ready"):
            return True
        why = snap.get("error") or self._service_text or "the model is still loading"
        return _ask(
            self.win, self.ui, "Health bars",
            f"The health model is not ready ({why}).\n\nStart capturing anyway? Inputs are recorded normally, "
            "but this match will have no health data (you can still import the recording later).\n\n"
            "Choose No to wait for '● ready' in the Health bars line.")

    def on_round_event(self, ev: dict) -> None:
        if self.worker is not None and ev.get("kind") in ("round_start", "round_end"):
            self.worker.boundary()                      # fronteira confirmada: o filtro ao vivo recomeça

    # ---- estado ---------------------------------------------------------------------
    def on_service_status(self, text: str, ok: bool) -> None:
        self._service_text, self._service_ok = text, ok

    def refresh(self) -> None:
        mode = self.hcfg["mode"]
        snap = self.worker.snapshot() if self.worker is not None else {}
        live = mode == "screen" and snap.get("active") and snap.get("ready")
        self.live_panel.set_health({"p1": snap.get("p1"), "p2": snap.get("p2")} if live else None)
        if mode != "screen":
            self.row.set_status("from video, after capture", "muted",
                                "Health is added after capture from the recording (no screen capture now). "
                                "Use 'Import recording…' when the matches are over.")
        elif not self._service_ok or snap.get("error"):
            detail = self._service_text if not self._service_ok else f"Health: {snap['error']}"
            self.row.set_status("⚠ unavailable", "warn", detail + "  Inputs keep recording.")
        elif live:
            hz, lat = snap.get("hz"), snap.get("latency_p95")
            hz_t, lat_t = ("-" if hz is None else f"{hz:.1f}"), ("-" if lat is None else f"{lat:.0f}")
            self.row.set_status(f"● {hz_t} Hz · {lat_t} ms · {snap.get('dropped', 0)} drop", "ok",
                                f"P1 {STATE_SHORT[snap['p1']]} · P2 {STATE_SHORT[snap['p2']]} · {hz_t} Hz effective · "
                                f"acquisition-to-result latency p95 {lat_t} ms · {snap.get('dropped', 0)} frames "
                                f"dropped · {snap.get('device') or ''}")
        elif snap.get("ready"):
            dev = "CPU" if snap.get("device") == "cpu" else "GPU"
            self.row.set_status(f"● ready ({dev})", "ok", self._service_text or "Model loaded; the screen is only "
                                "read while a match is being captured.")
        else:
            self.row.set_status("loading model…", "muted", self._service_text)

    # ---- diálogos -------------------------------------------------------------------
    def open_setup(self) -> None:
        from health_live import list_monitors
        dlg = self.setup_dlg = HealthSetupDialog(self.win, self.ui, self.hcfg, list_monitors())
        dlg.test_requested.connect(self.on_test_requested)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.hcfg.update(dlg.values())
            self.push()
        elif self.worker is not None:
            self.worker.cmd("config", copy.deepcopy(self.hcfg))     # desfaz o que o teste aplicou
        self.setup_dlg = None

    def on_test_requested(self, values: dict) -> None:
        if self.worker is None or self._recording:
            self.setup_dlg.show_test({"ok": False, "error": "not available while a match is being captured"
                                      if self._recording else "health worker not running"})
            return
        self.worker.cmd("config", {**values, "mode": self.hcfg["mode"]})   # testa os valores do diálogo
        self.worker.cmd("test")

    def on_test_ready(self, res: dict) -> None:
        if self.setup_dlg is not None:
            self.setup_dlg.show_test(res)

    def open_import(self) -> None:
        writing = getattr(self.win, "_snap_name", "")
        exclude = (writing[:-len("_comandos.csv")],) if writing.endswith("_comandos.csv") else ()
        dlg = ImportDialog(self.win, self.ui, self.cfg["output_dir"], self.hcfg, exclude, self.win.scan_files)
        dlg.exec()
        save_config(self.cfg)
