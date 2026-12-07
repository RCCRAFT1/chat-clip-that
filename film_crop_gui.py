#!/usr/bin/env python3
"""
film_crop_gui.py - a small window around film_crop.

  .venv/bin/python film_crop_gui.py

Pick an input folder (every RAW / image in it is processed) and an output folder, press
Start. Each scan is straightened, cropped and saved; the list shows progress, and selecting
a scan shows its detection (debug) image next to the cropped output, plus its report.

Sessions
  Every run is logged to a session file in the output folder:
      <output>/film_crop_session_<date>_<time>.json
      <output>/film_crop_session_<date>_<time>/debug/<scan>_debug.jpg
      <output>/film_crop_session_<date>_<time>/preview/<scan>_preview.jpg
  The JSON lists every scan with its source file, cropped output, debug image, preview and
  report (paths relative to the JSON, so the output folder can be moved). "Open Session…"
  loads such a file back into the window; "Clear Session" empties the window and starts a
  new session on the next run (nothing on disk is deleted).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizePolicy, QSplitter, QVBoxLayout, QWidget)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import film_crop as fc  # noqa: E402

PREVIEW_LONG_SIDE = 1400
SESSION_GLOB = "film_crop_session_*.json"
FORMATS = ["tif (16-bit)", "dng (linear raw)", "jpg", "png"]
ASPECTS = ["auto", "5:4", "3:2", "4:3", "1:1", "none"]
ICON = {"ok": "✓", "warning": "⚠", "failed": "✗", "missing": "?", "pending": "·", "running": "…"}


def save_preview(path: Path, img: np.ndarray, norm: float = 1.0) -> None:
    """Any RGB array (uint8 / uint16 / float) -> downscaled, exposure-normalised JPEG file."""
    f = fc.to_float(img)
    if norm and norm > 1e-3:
        f = f / norm
    k = min(1.0, PREVIEW_LONG_SIDE / max(f.shape[:2]))
    if k < 1.0:
        f = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    fc.save_image(path, (np.clip(f, 0, 1) * 255).astype(np.uint8), quality=90)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- session file
class Session:
    """The JSON log of one session plus its folder of debug images and previews."""

    def __init__(self, path: Path, data: dict | None = None):
        self.path = Path(path)
        self.data = data or {"app": "film_crop", "version": 1, "created": now(), "updated": now(),
                             "input_folder": "", "output_folder": "", "options": {}, "images": []}

    # where this session keeps its debug images / previews
    @property
    def asset_dir(self) -> Path:
        return self.path.with_suffix("")

    @classmethod
    def new(cls, outdir: Path) -> "Session":
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        return cls(Path(outdir) / f"film_crop_session_{stamp}.json")

    @classmethod
    def load(cls, path: Path) -> "Session":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("app") != "film_crop" or "images" not in data:
            raise ValueError("not a film_crop session file")
        return cls(Path(path), data)

    def rel(self, p) -> str | None:
        if not p:
            return None
        try:
            return os.path.relpath(Path(p), self.path.parent)
        except ValueError:          # different drive (Windows) -> keep absolute
            return str(p)

    def abs(self, p) -> Path | None:
        if not p:
            return None
        p = Path(p)
        return p if p.is_absolute() else (self.path.parent / p).resolve()

    def put(self, entry: dict) -> None:
        """Add or replace the entry for entry['source'] and write the file."""
        imgs = [e for e in self.data["images"] if e.get("source") != entry["source"]]
        imgs.append(entry)
        imgs.sort(key=lambda e: Path(e["source"]).name.lower())
        self.data["images"] = imgs
        self.save()

    def save(self) -> None:
        self.data["updated"] = now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)
        os.replace(tmp, self.path)          # atomic: never a half-written session file


# --------------------------------------------------------------------------- worker
class Worker(QThread):
    started_file = Signal(int)
    finished_file = Signal(int, dict)       # index, session entry

    def __init__(self, files, outdir, opts, session: Session):
        super().__init__()
        self.files, self.outdir, self.opts, self.session = files, outdir, opts, session
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        dbg_dir, prev_dir = self.session.asset_dir / "debug", self.session.asset_dir / "preview"
        for i, path in enumerate(self.files):
            if self._stop:
                break
            self.started_file.emit(i)
            entry = {"source": str(path), "processed": now()}
            try:
                r = fc.crop_file(path, self.outdir, **self.opts)
                stem = Path(r["dest"]).stem.removesuffix("_crop")
                dbg = dbg_dir / f"{stem}_debug.jpg"
                prev = prev_dir / f"{stem}_preview.jpg"
                dbg.parent.mkdir(parents=True, exist_ok=True)
                fc.save_image(dbg, r["debug"], quality=90)
                save_preview(prev, r["out"], r["norm"])
                res = r["res"]
                entry.update(
                    status="warning" if res.warnings else "ok",
                    output=self.session.rel(r["dest"]), debug=self.session.rel(dbg),
                    preview=self.session.rel(prev), report=r["report"],
                    angle=round(float(res.angle), 4),
                    size=[int(r["out"].shape[1]), int(r["out"].shape[0])],
                    aspect=f"{res.aspect[0]}:{res.aspect[1]}" if getattr(res, "aspect", None) else None,
                    warnings=list(res.warnings))
            except Exception as e:  # noqa: BLE001
                entry.update(status="failed", error=f"{type(e).__name__}: {e}",
                             report=[f"failed: {type(e).__name__}: {e}"])
            self.session.put(entry)
            self.finished_file.emit(i, entry)


# --------------------------------------------------------------------------- widgets
class ImagePane(QLabel):
    """Shows an image file scaled to fit. Double-click opens the linked file."""

    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#1e1e1e; color:#888; border-radius:4px;")
        self._pix, self.open_path, self._placeholder = None, None, placeholder

    def show_file(self, image: Path | None, open_path: Path | None = None, missing_text=None):
        self.open_path = open_path
        pix = QPixmap(str(image)) if image and Path(image).exists() else QPixmap()
        if pix.isNull():
            self._pix = None
            self.setPixmap(QPixmap())
            self.setText(missing_text if image else self._placeholder)
            return
        self._pix = pix
        self._rescale()

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def mouseDoubleClickEvent(self, e):
        if self.open_path and Path(self.open_path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.open_path)))


def reveal(path: Path):
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))


# --------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Film Crop")
        self.resize(1400, 860)
        self.settings = QSettings("film_crop", "gui")
        self.files: list[Path] = []
        self.entries: dict[int, dict] = {}
        self.session: Session | None = None
        self.worker: Worker | None = None
        self.follow = True        # auto-show the latest finished scan until the user picks one

        # --- menu
        m = self.menuBar().addMenu("&Session")
        for text, key, slot in (("Open Session…", "Ctrl+O", self.open_session),
                                ("Clear Session", "Ctrl+Shift+N", self.clear_session),
                                ("Show Session File in Finder", None, self.reveal_session)):
            act = QAction(text, self)
            if key:
                act.setShortcut(key)
            act.triggered.connect(slot)
            m.addAction(act)

        # --- folders
        self.in_edit, self.out_edit = QLineEdit(), QLineEdit()
        self.in_edit.setPlaceholderText("Folder with scans (3FR, ARW, DNG, other RAW, TIFF, JPEG ...)")
        self.out_edit.setPlaceholderText("Where the cropped images and the session file go")
        self.in_edit.setText(self.settings.value("input", ""))
        self.out_edit.setText(self.settings.value("output", ""))
        in_btn, out_btn = QPushButton("Browse…"), QPushButton("Browse…")
        in_btn.clicked.connect(lambda: self.pick(self.in_edit, "Choose input folder"))
        out_btn.clicked.connect(lambda: self.pick(self.out_edit, "Choose output folder"))
        self.in_edit.editingFinished.connect(self.load_list)
        self.out_edit.editingFinished.connect(self.check_session_folder)

        # --- options
        self.aspect = QComboBox()
        self.aspect.addItems(ASPECTS)
        self.aspect.setToolTip("auto = the film format's own shape (3:2 for 35mm, 5:4 for 6x7, "
                               "1:1 for 6x6 ...); none = keep the detected frame shape")
        self.fmt = QComboBox()
        self.fmt.addItems(FORMATS)
        self.fmt.setToolTip("tif: 16-bit TIFF · dng: linear DNG, opens as a raw file in "
                            "Lightroom / Negative Lab Pro · jpg: 8-bit JPEG")
        self.trim = QDoubleSpinBox()
        self.trim.setRange(0.0, 5.0)
        self.trim.setSingleStep(0.1)
        self.trim.setDecimals(1)
        self.trim.setSuffix(" %")
        self.trim.setValue(0.6)
        self.trim.setToolTip("Extra safety crop on every side, % of the short side")
        self.start_btn = QPushButton("Start")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.start_stop)
        self.open_btn = QPushButton("Open Session…")
        self.open_btn.clicked.connect(self.open_session)
        self.clear_btn = QPushButton("Clear Session")
        self.clear_btn.clicked.connect(self.clear_session)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m")
        self.session_lbl = QLabel()
        self.session_lbl.setStyleSheet("color:#888;")
        self.session_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)

        top = QVBoxLayout()
        for label, edit, btn in (("Input folder", self.in_edit, in_btn),
                                 ("Output folder", self.out_edit, out_btn)):
            row = QHBoxLayout()
            lab = QLabel(label)
            lab.setFixedWidth(90)
            row.addWidget(lab)
            row.addWidget(edit, 1)
            row.addWidget(btn)
            top.addLayout(row)
        opts = QHBoxLayout()
        for label, w in (("Aspect", self.aspect), ("Format", self.fmt), ("Safety trim", self.trim)):
            opts.addWidget(QLabel(label))
            opts.addWidget(w)
            opts.addSpacing(12)
        opts.addStretch(1)
        opts.addWidget(self.progress, 2)
        opts.addWidget(self.start_btn)
        top.addLayout(opts)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Session"))
        srow.addWidget(self.session_lbl, 1)
        srow.addWidget(self.open_btn)
        srow.addWidget(self.clear_btn)
        top.addLayout(srow)

        # --- file list | images + report
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.show_result)
        self.list.itemClicked.connect(lambda *_: setattr(self, "follow", False))
        self.list.itemDoubleClicked.connect(lambda it: self.open_file(self.list.row(it), "output"))
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.list_menu)
        self.dbg_pane = ImagePane("Debug image")
        self.out_pane = ImagePane("Output image")
        self.dbg_pane.setToolTip("Double-click to open the debug image")
        self.out_pane.setToolTip("Double-click to open the cropped file")
        panes = QHBoxLayout()
        for title, pane in (("Detection (debug)", self.dbg_pane), ("Output", self.out_pane)):
            box = QGroupBox(title)
            v = QVBoxLayout(box)
            v.setContentsMargins(4, 4, 4, 4)
            v.addWidget(pane)
            panes.addWidget(box, 1)
        legend = QLabel("Debug: blue tint = detected border / film base · orange = frame candidates · "
                        "green = final crop.   Double-click an image (or a list entry) to open the file; "
                        "right-click a list entry for more.")
        legend.setStyleSheet("color:#888;")
        legend.setWordWrap(True)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(150)
        self.report.setStyleSheet("font-family: Menlo, monospace; font-size: 11px;")
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addLayout(panes, 1)
        rv.addWidget(legend)
        rv.addWidget(self.report)
        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(right)
        split.setSizes([260, 1140])

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        self.setCentralWidget(central)
        self.update_session_label()
        self.statusBar().showMessage("Choose an input folder to begin, or open a session.")
        if self.in_edit.text():
            self.load_list()

    # ------------------------------------------------------------------ helpers
    def busy(self) -> bool:
        return bool(self.worker and self.worker.isRunning())

    def update_session_label(self):
        if self.session is None:
            self.session_lbl.setText("new session (a session file is created in the output folder "
                                     "when you press Start)")
        else:
            n = len(self.session.data.get("images", []))
            self.session_lbl.setText(f"{self.session.path.name}   ({n} image{'s' if n != 1 else ''} "
                                     f"logged, in {self.session.path.parent.name}/)")
        self.session_lbl.setToolTip(str(self.session.path) if self.session else "")

    def set_item(self, i: int, status: str):
        self.list.item(i).setText(f"{ICON.get(status, '·')}  {self.files[i].name}")

    def entry_path(self, i: int, key: str) -> Path | None:
        e = self.entries.get(i)
        if not e or self.session is None:
            return None
        return self.session.abs(e.get(key)) if key != "source" else Path(e["source"])

    # ------------------------------------------------------------------ folders
    def pick(self, edit: QLineEdit, title: str):
        d = QFileDialog.getExistingDirectory(self, title, edit.text() or str(Path.home()))
        if d:
            edit.setText(d)
            if edit is self.in_edit:
                if not self.out_edit.text():
                    self.out_edit.setText(str(Path(d) / "cropped"))
                self.load_list()
            else:
                self.check_session_folder()

    def check_session_folder(self):
        """A session lives in one output folder: changing the folder starts a new session."""
        if self.session and not self.busy():
            out = Path(self.out_edit.text().strip()).expanduser()
            if out.resolve() != self.session.path.parent.resolve():
                self.session = None
                self.update_session_label()

    def load_list(self):
        if self.busy():
            return
        self.list.clear()
        self.entries.clear()
        self.show_result(-1)
        d = Path(self.in_edit.text().strip()).expanduser()
        try:
            self.files = fc.list_inputs([d]) if d.is_dir() else []
        except OSError as e:          # e.g. macOS privacy block on Desktop / Documents
            self.files = []
            self.statusBar().showMessage(f"Cannot read the input folder: {e.strerror or e}")
            return
        # scans already logged in the current session show their earlier result
        logged = {}
        if self.session:
            logged = {e["source"]: e for e in self.session.data["images"]}
        for i, p in enumerate(self.files):
            self.list.addItem(QListWidgetItem(""))
            e = logged.get(str(p))
            if e:
                self.entries[i] = e
            self.set_item(i, e["status"] if e else "pending")
        self.progress.setRange(0, max(1, len(self.files)))
        self.progress.setValue(0)
        if d.is_dir():
            self.statusBar().showMessage(f"{len(self.files)} scan(s) found in {d}")
        elif self.in_edit.text().strip():
            self.statusBar().showMessage("Input folder not found.")

    # ------------------------------------------------------------------ sessions
    def open_session(self):
        if self.busy():
            return
        start = self.out_edit.text().strip() or str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(self, "Open session", start,
                                            f"Film Crop sessions ({SESSION_GLOB});;JSON (*.json)")
        if fn:
            self.load_session(Path(fn))

    def load_session(self, path: Path):
        try:
            s = Session.load(path)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            QMessageBox.warning(self, "Film Crop", f"Could not open the session:\n{e}")
            return
        self.session = s
        d = s.data
        self.in_edit.setText(d.get("input_folder", ""))
        self.out_edit.setText(str(s.path.parent))
        o = d.get("options", {})
        if o.get("aspect") in ASPECTS:
            self.aspect.setCurrentText(o["aspect"])
        for f in FORMATS:
            if f.split()[0] == o.get("format"):
                self.fmt.setCurrentText(f)
        if "trim_percent" in o:
            self.trim.setValue(float(o["trim_percent"]))
        # the list shows exactly what the session logged
        self.list.clear()
        self.entries.clear()
        self.files = [Path(e["source"]) for e in d["images"]]
        missing = 0
        for i, e in enumerate(d["images"]):
            self.list.addItem(QListWidgetItem(""))
            self.entries[i] = e
            out = s.abs(e.get("output"))
            gone = e.get("status") != "failed" and not (out and out.exists())
            missing += gone
            self.set_item(i, "missing" if gone else e.get("status", "ok"))
        self.progress.setRange(0, max(1, len(self.files)))
        self.progress.setValue(len(self.files))
        self.follow = False
        self.update_session_label()
        if self.files:
            self.list.setCurrentRow(0)
        self.statusBar().showMessage(
            f"Opened session: {len(self.files)} image(s), created {d.get('created', '?')}"
            + (f" - {missing} output file(s) missing" if missing else ""))

    def clear_session(self):
        if self.busy():
            QMessageBox.information(self, "Film Crop", "Stop the current run first.")
            return
        self.session = None
        self.list.clear()
        self.entries.clear()
        self.files = []
        self.show_result(-1)
        self.progress.reset()
        self.update_session_label()
        self.statusBar().showMessage("Session cleared. Files on disk are untouched; the next run "
                                     "starts a new session file.")

    def reveal_session(self):
        if self.session and self.session.path.exists():
            reveal(self.session.path)
        else:
            self.statusBar().showMessage("No session file yet.")

    # ------------------------------------------------------------------ run
    def start_stop(self):
        if self.busy():
            self.worker.stop()
            self.start_btn.setEnabled(False)
            self.start_btn.setText("Stopping…")
            return
        self.check_session_folder()
        self.load_list()
        if not self.files:
            QMessageBox.warning(self, "Film Crop", "No scans found in the input folder.")
            return
        out = self.out_edit.text().strip()
        if not out:
            QMessageBox.warning(self, "Film Crop", "Choose an output folder.")
            return
        outdir = Path(out).expanduser()
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Film Crop", f"Cannot use the output folder:\n{e}")
            return
        self.settings.setValue("input", self.in_edit.text().strip())
        self.settings.setValue("output", out)
        fmt = self.fmt.currentText().split()[0]
        opts = dict(aspect=self.aspect.currentText(), fmt="." + fmt, trim=self.trim.value() / 100.0)
        if self.session is None:
            self.session = Session.new(outdir)
        self.session.data.update(input_folder=str(Path(self.in_edit.text().strip()).expanduser()),
                                 output_folder=str(outdir),
                                 options={"aspect": opts["aspect"], "format": fmt,
                                          "trim_percent": self.trim.value()})
        try:
            self.session.save()
        except OSError as e:
            QMessageBox.warning(self, "Film Crop", f"Cannot write the session file:\n{e}")
            return
        self.update_session_label()
        self.follow = True
        self.worker = Worker(self.files, outdir, opts, self.session)
        self.worker.started_file.connect(self.on_started)
        self.worker.finished_file.connect(self.on_finished)
        self.worker.finished.connect(self.on_done)
        self.set_running(True)
        self.worker.start()

    def set_running(self, running: bool):
        for w in (self.in_edit, self.out_edit, self.aspect, self.fmt, self.trim,
                  self.open_btn, self.clear_btn):
            w.setEnabled(not running)
        self.start_btn.setEnabled(True)
        self.start_btn.setText("Stop" if running else "Start")

    def on_started(self, i: int):
        self.set_item(i, "running")
        self.statusBar().showMessage(f"Processing {self.files[i].name} ({i + 1}/{len(self.files)})")

    def on_finished(self, i: int, entry: dict):
        self.entries[i] = entry
        self.set_item(i, entry["status"])
        self.progress.setValue(self.progress.value() + 1)
        self.update_session_label()
        if self.follow or self.list.currentRow() == i:
            self.list.setCurrentRow(i)
            self.show_result(i)

    def on_done(self):
        st = [e["status"] for e in self.entries.values()]
        bad = st.count("failed")
        stopped = self.worker is not None and self.worker._stop
        self.set_running(False)
        self.statusBar().showMessage(
            f"{'Stopped' if stopped else 'Done'}: {len(st) - bad} cropped"
            + (f", {bad} failed" if bad else "") + f"  →  {self.out_edit.text()}   "
            f"(session: {self.session.path.name})")

    # ------------------------------------------------------------------ display / open
    def show_result(self, i: int):
        if i < 0 or i >= len(self.files):
            self.dbg_pane.show_file(None)
            self.out_pane.show_file(None)
            self.report.clear()
            return
        e = self.entries.get(i)
        if e is None:
            self.dbg_pane.show_file(None)
            self.out_pane.show_file(None)
            self.report.setPlainText(f"{self.files[i].name}\n(not processed yet)")
            return
        dbg, prev, out = (self.entry_path(i, k) for k in ("debug", "preview", "output"))
        self.dbg_pane.show_file(dbg, dbg, "Debug image not found")
        self.out_pane.show_file(prev, out, "Preview not found")
        head = f"{self.files[i].name}    [{e.get('status')}, processed {e.get('processed', '?')}]"
        lines = list(e.get("report", []))
        if out and not out.exists() and e.get("status") != "failed":
            lines.append(f"! output file missing: {out}")
        if dbg:
            lines.append(f"debug    : {dbg}")
        self.report.setPlainText(head + "\n" + "\n".join(lines))

    def open_file(self, i: int, key: str):
        p = self.entry_path(i, key)
        if p and p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        else:
            self.statusBar().showMessage(f"No {key} file for this scan.")

    def list_menu(self, pos):
        i = self.list.row(self.list.itemAt(pos)) if self.list.itemAt(pos) else -1
        if i < 0:
            return
        menu = QMenu(self)
        for text, key in (("Open Cropped Output", "output"), ("Open Debug Image", "debug"),
                          ("Open Source Scan", "source")):
            p = self.entry_path(i, key) if i in self.entries else (self.files[i] if key == "source" else None)
            act = menu.addAction(text)
            act.setEnabled(bool(p and p.exists()))
            act.triggered.connect(lambda _=False, p=p: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
        menu.addSeparator()
        out = self.entry_path(i, "output")
        act = menu.addAction("Show Output in Finder")
        act.setEnabled(bool(out and out.exists()))
        act.triggered.connect(lambda _=False, p=out: reveal(p))
        menu.exec(self.list.mapToGlobal(pos))

    def closeEvent(self, e):
        if self.busy():
            self.worker.stop()
            self.worker.wait()
        super().closeEvent(e)


class App(QApplication):
    """Opens session files handed over by Finder (double-click / drop on the app icon)."""

    def __init__(self, argv):
        super().__init__(argv)
        self.window: MainWindow | None = None
        self.pending: list[Path] = []

    def event(self, e):
        if e.type() == QEvent.FileOpen:
            p = Path(e.file())
            if p.suffix.lower() == ".json":
                if self.window:
                    self.window.load_session(p)
                else:
                    self.pending.append(p)
            return True
        return super().event(e)


def main():
    # `Film Crop.app/Contents/MacOS/Film Crop --cli ...` = the command-line cropper
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        # a bundled app starts in its own Resources folder: resolve relative paths against
        # the folder the command was run from
        base = Path(os.environ.get("PWD", os.getcwd()))
        args, prev = [], ""
        for a in sys.argv[2:]:
            if not a.startswith("-") and not Path(a).is_absolute() and prev not in ("-f", "--format", "--aspect", "--film", "--trim", "--inset", "--max-angle", "--angle"):
                a = str(base / a)
            args.append(a)
            prev = a
        return fc.main(args)
    app = App(sys.argv)
    app.setApplicationName("Film Crop")
    w = MainWindow()
    app.window = w
    base = Path(os.environ.get("PWD", os.getcwd()))
    args = [str(base / a) for a in sys.argv[1:] if a.lower().endswith(".json")]
    for p in app.pending + [Path(a) for a in args]:
        w.load_session(Path(p))                  # film_crop_gui.py <session.json>
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
