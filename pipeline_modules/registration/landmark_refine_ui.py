"""Interactive landmark refinement of a registration (napari).

    python -m pipeline_modules.registration.landmark_refine_ui --sample-dir <sample>

Click twice to mark one landmark pair on the 25 um registration grid: the first
click is where a labelled structure currently sits, the second is where it sits
in the tissue. Every click refits the correction and the label layer follows
immediately. Models: ``rigid`` / ``similarity`` / ``affine`` move the whole
brain; ``local`` moves only the neighbourhood of each landmark (radius in mm)
and leaves the rest untouched.

Atlas regions listed in ``registration.atlas_exclude_keywords`` of the sample
config are not shown and not written (the registration drops them too).
Slices are resampled on demand, so the preview is instant at any brain size.

"Apply" merges the correction into the transform files under ``transforms/``
(originals backed up, ``landmark_correction undo`` restores them) and
regenerates the label products through the queue
(see :mod:`pipeline_modules.registration.landmark_correction`).
Pairs, model and radius are saved to ``<sample>/landmark_pairs.json`` after every change.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pipeline_modules.registration.landmark_correction import (
    DEFAULT_RADIUS_MM,
    MODELS,
    VOXEL_UM,
    CorrectedLabel,
    correction_record,
    harness_environment,
    correction_summary,
    ensure_base_label_25um,
    report_lines,
)

LANDMARKS_FILE = "landmark_pairs.json"
COLOR_SRC = np.array([0.1, 1.0, 0.1, 1.0])
COLOR_DST = np.array([1.0, 0.1, 1.0, 1.0])
COLOR_PENDING = np.array([1.0, 1.0, 0.1, 1.0])


def _load_volume_zyx(nii_path: Path) -> np.ndarray:
    import nibabel as nib

    return np.transpose(np.asanyarray(nib.load(str(nii_path)).dataobj), (2, 1, 0)).astype(np.float32)


def _contrast(volume: np.ndarray) -> tuple[float, float]:
    sub = volume[::4, ::4, ::4]
    sub = sub[sub > 0]
    if not sub.size:
        return 0.0, 1.0
    return float(np.percentile(sub, 5)), float(np.percentile(sub, 99.5))


class LandmarkRefineWidget:
    """Dock widget: click landmark pairs, watch the correction live, apply it."""

    def __init__(self, viewer, sample_dir: Path, atlas_image: Path | None = None, atlas_label: Path | None = None):
        from qtpy.QtWidgets import (
            QComboBox,
            QDoubleSpinBox,
            QHBoxLayout,
            QLabel,
            QListWidget,
            QMessageBox,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )

        self.viewer = viewer
        self.sample_dir = Path(sample_dir)
        self.atlas_image, self.atlas_label = atlas_image, atlas_label
        self.pairs: list[list[list[float]]] = []
        self.pending: list[float] | None = None

        self.base, _ = ensure_base_label_25um(self.sample_dir, atlas_image, atlas_label, log=lambda m: print(m, flush=True))
        volume = _load_volume_zyx(self.sample_dir / "ch0_downsample" / "volume.nii.gz")
        lo, hi = _contrast(volume)
        self.signal_layer = viewer.add_image(volume, name="signal (ch0, 25um)", contrast_limits=(lo, hi), blending="opaque")
        self.label_layer = viewer.add_labels(CorrectedLabel(self.base, np.eye(4)), name="atlas label (corrected)", opacity=0.55)
        self.points_layer = viewer.add_points(np.zeros((0, 3)), name="landmarks", size=7, border_width=0.1,
                                              border_color="white", ndim=3)
        self.points_layer.mode = "pan_zoom"
        self.lines_layer = viewer.add_shapes(np.zeros((0, 2, 3)), shape_type="line", edge_color="yellow",
                                             edge_width=0.6, name="landmark pairs", ndim=3)
        for layer in (self.points_layer, self.label_layer, self.signal_layer):
            layer.mouse_drag_callbacks.append(self._on_click)
        viewer.dims.ndisplay = 2

        panel = QWidget()
        box = QVBoxLayout(panel)
        hint = QLabel("Click = where the label is now.  Click again = where it should be.\n"
                      "Clicks land on the selected layer, any layer works; drag to pan, scroll to zoom.")
        hint.setWordWrap(True)
        box.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(QLabel("Correction model"))
        self.model_box = QComboBox()
        self.model_box.addItems(["none", *MODELS])
        self.model_box.currentIndexChanged.connect(self._refit)
        row.addWidget(self.model_box)
        box.addLayout(row)
        radius_row = QHBoxLayout()
        radius_row.addWidget(QLabel("Local radius (mm)"))
        self.radius_box = QDoubleSpinBox()
        self.radius_box.setRange(0.1, 5.0)
        self.radius_box.setSingleStep(0.1)
        self.radius_box.setDecimals(2)
        self.radius_box.setValue(DEFAULT_RADIUS_MM)
        self.radius_box.valueChanged.connect(self._refit)
        self.radius_box.setEnabled(False)
        radius_row.addWidget(self.radius_box)
        box.addLayout(radius_row)
        self.report = QListWidget()
        box.addWidget(self.report, 1)
        buttons = QHBoxLayout()
        self.undo_btn, self.clear_btn, self.apply_btn = QPushButton("Undo"), QPushButton("Clear all"), QPushButton("Apply")
        for b in (self.undo_btn, self.clear_btn, self.apply_btn):
            buttons.addWidget(b)
        box.addLayout(buttons)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        self.undo_btn.clicked.connect(self._undo)
        self.clear_btn.clicked.connect(self._clear)
        self.apply_btn.clicked.connect(self._apply)
        self.widget = panel
        self._QMessageBox = QMessageBox
        viewer.window.add_dock_widget(panel, area="right", name="Landmark correction")
        viewer.layers.selection.active = self.points_layer

        saved = self.sample_dir / LANDMARKS_FILE
        if saved.exists():
            try:
                payload = json.loads(saved.read_text(encoding="utf-8"))
                self.pairs = [p for p in payload["pairs"] if len(p) == 2]
                if payload.get("radius_mm"):
                    self.radius_box.setValue(float(payload["radius_mm"]))
                if payload.get("model") in ("none", *MODELS):
                    self.model_box.setCurrentText(payload["model"])
            except (KeyError, ValueError, OSError, json.JSONDecodeError):
                self.pairs = []
        done = correction_record(self.sample_dir)
        if done:
            self.status.setText(f"A landmark correction is already applied ({done['date']}, model {done['model']}). "
                                "The preview here is relative to that corrected result.")
        self._refit()

    # -- state -----------------------------------------------------------------
    def _sources(self):
        return [p[0] for p in self.pairs]

    def _targets(self):
        return [p[1] for p in self.pairs]

    def _model(self) -> str:
        return self.model_box.currentText()

    def _radius_vox(self) -> float:
        return self.radius_box.value() * 1000.0 / VOXEL_UM

    def _summary(self):
        return correction_summary(self._sources(), self._targets(), self._model(), self._radius_vox())

    def _refit(self, *args) -> None:
        summary = self._summary()
        self.radius_box.setEnabled(self._model() == "local")
        corr = summary["correction"] if summary.get("ok") else np.eye(4)
        self.label_layer.data = CorrectedLabel(self.base, corr)
        pts, colors = [], []
        for src, dst in self.pairs:
            pts += [src, dst]
            colors += [COLOR_SRC, COLOR_DST]
        if self.pending is not None:
            pts.append(self.pending)
            colors.append(COLOR_PENDING)
        self.points_layer.data = np.asarray(pts, float).reshape(-1, 3)
        self.points_layer.face_color = np.asarray(colors).reshape(-1, 4)
        self.lines_layer.data = np.asarray([p for p in self.pairs], float).reshape(-1, 2, 3)
        self.report.clear()
        self.report.addItems(report_lines(summary, VOXEL_UM))
        self.status.setText(f"{len(self.pairs)} complete pair(s), {1 if self.pending is not None else 0} unpaired click. "
                            f"local needs 1 pair; rigid / similarity need 3; affine needs 4.")
        self._save()

    def _save(self) -> None:
        payload = {"pairs": self.pairs, "model": self._model(), "radius_mm": self.radius_box.value(),
                   "updated": time.strftime("%Y-%m-%d %H:%M"),
                   "note": "(z, y, x) voxel indices of the 25 um registration volume; [where the label is, where it should be]"}
        (self.sample_dir / LANDMARKS_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    # -- interaction -----------------------------------------------------------
    def _on_click(self, layer, event):
        if getattr(event, "button", 1) not in (1, "left", None):
            return
        start = np.asarray(event.position, dtype=float)
        yield
        while event.type == "mouse_move":
            yield
        if np.linalg.norm(np.asarray(event.position, dtype=float) - start) > 3:
            return                                   # it was a pan, not a click
        zyx = np.round(np.asarray(self.label_layer.world_to_data(event.position), dtype=float)).astype(int)
        zyx[0] = int(self.viewer.dims.point[0])
        if self.pending is None:
            self.pending = zyx.tolist()
        else:
            self.pairs.append([self.pending, zyx.tolist()])
            self.pending = None
        self._refit()

    def _undo(self, *args) -> None:
        if self.pending is not None:
            self.pending = None
        elif self.pairs:
            self.pairs.pop()
        self._refit()

    def _clear(self, *args) -> None:
        self.pending = None
        self.pairs = []
        self._refit()

    def _apply(self, *args) -> None:
        summary = self._summary()
        if self._model() == "none" or not summary.get("ok"):
            self._QMessageBox.warning(self.widget, "Landmark correction", "Nothing to apply: " + summary.get("error", "model is 'none'."))
            return
        answer = self._QMessageBox.question(
            self.widget, "Apply landmark correction",
            f"Merge a {self._model()} correction into the transform files and regenerate the label products?\n"
            "The current transforms and labels are backed up under Temp/ first, and the\n"
            "merged transforms must pass a numeric check before any label is rebuilt.\n"
            "This runs in the background for about 20-40 minutes.",
            self._QMessageBox.Yes | self._QMessageBox.No, self._QMessageBox.No)
        if answer != self._QMessageBox.Yes:
            return
        self._save()
        repo = Path(__file__).resolve().parents[2]
        env = harness_environment(self.sample_dir)
        cmd = [sys.executable, "-m", "pipeline_modules.harness", "wrap", "--sample-dir", str(self.sample_dir),
               "--title", "landmark_correction", "--", sys.executable, "-m",
               "pipeline_modules.registration.landmark_correction", "apply", "--sample-dir", str(self.sample_dir),
               "--landmarks", str(self.sample_dir / LANDMARKS_FILE), "--model", self._model(),
               "--radius-mm", str(self.radius_box.value())]
        if self.atlas_image or self.atlas_label:
            cmd += ["--atlas-image", str(self.atlas_image), "--atlas-label", str(self.atlas_label)]
        (self.sample_dir / "Temp").mkdir(exist_ok=True)
        log = open(self.sample_dir / "Temp" / "landmark_correction.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=log, stderr=subprocess.STDOUT)
        self.apply_btn.setEnabled(False)
        self.status.setText(f"Apply started (pid {proc.pid}); progress in the Yifu queue and Temp/landmark_correction.log. "
                            "Reopen this tool after it finishes.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Interactive landmark refinement of a registration.")
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--atlas-image", default="")
    parser.add_argument("--atlas-label", default="")
    args = parser.parse_args(argv)
    import napari

    viewer = napari.Viewer()
    LandmarkRefineWidget(viewer, Path(args.sample_dir), Path(args.atlas_image) if args.atlas_image else None,
                         Path(args.atlas_label) if args.atlas_label else None)
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
