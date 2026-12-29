#!/usr/bin/env python
"""Deterministic QA for the three generated cFos standard figures.

Checks file presence, pixel sizes, black backgrounds, shared colorbar assets,
legends/labels and key metadata. Run automatically at the end of
run_standard_delivery.py, or standalone with --out-dir/--project-id/--samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


REGION_LABELS = [
    "Isocortex", "Olfactory areas", "Hippocampal formation", "Cortical subplate",
    "Striatum", "Pallidum", "Thalamus", "Hypothalamus", "Midbrain", "Hindbrain", "Cerebellum",
]
def _open_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _pdf_text_lines(path: Path) -> list[str] | None:
    try:
        import fitz  # type: ignore
    except Exception:
        return None
    doc = fitz.open(str(path))
    text = "".join(page.get_text() for page in doc)
    doc.close()
    return [line.strip() for line in text.splitlines() if line.strip()]


def _check_pdf(path: Path, expected_lines: list[str] | None, *, allow_extra: bool = False) -> None:
    assert path.is_file() and path.stat().st_size > 1000, f"missing/empty PDF: {path}"
    lines = _pdf_text_lines(path)
    if lines is None:
        print(f"  NOTE: PyMuPDF not installed, skipped PDF text check: {path.name}")
        return
    if expected_lines is not None:
        if allow_extra:
            missing = [x for x in expected_lines if x not in lines]
            assert not missing, f"{path.name}: missing PDF labels {missing}; got {lines}"
        else:
            assert sorted(lines) == sorted(expected_lines), (
                f"{path.name}: unexpected PDF text. expected={expected_lines} got={lines}"
            )
    print(f"  PDF text OK: {path.name} ({len(lines)} lines)")


def verify(out_dir: Path, project_id: str, samples: list[str]) -> None:
    assert len(samples) == 2
    first, second = samples
    print(f"VERIFY out={out_dir} project={project_id} samples={samples}", flush=True)
    # ---- 01 triptych
    tdir = out_dir / "01_wholebrain_3D_triptych"
    legend_only = ["Isocortex (ISO)", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB", "Other (fiber tracts + VS)"]
    for sample in samples:
        png = tdir / f"{project_id}_{sample}_wholebrain_3D_triptych.png"
        pdf = png.with_suffix(".pdf")
        arr = _open_rgb(png)
        assert arr.shape[:2] == (2000, 4800), f"triptych wrong size: {png.name} {arr.shape[:2]}"
        assert int(arr.max()) > 100 and int((arr.max(axis=2) > 8).mean() * 100) > 5, f"triptych appears empty: {png.name}"
        # no title area: top 20 rows should be pure black
        assert int(arr[:20].max()) == 0, f"triptych has non-black pixels in top margin: {png.name}"
        _check_pdf(pdf, legend_only)
        print(f"  triptych OK: {png.name} {arr.shape[1]}x{arr.shape[0]}")
    # ---- 02 bregma
    bdir = out_dir / "02_bregma_heatmaps_10positions"
    main_png = bdir / f"{project_id}_cfos_local_density_bregma_slices_with_difference_3columns_noscale.png"
    scales_png = bdir / f"{project_id}_bregma_color_scales.png"
    m = _open_rgb(main_png)
    assert m.shape[:2] == (5450, 2550), f"bregma main wrong size: {m.shape[:2]}"
    assert int(m[:, 2450:].max()) == 0, "bregma main figure has non-black pixels in right margin (colorbar leaked into main figure?)"
    assert int(m[:15].max()) == 0 and int(m[-20:].max()) == 0, "bregma main top/bottom margin is not black"
    assert m.max() > 100, "bregma main appears empty"
    sc = _open_rgb(scales_png)
    assert sc.shape[:2] == (600, 2100), f"color scales wrong size: {sc.shape[:2]}"
    assert int(sc[:10].max()) == 0 and int(sc[-10:].max()) == 0, "color scales top/bottom margins not black"
    assert int(((sc.max(axis=2) > 8)).mean() * 100) > 0.5, "color scales image appears empty"
    # two independent bars must have both cyan and red pixels on the difference bar
    sat = sc.astype(np.int16)
    r, g, b = sat[..., 0], sat[..., 1], sat[..., 2]
    red = (r > 100) & (r > 1.5 * g) & (r > 1.5 * b)
    cyan = ((b - r) > 25) & (g > r + 15)
    assert red.any() and cyan.any(), "color scales missing red or cyan pixels"
    # main-figure labels: Bregma + two names + difference + ten mm values. fitz optional.
    ml = _pdf_text_lines(main_png.with_suffix(".pdf"))
    if ml is not None:
        assert any("Bregma" == x for x in ml), "bregma main missing Bregma axis label"
        assert first in ml and second in ml, "bregma main missing sample column label"
        assert any(x.endswith(" mm") for x in ml) and sum(1 for x in ml if x.endswith(" mm")) == 10
        assert not any(k in " ".join(ml) for k in ["Local c-Fos density", "percentage points", "|Δ|", "colour shown"]), (
            "bregma main figure still contains scale/colorbar text"
        )
    _check_pdf(scales_png.with_suffix(".pdf"), None, allow_extra=True)
    slices_first = bdir / "slices" / first
    slices_second = bdir / "slices" / second
    diff_dir = bdir / "slices" / f"difference_{second}_minus_{first}"
    assert len(list(slices_first.glob("*.png"))) == 10, f"expected 10 first-sample slices in {slices_first}"
    assert len(list(slices_second.glob("*.png"))) == 10, f"expected 10 second-sample slices in {slices_second}"
    assert len(list(diff_dir.glob("*.png"))) == 10, f"expected 10 difference slices in {diff_dir}"
    meta = json.loads((bdir / "figure_metadata.json").read_text(encoding="utf-8"))
    assert meta["figure_pixels"] == [2550, 5450] and meta["main_figure_contains_colorbars"] is False
    assert meta["difference_column"]["display_threshold_abs_percentage_points"] == 0.2
    assert meta["difference_column"]["vmin_percentage_points"] == -0.4
    assert meta["difference_column"]["vmax_percentage_points"] == 0.4
    assert meta["columns_left_to_right"][0] == first and meta["columns_left_to_right"][1] == second
    diff_stats = bdir / "source_data" / f"difference_{second}_minus_{first}_stats.json"
    assert diff_stats.is_file(), f"missing difference stats {diff_stats}"
    print(f"  bregma OK: main {m.shape[1]}x{m.shape[0]}, scales {sc.shape[1]}x{sc.shape[0]}, 30 slices")
    # ---- 03 matrix
    mdir = out_dir / "03_region_3D_heatmap_matrix"
    matrix_png = mdir / f"{project_id}_3D_region_heatmap_matrix_2x11.png"
    mat = _open_rgb(matrix_png)
    assert mat.shape[:2] == (780, 5550), f"region matrix wrong size: {mat.shape[:2]}"
    expected = REGION_LABELS + samples + ["0.0", "0.3", "0.6", "0.9", "1.2", "1.5", "Local c-Fos density (% of local tissue volume)"]
    _check_pdf(matrix_png.with_suffix(".pdf"), expected)
    # 22 cells non-empty: geometry from compose_cfos_region_heatmap_matrix.py
    left0, panel_w, gap, top0, row_gap = 220, 430, 14, 62, 12
    panel_h = panel_w * 1350.0 / 1800.0
    for row in range(2):
        for col in range(11):
            x0 = left0 + col * (panel_w + gap)
            y0 = top0 + row * (panel_h + row_gap)
            cell = mat[int(round(y0)):int(round(y0 + panel_h)), int(x0):int(x0 + panel_w)]
            assert int((cell.max(axis=2) > 8).sum()) > 100, f"empty matrix cell row={row} col={col}"
    assert (mdir / "region_heatmap_density_summary.xlsx").is_file(), "missing region density summary xlsx"
    print(f"  matrix OK: {mat.shape[1]}x{mat.shape[0]}, 22 non-empty cells; summary xlsx present")
    print("ALL CHECKS PASSED")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--project-id", required=True)
    p.add_argument("--samples", required=True, help="comma list in first,second order")
    a = p.parse_args()
    verify(Path(a.out_dir).expanduser().resolve(), a.project_id, [x.strip() for x in a.samples.split(",") if x.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
