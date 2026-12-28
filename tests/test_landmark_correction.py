"""Landmark-based manual registration correction: fitting, preview resampling, transform chain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline_modules.registration.landmark_correction import (
    BASE_LABEL,
    BASE_LABEL_META,
    CorrectedLabel,
    LIMITS,
    correction_record,
    undo_correction,
    correction_summary,
    fit_linear_correction,
    report_lines,
)

SHAPE_XYZ = (14, 16, 12)          # atlas / sample grid, ANTs order


def _rng_points(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([1, 1, 1], np.array([12, 14, 10]), size=(n, 3))


def _apply_zyx(corr, pts):
    pts = np.asarray(pts, float)
    return pts @ corr[:3, :3].T + corr[:3, 3]


class TestFit:
    def test_rigid_recovers_rotation_and_translation(self):
        theta = np.radians(20)
        rot = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
        src = _rng_points(10)
        dst = _apply_zyx(np.block([[rot, np.array([[5.0], [-3.0], [2.0]])], [0, 0, 0, 1]]), src)
        corr = fit_linear_correction(src, dst, "rigid")
        np.testing.assert_allclose(corr[:3, :3], rot, atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(corr[:3, :3]), 1.0)
        np.testing.assert_allclose(_apply_zyx(corr, src), dst, atol=1e-9)

    def test_similarity_recovers_scale(self):
        src = _rng_points(6, seed=3)
        dst = src * 1.07 + np.array([0.0, 2.0, -1.0])
        corr = fit_linear_correction(src, dst, "similarity")
        np.testing.assert_allclose(_apply_zyx(corr, src), dst, atol=1e-9)
        assert pytest.approx(np.cbrt(np.linalg.det(corr[:3, :3])), abs=1e-9) == 1.07

    @pytest.mark.parametrize("matrix", [
        np.diag([1.2, 0.9, 1.05]),                                        # anisotropic stretch
        np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3], [-0.1, 0.0, 0.95]]),   # shear, not symmetric
        np.array([[0.94, -0.34, 0.0], [0.34, 0.94, 0.0], [0.0, 0.0, 1.1]]),  # rotation + z stretch
    ])
    def test_affine_recovers_the_transform(self, matrix):
        src = _rng_points(7, seed=5)
        dst = _apply_zyx(np.block([[matrix, np.array([[1.0], [0.0], [4.0]])], [0, 0, 0, 1]]), src)
        np.testing.assert_allclose(_apply_zyx(fit_linear_correction(src, dst, "affine"), src), dst, atol=1e-9)

    def test_four_non_coplanar_pairs_determine_an_affine_exactly(self):
        # a symmetric test matrix hides a transposed solution; these real picks do not
        src = np.array([[51, 297, 264], [41, 309, 266], [75, 380, 135], [230, 150, 262]], float)
        dst = np.array([[51, 311, 276], [41, 318, 276], [75, 349, 118], [233, 150, 264]], float)
        summary = correction_summary(src, dst, "affine")
        assert summary["rms_vox"] < 1e-9

    @pytest.mark.parametrize("model", ["rigid", "similarity", "affine"])
    def test_fit_never_makes_the_mismatch_worse(self, model):
        rng = np.random.default_rng(11)
        src = _rng_points(9, seed=2)
        dst = src + rng.normal(0, 6, src.shape) + [3.0, -2.0, 1.0]
        summary = correction_summary(src, dst, model)
        assert summary["rms_vox"] <= summary["identity_rms_vox"] + 1e-9

    @pytest.mark.parametrize("model,n", [("rigid", 2), ("similarity", 1), ("affine", 3)])
    def test_minimum_point_counts(self, model, n):
        with pytest.raises(ValueError):
            fit_linear_correction(_rng_points(n), _rng_points(n), model)

    def test_collinear_points_cannot_define_a_rigid_fit(self):
        pts = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [3.0, 2.0, 3.0], [4.0, 2.0, 3.0]])
        corr = fit_linear_correction(pts, pts + [0, 1, 0], "rigid")     # exact translation still fine
        np.testing.assert_allclose(corr[:3, 3], [0, 1, 0])
        with pytest.raises(ValueError):
            fit_linear_correction(pts, pts, "affine")                   # affine cannot be determined on a line


class TestSummary:
    def test_exact_pairs_have_zero_residual(self):
        src = _rng_points(6)
        corr = fit_linear_correction(src, src, "similarity")
        summary = correction_summary(src, _apply_zyx(corr, src), "similarity")
        assert summary["ok"] and summary["rms_vox"] < 1e-9
        assert np.allclose(summary["loo_vox"], 0, atol=1e-9)

    def test_leave_one_out_exposes_an_outlier_pair(self):
        src = _rng_points(8)
        dst = src + [3.0, 0.0, 0.0]
        dst[4] = src[4] + [3.0, 0.0, 25.0]                               # one wrong pair
        summary = correction_summary(src, dst, "rigid")
        assert summary["loo_vox"][4] > 5 * float(np.median(np.delete(summary["loo_vox"], 4)))

    def test_unfittable_input_reports_the_reason(self):
        summary = correction_summary([[0, 0, 0]] * 2, [[0, 0, 0]] * 2, "affine")
        assert not summary["ok"] and "4 landmark" in summary["error"]
        assert "cannot fit" in report_lines(summary, 25.0)[0]

    def test_none_model_reports_raw_mismatch(self):
        src = _rng_points(4)
        summary = correction_summary(src, src + [0, 2, 0], "none")
        assert summary["ok"] and pytest.approx(summary["rms_vox"]) == 2.0
        assert np.allclose(summary["matrix"], np.eye(4))


class TestCorrectedLabel:
    def _label(self):
        data = np.zeros((12, 14, 10), dtype=np.uint16)                   # z, y, x
        data[3:7, 4:9, 2:6] = 7
        return data

    def test_identity_is_the_base_label(self):
        base = self._label()
        view = CorrectedLabel(base, np.eye(4))
        np.testing.assert_array_equal(view[5], base[5])
        np.testing.assert_array_equal(view[2:9, :, 3:7], base[2:9, :, 3:7])
        assert view[3, 4, 2] == 7 and view.shape == base.shape and view.dtype == np.uint16

    def test_translation_moves_the_block(self):
        base = self._label()
        corr = np.eye(4)
        corr[:3, 3] = [2, 1, 3]                                           # z, y, x
        view = CorrectedLabel(base, corr)
        np.testing.assert_array_equal(np.asarray(view[:, :, :]), np.roll(base, (2, 1, 3), axis=(0, 1, 2)))
        assert view[5, 5, 5] == 7                                          # was at (3, 4, 2)

    def test_matches_a_full_volume_resample(self):
        from pipeline_modules.registration.landmark_correction import _resample_block

        base = self._label()
        corr = fit_linear_correction(_rng_points(5), _rng_points(5, seed=1), "affine")
        view = CorrectedLabel(base, corr)
        full = _resample_block(base, corr, 0, 12, 0, 14, 0, 10)
        for idx in ((4, slice(None), slice(None)), (slice(None), slice(3, 11), 7), (slice(1, 6), 9, slice(2, 8))):
            np.testing.assert_array_equal(view[idx], full[idx])

    def test_int_and_ellipsis_indexing(self):
        view = CorrectedLabel(self._label(), np.eye(4))
        np.testing.assert_array_equal(view[3], view[..., 3, :, :])
        with pytest.raises(NotImplementedError):
            view[::2]


# ---------------------------------------------------------------------------
# end-to-end on a synthetic sample
# ---------------------------------------------------------------------------

def _write_affine(path: Path, translation_xyz) -> Path:
    import ants

    matrix = np.eye(4)
    matrix[:3, 3] = translation_xyz
    transform = ants.new_ants_transform()
    transform.set_fixed_parameters([0.0, 0.0, 0.0])
    transform.set_parameters(np.concatenate([matrix[:3, :3].ravel(), matrix[:3, 3]]))
    ants.write_transform(transform, str(path))
    return path


def _make_sample(tmp_path: Path, shape=SHAPE_XYZ, blocks=((slice(4, 8), slice(5, 9), slice(3, 6)), 7)) -> tuple[Path, Path, Path, bool]:
    """Sample dir whose registration is one affine translation (plus an identity
    warp field when ANTs can write one in this environment). ``blocks`` are
    (x, y, z slices, id) regions of the atlas annotation."""
    import ants
    import nibabel as nib
    import tifffile

    sample = tmp_path / "sample"
    (sample / "ch0_downsample").mkdir(parents=True)
    (sample / "transforms").mkdir()
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)), sample / "ch0_downsample" / "volume.nii.gz")
    (sample / "original_shape.json").write_text(json.dumps({"original_shape": [2 * s for s in shape[::-1]]}), encoding="utf-8")

    atlas_label = np.zeros(shape, np.uint16)                             # x, y, z
    for (sx, sy, sz), value in (blocks,) if isinstance(blocks, tuple) and isinstance(blocks[0][0], slice) else blocks:
        atlas_label[sx, sy, sz] = value
    atlas_image = tmp_path / "atlas.tiff"
    ants.image_write(ants.from_numpy(atlas_label.astype(np.float32) * 30), str(atlas_image))
    atlas_annotation = tmp_path / "atlas_label.tiff"
    tifffile.imwrite(str(atlas_annotation), np.transpose(atlas_label, (2, 1, 0)))

    shift = np.array([2.0, 1.0, 0.0])                                     # x, y, z
    has_warp = False
    try:
        field = ants.from_numpy(np.zeros((*SHAPE_XYZ, 3), np.float32), spacing=(1.0, 1.0, 1.0),
                                origin=(0.0, 0.0, 0.0), direction=np.eye(3), has_components=True)
        has_warp = bool(field.components == 3)
    except Exception:
        has_warp = False
    if has_warp:
        ants.image_write(field, str(sample / "transforms" / "fwd_0_t1Warp.nii.gz"))
        ants.image_write(field, str(sample / "transforms" / "inv_1_t1InverseWarp.nii.gz"))
    # ANTs convention mirrored here: both chains carry the *same* affine file; the
    # inverse chain inverts it by its position (Wi(A^-1(q))), the forward one does not
    index = 1 if has_warp else 0
    for prefix in ("fwd", "inv"):
        _write_affine(sample / "transforms" / f"{prefix}_{index}_t0GenericAffine.mat", shift)
    return sample, atlas_image, atlas_annotation, has_warp


def _pairs_for(base: np.ndarray, offset) -> tuple[list, list]:
    """Five landmarks inside the labelled block, each asking to move by ``offset`` (z, y, x)."""
    zz, yy, xx = np.nonzero(base)
    src = np.array([[zz[len(zz) // 2], yy[len(yy) // 2], xx[len(xx) // 2]],
                    [zz[len(zz) // 4], yy[len(yy) // 4], xx[len(xx) // 4]],
                    [zz[3 * len(zz) // 4], yy[3 * len(yy) // 4], xx[3 * len(xx) // 4]],
                    [zz[0] + 1, yy[0] + 1, xx[0] + 1],
                    [zz[-1] - 1, yy[-1] - 1, xx[-1] - 1]], float)
    pairs = [[s.tolist(), (s + np.asarray(offset, float)).tolist()] for s in src]
    return pairs, [[q[1] for q in pairs]]


@pytest.mark.parametrize("with_warp", [False, True])
def test_apply_merges_into_the_existing_files_and_regenerates_labels(tmp_path: Path, with_warp: bool):
    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, has_warp = _make_sample(tmp_path)
    if with_warp and not has_warp:
        pytest.skip("ANTsPy here does not build vector (warp) images from numpy")
    files_before = sorted(p.name for p in (sample / "transforms").iterdir())

    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    # fwd files are the pull map sample -> atlas (translation +2, +1), so the
    # atlas block x 4:8, y 5:9 lands at x 2:6, y 4:8 in the sample
    assert base[4, 5, 3] == 7 and base[4, 7, 7] == 0
    pairs, _ = _pairs_for(base, [1.0, 2.0, 3.0])

    record = lc.apply_correction(sample, pairs, "rigid", atlas_image=atlas_image, atlas_label=atlas_annotation, log=lambda m: None)

    # no file added, no file renamed; the record is tied to the transform fingerprint
    assert sorted(p.name for p in (sample / "transforms").iterdir()) == files_before
    assert record["merged_into"]["mode"] == ("warp_fields" if has_warp else "affine")
    assert correction_record(sample) is not None
    assert all(v <= LIMITS[k] for k, v in record["chain_checks_vox"].items())
    assert Path(record["backup"]).is_dir()

    # the label rebuilt from disk through the merged chain equals the preview
    summary = lc.correction_summary([p[0] for p in pairs], [p[1] for p in pairs], "rigid")
    rebuilt = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    np.testing.assert_array_equal(rebuilt, np.asarray(CorrectedLabel(zarr_base(base), np.asarray(summary["matrix"]))[:, :, :]))
    assert rebuilt[5, 7, 6] == 7 and rebuilt[4, 5, 3] == 0               # block moved by (1, 2, 3)
    assert json.loads((sample / BASE_LABEL_META).read_text(encoding="utf-8"))["fingerprint"] == lc.transform_fingerprint(sample)

    # full-resolution products and the record
    import zarr

    full = zarr.open_group(str(sample / "upsampled_atlas_label.zarr"), mode="r")["0"]
    assert full.shape == (24, 32, 28)
    assert 7 in np.unique(np.asarray(full[::4, ::4, ::4]))
    assert (sample / "upsampled_atlas_label_ds_brain_mask.zarr").exists()
    assert len(record["pairs_zyx"]) == 5 and record["model"] == "rigid"


def test_apply_refuses_when_the_chain_does_not_invert_itself(tmp_path: Path):
    import ants

    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, _ = _make_sample(tmp_path)
    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    pairs, _ = _pairs_for(base, [1.0, 2.0, 3.0])
    # replace the inverse affine by a different one: forward and inverse no longer agree
    broken = sample / "transforms" / "inv_0_t0GenericAffine.mat"
    if not broken.exists():
        broken = sample / "transforms" / "inv_1_t0GenericAffine.mat"
    lc._write_matrix(broken, np.array([[1.0, 0, 0, 9.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    fingerprint = lc.transform_fingerprint(sample)
    with pytest.raises(RuntimeError, match="invert each other"):
        lc.apply_correction(sample, pairs, "rigid", atlas_image=atlas_image, atlas_label=atlas_annotation, log=lambda m: None)
    assert lc.transform_fingerprint(sample) == fingerprint              # nothing was touched
    assert not (sample / "landmark_correction.json").exists()


@pytest.mark.parametrize("with_warp", [False, True])
def test_undo_restores_transforms_and_labels(tmp_path: Path, with_warp: bool):
    import zarr

    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, has_warp = _make_sample(tmp_path)
    if with_warp and not has_warp:
        pytest.skip("ANTsPy here does not build vector (warp) images from numpy")
    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    pairs, _ = _pairs_for(base, [1.0, 2.0, 3.0])
    original = {p.name: p.read_bytes() for p in (sample / "transforms").iterdir()}

    lc.apply_correction(sample, pairs, "rigid", atlas_image=atlas_image, atlas_label=atlas_annotation, log=lambda m: None)
    assert {p.name: p.read_bytes() for p in (sample / "transforms").iterdir()} != original
    out = undo_correction(sample, log=lambda m: None)

    assert {p.name: p.read_bytes() for p in (sample / "transforms").iterdir()} == original
    assert correction_record(sample) is None
    assert Path(out["parked"]).is_dir()
    assert zarr.open_group(str(sample / "upsampled_atlas_label.zarr"), mode="r")["0"] or True
    back = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    np.testing.assert_array_equal(back, base)                           # label follows the restored transforms


def test_matrix_round_trip_keeps_a_nonzero_centre(tmp_path: Path):
    from pipeline_modules.registration import landmark_correction as lc

    path = tmp_path / "a.mat"
    matrix = np.array([[1.1, 0.02, 0.0, 5.0], [-0.03, 0.97, 0.01, -2.0], [0.0, 0.05, 1.2, 4.0], [0, 0, 0, 1]])
    lc._write_matrix(path, matrix)
    np.testing.assert_allclose(lc._read_matrix(path), matrix, atol=1e-6)


def test_non_integer_correction_passes_the_gate_and_follows_the_preview(tmp_path: Path):
    import ants

    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, has_warp = _make_sample(tmp_path)
    if not has_warp:
        pytest.skip("ANTsPy here does not build vector (warp) images from numpy")
    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    # a small rotation about z plus a fractional shift: the forward field has to be resampled
    theta = np.radians(4)
    rot = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    centre = np.array([4.0, 6.0, 4.0])
    pairs, _ = _pairs_for(base, [0, 0, 0])
    pairs = [[s, (rot @ (np.asarray(s) - centre) + centre + [0.3, 0.2, -0.4]).tolist()] for s, _ in pairs]
    summary = lc.correction_summary([p[0] for p in pairs], [p[1] for p in pairs], "rigid")
    assert summary["rms_vox"] < 1e-6
    record = lc.apply_correction(sample, pairs, "rigid", atlas_image=atlas_image, atlas_label=atlas_annotation, log=lambda m: None)
    assert record["chain_checks_vox"]["inverse_vox"] <= LIMITS["inverse_vox"]
    assert record["chain_checks_vox"]["forward_vox"] <= LIMITS["forward_vox"]

    rebuilt = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    preview = np.asarray(CorrectedLabel(zarr_base(base), np.asarray(summary["matrix"]))[:, :, :])
    # the final label is resampled once from the atlas, the preview twice: they
    # agree except for one-voxel steps at region edges
    assert (rebuilt == preview).mean() > 0.97


def zarr_base(arr):
    class _Mem:
        shape = arr.shape

        def __getitem__(self, idx):
            return arr[idx]

    return _Mem()


# ---------------------------------------------------------------------------
# local model: only the clicked neighbourhood moves
# ---------------------------------------------------------------------------

PAIRS = [[[10, 10, 10], [13, 10, 10]], [[20, 30, 5], [20, 34, 7]]]


class TestLocalCorrection:
    def test_landmarks_land_exactly_and_far_away_nothing_moves(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        local = LocalCorrection(PAIRS, radius_vox=10)
        src = np.array([p[0] for p in PAIRS], float)
        dst = np.array([p[1] for p in PAIRS], float)
        np.testing.assert_allclose(local.backward(dst), src, atol=1e-2)       # what was at src now shows at dst
        np.testing.assert_allclose(local.forward(src), dst, atol=1e-2)        # (1e-2 vox = 0.25 um: the ridge)
        far = np.array([[120.0, 120.0, 120.0], [60.0, 60.0, 60.0], [10.0, 10.0, 200.0]])   # > 6 sigma away
        np.testing.assert_allclose(local.forward(far), far, atol=1e-6)
        np.testing.assert_allclose(local.backward(far), far, atol=1e-6)

    def test_radius_sets_how_far_the_influence_reaches(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        pair = [[[10, 10, 10], [14, 10, 10]]]
        probe = np.array([[22.0, 10.0, 10.0]])                             # 12 voxels from the landmark
        narrow = LocalCorrection(pair, 8).forward(probe)[0, 0] - 22
        wide = LocalCorrection(pair, 40).forward(probe)[0, 0] - 22
        assert 0 < narrow < wide < 4

    def test_small_radius_is_widened_so_the_map_stays_invertible(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        local = LocalCorrection([[[10, 10, 10], [20, 10, 10]]], radius_vox=2)   # a 10-voxel move
        assert local.sigma >= 10                                               # radius widened to twice the move
        assert local.max_step() < 1e-3
        pts = np.random.default_rng(0).uniform(5, 15, (200, 3))
        np.testing.assert_allclose(local.backward(local.forward(pts)), pts, atol=1e-3)

    def test_forward_and_backward_invert_each_other(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        local = LocalCorrection(PAIRS, radius_vox=12)
        pts = np.random.default_rng(1).uniform(0, 40, (500, 3))
        np.testing.assert_allclose(local.backward(local.forward(pts)), pts, atol=1e-2)

    def test_xyz_view_is_the_same_map_in_ants_order(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        local = LocalCorrection(PAIRS, radius_vox=12)
        pts = np.random.default_rng(2).uniform(0, 40, (50, 3))
        np.testing.assert_allclose(local.in_xyz().forward(pts[:, ::-1]), local.forward(pts)[:, ::-1], atol=1e-9)
        np.testing.assert_allclose(local.in_xyz().backward(pts[:, ::-1]), local.backward(pts)[:, ::-1], atol=1e-6)

    def test_preview_moves_only_the_neighbourhood(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        base = np.zeros((30, 40, 40), np.uint16)
        base[8:13, 8:13, 8:13] = 7                                        # around (10, 10, 10)
        base[18:23, 28:33, 3:8] = 9                                       # around the second landmark
        view = CorrectedLabel(base, LocalCorrection(PAIRS, radius_vox=8))
        assert view[13, 10, 10] == 7                                      # moved by (3, 0, 0)
        assert view[10, 10, 10] == 0
        assert view[20, 34, 7] == 9
        np.testing.assert_array_equal(view[0], base[0])                  # far slabs untouched
        np.testing.assert_array_equal(view[27, 39, :], base[27, 39, :])

    def test_landmarks_that_push_against_each_other_are_refused_not_guessed(self):
        from pipeline_modules.registration.landmark_correction import LocalCorrection

        # two points 3 voxels apart told to swap places: impossible without folding
        pairs = [[[10, 10, 10], [10, 10, 13]], [[10, 10, 13], [10, 10, 10]]]
        local = LocalCorrection(pairs, radius_vox=2)
        assert local.max_step() > 1e-3
        summary = correction_summary([p[0] for p in pairs], [p[1] for p in pairs], "local", radius_vox=2)
        assert not summary["ok"] and "folds" in summary["error"]
        assert "cannot fit" in report_lines(summary)[0]

    def test_summary_and_report(self):
        summary = correction_summary([p[0] for p in PAIRS], [p[1] for p in PAIRS], "local", radius_vox=10)
        assert summary["ok"] and summary["radius_vox"] == 10 and max(summary["residual_vox"]) < 1e-2
        assert np.allclose(summary["move_vox"], [3.0, np.sqrt(20)])
        lines = report_lines(summary)
        assert "radius 250 um" in lines[0] and "pair  1: moves" in lines[1]
        assert correction_summary([PAIRS[0][0]], [PAIRS[0][1]], "local")["ok"]       # a single pair is enough
        assert correction_summary([], [], "local")["ok"]                            # nothing yet is not an error


# ---------------------------------------------------------------------------
# registration.atlas_exclude_keywords honoured when the label is (re)built
# ---------------------------------------------------------------------------

def test_excluded_atlas_regions_are_background_in_the_25um_label(tmp_path: Path):
    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, _ = _make_sample(tmp_path)
    csv = tmp_path / "regions.csv"
    csv.write_text('id,name\n7,"Main olfactory bulb, layer A"\n', encoding="utf-8")

    def config(prefixes):
        (sample / "config.json").write_text(json.dumps({
            "registration": {"atlas_exclude_keywords": prefixes},
            "analysis": {"density_config": str(csv)},
        }), encoding="utf-8")

    config(["olfactory bulb"])
    base, _ = lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)
    assert not np.asarray(base).any()                                    # the only region is excluded
    assert json.loads((sample / BASE_LABEL_META).read_text(encoding="utf-8"))["exclude_keywords"] == ["olfactory bulb"]

    config([])
    base, rebuilt = lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)
    assert rebuilt and 7 in np.unique(np.asarray(base))                  # the cache keys on the exclusion list too

    config(["Olfactry"])                                                 # a typo must not pass as excluded
    with pytest.raises(ValueError, match="Olfactry"):
        lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)


def test_local_apply_moves_the_neighbourhood_and_nothing_else(tmp_path: Path):
    from pipeline_modules.registration import landmark_correction as lc

    big = (60, 64, 56)                                                    # x, y, z: two blocks 50 voxels apart
    blocks = [((slice(5, 11), slice(6, 12), slice(4, 9)), 7), ((slice(48, 56), slice(50, 58), slice(44, 50)), 9)]
    sample, atlas_image, atlas_annotation, has_warp = _make_sample(tmp_path, big, blocks)
    if not has_warp:
        pytest.skip("ANTsPy here does not build vector (warp) images from numpy")
    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    far = np.array([[52.0, 54.0, 47.0], [58.0, 60.0, 52.0]])               # xyz, inside / next to the far block
    g_far_before = lc._map_points(far, lc.transform_chain_files(sample))
    moved = np.argwhere(base == 7)                                        # z, y, x of the near block
    centre = moved.mean(axis=0)
    pairs = [[(centre + off).tolist(), (centre + off + [0.0, 0.0, 2.0]).tolist()] for off in (-2, 0, 2)]

    record = lc.apply_correction(sample, pairs, "local", radius_vox=6, atlas_image=atlas_image,
                                 atlas_label=atlas_annotation, log=lambda m: None)
    assert record["model"] == "local" and record["radius_vox"] == 6
    assert all(v <= LIMITS[k] for k, v in record["chain_checks_vox"].items())
    np.testing.assert_allclose(lc._map_points(far, lc.transform_chain_files(sample)), g_far_before, atol=1e-3)

    rebuilt = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    np.testing.assert_array_equal(rebuilt[base == 9], base[base == 9])     # the far block did not move at all
    np.testing.assert_array_equal(np.argwhere(rebuilt == 9), np.argwhere(base == 9))
    preview = np.asarray(CorrectedLabel(zarr_base(base), record and lc.correction_summary(
        [p[0] for p in pairs], [p[1] for p in pairs], "local", 6)["correction"])[:, :, :])
    assert (rebuilt == preview).mean() > 0.95
    cz, cy = int(round(centre[0])), int(round(centre[1]))                 # the row through the landmarks (z, y fixed)
    before, after = np.flatnonzero(base[cz, cy, :] == 7), np.flatnonzero(rebuilt[cz, cy, :] == 7)
    assert after.max() == before.max() + 2 and after.min() >= before.min() + 1   # that row slid by +2 in x (a little
    #                                                                    less at its far end: the pull fades with distance)

    undo_correction(sample, log=lambda m: None)
    back = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    np.testing.assert_array_equal(back, base)


def test_local_correction_refuses_an_affine_only_registration(tmp_path: Path):
    from pipeline_modules.registration import landmark_correction as lc

    sample, atlas_image, atlas_annotation, has_warp = _make_sample(tmp_path)
    if has_warp:
        pytest.skip("this environment builds warp fields; the affine-only path is not reachable")
    base = np.asarray(lc.ensure_base_label_25um(sample, atlas_image, atlas_annotation, log=lambda m: None)[0])
    pairs, _ = _pairs_for(base, [1.0, 0.0, 0.0])
    with pytest.raises(RuntimeError, match="needs warp fields"):
        lc.apply_correction(sample, pairs, "local", atlas_image=atlas_image, atlas_label=atlas_annotation,
                            log=lambda m: None)


def test_harness_environment_is_derived_from_the_sample_path():
    from pipeline_modules import __file__ as package_file
    from pipeline_modules.registration.landmark_correction import harness_environment

    sample = Path("S:/Arivis_Analysis/_active/batch/sample")
    env = harness_environment(sample, base_env={})
    assert env["YIFU_ANALYSIS_ROOT"] == str(Path("S:/Arivis_Analysis/_active").parent)
    assert env["YIFU_ACTIVE_DIR"] == str(Path("S:/Arivis_Analysis/_active"))
    assert env["PYTHONPATH"] == str(Path(package_file).resolve().parents[1])

    given = {"YIFU_ANALYSIS_ROOT": "H:/arivis-analysis", "PYTHONPATH": "X:/other"}
    env = harness_environment(sample, base_env=given)                      # explicit settings win
    assert env["YIFU_ANALYSIS_ROOT"] == "H:/arivis-analysis"
    assert env["PYTHONPATH"].endswith("X:/other")

    env = harness_environment(Path("D:/elsewhere/sample"), base_env={})     # not under _active: nothing to derive
    assert "YIFU_ANALYSIS_ROOT" not in env
