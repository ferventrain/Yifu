"""Tests for the registration module's agent-native layer.

Covers:
- Pydantic config models (RegistrationCfg, AnalysisCfg)
- layout_for_sample helper
- export_json_schema / load_capability_manifest
- Smoke test for merge_atlas_regions helpers (load_region_tree, build_nearest_ancestor_mapping)
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Config models
# ---------------------------------------------------------------------------


class TestRegistrationCfg:
    def test_defaults(self):
        from pipeline_modules.registration.config import RegistrationCfg

        cfg = RegistrationCfg()
        assert cfg.method == "ants"
        assert cfg.mode == "atlas2image"
        assert cfg.transform_type == "SyNRA"
        assert cfg.allow_reflection is False
        assert cfg.save_registered_image is False
        assert cfg.save_upsampled_label is True
        assert cfg.save_upsampled_label_zarr is True
        assert cfg.save_upsampled_label_hemisphere_zarr is False
        assert cfg.flip_atlas == [False, False, False]
        assert cfg.auto_orient is True
        assert cfg.orientation_confidence_min == 0.02
        assert cfg.upsample_method == "nearest"
        assert cfg.chunk_size == 50
        # Brain masking is strictly opt-in; no halo mode exists anymore.
        assert cfg.brain_mask_source == "none"
        assert cfg.brain_mask_erode == 1
        assert cfg.brain_mask_force_recompute is False
        assert cfg.brain_mask_model_path == ""

    def test_brain_mask_source_is_explicit_and_legacy_halo_is_inert(self):
        from pipeline_modules.registration.config import RegistrationCfg

        assert RegistrationCfg(brain_mask_source="dl_fusion3").brain_mask_source == "dl_fusion3"
        legacy = RegistrationCfg(brain_mask_source=" HALO ", halo_mask=True)
        assert legacy.brain_mask_source == "none"
        assert not hasattr(legacy, "halo_mask")
        assert RegistrationCfg(brain_mask_source="").brain_mask_source == "none"

    def test_from_dict(self):
        from pipeline_modules.registration.config import RegistrationCfg

        d = {
            "method": "ants",
            "mode": "image2atlas",
            "atlas_path": "/data/atlas.tiff",
            "annotation_path": "/data/label.tiff",
            "transform_type": "Affine",
            "allow_reflection": False,
            "save_registered_image": True,
            "save_transforms": True,
            "save_upsampled_label": False,
            "save_upsampled_label_zarr": True,
            "upsample_method": "linear",
            "chunk_size": 100,
        }
        cfg = RegistrationCfg(**d)
        assert cfg.mode == "image2atlas"
        assert cfg.save_transforms is True
        assert cfg.save_upsampled_label is False
        assert cfg.save_upsampled_label_zarr is True
        assert cfg.chunk_size == 100

    def test_invalid_mode(self):
        from pipeline_modules.registration.config import RegistrationCfg

        with pytest.raises(ValueError, match="mode must be"):
            RegistrationCfg(mode="invalid")

    def test_invalid_transform(self):
        from pipeline_modules.registration.config import RegistrationCfg

        with pytest.raises(ValueError, match="transform_type must be"):
            RegistrationCfg(transform_type="BSpline")

    def test_invalid_flip_atlas_length(self):
        from pipeline_modules.registration.config import RegistrationCfg

        with pytest.raises(ValueError, match="flip_atlas must have 3 entries"):
            RegistrationCfg(flip_atlas=[False, True])

    def test_frozen(self):
        from pipeline_modules.registration.config import RegistrationCfg

        cfg = RegistrationCfg()
        with pytest.raises(Exception):
            cfg.method = "something_else"  # type: ignore[misc]


class TestAnalysisCfg:
    def test_defaults(self):
        from pipeline_modules.registration.config import AnalysisCfg

        cfg = AnalysisCfg()
        assert cfg.foreground_mode == "equal"
        assert cfg.foreground_label == 1
        assert cfg.min_voxels == 10
        assert cfg.pass1_workers == 1
        assert cfg.block_size is None
        assert cfg.resolution_xyz == (1.0, 1.0, 1.0)
        assert cfg.use_hemisphere_label is False

    def test_resolution_from_string(self):
        from pipeline_modules.registration.config import AnalysisCfg

        cfg = AnalysisCfg(resolution_xyz="1.8,1.8,2.0")
        assert cfg.resolution_xyz == (1.8, 1.8, 2.0)

    def test_block_size_from_string(self):
        from pipeline_modules.registration.config import AnalysisCfg

        cfg = AnalysisCfg(block_size="64,128,128")
        assert cfg.block_size == (64, 128, 128)

    def test_block_size_none_string(self):
        from pipeline_modules.registration.config import AnalysisCfg

        cfg = AnalysisCfg(block_size="")
        assert cfg.block_size is None

    def test_invalid_foreground_mode(self):
        from pipeline_modules.registration.config import AnalysisCfg

        with pytest.raises(ValueError, match="foreground_mode must be"):
            AnalysisCfg(foreground_mode="threshold")


# ---------------------------------------------------------------------------
# layout_for_sample
# ---------------------------------------------------------------------------


class TestLayoutForSample:
    def test_returns_layout(self, tmp_path):
        from pipeline_modules.registration.config import layout_for_sample

        sample = tmp_path / "mouse01"
        sample.mkdir()
        layout = layout_for_sample(str(sample), signal_ch="ch0", reg_ch="ch1")
        assert layout.sample_dir == sample
        assert layout.signal_ch == "ch0"
        assert layout.reg_ch == "ch1"


# ---------------------------------------------------------------------------
# Atlas label id encoding
# ---------------------------------------------------------------------------


class TestAtlasLabelCodec:
    def test_tiff_stack_loads_in_ants_xyz_order(self, tmp_path):
        import numpy as np
        import tifffile

        from pipeline_modules.registration.label_codec import load_label_array_preserving_ids

        labels_zyx = np.arange(2 * 3 * 4, dtype=np.uint32).reshape(2, 3, 4)
        path = tmp_path / "atlas_label.tiff"
        tifffile.imwrite(path, labels_zyx)

        loaded = load_label_array_preserving_ids(path)
        assert loaded.shape == (4, 3, 2)
        np.testing.assert_array_equal(loaded, np.transpose(labels_zyx, (2, 1, 0)))

    def test_large_allen_ids_round_trip_without_float32_quantization(self):
        import numpy as np

        from pipeline_modules.registration.label_codec import (
            build_label_id_codec,
            decode_label_codes,
        )

        labels = np.asarray(
            [
                [[0, 589508447], [589508451, 589508455]],
                [[607344830, 607344834], [312782562, 182305697]],
            ],
            dtype=np.uint32,
        )

        encoded, lut = build_label_id_codec(labels)
        assert encoded.max() < 10
        assert int(np.float32(589508447)) == 589508416

        decoded = decode_label_codes(encoded.astype(np.float32), lut)
        np.testing.assert_array_equal(decoded, labels.astype(np.int64))


# ---------------------------------------------------------------------------
# export_json_schema / load_capability_manifest
# ---------------------------------------------------------------------------


class TestExportAndManifest:
    def test_export_json_schema(self):
        from pipeline_modules.registration.config import export_json_schema

        schema = export_json_schema()
        assert "RegistrationCfg" in schema
        assert "AnalysisCfg" in schema
        # Spot-check a property name
        assert "mode" in schema["RegistrationCfg"]["properties"]

    def test_load_capability_manifest(self):
        from pipeline_modules.registration.config import load_capability_manifest

        manifest = load_capability_manifest()
        assert manifest["module"] == "registration"
        assert len(manifest["entrypoints"]) == 7
        entry_ids = {e["id"] for e in manifest["entrypoints"]}
        assert "run_full_pipeline" in entry_ids
        assert "analyze_zarr_graph" in entry_ids
        assert "convert_atlas_label_to_hemisphere" in entry_ids
        assert "merge_atlas_regions" in entry_ids
        assert "run_spinal_segment_analysis" in entry_ids
        assert "landmark_refine_ui" in entry_ids
        assert "landmark_correction" in entry_ids


# ---------------------------------------------------------------------------
# Smoke tests for merge_atlas_regions helpers
# ---------------------------------------------------------------------------


class TestMergeAtlasRegionsHelpers:
    def test_load_region_tree(self, tiny_region_csv):
        from pipeline_modules.registration.merge_atlas_regions import load_region_tree

        nodes = load_region_tree(str(tiny_region_csv))
        assert 10 in nodes
        assert 20 in nodes

    def test_build_nearest_ancestor_mapping(self, tiny_region_csv):
        from pipeline_modules.registration.merge_atlas_regions import (
            build_nearest_ancestor_mapping,
            load_region_tree,
            resolve_target_specs,
        )

        nodes = load_region_tree(str(tiny_region_csv))
        # wb20 preset ids are absent from the tiny CSV -> validation raises
        with pytest.raises(KeyError):
            resolve_target_specs(nodes, "wb20", "")
        target_specs = resolve_target_specs(nodes, "", "1")
        merge_mapping, summaries = build_nearest_ancestor_mapping(nodes, target_specs)
        # Everything should map to root (id=1)
        assert len(merge_mapping) > 0


# ---------------------------------------------------------------------------
# N4 (SimpleITK masked) + alignment-check QC rendering
# ---------------------------------------------------------------------------


class TestN4AndAlignmentCheck:
    def test_n4_bias_correct_masked_flattens_gradient(self):
        ants = pytest.importorskip("ants")
        pytest.importorskip("SimpleITK")
        import numpy as np

        from pipeline_modules.registration.ANTs_registration import n4_bias_correct_masked

        shape = (24, 24, 24)
        zz, yy, xx = np.mgrid[0:24, 0:24, 0:24]
        blob = 500.0 * np.exp(-((zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2) / 40.0)
        bias = 1.0 + 0.5 * xx / 24.0  # smooth x-ramp: classic bias field
        volume = (blob * bias).astype(np.float32)
        mask = blob > 50.0

        corrected = n4_bias_correct_masked(volume, mask, (1.0, 1.0, 1.0))
        assert corrected.shape == shape
        assert np.isfinite(corrected).all()
        # the corrected volume's x-dependence inside the blob must shrink
        def _x_slope(vol):
            vals = [vol[:, :, i][mask[:, :, i]].mean() for i in range(4, 20)]
            return abs(vals[-1] - vals[0]) / max(vals[0], 1e-6)
        assert _x_slope(corrected) < _x_slope(volume)

    def test_render_alignment_check_png_writes_grid(self, tmp_path: Path):
        ants = pytest.importorskip("ants")
        pytest.importorskip("PIL")
        import numpy as np
        from PIL import Image

        from pipeline_modules.registration.ANTs_registration import render_alignment_check_png

        shape = (16, 20, 24)  # x, y, z
        zz, yy, xx = np.mgrid[0:16, 0:20, 0:24]
        blob = 800 * np.exp(-((zz - 8) ** 2 + (yy - 10) ** 2 + (xx - 12) ** 2) / 30.0)
        fixed = ants.from_numpy(blob.astype(np.float32), spacing=(1.0, 1.0, 1.0))
        warped = ants.from_numpy(
            np.roll(blob, 2, axis=1).astype(np.float32), spacing=(1.0, 1.0, 1.0)
        )

        out_png = tmp_path / "qc" / "check.png"
        render_alignment_check_png(fixed, warped, out_png, "unit-test")
        assert out_png.exists()
        with Image.open(out_png) as img:
            # 3 rows x 4 columns of small planes on a dark sheet
            assert img.width > 4 * 10
            assert img.height > 3 * 10

    def test_rigid_preflight_qc_runs_and_renders(self, tmp_path: Path):
        """End-to-end smoke of the preflight path with tiny ANTs images,
        guarding against ants-version parameter drift (e.g. random_seed)."""
        ants = pytest.importorskip("ants")
        import numpy as np

        from pipeline_modules.registration.ANTs_registration import (
            BidirectionalRegistration,
        )

        registrator = BidirectionalRegistration.__new__(BidirectionalRegistration)
        registrator.sample_dir = tmp_path
        shape = (24, 24, 24)
        zz, yy, xx = np.mgrid[0:24, 0:24, 0:24]
        blob = 900 * np.exp(-((zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2) / 30.0)
        fixed = ants.from_numpy(blob.astype(np.float32), spacing=(1.0, 1.0, 1.0))
        moved = ants.from_numpy(
            np.roll(blob, 2, axis=1).astype(np.float32), spacing=(1.0, 1.0, 1.0)
        )
        registrator._run_rigid_preflight_qc(fixed, moved)
        assert (tmp_path / "qc" / "registration_rigid_check.png").exists()


# ---------------------------------------------------------------------------
# Orientation preflight
# ---------------------------------------------------------------------------


def _orientation_brain(shape=(40, 72, 40)):
    """AP/DV-asymmetric, ML-symmetric mask (x=ML, y=AP, z=DV)."""
    import numpy as np

    xx, yy, zz = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    x = xx - (shape[0] - 1) / 2
    y = yy - (shape[1] - 1) / 2
    z = zz - (shape[2] - 1) / 2
    mask = (x / 14) ** 2 + (y / 26) ** 2 + (z / 11) ** 2 <= 1
    mask |= (x / 7) ** 2 + ((y - 21) / 7) ** 2 + ((z + 1) / 6) ** 2 <= 1
    mask |= (x / 8) ** 2 + ((y + 27) / 7) ** 2 + ((z - 6) / 6) ** 2 <= 1
    mask |= (x / 6) ** 2 + ((y + 3) / 14) ** 2 + ((z - 12) / 4) ** 2 <= 1
    mask |= (x / 4) ** 2 + ((y - 5) / 7) ** 2 + ((z + 12) / 3) ** 2 <= 1
    return mask


def _orientation_registrator(tmp_path, atlas_mask, sample_mask):
    import ants

    from pipeline_modules.registration.ANTs_registration import (
        BidirectionalRegistration,
    )

    registrator = BidirectionalRegistration.__new__(BidirectionalRegistration)
    registrator.sample_dir = tmp_path
    registrator.register_image = ants.from_numpy(sample_mask.astype("float32"))
    registrator.atlas_image = ants.from_numpy(atlas_mask.astype("float32"))
    registrator.atlas_label = ants.from_numpy(atlas_mask.astype("float32"))
    registrator.auto_orient = True
    registrator.orientation_confidence_min = 0.02
    registrator.config_flip_atlas = [False, False, False]
    registrator.effective_flip_atlas = [False, False, False]
    registrator._orientation_checked = False
    return registrator


class TestOrientationPreflight:
    def test_auto_orient_flips_atlas_and_writes_report(self, tmp_path: Path):
        pytest.importorskip("ants")
        import numpy as np

        atlas = _orientation_brain()
        registrator = _orientation_registrator(tmp_path, atlas, np.flip(atlas, axis=1))

        registrator._maybe_auto_orient()

        assert registrator.effective_flip_atlas == [False, True, False]
        np.testing.assert_array_equal(
            registrator.atlas_label.numpy(), np.flip(atlas, axis=1).astype(np.float32)
        )
        report = json.loads(
            (tmp_path / "qc" / "orientation_check.json").read_text(encoding="utf-8")
        )
        assert report["source"] == "auto"
        assert report["applied_flip"] == [False, True, False]
        assert report["reliable"] is True

    def test_low_confidence_keeps_atlas_unflipped(self, tmp_path: Path):
        pytest.importorskip("ants")
        import numpy as np

        atlas = _orientation_brain()
        registrator = _orientation_registrator(tmp_path, atlas, np.flip(atlas, axis=1))
        registrator.orientation_confidence_min = 1.0

        registrator._maybe_auto_orient()

        assert registrator.effective_flip_atlas == [False, False, False]
        np.testing.assert_array_equal(
            registrator.atlas_label.numpy(), atlas.astype(np.float32)
        )
        report = json.loads(
            (tmp_path / "qc" / "orientation_check.json").read_text(encoding="utf-8")
        )
        assert report["reliable"] is False
        assert report["applied_flip"] == [False, False, False]

    def test_explicit_flip_skips_auto_detection(self, tmp_path: Path):
        pytest.importorskip("ants")
        import numpy as np

        atlas = _orientation_brain()
        flipped = np.flip(atlas, axis=1)
        registrator = _orientation_registrator(tmp_path, flipped, atlas)
        registrator.config_flip_atlas = [False, True, False]
        registrator.effective_flip_atlas = [False, True, False]

        registrator._maybe_auto_orient()

        assert registrator.effective_flip_atlas == [False, True, False]
        np.testing.assert_array_equal(
            registrator.atlas_label.numpy(), flipped.astype(np.float32)
        )
        report = json.loads(
            (tmp_path / "qc" / "orientation_check.json").read_text(encoding="utf-8")
        )
        assert report["source"] == "config"


class TestIntensityClip:
    def test_clip_caps_bright_blobs_and_keeps_geometry(self):
        pytest.importorskip("ants")
        import ants
        import numpy as np

        from pipeline_modules.registration.ANTs_registration import (
            clip_image_intensity,
        )

        rng = np.random.default_rng(0)
        arr = rng.uniform(0, 40, (6, 7, 5)).astype("float32")
        arr[2, 3, 1] = 4000.0  # bright tracer blob
        img = ants.from_numpy(
            arr, spacing=(0.5, 0.6, 0.7), origin=(1.0, 2.0, 3.0)
        )

        out = clip_image_intensity(img, 100.0)

        out_arr = np.asarray(out.numpy())
        assert out_arr.max() == pytest.approx(100.0)
        assert out_arr[2, 3, 1] == pytest.approx(100.0)
        # dim voxels are untouched
        np.testing.assert_allclose(
            out_arr[out_arr < 100.0], arr[out_arr < 100.0], rtol=1e-6
        )
        # grid metadata survives so the transforms stay on the same physical frame
        assert out.spacing == img.spacing
        assert out.origin == img.origin

    def test_intensity_clip_config_validation(self):
        """Config parsing: None default, positive float accepted, <=0 rejected."""
        from pipeline_modules.registration.ANTs_registration import (
            _parse_intensity_clip,
        )

        assert _parse_intensity_clip({}) is None
        assert _parse_intensity_clip({"intensity_clip": 100}) == 100.0
        with pytest.raises(ValueError):
            _parse_intensity_clip({"intensity_clip": 0})


# ---------------------------------------------------------------------------
# Label upsampling: direct-to-Zarr must equal the legacy TIFF path
# ---------------------------------------------------------------------------


def _upsample_registrator(tmp_path: Path, original_shape):
    from pipeline_modules.registration.ANTs_registration import (
        BidirectionalRegistration,
    )

    registrator = BidirectionalRegistration.__new__(BidirectionalRegistration)
    registrator.sample_dir = tmp_path
    registrator.original_shape = tuple(original_shape)
    registrator.zarr_chunk_size = (5, 40, 40)
    return registrator


class TestUpsampleLabelDirectToZarr:
    def test_direct_zarr_equals_legacy_tiff_stack(self, tmp_path: Path):
        ants = pytest.importorskip("ants")
        import numpy as np
        import tifffile
        import zarr

        rng = np.random.default_rng(0)
        source = rng.integers(0, 7, size=(6, 30, 25)).astype(np.float32)
        label_image = ants.from_numpy(np.transpose(source, (2, 1, 0)))  # ANTs is (X, Y, Z)
        original_shape = (37, 118, 97)
        registrator = _upsample_registrator(tmp_path, original_shape)

        legacy_dir = tmp_path / "legacy"
        registrator.upsample_label_chunked(label_image, str(legacy_dir), max_workers=2, slice_batch=4)
        direct_path = tmp_path / "direct.zarr"
        registrator.upsample_label_chunked(
            label_image, str(tmp_path / "unused"), max_workers=2, slice_batch=4, zarr_output=direct_path
        )

        legacy = np.stack([tifffile.imread(p) for p in sorted(legacy_dir.glob("label_*.tiff"))])
        direct = zarr.open_group(str(direct_path), mode="r")["0"][:]
        assert legacy.shape == original_shape
        np.testing.assert_array_equal(direct, legacy)
        assert direct.dtype == legacy.dtype
        assert not (tmp_path / "unused").exists()

    def test_store_layout_matches_tiff_to_zarr(self, tmp_path: Path):
        ants = pytest.importorskip("ants")
        import numpy as np
        import zarr

        source = np.arange(2 * 10 * 10, dtype=np.float32).reshape(2, 10, 10) % 5
        label_image = ants.from_numpy(np.transpose(source, (2, 1, 0)))
        direct_path = tmp_path / "direct.zarr"
        _upsample_registrator(tmp_path, (12, 40, 40)).upsample_label_chunked(
            label_image, str(tmp_path / "unused"), zarr_output=direct_path
        )

        root = zarr.open_group(str(direct_path), mode="r")
        assert root.attrs["multiscales"][0]["axes"][0]["name"] == "z"
        assert list(root["0"].chunks) == [5, 40, 40]

    def test_nearest_index_lookup_matches_cv2_resize(self):
        """The chunk-wise direct path gathers by index instead of calling
        cv2.resize on a full slice; both must pick the same source pixel."""
        cv2 = pytest.importorskip("cv2")
        import numpy as np

        from pipeline_modules.registration.ANTs_registration import _nearest_source_indices

        rng = np.random.default_rng(0)
        for n_src, n_dst in [(664, 8854), (553, 7437), (30, 118), (3, 997), (999, 1001), (1, 5), (5, 1)]:
            src = rng.integers(0, 5000, size=(n_src, 11)).astype(np.float32)
            cv2_rows = np.rint(cv2.resize(src, (11, n_dst), interpolation=cv2.INTER_NEAREST))
            assert np.array_equal(np.rint(src[_nearest_source_indices(n_src, n_dst, 0, n_dst)]), cv2_rows)
            # a sub-range looked up on its own equals the crop of the full result
            mid = n_dst // 2
            assert np.array_equal(
                np.rint(src[_nearest_source_indices(n_src, n_dst, mid, n_dst)]), cv2_rows[mid:]
            )


def test_zarr_only_registration_skips_tiff_round_trip(tmp_path: Path):
    """save_upsampled_label=false + save_upsampled_label_zarr=true must go straight
    to the Zarr store; the TIFF->Zarr conversion stays reserved for the TIFF branch."""
    source = (Path(__file__).resolve().parents[1] / "pipeline_modules" / "registration" / "ANTs_registration.py").read_text(
        encoding="utf-8"
    )
    block = source.split("def save_registration_results")[1].split("def check_and_run_density_analysis")[0]
    direct_pos = block.find("zarr_output=label_zarr")
    convert_pos = block.find("convert_tiff_to_zarr(")
    assert 0 < direct_pos < convert_pos
    assert "elif not self.save_upsampled_label:" in block


def test_zarr_only_save_runs_post_label_steps(tmp_path: Path, monkeypatch) -> None:
    """Behavioural guard for the direct-to-Zarr path: NGFF marking and the
    factor-4 brain-mask cache must be produced just like on the TIFF path.
    (An earlier version put the branch before those steps and silently skipped
    them; XMQ_B 2026-12-10 shipped a label with no hemisphere zarr.)"""
    ants = pytest.importorskip("ants")
    import numpy as np
    import tifffile
    import zarr

    from pipeline_modules.registration.ANTs_registration import BidirectionalRegistration
    from pipeline_modules.registration.brain_mask_ds import brain_mask_ds_path

    atlas_label = tmp_path / "atlas_label.tiff"
    label = np.zeros((30, 30, 30), dtype=np.uint16)
    label[8:22, 8:22, 8:22] = 315  # one region
    tifffile.imwrite(str(atlas_label), label)
    fixed = ants.from_numpy(label.astype(np.float32))
    monkeypatch.setattr(ants, "registration", lambda *a, **k: {"fwdtransforms": [], "warpedmovout": fixed})

    registrator = BidirectionalRegistration.__new__(BidirectionalRegistration)
    registrator.sample_dir = tmp_path
    registrator.save_upsampled_label = False
    registrator.save_upsampled_label_zarr = True
    registrator.registration_config = {"save_upsampled_label_hemisphere_zarr": False}
    registrator.atlas_label_path = atlas_label
    registrator.register_image = fixed
    registrator.original_shape = (60, 60, 60)
    registrator.effective_flip_atlas = [False, False, False]
    registrator.atlas_label_id_lut = None
    registrator.zarr_chunk_size = (16, 32, 32)

    registrator.save_registration_results(
        {"mode": "atlas2image", "warped_label": fixed, "warped_image": fixed,
         "transforms": {"fwdtransforms": []}},
        save_transforms=False, save_registered_image=False,
    )

    attrs = zarr.open_group(str(tmp_path / "upsampled_atlas_label.zarr"), mode="r").attrs
    assert attrs.get("image-label") == {"version": "0.4"}, "NGFF label marking skipped"
    assert brain_mask_ds_path(tmp_path / "upsampled_atlas_label.zarr").exists(), "brain-mask cache skipped"
    assert not (tmp_path / "upsampled_atlas_label").exists()


# ---------------------------------------------------------------------------
# registration.atlas_exclude_keywords: structures the sample does not have
# ---------------------------------------------------------------------------


class TestAtlasExcludeKeywords:
    """A knocked-off olfactory bulb must not pull the registration and must not
    appear in any label the module writes."""

    IDS = (11, 12, 21)                                                # two bulb layers, one other region

    def _fixture(self, tmp_path: Path):
        import ants
        import numpy as np
        import tifffile

        from pipeline_modules.registration.ANTs_registration import BidirectionalRegistration

        shape = (10, 12, 8)                                          # x, y, z
        label = np.zeros(shape, np.uint16)
        label[1:4] = self.IDS[0]
        label[4:7] = self.IDS[1]
        label[7:10] = self.IDS[2]
        atlas_image = tmp_path / "atlas.tiff"
        atlas_label = tmp_path / "atlas_label.tiff"
        ants.image_write(ants.from_numpy(label.astype(np.float32) * 10), str(atlas_image))
        tifffile.imwrite(str(atlas_label), np.transpose(label, (2, 1, 0)))
        csv = tmp_path / "regions.csv"
        csv.write_text('id,name,acronym\n11,"Main olfactory bulb, layer A",MOB-a\n'
                       '12,"olfactory nerve layer of main olfactory bulb",MOB-onl\n'
                       '21,"Bulbocerebellar tract",bct\n91,"Accessory olfactory bulb, granular layer",AOBgr\n'
                       '99,"Gone region",GONE\n',
                       encoding="utf-8")
        import nibabel as nib

        sample = tmp_path / "sample"
        (sample / "ch0_downsample").mkdir(parents=True)
        nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)), sample / "ch0_downsample" / "volume.nii.gz")
        return BidirectionalRegistration, atlas_image, atlas_label, csv, sample

    def _make(self, cls, sample, atlas_image, atlas_label, csv, prefixes):
        import json

        config = sample / "config.json"
        config.write_text(json.dumps({
            "input": {"resolution_xyz": [1, 1, 1]},
            "preprocessing": {"downsample": {"target_resolution_xyz": [1, 1, 1]}},
            "registration": {"atlas_exclude_keywords": prefixes},
        }), encoding="utf-8")
        return cls(str(sample), "1", str(atlas_image), str(atlas_label), "0",
                   original_shape=(16, 24, 20), density_cfg_path=str(csv), config_path=str(config))

    def test_keyword_resolves_to_ids_present_in_the_annotation(self, tmp_path: Path):
        from pipeline_modules.registration.label_codec import atlas_ids_matching

        *_, csv, _sample = self._fixture(tmp_path)
        # case-insensitive substring: every bulb layer, including the
        # lowercase-named nerve layer and the accessory bulb, but never a
        # tract that merely has "bulb" in its name
        assert atlas_ids_matching(["olfactory bulb"], csv, (11, 12, 21, 91)).tolist() == [11, 12, 91]
        assert atlas_ids_matching(["Main olfactory bulb"], csv, self.IDS).tolist() == [11, 12]   # substring, case-insensitive
        assert atlas_ids_matching([], csv, self.IDS).size == 0
        with pytest.raises(ValueError, match="Gone"):                    # in the CSV, not in this annotation
            atlas_ids_matching(["Gone"], csv, self.IDS)
        with pytest.raises(ValueError, match="Typo"):                    # a typo must not pass as excluded
            atlas_ids_matching(["Typo"], csv, self.IDS)

    def test_excluded_regions_are_removed_from_the_atlas_image_only(self, tmp_path: Path):
        cls, atlas_image, atlas_label, csv, sample = self._fixture(tmp_path)
        reg = self._make(cls, sample, atlas_image, atlas_label, csv, ["Main olfactory bulb"])

        assert reg.excluded_atlas_ids.tolist() == [11, 12]
        image = reg.atlas_image.numpy()
        assert (image[1:7] == 0).all()                                   # both bulb layers
        assert (image[7:10] == 210).all()                                 # the other region untouched
        assert set(np.unique(np.asarray(reg.atlas_label.numpy(), dtype=int)).tolist()) == {0, 1, 2, 3}

    def test_without_the_key_nothing_is_excluded(self, tmp_path: Path):
        cls, atlas_image, atlas_label, csv, sample = self._fixture(tmp_path)
        reg = self._make(cls, sample, atlas_image, atlas_label, csv, [])

        assert reg.excluded_atlas_ids.size == 0
        assert (reg.atlas_image.numpy()[1:4] == 110).all()

    def test_upsampled_label_and_brain_mask_drop_the_excluded_regions(self, tmp_path: Path, monkeypatch):
        import numpy as np
        import zarr

        cls, atlas_image, atlas_label, csv, sample = self._fixture(tmp_path)
        reg = self._make(cls, sample, atlas_image, atlas_label, csv, ["Main olfactory bulb"])
        reg.zarr_chunk_size = (4, 8, 8)

        out = tmp_path / "label.zarr"
        reg.upsample_label_chunked(reg.atlas_label, str(tmp_path / "unused"), label_id_lut=reg.atlas_label_id_lut,
                                   zarr_output=out)
        values, counts = np.unique(np.asarray(zarr.open_group(str(out), mode="r")["0"][:]), return_counts=True)
        assert values.tolist() == [0, 21] and counts[1] > 0             # bulb ids never reach the output

        captured = {}
        import pipeline_modules.registration.ANTs_registration as module

        monkeypatch.setattr(module, "write_brain_mask_ds_from_source",
                            lambda mask, *a, **k: captured.update(mask=np.asarray(mask)))
        import json as _json

        (tmp_path / "original_shape.json").write_text(_json.dumps({"original_shape": [16, 24, 20]}), encoding="utf-8")
        reg._write_ds_brain_mask_cache(reg.atlas_label, tmp_path / "unused.zarr")
        source = captured["mask"]                                        # z, y, x
        assert source.shape == (8, 12, 10)
        assert not source[:, :, 1:7].any() and source[:, :, 7:10].all()


    def test_hemisphere_label_is_cleared_where_the_label_has_no_region(self, tmp_path: Path, monkeypatch):
        import pipeline_modules.registration.atlas_label_to_hemisphere as module
        from pipeline_modules.registration.atlas_label_to_hemisphere import convert_hemisphere_from_transform

        cls, atlas_image, atlas_label, csv, sample = self._fixture(tmp_path)
        reg = self._make(cls, sample, atlas_image, atlas_label, csv, [])
        written = {}
        monkeypatch.setattr(module, "_upsample_hemi_and_write", lambda warped, *a, **k: written.update(warped=np.array(warped)) or np.array([1.0]))

        def build(**extra):
            written.clear()
            convert_hemisphere_from_transform(sample, tmp_path / "hemi.zarr", atlas_label, transformlist=[],
                                              fixed_image=reg.register_image, atlas_image=reg.atlas_image,
                                              target_shape=(16, 24, 20), flip_axes=(), **extra)

        build()
        plain = written["warped"]
        assert set(np.unique(plain).tolist()) <= {0, 1, 2} and (plain > 0).any()
        label = np.where(plain == 2, 0, 7)                                    # a registered label without the right side
        build(label_zyx=label)
        masked = written["warped"]
        assert set(np.unique(masked).tolist()) <= {0, 1}                      # the right side was cleared
        np.testing.assert_array_equal(masked == 1, plain == 1)                # and nothing else changed
        with pytest.raises(ValueError, match="differs from the warped hemisphere grid"):
            build(label_zyx=label[:-1])
