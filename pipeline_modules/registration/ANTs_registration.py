import os
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple, Union, Dict

import numpy as np
import ants
import tifffile

try:
    from pipeline_modules.registration.label_codec import (
        atlas_ids_matching,
        build_label_id_codec,
        decode_label_codes,
        ensure_label_storage_dtype,
        load_label_array_preserving_ids,
    )
    from pipeline_modules.preprocessing.tiff_to_zarr import convert_tiff_to_zarr
    from pipeline_modules.registration.brain_mask_ds import (
        DS_FACTOR,
        brain_mask_ds_path,
        write_brain_mask_ds_from_source,
    )
    from pipeline_modules.registration.orientation import (
        axes_from_flip,
        detect_axis_flips,
        write_orientation_report,
    )
    from pipeline_modules.utils.tiff_stack_io import (
        iter_batch_ranges,
        normalize_tiff_compression,
        resolve_slice_batch,
        resolve_stack_workers,
        run_bounded_batches,
    )
    from pipeline_modules.utils.errors import ErrorCode, PipelineError
    from pipeline_modules.utils.run_manifest import write_run_manifest
except ImportError:
    from .label_codec import (  # type: ignore[no-redef]
        atlas_ids_matching,  # type: ignore[no-redef]
        build_label_id_codec,
        decode_label_codes,
        ensure_label_storage_dtype,
        load_label_array_preserving_ids,
    )
    from .brain_mask_ds import (  # type: ignore[no-redef]
        DS_FACTOR,
        brain_mask_ds_path,
        write_brain_mask_ds_from_source,
    )
    from .orientation import (  # type: ignore[no-redef]
        axes_from_flip,
        detect_axis_flips,
        write_orientation_report,
    )

    convert_tiff_to_zarr = None  # type: ignore[assignment]
    PipelineError = None  # type: ignore[assignment,misc]
    ErrorCode = None  # type: ignore[assignment]
    write_run_manifest = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _nifti_spacing_from_affine(affine: np.ndarray):
    return tuple(float(abs(affine[i, i])) for i in range(3))


def _load_nifti_as_ants(path):
    """Load NIfTI via nibabel and convert to ANTs image.

    ANTs/ITK image_read can crash on Windows when the path contains non-ASCII
    characters (e.g. Chinese folder names on NAS paths).
    """
    try:
        import nibabel as nib
    except ModuleNotFoundError as exc:
        raise RuntimeError("nibabel is required to load NIfTI registration volumes") from exc

    nii = nib.load(str(path))
    data = np.asanyarray(nii.dataobj)
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float32)
    return ants.from_numpy(data, spacing=_nifti_spacing_from_affine(nii.affine))


def _ants_image_read(path):
    path_str = str(path)
    if path_str.lower().endswith((".nii", ".nii.gz")):
        return _load_nifti_as_ants(path)
    return ants.image_read(path_str)


def clip_image_intensity(img, limit: float):
    """Cap image intensities at ``limit`` in place-preserving fashion.

    Sparse-tracer samples carry a few thousand-bright blobs that dominate the
    MI metric; np.clip(volume, 0, limit) flattens them so SyN follows anatomy
    instead of the signal (validated recipe: clip 100).
    """
    arr = np.clip(np.asarray(img.numpy(), dtype=np.float32), 0.0, limit)
    return ants.from_numpy(
        arr, spacing=img.spacing, origin=img.origin, direction=img.direction
    )


def _parse_intensity_clip(registration_config: dict) -> float | None:
    limit = registration_config.get("intensity_clip")
    if limit is None:
        return None
    limit = float(limit)
    if limit <= 0:
        raise ValueError(f"registration.intensity_clip must be > 0, got {limit}")
    return limit


def n4_bias_correct_masked(volume_xyz: np.ndarray, mask_xyz: np.ndarray, spacing_xyz) -> np.ndarray:
    """Mask-constrained N4 bias correction via SimpleITK.

    ANTsPy 0.6.3 on Windows crashes natively (0xC0000005) in
    n4_bias_field_correction as soon as a mask is passed, so the mask-fit
    variant runs through SimpleITK with AIND-equivalent settings
    ([50]x4 iterations, tol 1e-7). Arrays are (x,y,z); spacing is (sx,sy,sz).
    """
    import SimpleITK as sitk

    arr = np.transpose(volume_xyz, (2, 1, 0)).astype(np.float32)  # -> z,y,x
    msk = (np.transpose(mask_xyz, (2, 1, 0)) > 0).astype(np.uint8)
    spacing = tuple(float(v) for v in reversed(spacing_xyz))  # sitk axes are x,y,z
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing(spacing)
    mask_img = sitk.GetImageFromArray(msk)
    mask_img.SetSpacing(spacing)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([50, 50, 50, 50])
    n4.SetConvergenceThreshold(1e-7)
    corrected = n4.Execute(sitk.Cast(image, sitk.sitkFloat32), mask_img)
    return np.transpose(sitk.GetArrayFromImage(corrected), (2, 1, 0))  # -> x,y,z


def _qc_norm_u8(plane: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(plane, [1.0, 99.8])
    if hi <= lo:
        hi = lo + 1
    return np.clip((plane.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _qc_overlay_panel(sample: np.ndarray, warped: np.ndarray) -> np.ndarray:
    """Green = sample only, magenta = warped only, white = both."""
    rgb = np.zeros((*sample.shape, 3), dtype=np.uint8)
    rgb[..., 1] = sample
    rgb[..., 0] = warped
    rgb[..., 2] = warped
    return rgb


def _qc_difference_panel(sample: np.ndarray, warped: np.ndarray) -> np.ndarray:
    """Diverging residual: red = sample brighter, blue = warped brighter."""
    delta = sample.astype(np.int16) - warped.astype(np.int16)
    rgb = np.full((*sample.shape, 3), 24, dtype=np.uint8)
    rgb[..., 0] = np.clip(delta, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(-delta, 0, 255).astype(np.uint8)
    return rgb


def render_alignment_check_png(fixed_ants, warped_ants, out_png: Path, title: str) -> None:
    """3x3 QC grid (axial/coronal/sagittal x sample/warped/overlay+diff-ish).

    Volumes are ANTs images in (x,y,z) array layout; plane conventions match
    pipeline_qc: axial (y,x), coronal (z,x), sagittal (z,y). Panel helpers
    are local on purpose: pipeline_qc is under active refactor and this
    registration-side renderer must not track its churn.
    """
    from PIL import Image, ImageDraw

    _difference_panel = _qc_difference_panel
    _norm_u8 = _qc_norm_u8
    _overlay_panel = _qc_overlay_panel

    fixed = fixed_ants.numpy()
    warped = warped_ants.numpy()
    nx, ny, nz = fixed.shape
    fixed_u8 = _norm_u8(fixed)
    warped_u8 = _norm_u8(warped)
    planes = {
        "axial": (np.transpose(fixed_u8[:, :, nz // 2]), np.transpose(warped_u8[:, :, nz // 2])),
        "coronal": (np.transpose(fixed_u8[:, ny // 2, :]), np.transpose(warped_u8[:, ny // 2, :])),
        "sagittal": (fixed_u8[nx // 2, :, :], warped_u8[nx // 2, :, :]),
    }
    rows = []
    for name, (a, b) in planes.items():
        row = []
        for arr, label in (
            (np.dstack([a] * 3), f"{name} sample"),
            (np.dstack([b] * 3), f"{name} warped"),
            (_overlay_panel(a, b), f"{name} overlay"),
            (_difference_panel(a, b), f"{name} diff"),
        ):
            img = Image.fromarray(arr)
            ImageDraw.Draw(img).text((3, 2), label, fill=(255, 255, 255))
            row.append(img)
        rows.append(row)
    gap = 12
    width = max(sum(img.width for img in row) + gap * (len(row) - 1) for row in rows)
    heights = [max(img.height for img in row) for row in rows]
    sheet = Image.new("RGB", (width, sum(heights) + gap * (len(rows) - 1) + 22), (20, 20, 20))
    ImageDraw.Draw(sheet).text((6, 2), title, fill=(255, 255, 0))
    y = 22
    for row, h in zip(rows, heights):
        x = 0
        for img in row:
            sheet.paste(img, (x, y))
            x += img.width + gap
        y += h + gap
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def _write_tiff_volume_batch(job: dict[str, object]) -> int:
    arr = job["arr"]
    start = int(job["start"])
    end = int(job["end"])
    output_dtype = job["dtype"]
    compression = normalize_tiff_compression(job.get("compression"))  # type: ignore[arg-type]
    for offset, z_index in enumerate(range(start, end)):
        tifffile.imwrite(
            str(job["paths"][offset]),
            arr[z_index, :, :].astype(output_dtype, copy=False),
            compression=compression,
        )
    return end - start


def _upsample_label_batch(job: dict[str, object]) -> int:
    import cv2

    source_volume = job["source_volume"]
    z_indices = job["z_indices"]
    target_start = int(job["target_start"])
    target_xy = job["target_xy"]
    output_dtype = job["dtype"]
    output_dir = Path(job["output_dir"])
    compression = normalize_tiff_compression(job.get("compression"))  # type: ignore[arg-type]
    written = 0
    for local_offset, source_z in enumerate(z_indices):
        target_i = target_start + local_offset
        resized_slice = cv2.resize(
            source_volume[int(source_z)],
            target_xy,
            interpolation=cv2.INTER_NEAREST,
        )
        tifffile.imwrite(
            str(output_dir / f"label_{target_i:06d}.tiff"),
            np.rint(resized_slice).astype(output_dtype, copy=False),
            compression=compression,
        )
        written += 1
    return written


def _nearest_source_indices(n_src: int, n_dst: int, dst_start: int, dst_stop: int) -> np.ndarray:
    """Source index for each destination pixel of cv2.resize(..., INTER_NEAREST).

    cv2 maps destination ``d`` to ``floor(d * n_src / n_dst)``, so the lookup is
    per pixel and a sub-rectangle computed on its own equals the full-slice
    result cropped (verified against cv2 on 12 size pairs incl. tile crops).
    """
    return np.floor(np.arange(dst_start, dst_stop, dtype=np.float64) * n_src / n_dst).astype(np.int64)


def _write_upsampled_label_chunk(job: dict[str, object]) -> int:
    """Compute one whole Zarr chunk of the upsampled label and write it.

    A chunk is written exactly once, in full: writing thin slabs into tall
    chunks re-compresses every touched chunk per slab (a 12-slice slab into
    256-slice chunks re-wrote ~17 GB per slice on a 7437x8854 brain).
    """
    dataset = job["dataset"]
    source_volume = job["source_volume"]
    z_indices = job["z_indices"]
    cz, cy, cx = job["chunk_shape"]
    iz, iy, ix = job["chunk_index"]
    z0, y0, x0 = iz * cz, iy * cy, ix * cx
    zr = z_indices[z0:min(z0 + cz, len(z_indices))]
    rows = _nearest_source_indices(source_volume.shape[1], job["dst_shape"][1], y0, min(y0 + cy, job["dst_shape"][1]))
    cols = _nearest_source_indices(source_volume.shape[2], job["dst_shape"][2], x0, min(x0 + cx, job["dst_shape"][2]))
    block = source_volume[zr[:, None, None], rows[None, :, None], cols[None, None, :]]
    dataset[z0:z0 + len(zr), y0:y0 + len(rows), x0:x0 + len(cols)] = np.rint(block).astype(
        job["dtype"], copy=False
    )
    return 1


class BidirectionalRegistration:
    """双向配准类：支持atlas到image和image到atlas的配准"""
    
    UPSAMPLING_METHODS = {
        'nearest': 0,
        'linear': 1,
        'cubic': 3,
        'quintic': 5
    }
    
    def __init__(self, 
                 sample_dir: str,
                 signal_channel: str,
                 atlas_image_path: str, 
                 atlas_label_path: str,
                 register_channel: str,
                 original_shape: Optional[Tuple[int, int, int]] = None,
                 density_cfg_path: Optional[str] = None,
                 config_path: Optional[str] = None):
        
        self.sample_dir = Path(sample_dir)
        self.signal_channel = signal_channel
        self.register_channel = register_channel
        
        # Try to infer original shape if not provided
        if original_shape is None:
            self.original_shape = self._infer_original_shape()
        else:
            self.original_shape = original_shape
            
        if self.original_shape is None:
            logger.warning("Could not determine original shape. Upsampling will be skipped/fail.")
        else:
            logger.info("Original shape determined: %s", self.original_shape)

        # Load Atlas
        self.atlas_image = ants.image_read(atlas_image_path)
        self.atlas_label_id_lut: np.ndarray | None = None
        self.atlas_label_path = atlas_label_path
        self.atlas_label = self._load_encoded_atlas_label(atlas_label_path)
        
        # Force direction matrix to identity to avoid flipping/reflection
        # [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        identity_direction = np.eye(3)
        self.atlas_image.set_direction(identity_direction)
        self.atlas_label.set_direction(identity_direction)
        logger.info("Forced atlas direction matrix to identity (no flipping)")
        
        # Load Config
        if config_path and os.path.exists(config_path):
             with open(config_path, 'r', encoding='utf-8-sig') as f:
                full_config = json.load(f)
                # Parse resolution from main config structure
                # Input resolution (Source)
                self.source_resolution = full_config['input']['resolution_xyz']
                # Target resolution (Downsample target)
                self.atlas_resolution = full_config['preprocessing']['downsample']['target_resolution_xyz']
        else:
            # Fallback to old behavior if config_path not provided (though we should enforce it)
            logger.warning("Config path not provided or not found. Falling back to resolution.json (Deprecated).")
            current_dir = Path(__file__).parent
            resolution_config_path = current_dir / 'resolution.json'
            if resolution_config_path.exists():
                with open(resolution_config_path, 'r', encoding='utf-8') as f:
                    self.config = json.load(f)
                self.source_resolution = self.config['source_resolution']
                self.atlas_resolution = self.config['target_resolution']
            else:
                # Absolute fallback default
                logger.error("No resolution config found. Using defaults.")
                self.source_resolution = [1.8, 1.8, 2.0]
                self.atlas_resolution = [25.0, 25.0, 25.0]

        logger.info("Source Resolution: %s", self.source_resolution)
        logger.info("Target Resolution: %s", self.atlas_resolution)
        registration_config = getattr(self, "config", {})
        if config_path and os.path.exists(config_path):
            registration_config = full_config.get("registration", {})
        self.registration_config = registration_config
        self.grad_step = float(registration_config.get("grad_step", 0.1))
        self.syn_iterations = tuple(
            int(v) for v in registration_config.get("syn_iterations", (40, 20, 0))
        )
        # 2026-10-08 additions (AIND comparison outcome): N4 bias correction
        # before histogram matching, and a fast rigid pre-pass whose QC image
        # catches catastrophic misalignment ~20s into the run.
        self.n4_preprocess = bool(registration_config.get("n4_preprocess", True))
        self.rigid_preflight_qc = bool(registration_config.get("rigid_preflight_qc", True))
        self.auto_orient = bool(registration_config.get("auto_orient", True))
        self.orientation_confidence_min = float(
            registration_config.get("orientation_confidence_min", 0.02)
        )
        self._orientation_checked = False
        # 2026-10-12 additions (edge-focused variant): SyN similarity metric
        # override (e.g. "CC" — RA stages stay Mattes MI) and histogram
        # matching toggle; defaults keep the production behavior.
        self.syn_metric = str(registration_config.get("syn_metric", "mattes"))
        # Histogram matching defaults OFF (2026-11-26): without a brain mask it
        # amplifies the scattering halo in the registration input (mid-low
        # sample intensities get stretched to atlas-bright values). Opt in via
        # registration.histogram_matching=true.
        self.histogram_matching = bool(registration_config.get("histogram_matching", False))
        # Restrict the affine/SyN metric to the optional brain_mask.nii.gz so
        # extra-cerebral signal cannot pull the deformation (opt-in via config).
        self.mask_registration = bool(registration_config.get("mask_registration", False))
        # Cap sample intensities before registration (sparse-tracer recipe:
        # bright brainstem blobs dominate the MI metric and misalign SyN;
        # np.clip(volume, 0, 100) flattens them). None = no clipping.
        self.intensity_clip = _parse_intensity_clip(registration_config)
        if self.intensity_clip is not None:
            logger.info("Registration intensity clip at %s", self.intensity_clip)
        logger.info(
            "SyN deformation params: grad_step=%s, syn_iterations=%s, syn_metric=%s, histogram_matching=%s",
            self.grad_step,
            self.syn_iterations,
            self.syn_metric,
            self.histogram_matching,
        )

        # Flip atlas if configured; automatic orientation detection runs later,
        # once the registration image is loaded (see _maybe_auto_orient).
        flip_atlas = [
            bool(v) for v in registration_config.get("flip_atlas", [False, False, False])
        ]
        if len(flip_atlas) != 3:
            raise ValueError(f"registration.flip_atlas must have 3 entries, got {flip_atlas}")
        self.config_flip_atlas = flip_atlas
        self.effective_flip_atlas = list(flip_atlas)
        if any(flip_atlas):
            self._apply_atlas_flip(flip_atlas, source="config")
        logger.info(
            "Orientation preflight: auto_orient=%s, confidence_min=%.3f, configured flip_atlas=%s",
            self.auto_orient,
            self.orientation_confidence_min,
            self.config_flip_atlas,
        )

        self.save_upsampled_label = bool(registration_config.get("save_upsampled_label", True))
        self.save_upsampled_label_zarr = bool(registration_config.get("save_upsampled_label_zarr", True))
        self.zarr_chunk_size = tuple(
            full_config.get("preprocessing", {})
            .get("zarr", {})
            .get("chunk_size", (128, 256, 256))
        ) if config_path and os.path.exists(config_path) else (128, 256, 256)
        
        # Load Target Image (used for image2atlas warping)
        # Simplified: We don't load signal channel image by default to reduce dependencies
        self.target_image = None
        
        # Load Register Image (downsampled sample)
        reg_img_path = self.sample_dir / f"ch{self.register_channel}_downsample/volume.nii.gz"
        if not reg_img_path.exists():
            raise FileNotFoundError(f"Registration image not found at {reg_img_path}. Please run downsampling first.")
        
        self.register_image = _ants_image_read(reg_img_path)
        
        # Force direction matrix to identity to avoid flipping/reflection
        identity_direction = np.eye(3)
        self.register_image.set_direction(identity_direction)
        logger.info("Forced register image direction matrix to identity (no flipping)")

        if self.intensity_clip is not None:
            self.register_image = clip_image_intensity(self.register_image, self.intensity_clip)
        
        # Density Config
        self.density_cfg_path = density_cfg_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Region_Csv_Rev2_updated.CSV')

        # Atlas regions the sample does not have (registration.atlas_exclude_keywords,
        # e.g. an olfactory bulb knocked off): removed from the atlas image before
        # any registration stage so nothing tries to match them, and dropped from
        # every label this object writes.
        self.excluded_atlas_ids = atlas_ids_matching(
            registration_config.get("atlas_exclude_keywords"), self.density_cfg_path,
            self.atlas_label_id_lut if self.atlas_label_id_lut is not None else [],
        )
        if self.excluded_atlas_ids.size:
            self._drop_excluded_from_atlas_image()

    def _drop_excluded_from_atlas_image(self) -> None:
        codes = np.rint(self.atlas_label.numpy()).astype(np.int64, copy=False)
        drop_xyz = np.isin(np.asarray(self.atlas_label_id_lut)[codes], self.excluded_atlas_ids)
        image = self.atlas_image.numpy()
        self.atlas_image = self.atlas_image.new_image_like(np.where(drop_xyz, 0, image).astype(image.dtype))
        logger.info(
            "Excluded from registration by registration.atlas_exclude_keywords: %d atlas regions "
            "(ids %s), %d template voxels set to background",
            int(self.excluded_atlas_ids.size), self.excluded_atlas_ids.tolist(), int(drop_xyz.sum()),
        )

    def _drop_excluded_ids(self, label_zyx: np.ndarray) -> np.ndarray:
        """Background inside the excluded atlas regions (0 elsewhere untouched)."""
        excluded = getattr(self, "excluded_atlas_ids", np.empty(0, dtype=np.int64))
        if excluded.size:
            hit = np.isin(label_zyx, excluded)
            if hit.any():
                label_zyx = np.where(hit, 0, label_zyx)
        return label_zyx

    def _apply_atlas_flip(self, flip, *, source: str) -> None:
        axes = axes_from_flip(flip)
        if not axes:
            return
        logger.info(
            "Flipping atlas along axis indices %s (x=%s, y=%s, z=%s; source=%s)",
            axes, flip[0], flip[1], flip[2], source,
        )
        self.atlas_image = ants.from_numpy(
            np.flip(self.atlas_image.numpy(), axis=axes).copy(),
            spacing=self.atlas_image.spacing,
            origin=self.atlas_image.origin,
            direction=self.atlas_image.direction,
        )
        self.atlas_label = ants.from_numpy(
            np.flip(self.atlas_label.numpy(), axis=axes).copy(),
            spacing=self.atlas_label.spacing,
            origin=self.atlas_label.origin,
            direction=self.atlas_label.direction,
        )
        self.effective_flip_atlas = [bool(v) for v in flip]

    def _maybe_auto_orient(self) -> None:
        """Detect the sample's AP/DV orientation before SyN and flip the atlas.

        The mask comparison takes a few seconds and runs before N4/histogram
        matching. An explicit flip_atlas wins; otherwise the detected AP/DV
        flip is applied only when the Dice gap clears the confidence floor.
        ML is never auto-flipped because a mouse brain is near left-right
        symmetric.
        """
        if self._orientation_checked:
            return
        self._orientation_checked = True

        report_path = self.sample_dir / "qc" / "orientation_check.json"
        if not self.auto_orient:
            logger.info("Orientation preflight disabled (registration.auto_orient=false)")
            return
        if any(self.config_flip_atlas):
            write_orientation_report(
                report_path,
                {
                    "source": "config",
                    "axis_order": ["ML", "AP", "DV"],
                    "applied_flip": list(self.effective_flip_atlas),
                    "auto_orient": False,
                    "note": "registration.flip_atlas was set explicitly; automatic detection skipped.",
                },
            )
            logger.info(
                "Orientation preflight skipped: flip_atlas explicitly configured as %s",
                self.effective_flip_atlas,
            )
            return

        sample_mask = np.asarray(self.register_image.numpy()) > 0
        atlas_mask = np.asarray(self.atlas_label.numpy()) > 0
        try:
            result = detect_axis_flips(
                sample_mask,
                atlas_mask,
                min_confidence=self.orientation_confidence_min,
            )
        except Exception as exc:
            logger.exception("Orientation preflight failed; keeping the unflipped atlas")
            write_orientation_report(
                report_path,
                {
                    "source": "auto",
                    "axis_order": ["ML", "AP", "DV"],
                    "error": str(exc),
                    "applied_flip": [False, False, False],
                    "reliable": False,
                },
            )
            return

        applied = (
            list(result["detected_flip"]) if result["reliable"] else [False, False, False]
        )
        if any(applied):
            self._apply_atlas_flip(applied, source="auto")
        result["source"] = "auto"
        result["applied_flip"] = applied
        write_orientation_report(report_path, result)

        if result["reliable"]:
            logger.info(
                "Orientation preflight: detected %s (Dice %.4f vs %.4f, confidence %.4f) "
                "-> applied %s; ML ambiguous=%s",
                result["detected_flip"],
                result["best_score"],
                result["runner_up_score"],
                result["confidence"],
                applied,
                result["ml_ambiguous"],
            )
        else:
            logger.warning(
                "Orientation preflight inconclusive: best %s (Dice %.4f), runner-up %.4f, "
                "confidence %.4f < %.4f; keeping atlas unflipped (see %s)",
                result["detected_flip"],
                result["best_score"],
                result["runner_up_score"],
                result["confidence"],
                result["threshold"],
                report_path,
            )
        if result["ml_ambiguous"]:
            logger.info(
                "Orientation preflight: left/right (ML) is near-symmetric and was not auto-flipped."
            )

    def _load_encoded_atlas_label(self, atlas_label_path: str) -> ants.ANTsImage:
        label_array = load_label_array_preserving_ids(atlas_label_path)
        encoded, label_id_lut = build_label_id_codec(label_array)
        self.atlas_label_id_lut = label_id_lut
        logger.info(
            "Encoded atlas label ids for ANTs warp: %d original ids -> codes 0..%d",
            len(label_id_lut),
            len(label_id_lut) - 1,
        )
        return ants.from_numpy(
            encoded,
            spacing=self.atlas_image.spacing,
            origin=self.atlas_image.origin,
            direction=self.atlas_image.direction,
        )

    def _infer_original_shape(self) -> Optional[Tuple[int, int, int]]:
        """Try to infer original shape from raw TIFF files"""
        logger.info("Attempting to infer original shape from raw data...")
        
        # Try target channel folder first, then register channel folder
        possible_folders = [
            self.sample_dir / f"ch{self.signal_channel}",
            self.sample_dir / f"ch{self.register_channel}"
        ]
        
        for folder in possible_folders:
            if folder.exists() and folder.is_dir():
                tiff_files = sorted(list(folder.glob("*.tif*")))
                if tiff_files:
                    try:
                        first_img = tifffile.imread(str(tiff_files[0]))
                        # Shape is (Z, Y, X)
                        shape = (len(tiff_files),) + first_img.shape
                        logger.info("Found raw data in %s. Inferred shape: %s", folder, shape)
                        return shape
                    except Exception as e:
                        logger.error("Error reading %s: %s", folder, e)

        # No-TIFF production: fall back to the channel Zarr stores (Z, Y, X).
        possible_zarrs = [
            self.sample_dir / f"ch{self.signal_channel}.zarr",
            self.sample_dir / f"ch{self.register_channel}.zarr",
        ]
        # Metadata-only first: works for ANY v2 store regardless of codec/async
        # readability (plain-array stores included).
        try:
            from pipeline_modules.utils.zarr_io import read_zarr_shape

            for zarr_path in possible_zarrs:
                if zarr_path.exists():
                    shape = read_zarr_shape(zarr_path)
                    if shape:
                        logger.info("Inferred shape from zarr metadata %s: %s", zarr_path, shape)
                        return tuple(int(v) for v in shape)
        except Exception as exc:  # noqa: BLE001 - fall through to data-open path
            logger.debug("Metadata shape inference failed: %s", exc)
        for zarr_path in possible_zarrs:
            if zarr_path.exists():
                try:
                    from pipeline_modules.segmentation.zarr_utils import open_zarr_dataset

                    shape = tuple(int(v) for v in open_zarr_dataset(zarr_path).shape)
                    logger.info("Found raw data in %s. Inferred shape: %s", zarr_path, shape)
                    return shape
                except Exception as e:
                    logger.error("Error reading %s: %s", zarr_path, e)

        return None
    
    def _load_tiff_stack(self, folder_path: Path) -> np.ndarray:
        """加载TIFF栈"""
        tiff_files = sorted(folder_path.glob('*.tif*'))
        stack = [tifffile.imread(f) for f in tiff_files]
        return np.stack(stack, axis=0)

    def _save_volume_as_tiff(self, data: Union[ants.ANTsImage, np.ndarray], output_dir: Path, prefix: str = "image"):
        """通用保存 TIFF 栈方法"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if isinstance(data, ants.ANTsImage):
            arr = data.numpy()
            # ANTs: (X, Y, Z) -> TIFF: (Z, Y, X)
            arr = np.transpose(arr, (2, 1, 0))
        else:
            arr = data
            
        # Ensure 3D (Z, Y, X) - each slice along Z is (Y, X)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {arr.shape}")

        output_dtype = ensure_label_storage_dtype(arr) if prefix in {"label", "mask"} else np.uint16
        logger.info("Saving dtype for %s: %s", prefix, output_dtype)
            
        logger.info("Saving %s TIFFs to %s (shape: %s)...", prefix, output_dir, arr.shape)
        read_batch = resolve_slice_batch(None, default=16)
        worker_count = resolve_stack_workers(0)
        jobs: list[dict[str, object]] = []
        for start, end in iter_batch_ranges(int(arr.shape[0]), read_batch):
            paths = [output_dir / f"{prefix}_{z_index:04d}.tiff" for z_index in range(start, end)]
            jobs.append(
                {
                    "arr": arr,
                    "start": start,
                    "end": end,
                    "paths": paths,
                    "dtype": output_dtype,
                    "compression": "lzw",
                }
            )
        run_bounded_batches(
            jobs,
            _write_tiff_volume_batch,
            worker_count=worker_count,
            progress_total=int(arr.shape[0]),
            desc=f"Save {prefix} TIFFs",
            unit="slice",
        )

    def _perform_registration(self, fixed: ants.ANTsImage, moving: ants.ANTsImage, 
                            reg_type: str, **kwargs) -> Dict:
        """通用配准核心逻辑"""
        logger.info("Performing %s registration...", reg_type)
        logger.info("--- METADATA VERIFICATION ---")
        logger.info("Fixed Image  | Shape: %s, Spacing: %s, Origin: %s, Direction: %s", fixed.shape, fixed.spacing, fixed.origin, fixed.direction)
        logger.info("Moving Image | Shape: %s, Spacing: %s, Origin: %s, Direction: %s", moving.shape, moving.spacing, moving.origin, moving.direction)
        logger.info("Constraining: reflection disabled (orientation is manually aligned)")
        
        return ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=reg_type,
            grad_step=self.grad_step,
            reg_iterations=self.syn_iterations,
            aff_random_sampling_rate=0.5,
            aff_do_reflection=False,
            syn_metric=self.syn_metric,
            **kwargs
        )

    def _apply_n4_preprocess(self, fixed: ants.ANTsImage) -> ants.ANTsImage:
        """N4 bias correction (mask-constrained, SimpleITK) before matching.

        Uses the DL brain_mask.nii.gz written next to the registration
        volume (zarr_to_registration_nii --brain_mask); skips with a warning
        when absent.
        """
        import nibabel as nib

        mask_path = self.sample_dir / f"ch{self.register_channel}_downsample" / "brain_mask.nii.gz"
        if not mask_path.exists():
            logger.warning("N4 skipped: brain mask not found at %s", mask_path)
            return fixed
        mask = np.asanyarray(nib.load(str(mask_path)).dataobj) > 0
        started = time.time()
        corrected = n4_bias_correct_masked(fixed.numpy(), mask, fixed.spacing)
        logger.info("N4 bias correction done in %.0fs (mask=%s)", time.time() - started, mask_path.name)
        return ants.from_numpy(
            corrected.astype(np.float32),
            spacing=fixed.spacing,
            origin=fixed.origin,
            direction=fixed.direction,
        )

    def _load_registration_mask(self):
        """Load the optional brain_mask.nii.gz on the registration grid.

        Passed to ants.registration so the metric only sees in-brain voxels
        (same file the masked N4 uses). Returns None when absent — standalone
        reg dirs without a brain mask keep the unmasked behavior.
        """
        mask_path = self.sample_dir / f"ch{self.register_channel}_downsample" / "brain_mask.nii.gz"
        if not mask_path.exists():
            logger.warning("mask_registration on but mask not found at %s; proceeding unmasked", mask_path)
            return None
        mask = _ants_image_read(mask_path)
        mask.set_direction(np.eye(3))
        if tuple(mask.shape) != tuple(self.register_image.shape):
            raise ValueError(
                f"brain_mask shape {mask.shape} does not match registration image {self.register_image.shape}"
            )
        logger.info(
            "Registration mask loaded: %s (in-mask %.1f%%)",
            mask_path.name,
            100.0 * float(np.count_nonzero(mask.numpy()) / mask.numpy().size),
        )
        return mask

    def _run_rigid_preflight_qc(self, fixed: ants.ANTsImage, moving: ants.ANTsImage) -> None:
        """Fast rigid pre-pass (~20s) + QC image for early failure detection.

        Diagnostic only: its transform is NOT chained into the main
        registration; a bad rigid overlay here means the run should be
        cancelled instead of waiting out the full SyN.
        """
        started = time.time()
        rigid = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform="Rigid",
            aff_metric="mattes",
            aff_iterations=[60, 30, 15, 5],
        )
        out_png = self.sample_dir / "qc" / "registration_rigid_check.png"
        render_alignment_check_png(
            fixed, rigid["warpedmovout"], out_png,
            "rigid pre-check: sample | rigid-warped atlas | overlay | diff",
        )
        logger.info(
            "Rigid pre-check done in %.0fs -> %s", time.time() - started, out_png
        )

    def register(self, mode: str = 'atlas2image', registration_type: str = 'SyNRA', **kwargs) -> Dict:
        """执行配准"""
        if mode not in ['atlas2image', 'image2atlas']:
            raise ValueError(f"Invalid mode: {mode}")

        self._maybe_auto_orient()
        fixed = self.register_image
        if self.n4_preprocess:
            fixed = self._apply_n4_preprocess(fixed)

        # Histogram matching (Sample matches Atlas); optional for
        # edge-focused variants (CC metric works on raw intensities).
        if self.histogram_matching:
            logger.info("Performing histogram matching (Sample -> Atlas)...")
            self.register_image = ants.histogram_match_image(fixed, self.atlas_image)
        else:
            logger.info("Histogram matching disabled by config; registering raw N4 output.")
            self.register_image = fixed

        if mode == 'atlas2image':
            if self.rigid_preflight_qc:
                self._run_rigid_preflight_qc(self.register_image, self.atlas_image)
            logger.info("Mode: Atlas -> Image")
            reg_kwargs = dict(kwargs)
            if self.mask_registration:
                mask_img = self._load_registration_mask()
                if mask_img is not None:
                    # fixed = sample: restrict the metric to brain-mask voxels
                    reg_kwargs['mask'] = mask_img
                    reg_kwargs['mask_all_stages'] = True
            reg_result = self._perform_registration(
                fixed=self.register_image,
                moving=self.atlas_image,
                reg_type=registration_type,
                **reg_kwargs
            )
            try:
                render_alignment_check_png(
                    self.register_image,
                    reg_result['warpedmovout'],
                    self.sample_dir / "qc" / "registration_final_check.png",
                    "final check: sample | SyN-warped atlas | overlay | diff",
                )
            except Exception:
                logger.exception("final registration QC render failed (non-fatal)")

            # Apply transform to Atlas Label
            warped_label = ants.apply_transforms(
                fixed=self.register_image,
                moving=self.atlas_label,
                transformlist=reg_result['fwdtransforms'],
                interpolator='nearestNeighbor'
            )

            return {
                'warped_image': reg_result['warpedmovout'],
                'warped_label': warped_label,
                'transforms': reg_result,
                'mode': mode
            }
            
        else: # image2atlas
            logger.info("Mode: Image -> Atlas")
            reg_kwargs = dict(kwargs)
            if self.mask_registration:
                mask_img = self._load_registration_mask()
                if mask_img is not None:
                    # fixed = atlas here: the sample side is the moving image
                    reg_kwargs['moving_mask'] = mask_img
                    reg_kwargs['mask_all_stages'] = True
            reg_result = self._perform_registration(
                fixed=self.atlas_image,
                moving=self.register_image,
                reg_type=registration_type,
                **reg_kwargs
            )
            
            # Simplified: Target image warping logic moved to analysis/heatmap program
            logger.info("Note: Target image warping logic has been moved to the analysis program.")
            
            return {
                'warped_image': reg_result['warpedmovout'],
                'warped_label': None,
                'atlas_label': self.atlas_label,
                'transforms': reg_result,
                'mode': mode
            }

    def upsample_label_chunked(self, label_image: ants.ANTsImage, output_dir: str, 
                             method: str = 'nearest', chunk_size: int = 50,
                             label_id_lut: np.ndarray | None = None,
                             *,
                             max_workers: int = 0,
                             slice_batch: int | None = None,
                             zarr_output: Path | None = None) -> None:
        """分块上采样标签图像 - 强制对齐到原始尺寸

        ``zarr_output`` given: the label is upsampled chunk-by-chunk straight
        into a new Zarr (same layout/attrs as the TIFF->Zarr conversion) and
        ``output_dir`` is ignored. Without it the legacy TIFF stack is written.
        """
        _ = method, chunk_size
        if zarr_output is None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        arr = label_image.numpy()
        # ANTs numpy is (X, Y, Z); pipeline volumes are saved as (Z, Y, X).
        source_volume = self._drop_excluded_ids(decode_label_codes(np.transpose(arr, (2, 1, 0)), label_id_lut))
        
        source_shape = source_volume.shape
        target_shape = self.original_shape # (Z, Y, X)
        output_dtype = ensure_label_storage_dtype(source_volume)
        
        logger.info("Upsampling from %s to %s...", source_shape, target_shape)
        logger.debug("ANTs raw shape = %s, after transpose = %s", arr.shape, source_volume.shape)
        logger.info("Preserving label dtype as %s", output_dtype)
        
        # Z-axis mapping: For each target slice i, which source slice does it correspond to?
        z_indices = np.round(np.linspace(0, source_shape[0] - 1, target_shape[0])).astype(int)
        target_xy = (target_shape[2], target_shape[1])  # (X, Y) for cv2.resize

        read_batch = resolve_slice_batch(slice_batch, default=16)
        worker_count = resolve_stack_workers(max_workers)

        if zarr_output is not None:
            self._write_upsampled_label_zarr(
                zarr_output, source_volume, z_indices, target_shape, output_dtype,
                worker_count=worker_count,
            )
            logger.info("Saved %d slices to %s", len(z_indices), zarr_output)
            return

        logger.info(
            "Upsampling with %d worker(s), %d slice(s) per batch",
            worker_count,
            read_batch,
        )

        jobs: list[dict[str, object]] = []
        for start, end in iter_batch_ranges(len(z_indices), read_batch):
            jobs.append(
                {
                    "source_volume": source_volume,
                    "z_indices": z_indices[start:end],
                    "target_start": start,
                    "target_xy": target_xy,
                    "dtype": output_dtype,
                    "output_dir": output_path,
                    "compression": "lzw",
                }
            )

        run_bounded_batches(
            jobs,
            _upsample_label_batch,
            worker_count=worker_count,
            progress_total=len(z_indices),
            desc="Upsampling slices",
            unit="slice",
        )
            
        logger.info("Saved %d slices to %s", len(z_indices), output_path)

    def _write_upsampled_label_zarr(
        self, zarr_path: Path, source_volume: np.ndarray, z_indices: np.ndarray,
        target_shape: Tuple[int, int, int], output_dtype, *, worker_count: int,
    ) -> None:
        """Upsampled label written into a fresh Zarr store, one whole chunk per job.

        Each Zarr chunk is computed from the source by direct index lookup and
        written once in full, so peak memory is a few chunks regardless of brain
        size, and no chunk is ever read-modify-written.
        """
        from pipeline_modules.utils.zarr_io import (
            create_array,
            ome_ngff_multiscales,
            open_output_group,
        )

        root = open_output_group(zarr_path)
        dataset = create_array(
            root,
            "0",
            shape=tuple(int(v) for v in target_shape),
            chunks=tuple(self.zarr_chunk_size),
            dtype=output_dtype,
            compressor="default",
        )
        root.attrs["multiscales"] = ome_ngff_multiscales(["0"], ndim=3)

        cz, cy, cx = (int(v) for v in self.zarr_chunk_size)
        tz, ty, tx = (int(v) for v in target_shape)
        chunk_jobs = [
            (iz, iy, ix)
            for iz in range(-(-tz // cz))
            for iy in range(-(-ty // cy))
            for ix in range(-(-tx // cx))
        ]
        base_job: dict[str, object] = {
            "dataset": dataset,
            "source_volume": source_volume,
            "z_indices": z_indices,
            "chunk_shape": (cz, cy, cx),
            "dst_shape": (tz, ty, tx),
            "dtype": output_dtype,
        }
        logger.info(
            "Upsampling %d slices chunk-wise into %s: %d chunk(s) of %s with %d worker(s)",
            len(z_indices), zarr_path, len(chunk_jobs), (cz, cy, cx), worker_count,
        )
        run_bounded_batches(
            [ {**base_job, "chunk_index": idx} for idx in chunk_jobs ],
            _write_upsampled_label_chunk,
            worker_count=worker_count,
            progress_total=len(chunk_jobs),
            desc="Upsampling label chunks",
            unit="chunk",
        )

    def _write_ds_brain_mask_cache(self, warped_label, cache_path: Path) -> None:
        """Write the factor-4 brain-mask cache derived from the warped label.

        Computed from the registration-resolution source (seconds) instead of
        re-streamming the full-resolution upsampled label.
        """
        arr = warped_label.numpy()
        label_zyx = np.transpose(arr, (2, 1, 0))
        lut = getattr(self, "atlas_label_id_lut", None)
        if lut is not None:
            label_zyx = decode_label_codes(label_zyx, lut)     # registration passes the encoded image
        source_mask = self._drop_excluded_ids(label_zyx) != 0
        z_indices = np.round(
            np.linspace(0, source_mask.shape[0] - 1, self.original_shape[0])
        ).astype(int)
        spacing_xyz = tuple(float(s) for s in warped_label.spacing)
        spacing_zyx = spacing_xyz[::-1]
        target = tuple(int(v) for v in self.original_shape)
        ds_spacing_um = [
            spacing_zyx[i] * target[i] / source_mask.shape[i] * DS_FACTOR
            for i in range(3)
        ]
        write_brain_mask_ds_from_source(
            source_mask, z_indices, target, cache_path, spacing_zyx_um=ds_spacing_um
        )
        logger.info("Wrote factor-%d brain-mask cache: %s", DS_FACTOR, cache_path)

    def save_registration_results(self, results: Dict, save_transforms: bool = False, 
                                save_registered_image: bool = False) -> None:
        """保存配准结果"""
        mode = results['mode']
        
        # 1. Save Warped Label / Mask
        if results.get('warped_label') is not None:
            if mode == 'atlas2image':
                # Upsample atlas label to original space
                # Save once per sample so all signal channels can reuse the same atlas label
                label_dir = self.sample_dir / "upsampled_atlas_label"
                label_zarr = self.sample_dir / "upsampled_atlas_label.zarr"
                need_tiff = self.save_upsampled_label or self.save_upsampled_label_zarr
                if not need_tiff:
                    logger.info(
                        "Skipping upsampled atlas label output "
                        "(registration.save_upsampled_label=false, save_upsampled_label_zarr=false)."
                    )
                elif not self.save_upsampled_label:
                    # Zarr only: upsample straight into the store. No TIFF stack
                    # is written and read back (that round trip asked for 222 GiB
                    # of RAM on a large brain and doubled the wall time).
                    label_zarr = self.sample_dir / "upsampled_atlas_label.zarr"
                    if label_dir.exists():
                        shutil.rmtree(label_dir)
                    if label_zarr.exists():
                        shutil.rmtree(label_zarr)
                    self.upsample_label_chunked(
                        results['warped_label'],
                        str(label_dir),
                        label_id_lut=self.atlas_label_id_lut,
                        zarr_output=label_zarr,
                    )
                else:
                    # Label outputs are derived from THIS registration run:
                    # stale files from an earlier registration (e.g. before a
                    # flip_atlas fix) must never survive a re-registration.
                    # Delete-then-regenerate instead of skip-if-exists (the
                    # skip kept a pre-flip label on disk through every rerun;
                    # hit 2026-10-22 on d21/d22).
                    if label_dir.exists():
                        shutil.rmtree(label_dir)
                    self.upsample_label_chunked(
                        results['warped_label'],
                        str(label_dir),
                        label_id_lut=self.atlas_label_id_lut,
                    )

                    if self.save_upsampled_label_zarr:
                        if label_zarr.exists():
                            shutil.rmtree(label_zarr)
                        if convert_tiff_to_zarr is None:
                            raise RuntimeError("TIFF-to-Zarr conversion support is unavailable.")
                        convert_tiff_to_zarr(
                            label_dir,
                            label_zarr,
                            chunk_size=self.zarr_chunk_size,
                            dataset_name="0",
                        )

                if self.save_upsampled_label_zarr and label_zarr.exists():
                    from pipeline_modules.utils.zarr_io import mark_ngff_label

                    mark_ngff_label(label_zarr)
                    logger.info(
                        "Marked label Zarr as NGFF Labels (opens in napari): %s",
                        label_zarr,
                    )

                if self.registration_config.get("save_upsampled_label_hemisphere_zarr", False):
                    hemisphere_zarr = self.sample_dir / "atlas_label_hemisphere.zarr"
                    if hemisphere_zarr.exists():
                        shutil.rmtree(hemisphere_zarr)
                    from pipeline_modules.registration.atlas_label_to_hemisphere import (
                        convert_hemisphere_from_transform,
                    )

                    # Warp the standard-space midline with this
                    # registration's own transform (in-memory objects).
                    convert_hemisphere_from_transform(
                        self.sample_dir,
                        hemisphere_zarr,
                        atlas_label_tiff=self.atlas_label_path,
                        transformlist=results["transforms"]["fwdtransforms"],
                        fixed_image=self.register_image,
                        target_shape=self.original_shape,
                        # Hemisphere painting must see the same atlas
                        # orientation as registration; otherwise an ML
                        # flip swaps left/right in the output labels.
                        flip_axes=axes_from_flip(self.effective_flip_atlas),
                        # regions excluded from the registration must not
                        # survive in the left/right label either
                        label_zyx=self._drop_excluded_ids(decode_label_codes(
                            np.transpose(results["warped_label"].numpy(), (2, 1, 0)), self.atlas_label_id_lut
                        )),
                        # NOTE: do NOT pass self.atlas_image here — its
                        # direction was forced to identity AFTER the label
                        # image was created; the label warp used the
                        # original atlas direction, and so must this.
                    )

                if self.save_upsampled_label_zarr and label_zarr.exists():
                    brain_mask_cache = brain_mask_ds_path(label_zarr)
                    if not brain_mask_cache.exists():
                        self._write_ds_brain_mask_cache(results["warped_label"], brain_mask_cache)

                if not self.save_upsampled_label and label_dir.exists():
                    shutil.rmtree(label_dir)
                    logger.info("Removed intermediate upsampled atlas label TIFF stack: %s", label_dir)
            else:
                # Save warped mask (already in atlas space)
                mask_dir = self.sample_dir / f"ch{self.signal_channel}_warped_mask"
                # For image2atlas, warped_label is actually the warped sample mask
                # We need to be careful about dimensions. 
                # warped_label is an ANTsImage. _save_volume_as_tiff handles it.
                self._save_volume_as_tiff(results['warped_label'], mask_dir, prefix="mask")

        # 2. Save Warped Image
        if save_registered_image:
            image_dir = self.sample_dir / f"ch{self.register_channel}_warped_image"
            self._save_volume_as_tiff(results['warped_image'], image_dir, prefix="image")
            
            # Also save NIfTI
            nii_path = image_dir / f"{self.register_channel}_warped_image.nii.gz"
            warped_img = results['warped_image']
            ants.image_write(warped_img, str(nii_path)) # Use ants.image_write directly

        # 3. Save Transforms
        if save_transforms and 'transforms' in results:
            transforms_dir = self.sample_dir / "transforms"
            transforms_dir.mkdir(exist_ok=True)
            # Remove previous-generation transforms first: reruns used to APPEND
            # new fwd_*/inv_* files next to the old ones, and every consumer
            # globs fwd_*/inv_* sorted by index -- a mixed old+new chain silently
            # corrupts all downstream warps (hit 2026-10-20: d21/d22 flip rerun
            # left two generations and the v2 label came out misaligned).
            for stale in transforms_dir.glob("fwd_*"):
                stale.unlink()
            for stale in transforms_dir.glob("inv_*"):
                stale.unlink()

            # Save Forward Transforms
            if 'fwdtransforms' in results['transforms']:
                for i, transform in enumerate(results['transforms']['fwdtransforms']):
                    if os.path.exists(transform):
                        shutil.copy(transform, transforms_dir / f"fwd_{i}_{os.path.basename(transform)}")
            
            # Save Inverse Transforms (Crucial for Heatmap/Image2Atlas later)
            if 'invtransforms' in results['transforms']:
                for i, transform in enumerate(results['transforms']['invtransforms']):
                    if os.path.exists(transform):
                        shutil.copy(transform, transforms_dir / f"inv_{i}_{os.path.basename(transform)}")

    def check_and_run_density_analysis(self, results: Dict):
        """检查并运行密度分析"""
        mask_folder = self.sample_dir / f"ch{self.signal_channel}_downsample_mask"
        
        if mask_folder.exists() and results.get('warped_label') is not None:
            logger.info("Found mask folder: %s. Starting density analysis...", mask_folder)
            
            # Save downsampled atlas label (registered)
            downsampled_label_dir = self.sample_dir / f"ch{self.signal_channel}_atlas_label_downsampled"
            self._save_volume_as_tiff(results['warped_label'], downsampled_label_dir, prefix="label")
            
            try:
                analyzer = BrainDensityAnalyzer(self.density_cfg_path)
                analysis_results = analyzer.analyze(str(mask_folder), str(downsampled_label_dir))
                
                output_excel = self.sample_dir / f"density_analysis_ch{self.signal_channel}.xlsx"
                analyzer.write_to_excel(analysis_results, str(output_excel))
                logger.info("Density analysis completed. Saved to %s", output_excel)
            except Exception as e:
                logger.error("Error during density analysis: %s", e)
                import traceback
                traceback.print_exc()
        elif not mask_folder.exists():
            logger.info("Density analysis skipped. Mask folder %s not found.", mask_folder)

    def run_full_pipeline(self, mode: str = 'atlas2image', registration_type: str = 'SyNRA',
                         save_registered_image: bool = True, save_transforms: bool = False) -> None:
        """运行完整流程"""
        results = self.register(mode, registration_type)
        self.save_registration_results(results, save_transforms, save_registered_image)
        
        # Density analysis is now handled by main.py
        # if mode == 'atlas2image':
        #     self.check_and_run_density_analysis(results)


def main():
    import argparse
    import sys as _sys
    
    parser = argparse.ArgumentParser(description="Bidirectional registration between Allen atlas and LSFM images")
    parser.add_argument('--signal_channel', required=True, help='Signal channel (e.g. 0)')
    parser.add_argument('--sample_dir', required=True, help='Sample root directory')
    parser.add_argument('--atlas_image', required=True, help='Allen atlas image path')
    parser.add_argument('--atlas_label', required=True, help='Allen atlas label path')
    parser.add_argument('--register_channel', required=True, help='Registration channel')
    parser.add_argument('--save_registered_image', action='store_true', help='Save registered image')
    parser.add_argument('--mode', default='atlas2image', choices=['atlas2image', 'image2atlas'], help='Direction')
    parser.add_argument('--registration_type', default='SyNRA', choices=['Rigid', 'Affine', 'SyN', 'SyNRA', 'ElasticSyN'])
    parser.add_argument('--upsample_method', default='nearest', choices=['nearest', 'linear', 'cubic', 'quintic'])
    parser.add_argument('--chunk_size', type=int, default=50, help='Chunk size for upsampling')
    parser.add_argument('--save_transforms', action='store_true', help='Save transforms')
    parser.add_argument('--density_cfg', help='Density analysis config path')
    parser.add_argument('--config', help='Path to main config.json')
    parser.add_argument(
        '--json_logs',
        action='store_true',
        help='Emit NDJSON log records to stderr instead of plain text',
    )
    
    args = parser.parse_args()

    if args.json_logs:
        class _JsonFormatter(logging.Formatter):
            def format(self, record):
                return json.dumps({
                    "level": record.levelname,
                    "logger": record.name,
                    "message": record.getMessage(),
                })
        _handler = logging.StreamHandler(_sys.stderr)
        _handler.setFormatter(_JsonFormatter())
        logging.root.addHandler(_handler)
        logging.root.setLevel(logging.INFO)
    else:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        _started_at = time.time()

        # Load original shape if exists
        original_shape = None
        origin_shape_path = Path(args.sample_dir) / 'original_shape.json'
        if origin_shape_path.exists():
            with open(origin_shape_path, 'r', encoding='utf-8') as f:
                original_shape = tuple(json.load(f)['original_shape'])
            logger.info('Loaded original shape from %s: %s', origin_shape_path, original_shape)
        else:
            logger.info('Info: %s not found. Will infer original shape from raw data.', origin_shape_path)
        
        registrator = BidirectionalRegistration(
            args.sample_dir, args.signal_channel, args.atlas_image, args.atlas_label,
            args.register_channel, original_shape, args.density_cfg, args.config
        )
        
        registrator.run_full_pipeline(
            args.mode, args.registration_type, args.save_registered_image, args.save_transforms
        )

        # Write run manifest
        if write_run_manifest is not None:
            sample_dir = Path(args.sample_dir)
            _output_files = []
            label_dir = sample_dir / "upsampled_atlas_label"
            if label_dir.exists():
                _output_files.append(label_dir)
            label_zarr = sample_dir / "upsampled_atlas_label.zarr"
            if label_zarr.exists():
                _output_files.append(label_zarr)
            for qc_name in ("registration_rigid_check.png", "registration_final_check.png"):
                qc_png = sample_dir / "qc" / qc_name
                if qc_png.exists():
                    _output_files.append(qc_png)
            write_run_manifest(
                sample_dir,
                module="registration.ANTs_registration",
                entrypoint="run_full_pipeline",
                inputs={
                    "sample_dir": args.sample_dir,
                    "signal_channel": args.signal_channel,
                    "register_channel": args.register_channel,
                    "mode": args.mode,
                    "registration_type": args.registration_type,
                    "config": args.config,
                },
                outputs=_output_files,
                started_at=_started_at,
            )

        logger.info("Registration pipeline completed.")
    except Exception as exc:
        if PipelineError is not None and isinstance(exc, PipelineError):
            print(json.dumps({"error_code": exc.code.value, "message": str(exc.message)}), file=_sys.stderr)
            _sys.exit(exc.exit_code)
        logger.exception("Unhandled error: %s", exc)
        _sys.exit(1)


if __name__ == "__main__":
    main()
