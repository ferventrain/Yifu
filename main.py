import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))
PYTHON_EXE = sys.executable

from pipeline_modules.utils.step_markers import mark_step_complete, step_or_legacy_complete


def _marker_check(outputs, inputs, payload, outputs_present):
    """step_or_legacy_complete with a stub lane: always incomplete so every
    step still builds and records its command."""
    if _STUB["enabled"]:
        return False, "stub mode"
    return step_or_legacy_complete(outputs, inputs, payload, outputs_present)


def _mark_done(outputs, inputs, payload):
    """mark_step_complete with a stub lane: touch the declared outputs (empty
    files; directories get a ``.stub`` placeholder) so downstream exists()
    gates keep the wiring flowing without running anything."""
    if not _STUB["enabled"]:
        mark_step_complete(outputs, inputs, payload)
        return
    for raw in outputs:
        path = Path(raw)
        if path.suffix in {"", ".zarr"}:
            path.mkdir(parents=True, exist_ok=True)
            if not any(path.iterdir()):
                (path / ".stub").touch()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

MAIN_PIPELINE_REGISTRATION_MODE = "atlas2image"
PIPELINE_STEP_COUNT = 6
_PROGRESS = None
_STEP_TOTAL = PIPELINE_STEP_COUNT
_RUN_STARTED_AT = time.time()

#: Stub-run state: when enabled, every shell command is recorded and skipped
#: (no algorithm runs) while each step still touches its declared outputs, so
#: the whole 6-step wiring is exercised in seconds on a bare sample dir.
_STUB = {"enabled": False, "commands": []}


def print_pipeline_banner(sample_dir, config_path):
    print("\n" + "=" * 60)
    print("LSFM Pipeline")
    print(f"  Sample : {sample_dir}")
    print(f"  Config : {config_path}")
    print("=" * 60)


def print_step(step_num, title):
    print(f"\n{'-' * 60}")
    print(f"Step {step_num}/{_STEP_TOTAL}: {title}")
    print("-" * 60)
    if _PROGRESS is not None:
        _PROGRESS.begin_step(step_num, title)


def print_skip(reason):
    print(f"  SKIP: {reason}")
    if _PROGRESS is not None:
        _PROGRESS.note(f"SKIP: {reason}")
        _PROGRESS.mark_current_skipped()


def print_note(message):
    print(f"  NOTE: {message}")
    if _PROGRESS is not None:
        _PROGRESS.note(message)


def module_id_from_command(cmd: str):
    """pipeline_modules.<a>.<b>... inside a command -> '<a>.<b>...' (None if absent)."""
    match = re.search(r"pipeline_modules\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)", str(cmd))
    return match.group(1) if match else None


def run_command(cmd, desc, *, show_command=True):
    """Run a shell command, sampling the child process-tree memory so every
    step records its peak (progress step + job record + PM 资源面板)."""
    if _STUB["enabled"]:
        _STUB["commands"].append({"desc": desc, "cmd": cmd})
        print(f"  STUB: {desc}")
        if _PROGRESS is not None:
            _PROGRESS.note(f"STUB: {desc}")
        return

    print(f"\n  >> {desc}")
    if show_command:
        print(f"     Command: {cmd}")

    from pipeline_modules.harness.proc import tree_memory_mb

    proc = subprocess.Popen(cmd, shell=True)
    peak_mb = 0.0
    while True:
        mem = tree_memory_mb(proc.pid)
        if mem is not None and mem > peak_mb:
            peak_mb = mem
        if proc.poll() is not None:
            break
        time.sleep(5.0)
    if peak_mb > 0 and _PROGRESS is not None:
        _PROGRESS.record_step_peak(peak_mb)
        module_id = module_id_from_command(cmd)
        if module_id:
            _PROGRESS.annotate_current_module(module_id)
    if proc.returncode != 0:
        print(f"  ERROR: command failed (exit {proc.returncode})")
        sys.exit(1)


def load_config(config_path):
    """Load JSON config (partial run-configs inherit missing keys from the
    sample's config.json, then the cfos template)."""
    from pipeline_modules.utils.config_layering import resolve_partial_config

    _path, cfg = resolve_partial_config(config_path)
    return cfg


def resolve_project_path(path_value):
    """Resolve config paths: ${YIFU_DATA_DIR}/..., absolute, or repo-relative."""
    from pipeline_modules.utils.data_paths import expand_config_path

    return expand_config_path(path_value, project_root_override=project_root)


def directory_has_files(path):
    return path.exists() and any(path.iterdir())


def format_csv(values):
    return ",".join(map(str, values))


def remove_path(path):
    path = Path(path)
    if not path.exists():
        return
    if path.is_dir():
        for child in path.iterdir():
            remove_path(child)
        path.rmdir()
    else:
        path.unlink()


def newest_mtime(path):
    path = Path(path)
    if not path.exists():
        return None
    if path.is_file():
        return path.stat().st_mtime
    newest = path.stat().st_mtime
    for child in path.rglob("*"):
        try:
            newest = max(newest, child.stat().st_mtime)
        except OSError:
            continue
    return newest


def cfos_unet_checkpoint_path(model_cfg):
    checkpoint_value = str(model_cfg.get("checkpoint_path", "")).strip()
    if not checkpoint_value:
        return None
    return resolve_project_path(checkpoint_value)


def cfos_unet_outputs_are_stale(model_cfg, output_paths):
    if not model_cfg.get("rerun_if_model_updated", False):
        return False
    checkpoint_path = cfos_unet_checkpoint_path(model_cfg)
    if checkpoint_path is None:
        print("Warning: rerun_if_model_updated is enabled but checkpoint_path is empty.")
        return False
    if not checkpoint_path.exists():
        print(f"Warning: checkpoint not found for freshness check: {checkpoint_path}")
        return False
    checkpoint_mtime = checkpoint_path.stat().st_mtime
    existing_output_mtimes = [mtime for mtime in (newest_mtime(path) for path in output_paths if path) if mtime is not None]
    if not existing_output_mtimes:
        return True
    return checkpoint_mtime > min(existing_output_mtimes)


def spotiflow_model_mtime(model_cfg):
    model_value = str(model_cfg.get("model_dir", "model/spotiflow")).strip()
    if not model_value:
        return None
    model_path = Path(model_value)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    if not model_path.exists():
        return None

    model_files = [
        model_path / f"{model_cfg.get('which', 'best')}.pt",
        model_path / "config.yaml",
        model_path / "thresholds.yaml",
    ]
    existing_mtimes = [path.stat().st_mtime for path in model_files if path.exists()]
    if existing_mtimes:
        return max(existing_mtimes)

    existing_file_mtimes = [path.stat().st_mtime for path in model_path.rglob("*") if path.is_file()]
    if existing_file_mtimes:
        return max(existing_file_mtimes)
    return model_path.stat().st_mtime


def spotiflow_outputs_are_stale(model_cfg, output_paths):
    if not model_cfg.get("rerun_if_model_updated", True):
        return False
    model_mtime = spotiflow_model_mtime(model_cfg)
    if model_mtime is None:
        print("Warning: Spotiflow model folder not found for freshness check.")
        return False
    existing_output_mtimes = [mtime for mtime in (newest_mtime(path) for path in output_paths if path) if mtime is not None]
    if not existing_output_mtimes:
        return True
    return model_mtime > min(existing_output_mtimes)


def run_tiff_to_zarr(input_path, output_path, chunk_size, desc):
    chunk_str = format_csv(chunk_size)
    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.preprocessing.tiff_to_zarr '
        f'--input "{input_path}" '
        f'--output "{output_path}" '
        f'--chunk_size "{chunk_str}"'
    )
    run_command(cmd, desc)


def resolve_density_cfg_path(analysis_cfg):
    density_cfg_raw = analysis_cfg.get(
        "density_config",
        "pipeline_modules/registration/Region_Csv_Rev2_updated.CSV",
    )
    density_cfg_path = Path(density_cfg_raw)
    if not density_cfg_path.is_absolute():
        density_cfg_path = project_root / density_cfg_path

    if density_cfg_path.exists():
        return density_cfg_path

    fallback_density_cfg = (
        project_root / "pipeline_modules" / "registration" / "Region_Csv_Rev2_updated.CSV"
    )
    if fallback_density_cfg.exists():
        return fallback_density_cfg

    print(f"Error: Density config not found: {density_cfg_path}")
    sys.exit(1)


def calculate_downsample_factor_str(input_res, target_res):
    try:
        factors = [source / target for source, target in zip(input_res, target_res)]
    except Exception as exc:
        raise ValueError(f"Failed to calculate downsample factors: {exc}") from exc

    factors_zyx = factors[::-1]
    return ",".join(f"{factor:.4f}" for factor in factors_zyx)


def ensure_signal_tiff_dir(sample_dir, signal_ch, preprocessing_cfg, *, output_dir=None):
    from pipeline_modules.preprocessing.preprocessor import Preprocessor

    raw_tiff_dir = sample_dir / f"ch{signal_ch}"
    current_signal_tiff_dir = raw_tiff_dir

    preprocessor = Preprocessor(preprocessing_cfg)
    if preprocessor.steps:
        enhanced_dir = Path(output_dir) if output_dir is not None else sample_dir / f"ch{signal_ch}_preprocessed"
        if _STUB["enabled"]:
            print(f"  STUB: preprocess {len(preprocessor.steps)} step(s) over {current_signal_tiff_dir}")
        else:
            success = preprocessor.process_folder(
                input_folder=current_signal_tiff_dir,
                output_folder=enhanced_dir,
                max_workers=None,
                resume=True,
            )
            if not success:
                print("Preprocessing failed, exiting.")
                sys.exit(1)
        current_signal_tiff_dir = enhanced_dir
    else:
        print_note("No TIFF enhancement steps enabled; using raw signal channel.")

    return current_signal_tiff_dir


def ensure_signal_zarr(sample_dir, signal_ch, signal_tiff_dir, zarr_cfg):
    zarr_path = sample_dir / f"ch{signal_ch}.zarr"
    payload = {"step": "signal_zarr", "chunk_size": list(zarr_cfg["chunk_size"])}

    complete, reason = _marker_check([zarr_path], [signal_tiff_dir], payload, lambda: zarr_path.exists())
    if complete:
        print_skip(f"Signal Zarr up to date ({reason}): {zarr_path}")
    else:
        if zarr_path.exists():
            print_note(f"Signal Zarr exists but {reason}; rebuilding to avoid a partial store.")
        run_tiff_to_zarr(
            signal_tiff_dir,
            zarr_path,
            zarr_cfg["chunk_size"],
            "3.3 Convert signal TIFF to Zarr",
        )
        _mark_done([zarr_path], [signal_tiff_dir], payload)

    return zarr_path


def ensure_brain_mask_dl(sample_dir, reg_ch, reg_cfg):
    """Optional DL whole-brain mask; opt in explicitly, OFF by default.

    Runs the aind-brain-segmentation fusion3 model on ch{reg}_downsampled.zarr
    and writes ch{reg}_brain_mask_dl.zarr on the same grid only when the
    sample config explicitly sets registration.brain_mask_source="dl_fusion3".
    With the default (missing or "none") registration runs unmasked, with no
    mask zeroing and no brain_mask.nii.gz. The old Otsu halo mask mode has
    been removed and is never used as a fallback.
    """
    source = str(reg_cfg.get("brain_mask_source", "none") or "none").strip().lower()
    if source != "dl_fusion3":
        if source not in ("none", "off", "false", "disabled"):
            print_note(
                f"Brain mask OFF: registration.brain_mask_source={source!r} is not supported; "
                "only an explicit 'dl_fusion3' enables the DL brain mask (halo mask mode was removed)."
            )
        return None
    reg_downsampled_zarr = sample_dir / f"ch{reg_ch}_downsampled.zarr"
    if not reg_downsampled_zarr.exists():
        raise FileNotFoundError(
            f"registration.brain_mask_source='dl_fusion3' was explicitly requested, but "
            f"{reg_downsampled_zarr} is missing; the DL brain mask is opt-in and has no halo fallback."
        )
    mask_zarr = sample_dir / f"ch{reg_ch}_brain_mask_dl.zarr"
    model_name = Path(
        reg_cfg.get("brain_mask_model_path")
        or (project_root / "pipeline_modules/segmentation/models/smartspim_tissue_segmentation.safetensors")
    ).name
    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.brain_mask_aind '
        f'--sample_dir "{sample_dir}" --channel {int(reg_ch)}'
    )
    desc = "1.0 Registration brain mask (aind fusion3)"
    payload = {
        "step": "brain_mask_dl",
        "channel": int(reg_ch),
        "model": model_name,
        "threshold": 0.5,
    }
    complete, reason = _marker_check([mask_zarr], [reg_downsampled_zarr], payload, lambda: mask_zarr.exists())
    if complete:
        print_skip(f"DL brain mask up to date ({reason}): {mask_zarr}")
        return mask_zarr
    force = bool(reg_cfg.get("brain_mask_force_recompute", False))
    if mask_zarr.exists() and not force:
        # an existing mask is trusted: the DL mask depends on the coarse image,
        # not on metadata refreshes, so staleness alone never justifies a
        # ~1 h re-inference. Set registration.brain_mask_force_recompute=true
        # (or delete the mask zarr) to recompute deliberately.
        print_skip(f"DL brain mask exists ({reason}); skipping. Set registration."
                   f"brain_mask_force_recompute=true to recompute: {mask_zarr}")
        return mask_zarr
    if mask_zarr.exists():
        print_note(f"DL brain mask exists but {reason}; force_recompute=true, rebuilding.")
    run_command(cmd, desc)
    _mark_done([mask_zarr], [reg_downsampled_zarr], payload)
    return mask_zarr


def ensure_registration_downsample(sample_dir, reg_ch, input_res, target_res,
                                   brain_mask=None, brain_mask_erode=1):
    reg_downsample_dir = sample_dir / f"ch{reg_ch}_downsample"
    reg_nifti_path = reg_downsample_dir / "volume.nii.gz"

    brain_flag = ""
    if brain_mask:
        brain_flag = f' --brain_mask "{brain_mask}" --brain_mask_erode {int(brain_mask_erode)}'
    target_str = ",".join(f"{float(value):.4f}" for value in target_res)
    reg_tiff_dir = sample_dir / f"ch{reg_ch}"
    reg_zarr_path = sample_dir / f"ch{reg_ch}.zarr"
    reg_downsampled_zarr = sample_dir / f"ch{reg_ch}_downsampled.zarr"

    def _brain_payload(payload):
        if brain_mask:
            payload["brain_mask"] = str(brain_mask)
            payload["brain_mask_erode"] = int(brain_mask_erode)
        return payload

    # Resolve the source branch first so the completion marker can be checked
    # against the exact inputs/payload of the command that would run.
    if not reg_tiff_dir.exists() and reg_downsampled_zarr.exists():
        from pipeline_modules.preprocessing.zarr_to_registration_nii import resolve_input_resolution_xyz

        coarse_res, res_source = resolve_input_resolution_xyz(reg_downsampled_zarr, input_res)
        print_note(f"Coarse registration Zarr resolution {coarse_res} um (x,y,z) via {res_source}")
        input_str = ",".join(f"{value:.4f}" for value in coarse_res)
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.preprocessing.zarr_to_registration_nii '
            f'--input_zarr "{reg_downsampled_zarr}" '
            f'--output_nii "{reg_nifti_path}" '
            f'--input_resolution_xyz "{input_str}" '
            f'--target_resolution_xyz "{target_str}"'
            f" --overwrite{brain_flag}"
        )
        desc = "1.1 Downsample registration channel (from coarse Zarr)"
        source_input, payload = reg_downsampled_zarr, _brain_payload({
            "step": "registration_downsample",
            "variant": "coarse_zarr",
            "target_resolution_xyz": list(target_res),
        })
    elif not reg_tiff_dir.exists() and reg_zarr_path.exists():
        input_str = ",".join(f"{float(value):.4f}" for value in input_res)
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.preprocessing.zarr_to_registration_nii '
            f'--input_zarr "{reg_zarr_path}" '
            f'--output_nii "{reg_nifti_path}" '
            f'--input_resolution_xyz "{input_str}" '
            f'--target_resolution_xyz "{target_str}"'
            f" --overwrite{brain_flag}"
        )
        desc = "1.1 Downsample registration channel (from Zarr)"
        source_input, payload = reg_zarr_path, _brain_payload({
            "step": "registration_downsample",
            "variant": "zarr",
            "input_resolution_xyz": list(input_res),
            "target_resolution_xyz": list(target_res),
        })
    else:
        try:
            factor_str = calculate_downsample_factor_str(input_res, target_res)
            print_note(f"Downsample factors (z,y,x): {factor_str}")
        except ValueError as exc:
            print(f"Error calculating downsample factors from config: {exc}")
            sys.exit(1)

        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.preprocessing.downsample '
            f'--input_folder "{reg_tiff_dir}" '
            f'--factor "{factor_str}"'
        )
        desc = "1.1 Downsample registration channel"
        source_input, payload = reg_tiff_dir, {
            "step": "registration_downsample",
            "variant": "tiff",
            "input_resolution_xyz": list(input_res),
            "target_resolution_xyz": list(target_res),
        }

    complete, reason = _marker_check([reg_nifti_path], [source_input], payload, lambda: reg_nifti_path.exists())
    if complete:
        print_skip(f"Registration downsample up to date ({reason}): {reg_nifti_path}")
        return
    if reg_nifti_path.exists():
        print_note(f"Registration NIfTI exists but {reason}; rebuilding.")
    run_command(cmd, desc)
    _mark_done([reg_nifti_path], [source_input], payload)


def build_segmentation_command(seg_cfg, zarr_path, mask_zarr_path, probability_zarr_path=None):
    seg_method = seg_cfg["method"]

    if seg_method == "cellpose":
        cellpose_script = project_root / "pipeline_modules" / "segmentation" / "cellpose_distributed.py"
        if not cellpose_script.exists():
            print(f"Error: cellpose segmentation script not found: {cellpose_script}")
            sys.exit(1)
        cp_cfg = seg_cfg["cellpose"]
        return (
            f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.cellpose_distributed '
            f'--input_zarr "{zarr_path}" '
            f'--output_zarr "{mask_zarr_path}" '
            f'--workers {cp_cfg["workers"]} '
            f'--pretrained_model {cp_cfg["model"]} '
            f'--diameter {cp_cfg["diameter"]}'
        )

    if seg_method == "threshold":
        th_cfg = seg_cfg["threshold"]
        method = str(th_cfg.get("method", "global") or "global").strip().lower()
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.intensity_threshold_segmentor '
            f'--input_zarr "{zarr_path}" '
            f'--output_zarr "{mask_zarr_path}" '
            f'--threshold {th_cfg["value"]} '
            f'--sigma {th_cfg["sigma"]} '
            f'--min_size {th_cfg.get("min_object_size", 10)} '
            f'--output_mode "{th_cfg.get("output_mode", "binary")}"'
        )
        if str(th_cfg.get("dataset_name", "0")) != "0":
            cmd += f' --dataset_name "{th_cfg["dataset_name"]}"'
        if method != "global":
            cmd += f' --method "{method}"'
        if method == "hysteresis":
            if th_cfg.get("low") is not None:
                cmd += f' --low {th_cfg["low"]}'
            if th_cfg.get("high") is not None:
                cmd += f' --high {th_cfg["high"]}'
            if th_cfg.get("close_radius"):
                cmd += f' --close_radius {int(th_cfg["close_radius"])}'
            if th_cfg.get("slab_depth") and int(th_cfg["slab_depth"]) != 64:
                cmd += f' --slab_depth {int(th_cfg["slab_depth"])}'
        if method in ("percentile", "windowed"):
            if th_cfg.get("percentile_method", "blend") != "blend":
                cmd += f' --percentile_method "{th_cfg["percentile_method"]}"'
            for key in ("clamp_lo", "clamp_hi", "floor", "pct_nudge", "thr_scale",
                        "bright_local_p99", "bright_extra_nudge"):
                if th_cfg.get(key) is not None:
                    cmd += f' --{key} {th_cfg[key]}'
            for key in ("window", "stride"):
                if th_cfg.get(key) is not None:
                    cmd += f' --{key} {int(th_cfg[key])}'
            if th_cfg.get("clean_3d", False):
                cmd += " --clean_3d"
        return cmd

    if seg_method == "cfos_unet":
        model_cfg = seg_cfg["cfos_unet"]
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.cfos_unet_inference '
            f'--input_zarr "{zarr_path}" '
            f'--output_zarr "{mask_zarr_path}" '
            f'--checkpoint_path "{cfos_unet_checkpoint_path(model_cfg)}" '
            f'--dataset_name "{model_cfg.get("dataset_name", "0")}" '
            f'--overlap {model_cfg.get("overlap", 0.25)} '
            f'--batch_size {model_cfg.get("batch_size", 4)} '
            f'--device "{model_cfg.get("device", "auto")}" '
            f'--foreground_class {model_cfg.get("foreground_class", 1)} '
            f'--probability_threshold {model_cfg.get("probability_threshold", 0.5)} '
            f'--output_mode "{model_cfg.get("output_mode", "binary")}" '
            f'--output_dtype "{model_cfg.get("output_dtype", "uint8")}" '
            f'--probability_dtype "{model_cfg.get("probability_dtype", "float16")}"'
        )
        if probability_zarr_path:
            cmd += f' --probability_zarr "{probability_zarr_path}"'
        cmd += f' --normalize_scope "{model_cfg.get("normalize_scope", "global")}"'
        if model_cfg.get("patch_size"):
            cmd += f' --patch_size "{format_csv(model_cfg["patch_size"])}"'
        if model_cfg.get("chunk_size"):
            cmd += f' --chunk_size "{format_csv(model_cfg["chunk_size"])}"'
        if model_cfg.get("normalize_percentiles"):
            cmd += f' --normalize_percentiles "{format_csv(model_cfg["normalize_percentiles"])}"'
        if model_cfg.get("skip_below_threshold") is not None:
            cmd += f' --skip_below_threshold {model_cfg.get("skip_below_threshold")}'
        if model_cfg.get("restrict_to_label", False):
            label_zarr_path = Path(zarr_path).parent / "upsampled_atlas_label.zarr"
            if not label_zarr_path.exists():
                print(f"Error: restrict_to_label=true but atlas label zarr not found: {label_zarr_path}")
                sys.exit(1)
            cmd += f' --label_zarr "{label_zarr_path}"'
            cmd += f' --label_stride {int(model_cfg.get("label_stride", 8))}'
        if model_cfg.get("process_existing_only", False):
            cmd += ' --process_existing_only'
        return cmd

    print(f"Unknown segmentation method: {seg_method}")
    sys.exit(1)


def resolve_spotiflow_outputs(sample_dir, signal_ch, model_cfg):
    output_csv = model_cfg.get("output_csv") or f"ch{signal_ch}_spotiflow_points.csv"
    region_counts_csv = model_cfg.get("region_counts_csv") or f"ch{signal_ch}_spotiflow_region_counts.csv"
    summary_json = model_cfg.get("summary_json") or f"ch{signal_ch}_spotiflow_summary.json"

    def _resolve(path_value):
        path = Path(path_value)
        if not path.is_absolute():
            path = sample_dir / path
        return path

    return _resolve(output_csv), _resolve(region_counts_csv), _resolve(summary_json)


def build_spotiflow_command(
    model_cfg,
    zarr_path,
    output_csv,
    region_counts_csv,
    summary_json,
    label_zarr_path=None,
    density_cfg_path=None,
):
    model_dir = Path(model_cfg.get("model_dir", "model/spotiflow"))
    if not model_dir.is_absolute():
        model_dir = project_root / model_dir

    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.spotiflow_inference '
        f'--input_zarr "{zarr_path}" '
        f'--output_csv "{output_csv}" '
        f'--model_dir "{model_dir}" '
        f'--region_counts_csv "{region_counts_csv}" '
        f'--summary_json "{summary_json}" '
        f'--dataset_name "{model_cfg.get("dataset_name", "0")}" '
        f'--which "{model_cfg.get("which", "best")}" '
        f'--min_distance {model_cfg.get("min_distance", 1)} '
        f'--tile_overlap {model_cfg.get("tile_overlap", 16)} '
        f'--device "{model_cfg.get("device", "auto")}" '
        f'--peak_mode "{model_cfg.get("peak_mode", "fast")}"'
    )
    if model_cfg.get("prob_thresh") is not None:
        cmd += f' --prob_thresh {model_cfg.get("prob_thresh")}'
    if model_cfg.get("tile_size"):
        cmd += f' --tile_size "{format_csv(model_cfg["tile_size"])}"'
    if model_cfg.get("skip_below_threshold") is not None:
        cmd += f' --skip_below_threshold {model_cfg.get("skip_below_threshold")}'
    if model_cfg.get("normalizer") is None:
        cmd += ' --normalizer none'
    else:
        cmd += f' --normalizer "{model_cfg.get("normalizer", "auto")}"'
    if model_cfg.get("subpix") is True:
        cmd += ' --subpix true'
    elif model_cfg.get("subpix") is False:
        cmd += ' --subpix false'
    if model_cfg.get("use_tuned_tile_overlap", False):
        cmd += ' --use_tuned_tile_overlap'
    if model_cfg.get("checkpoint_tiles") is not None:
        cmd += f' --checkpoint_tiles {model_cfg.get("checkpoint_tiles")}'
    if model_cfg.get("qc_top_n"):
        cmd += f' --qc_top_n {model_cfg.get("qc_top_n")}'
        if model_cfg.get("qc_tile_csv"):
            qc_tile_csv = Path(model_cfg.get("qc_tile_csv"))
            if not qc_tile_csv.is_absolute():
                qc_tile_csv = zarr_path.parent / qc_tile_csv
            cmd += f' --qc_tile_csv "{qc_tile_csv}"'
        if model_cfg.get("qc_top_csv"):
            qc_top_csv = Path(model_cfg.get("qc_top_csv"))
            if not qc_top_csv.is_absolute():
                qc_top_csv = zarr_path.parent / qc_top_csv
            cmd += f' --qc_top_csv "{qc_top_csv}"'
        if model_cfg.get("qc_preview_dir"):
            qc_preview_dir = Path(model_cfg.get("qc_preview_dir"))
            if not qc_preview_dir.is_absolute():
                qc_preview_dir = zarr_path.parent / qc_preview_dir
            cmd += f' --qc_preview_dir "{qc_preview_dir}"'
        cmd += f' --qc_preview_mode "{model_cfg.get("qc_preview_mode", "mip")}"'
    if label_zarr_path:
        cmd += f' --label_zarr "{label_zarr_path}"'
    configured_label_zarr = model_cfg.get("label_zarr")
    if configured_label_zarr and not label_zarr_path:
        label_path = Path(configured_label_zarr)
        if not label_path.is_absolute():
            label_path = zarr_path.parent / label_path
        cmd += f' --label_zarr "{label_path}"'
    if density_cfg_path:
        cmd += f' --cfg "{density_cfg_path}"'
    elif model_cfg.get("cfg"):
        cfg_path = Path(model_cfg.get("cfg"))
        if not cfg_path.is_absolute():
            cfg_path = project_root / cfg_path
        cmd += f' --cfg "{cfg_path}"'
    return cmd


def ensure_spotiflow_outputs(
    sample_dir,
    signal_ch,
    zarr_path,
    model_cfg,
    label_zarr_path=None,
    density_cfg_path=None,
):
    output_csv, region_counts_csv, summary_json = resolve_spotiflow_outputs(sample_dir, signal_ch, model_cfg)
    outputs = [output_csv, summary_json]
    if label_zarr_path or model_cfg.get("label_zarr"):
        outputs.append(region_counts_csv)

    sf_inputs = [zarr_path]
    if label_zarr_path and Path(label_zarr_path).exists():
        sf_inputs.append(Path(label_zarr_path))
    sf_payload = {"step": "spotiflow", "config": model_cfg}

    force_rerun = spotiflow_outputs_are_stale(model_cfg, outputs)
    if force_rerun:
        print_note("Spotiflow model is newer than existing outputs; rerunning detection.")

    complete, reason = _marker_check(
        outputs, sf_inputs, sf_payload, lambda: all(Path(path).exists() for path in outputs)
    )
    if complete and not force_rerun:
        print_skip(f"Spotiflow outputs up to date ({reason}): {output_csv}")
        return output_csv, region_counts_csv, summary_json
    if not complete and outputs and all(Path(path).exists() for path in outputs):
        print_note(f"Spotiflow outputs exist but {reason}; rerunning detection.")

    cmd = build_spotiflow_command(
        model_cfg,
        zarr_path,
        output_csv,
        region_counts_csv,
        summary_json,
        label_zarr_path=label_zarr_path,
        density_cfg_path=density_cfg_path,
    )
    run_command(cmd, "4.1 Spotiflow whole-brain signal detection")
    _mark_done(outputs, sf_inputs, sf_payload)
    return output_csv, region_counts_csv, summary_json


def ensure_segmentation_outputs(sample_dir, signal_ch, zarr_path, seg_cfg):
    mask_zarr_path = sample_dir / f"ch{signal_ch}_mask.zarr"
    mask_tiff_dir = sample_dir / f"ch{signal_ch}_mask"
    export_mask_tiff = bool(seg_cfg.get("export_mask_tiff", False))
    probability_zarr_path = None
    force_rerun = False
    post_cfg = seg_cfg.get("postprocess") or {} if seg_cfg["method"] == "cfos_unet" else {}
    post_enabled = bool(post_cfg.get("enabled", False))
    raw_mask_path = sample_dir / f"ch{signal_ch}_mask_raw.zarr" if post_enabled else None
    seg_target_mask = raw_mask_path or mask_zarr_path
    if seg_cfg["method"] == "cfos_unet":
        model_cfg = seg_cfg["cfos_unet"]
        configured_probability_zarr = model_cfg.get("probability_zarr", "")
        if configured_probability_zarr:
            probability_zarr_path = Path(configured_probability_zarr)
            if not probability_zarr_path.is_absolute():
                probability_zarr_path = sample_dir / probability_zarr_path
        elif model_cfg.get("save_probability", False):
            probability_zarr_path = sample_dir / f"ch{signal_ch}_prob.zarr"
        freshness_outputs = [mask_zarr_path, probability_zarr_path]
        if export_mask_tiff:
            freshness_outputs.append(mask_tiff_dir)
        force_rerun = cfos_unet_outputs_are_stale(model_cfg, freshness_outputs)

    probability_ready = probability_zarr_path is None or probability_zarr_path.exists()
    if force_rerun:
        print_note("cFos U-Net checkpoint is newer than existing outputs; rerunning segmentation.")

    seg_outputs = [mask_zarr_path]
    if probability_zarr_path is not None:
        seg_outputs.append(probability_zarr_path)
    if export_mask_tiff:
        seg_outputs.append(mask_tiff_dir)
    seg_inputs = [zarr_path]
    if seg_cfg["method"] == "cfos_unet":
        checkpoint_path = cfos_unet_checkpoint_path(seg_cfg["cfos_unet"])
        if checkpoint_path is not None and checkpoint_path.exists():
            seg_inputs.append(checkpoint_path)
    seg_payload = {"step": "segmentation", "method": seg_cfg["method"], "config": seg_cfg}

    seg_legacy_present = lambda: (
        mask_zarr_path.exists()
        and probability_ready
        and (not export_mask_tiff or directory_has_files(mask_tiff_dir))
    )
    complete, reason = _marker_check(seg_outputs, seg_inputs, seg_payload, seg_legacy_present)
    if not force_rerun and complete:
        print_skip(f"Segmentation outputs up to date ({reason}): {mask_zarr_path}")
        return mask_zarr_path, mask_tiff_dir
    if reason.startswith(("step parameters changed", "input changed", "input missing")):
        force_rerun = True
        print_note(f"Segmentation invalidated ({reason}); rerunning.")
    elif not force_rerun and (mask_zarr_path.exists() or directory_has_files(mask_tiff_dir)):
        print_note(f"Segmentation outputs exist but {reason}; completing missing pieces.")

    segmentation_ran = False
    if force_rerun or not seg_target_mask.exists() or not probability_ready:
        seg_cmd = build_segmentation_command(seg_cfg, zarr_path, seg_target_mask, probability_zarr_path)
        run_command(seg_cmd, f'4.1 Segmentation ({seg_cfg["method"]})')
        segmentation_ran = True

    if post_enabled and (segmentation_ran or not mask_zarr_path.exists()):
        edge_shrink = float(post_cfg.get("edge_shrink_factor", 0.99))
        label_zarr_path = sample_dir / "upsampled_atlas_label.zarr"
        if edge_shrink > 0 and not label_zarr_path.exists():
            print(f"Error: segmentation.postprocess.edge_shrink_factor requires {label_zarr_path} (run registration first).")
            sys.exit(1)
        post_cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.segmentation.cfos_mask_postprocess '
            f'--signal_zarr "{zarr_path}" '
            f'--mask_zarr "{seg_target_mask}" '
            f'--output_mask_zarr "{mask_zarr_path}" '
            f'--edge_shrink_factor {edge_shrink} '
            f'--max_single_slice_voxels {int(post_cfg.get("max_single_slice_voxels", 200))} '
            f'--max_voxels {int(post_cfg.get("max_voxels", 0))} '
            f'--min_voxels {int(post_cfg.get("min_voxels", 0))} '
            f'--max_extent_ratio {float(post_cfg.get("max_extent_ratio", 0.0))} '
            f'--downsample_factor {int(post_cfg.get("downsample_factor", 4))}'
        )
        if label_zarr_path.exists():
            post_cmd += f' --label_zarr "{label_zarr_path}"'
        run_command(post_cmd, "4.2 Standard mask postprocess (edge/single-slice filters)")

    if force_rerun and segmentation_ran and directory_has_files(mask_tiff_dir):
        remove_path(mask_tiff_dir)

    if export_mask_tiff and not directory_has_files(mask_tiff_dir):
        export_cmd = (
            f'"{PYTHON_EXE}" -c "from pipeline_modules.segmentation '
            f'import export_zarr_to_tiff; '
            f"export_zarr_to_tiff(r'{mask_zarr_path}', r'{mask_tiff_dir}')\""
        )
        run_command(export_cmd, "4.2 Export mask Zarr to TIFF")
    elif not export_mask_tiff:
        print_skip("Mask TIFF export disabled (segmentation.export_mask_tiff=false).")

    _mark_done(seg_outputs, seg_inputs, seg_payload)
    return mask_zarr_path, mask_tiff_dir


def ensure_registration_outputs(sample_dir, signal_ch, reg_ch, reg_cfg, zarr_cfg, config_path):
    """Run ANTs registration and ensure requested label outputs exist.

    Returns (warped_label_tiff_dir, warped_label_zarr_path).
    """
    warped_label_dir = sample_dir / "upsampled_atlas_label"
    warped_label_zarr_path = sample_dir / "upsampled_atlas_label.zarr"
    save_label_tiff = bool(reg_cfg.get("save_upsampled_label", True))
    save_label_zarr = bool(reg_cfg.get("save_upsampled_label_zarr", True))

    if not save_label_tiff and not save_label_zarr:
        print_skip("Atlas label outputs disabled (save_upsampled_label and save_upsampled_label_zarr are both false).")
        return None, None

    atlas_path = resolve_project_path(reg_cfg["atlas_path"])
    annotation_path = resolve_project_path(reg_cfg["annotation_path"])
    transforms_dir = sample_dir / "transforms"
    reg_nifti_path = sample_dir / f"ch{reg_ch}_downsample" / "volume.nii.gz"
    # 2.1 registration marker: the label outputs 2.1 actually writes (label
    # Zarr from 2.2 and hemisphere Zarr from 2.3 have their own markers, so a
    # deleted downstream Zarr never triggers an expensive re-registration).
    # Transforms are deliberately NOT tracked: older runs may lack them and
    # the hemisphere step has a transform-less fallback.
    reg_outputs = ([warped_label_dir] if save_label_tiff else []) + (
        [warped_label_zarr_path] if save_label_zarr and not save_label_tiff else []
    )
    reg_inputs = [atlas_path, annotation_path, reg_nifti_path]
    reg_payload = {"step": "ants_registration", "config": reg_cfg, "signal_ch": signal_ch, "reg_ch": reg_ch}
    reg_legacy_present = lambda: (
        (not save_label_tiff or directory_has_files(warped_label_dir))
        and (not save_label_zarr or warped_label_zarr_path.exists())
    )

    complete, reason = _marker_check(reg_outputs, reg_inputs, reg_payload, reg_legacy_present)
    if complete:
        print_skip(f"Registration outputs up to date ({reason}).")
    else:
        if warped_label_zarr_path.exists() or directory_has_files(warped_label_dir):
            print_note(f"Registration outputs exist but {reason}; re-registering.")
        transform_type = reg_cfg.get("transform_type", "SyN")
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.registration.ANTs_registration '
            f'--sample_dir "{sample_dir}" '
            f'--signal_channel {signal_ch} '
            f'--register_channel {reg_ch} '
            f'--atlas_image "{atlas_path}" '
            f'--atlas_label "{annotation_path}" '
            f'--mode {MAIN_PIPELINE_REGISTRATION_MODE} '
            f'--registration_type {transform_type} '
            f'--save_registered_image '
            f'--save_transforms '
            f'--config "{config_path}"'
        )
        run_command(cmd, "2.1 ANTs registration (atlas -> image)")
        _mark_done(reg_outputs, reg_inputs, reg_payload)

    # Ensure label Zarr for downstream modules when requested. Older registration
    # runs may have produced only the TIFF stack.
    zarr_payload = {"step": "label_tiff_to_zarr", "chunk_size": list(zarr_cfg["chunk_size"])}
    if save_label_zarr and warped_label_zarr_path.exists() and not directory_has_files(warped_label_dir):
        # Production keeps only the Zarr (the TIFF stack is removed below when
        # save_upsampled_label=false); with the source gone there is nothing to
        # rebuild from, so the existing Zarr stands.
        print_skip(f"Atlas label Zarr exists (TIFF source removed): {warped_label_zarr_path}")
    elif save_label_zarr:
        zarr_complete, zarr_reason = _marker_check(
            [warped_label_zarr_path], [warped_label_dir], zarr_payload, lambda: warped_label_zarr_path.exists()
        )
        if zarr_complete:
            print_skip(f"Atlas label Zarr up to date ({zarr_reason}): {warped_label_zarr_path}")
        else:
            if not directory_has_files(warped_label_dir):
                print(f"Error: Label Zarr requested, but TIFF stack is unavailable at {warped_label_dir}.")
                sys.exit(1)
            if warped_label_zarr_path.exists():
                print_note(f"Atlas label Zarr exists but {zarr_reason}; rebuilding.")
            run_tiff_to_zarr(
                warped_label_dir,
                warped_label_zarr_path,
                zarr_cfg["chunk_size"],
                "2.2 Convert atlas label TIFF to Zarr",
            )
            _mark_done([warped_label_zarr_path], [warped_label_dir], zarr_payload)

    save_hemisphere_zarr = bool(reg_cfg.get("save_upsampled_label_hemisphere_zarr", False))
    hemisphere_zarr_path = sample_dir / "atlas_label_hemisphere.zarr"
    if save_hemisphere_zarr:
        # The hemisphere split always warps the standard-space midline with the
        # saved registration transform (curved per-slice midline). The old
        # single-flat-plane label fallback was removed: without transforms the
        # split cannot be trusted, so fail loudly instead.
        if not (transforms_dir.is_dir() and any(transforms_dir.glob("fwd_*"))):
            if _STUB["enabled"]:
                print("  STUB: Hemisphere Zarr from registration transform (no transforms in stub fixture)")
            else:
                print(f"Error: Hemisphere Zarr requires registration transforms under {transforms_dir} (rerun registration).")
                sys.exit(1)
        hemi_payload = {"step": "hemisphere_from_transform"}
        hemi_inputs = [transforms_dir]
        hemi_complete, hemi_reason = _marker_check(
            [hemisphere_zarr_path], hemi_inputs, hemi_payload, lambda: hemisphere_zarr_path.exists()
        )
        if hemi_complete:
            print_skip(f"Hemisphere Zarr up to date ({hemi_reason}): {hemisphere_zarr_path}")
        else:
            if hemisphere_zarr_path.exists():
                print_note(f"Hemisphere Zarr exists but {hemi_reason}; rebuilding.")
            cmd = (
                f'"{PYTHON_EXE}" -m pipeline_modules.registration.atlas_label_to_hemisphere '
                f'--sample_dir "{sample_dir}" '
                f'--output "{hemisphere_zarr_path}"'
            )
            run_command(cmd, "2.3 Hemisphere Zarr from registration transform")
            _mark_done([hemisphere_zarr_path], hemi_inputs, hemi_payload)

    if not save_label_tiff and directory_has_files(warped_label_dir):
        remove_path(warped_label_dir)

    return (
        warped_label_dir if save_label_tiff else None,
        warped_label_zarr_path if save_label_zarr else None,
    )


def ensure_mask_zarr(mask_tiff_dir, mask_zarr_path, zarr_cfg):
    if mask_zarr_path.exists():
        return

    if not directory_has_files(mask_tiff_dir):
        print(f"Error: Mask Zarr not found at {mask_zarr_path}, and mask TIFF folder is unavailable.")
        sys.exit(1)

    run_tiff_to_zarr(mask_tiff_dir, mask_zarr_path, zarr_cfg["chunk_size"], "5.1 Convert mask TIFF to Zarr")


def ensure_hemisphere_label_zarr(warped_label_zarr_path, hemisphere_zarr_path, zarr_cfg):
    if hemisphere_zarr_path.exists():
        print(f"Hemisphere label Zarr exists, skipping conversion: {hemisphere_zarr_path}")
        return

    if not warped_label_zarr_path or not warped_label_zarr_path.exists():
        print(f"Error: Cannot create hemisphere Zarr because label Zarr is unavailable: {warped_label_zarr_path}")
        sys.exit(1)

    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.registration.atlas_label_to_hemisphere '
        f'--input "{warped_label_zarr_path}" '
        f'--output "{hemisphere_zarr_path}" '
        f'--chunk_size "{format_csv(zarr_cfg["chunk_size"])}"'
    )
    run_command(cmd, "Step 2.3: Convert Atlas Label Zarr to Hemisphere Zarr")


def ensure_tubule_reconstruction(
    sample_dir,
    signal_ch,
    mask_zarr_path,
    tubule_cfg,
    input_resolution_xyz,
    annotation_zarr_path=None,
    density_cfg_path=None,
    config_path=None,
    skip_skeleton=False,
):
    """Run vessel skeletonization (+ optional whole-brain region morphology).

    Requires ``tubule_reconstruction.save_skeleton=true`` for region morphology.
    ``save_swc`` is optional visualization only and is not required for stats.
    """
    from pipeline_modules.tubule_reconstruction.config import TubuleReconstructionCfg

    cfg = TubuleReconstructionCfg(**tubule_cfg) if not isinstance(tubule_cfg, TubuleReconstructionCfg) else tubule_cfg
    if not cfg.enabled:
        print_skip("Tubule reconstruction disabled (tubule_reconstruction.enabled=false).")
        return None

    if not cfg.save_skeleton and cfg.region_analysis.enabled:
        print(
            "Error: tubule_reconstruction.region_analysis requires save_skeleton=true "
            "(save_swc is optional and only for visualization)."
        )
        sys.exit(1)

    sample_dir = Path(sample_dir)
    output_dir = sample_dir / cfg.output_dirname
    resolution_xyz = cfg.resolution_xyz or tuple(float(v) for v in input_resolution_xyz)

    halo = ",".join(str(v) for v in cfg.halo_zyx)
    res = ",".join(str(v) for v in resolution_xyz)
    method = str(getattr(cfg, "method", "vessel_express") or "vessel_express").strip().lower()

    if skip_skeleton:
        print_skip("Skeleton reconstruction skipped (--only_region_analysis); using existing CSVs.")
    elif method == "vessel_express":
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.tubule_reconstruction.vessel_express_reconstruction '
            f'--mask_zarr "{mask_zarr_path}" '
            f'--output_dir "{output_dir}" '
            f'--dataset_name "{cfg.mask_dataset_name}" '
            f'--resolution_xyz "{res}" '
            f'--foreground_label {cfg.foreground_label} '
            f'--dust_threshold {cfg.dust_threshold} '
            f'--downsample_factor {cfg.downsample_factor} '
            f'--downsample_method {cfg.downsample_method} '
            f'--workers {cfg.chunk_workers} '
            f'--merge_branch_points_distance_um {cfg.merge_branch_points_distance_um} '
            f'--prune_spurs_max_length_um {cfg.prune_spurs_max_length_um} '
            f'--through_angle_deg {cfg.through_angle_deg} '
            f'--kink_align_deg {cfg.kink_align_deg} '
            f'--max_in_memory_voxels 8000000000'
        )
        if cfg.occupancy_threshold is not None:
            cmd += f" --occupancy_threshold {cfg.occupancy_threshold}"
        if cfg.keep_downsampled_mask:
            cmd += " --keep_downsampled_mask"
        else:
            cmd += " --discard_downsampled_mask"
        if cfg.fill_holes:
            cmd += f" --fill_holes --max_hole_diameter_um {cfg.max_hole_diameter_um}"
        run_command(cmd, "6.1 VesselExpress skeleton reconstruction")
    elif cfg.chunkwise:
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.tubule_reconstruction.kimimaro_reconstruction '
            f'--mask_zarr "{mask_zarr_path}" '
            f'--output_dir "{output_dir}" '
            f'--dataset_name "{cfg.mask_dataset_name}" '
            f'--resolution_xyz "{res}" '
            f'--foreground_label {cfg.foreground_label} '
            f'--dust_threshold {cfg.dust_threshold} '
            f'--parallel {cfg.parallel} '
            f'--chunk_workers {cfg.chunk_workers} '
            f'--halo_zyx "{halo}" '
            f'--downsample_factor {cfg.downsample_factor} '
            f'--stitch_max_distance_um {cfg.stitch_max_distance_um} '
            f'--merge_branch_points_distance_um {cfg.merge_branch_points_distance_um} '
            f'--prune_spurs_max_length_um {cfg.prune_spurs_max_length_um}'
        )
        if not cfg.fix_borders:
            cmd += " --no_fix_borders"
        if cfg.save_skeleton:
            cmd += " --save_skeleton"
        else:
            cmd += " --no_save_skeleton"
        if cfg.save_swc:
            cmd += " --save_swc"
        if not cfg.process_existing_only:
            cmd += " --no_existing_only"
        if not cfg.stitch:
            cmd += " --no_stitch"
        if cfg.keep_downsampled_mask:
            cmd += " --keep_downsampled_mask"
        run_command(cmd, "6.1 Vessel skeleton reconstruction")
    else:
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.tubule_reconstruction.kimimaro_reconstruction '
            f'--mask_zarr "{mask_zarr_path}" '
            f'--output_dir "{output_dir}" '
            f'--dataset_name "{cfg.mask_dataset_name}" '
            f'--resolution_xyz "{res}" '
            f'--foreground_label {cfg.foreground_label} '
            f'--dust_threshold {cfg.dust_threshold} '
            f'--parallel {cfg.parallel} '
            f'--downsample_factor {cfg.downsample_factor} '
            f'--no_chunkwise '
            f'--merge_branch_points_distance_um {cfg.merge_branch_points_distance_um} '
            f'--prune_spurs_max_length_um {cfg.prune_spurs_max_length_um}'
        )
        if not cfg.fix_borders:
            cmd += " --no_fix_borders"
        if cfg.save_skeleton:
            cmd += " --save_skeleton"
        else:
            cmd += " --no_save_skeleton"
        if cfg.save_swc:
            cmd += " --save_swc"
        if cfg.keep_downsampled_mask:
            cmd += " --keep_downsampled_mask"
        run_command(cmd, "6.1 Vessel skeleton reconstruction")

    region_cfg = cfg.region_analysis
    if not region_cfg.enabled:
        print_skip("Region vessel analysis disabled (tubule_reconstruction.region_analysis.enabled=false).")
        return output_dir

    if annotation_zarr_path is None or not Path(annotation_zarr_path).exists():
        print_skip("Region vessel analysis skipped (atlas label Zarr unavailable).")
        return output_dir

    region_csv = resolve_project_path(region_cfg.cfg) if region_cfg.cfg else density_cfg_path
    if region_csv is None or not Path(region_csv).exists():
        print(f"Error: Region CSV not found for vessel analysis: {region_csv}")
        sys.exit(1)

    vertex_csv = output_dir / "skeleton_vertices.csv"
    edge_csv = output_dir / "skeleton_edges.csv"
    branch_csv = output_dir / "vessel_branch_metrics.csv"
    if not vertex_csv.exists() or not edge_csv.exists():
        print("Error: skeleton_vertices.csv / skeleton_edges.csv missing; cannot run region vessel analysis.")
        sys.exit(1)

    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.tubule_reconstruction.region_vessel_analysis '
        f'--vertex_csv "{vertex_csv}" '
        f'--edge_csv "{edge_csv}" '
        f'--branch_csv "{branch_csv}" '
        f'--mask_zarr "{mask_zarr_path}" '
        f'--mask_dataset_name "{region_cfg.mask_dataset_name}" '
        f'--annotation_zarr "{annotation_zarr_path}" '
        f'--annotation_dataset_name "{region_cfg.annotation_dataset_name}" '
        f'--cfg "{region_csv}" '
        f'--output_dir "{output_dir}"'
    )
    if region_cfg.foreground_label is None:
        cmd += ' --foreground_label ""'
    else:
        cmd += f" --foreground_label {region_cfg.foreground_label}"
    if region_cfg.annotation_resolution_xyz is not None:
        ann_res = ",".join(str(v) for v in region_cfg.annotation_resolution_xyz)
        cmd += f' --annotation_resolution_xyz "{ann_res}"'
    elif config_path is not None:
        cmd += f' --config "{config_path}"'
    if region_cfg.all_regions:
        cmd += " --all_regions"
    if region_cfg.regions:
        cmd += f' --regions "{";".join(region_cfg.regions)}"'
    if region_cfg.region_groups:
        groups = region_cfg.region_groups
        if isinstance(groups, str):
            cmd += f' --region_groups "{groups}"'
        else:
            import json as _json
            cmd += f" --region_groups {_json.dumps(groups, ensure_ascii=False)}"

    run_command(cmd, "6.2 Whole-brain region vessel morphology")
    return output_dir


def ensure_spinal_cord_outputs(
    sample_dir,
    signal_ch,
    zarr_path,
    mask_zarr_path,
    spinal_cfg,
    resolution_xyz,
):
    from pipeline_modules.utils.deliverable_paths import spinal_segment_stats_xlsx

    if not Path(zarr_path).exists():
        print(f"Error: Signal Zarr not found: {zarr_path}")
        sys.exit(1)
    if not Path(mask_zarr_path).exists():
        print(f"Error: Mask Zarr not found: {mask_zarr_path} (run the segmentation step first).")
        sys.exit(1)

    analysis_cfg = spinal_cfg.get("analysis", {})
    min_voxels = int(analysis_cfg.get("min_voxels", 300))
    max_voxels = int(analysis_cfg.get("max_voxels", 5000))
    pass1_workers = int(analysis_cfg.get("pass1_workers", 4))

    output_excel = spinal_segment_stats_xlsx(sample_dir, f"ch{signal_ch}")
    if output_excel.exists() and not bool(spinal_cfg.get("rerun", False)):
        print_skip(f"Output already exists: {output_excel}")
        return
    output_excel.parent.mkdir(parents=True, exist_ok=True)

    resolution_xyz_str = format_csv(resolution_xyz)
    segments_zarr = spinal_cfg.get("segments_zarr", "spinalj_segments")
    legend_csv = str(spinal_cfg.get("segments_legend_csv", "") or "").strip()
    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.registration.spinal_segment_signal_stats '
        f'--sample_dir "{sample_dir}" '
        f'--signal_ch {signal_ch} '
        f'--signal_zarr "{zarr_path}" '
        f'--mask_zarr "{mask_zarr_path}" '
        f'--segments_zarr "{segments_zarr}" '
        f'--min_voxels {min_voxels} '
        f'--max_voxels {max_voxels} '
        f'--resolution_xyz "{resolution_xyz_str}" '
        f'--pass1_workers {pass1_workers}'
    )
    if legend_csv:
        cmd += f' --legend_csv "{legend_csv}"'
    run_command(cmd, "3.1 Spinal cord per-vertebra signal statistics")
    print_note(f"Per-vertebra stats Excel: {output_excel}")
    print_note(f"Per-vertebra stats CSV: {output_excel.with_suffix('.csv')}")


def run_density_analysis(
    sample_dir,
    signal_ch,
    zarr_path,
    mask_zarr_path,
    warped_label_zarr_path,
    hemisphere_zarr_path,
    zarr_cfg,
    density_cfg_path,
    resolution_xyz,
    hemisphere_only=False,
    hemisphere_signal_mode="object",
):
    if not warped_label_zarr_path.exists():
        print(f"Error: Label Zarr not found at {warped_label_zarr_path}.")
        sys.exit(1)
    if hemisphere_zarr_path and not hemisphere_zarr_path.exists():
        print(f"Error: Hemisphere Zarr not found at {hemisphere_zarr_path}.")
        sys.exit(1)

    mask_tiff_dir = sample_dir / f"ch{signal_ch}_mask"
    ensure_mask_zarr(mask_tiff_dir, mask_zarr_path, zarr_cfg)

    output_excel = sample_dir / "results" / f"{sample_dir.name}_ch{signal_ch}_brain_distribution_stats.xlsx"
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    resolution_xyz_str = format_csv(resolution_xyz)

    cmd = (
        f'"{PYTHON_EXE}" -m pipeline_modules.registration.region_signal_analysis_zarr_graph '
        f'--mask_zarr "{mask_zarr_path}" '
        f'--label_zarr "{warped_label_zarr_path}" '
        f'--signal_zarr "{zarr_path}" '
        f'--cfg "{density_cfg_path}" '
        f'--output "{output_excel}" '
        f'--min_voxels 10 '
        f'--foreground_mode equal '
        f'--foreground_label 1 '
        f'--resolution_xyz "{resolution_xyz_str}" '
        f'--pass1_workers 4'
    )
    if hemisphere_zarr_path:
        cmd += f' --hemisphere_zarr "{hemisphere_zarr_path}"'
        if hemisphere_only:
            cmd += " --hemisphere_only"
        if hemisphere_signal_mode and hemisphere_signal_mode != "object":
            cmd += f' --hemisphere_signal_mode {hemisphere_signal_mode}'
    run_command(cmd, "5.2 Region density analysis")


def export_spotiflow_region_count_hierarchy(region_counts_csv, density_cfg_path, output_excel):
    """Export Spotiflow per-region counts as Level_* Allen hierarchy sheets."""
    import pandas as pd

    from openpyxl.styles import Alignment, Font

    from pipeline_modules.registration.region_signal_analysis_zarr_graph import load_region_tree

    region_counts_csv = Path(region_counts_csv)
    density_cfg_path = Path(density_cfg_path)
    output_excel = Path(output_excel)

    if not region_counts_csv.exists():
        raise FileNotFoundError(f"Spotiflow region count CSV not found: {region_counts_csv}")

    counts_df = pd.read_csv(region_counts_csv)
    required_columns = {"region_id", "signal_count"}
    missing_columns = required_columns.difference(counts_df.columns)
    if missing_columns:
        raise ValueError(
            f"Spotiflow region count CSV is missing columns: {sorted(missing_columns)}"
        )

    direct_counts = {}
    for _, row in counts_df.iterrows():
        region_id = int(row["region_id"])
        if region_id <= 0:
            continue
        direct_counts[region_id] = direct_counts.get(region_id, 0) + int(row["signal_count"])

    region_tree = load_region_tree(density_cfg_path)
    mapped_region_ids = set()
    rows = []

    def visit(node):
        label_id = node.get("id")
        direct_count = 0
        if isinstance(label_id, int) and label_id > 0:
            direct_count = int(direct_counts.get(label_id, 0))
            mapped_region_ids.add(label_id)

        signal_count = direct_count
        for child in node.get("children", []):
            signal_count += visit(child)

        if isinstance(label_id, int) and label_id > 0 and signal_count > 0:
            rows.append(
                {
                    "Name": node.get("name") or str(label_id),
                    "st_level": node.get("st_level"),
                    "Signal Count": int(signal_count),
                }
            )
        return int(signal_count)

    tree_total = visit(region_tree)
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        if dataframe.empty:
            pd.DataFrame(columns=["Name", "Signal Count"]).to_excel(writer, index=False, sheet_name="Level_0")
        else:
            dataframe = dataframe.sort_values(by=["st_level", "Name"], kind="stable").reset_index(drop=True)
            unique_levels = [int(level) for level in sorted(dataframe["st_level"].dropna().unique().tolist())]
            for level in unique_levels:
                export_frame = dataframe[dataframe["st_level"] == level][["Name", "Signal Count"]].reset_index(drop=True)
                sheet_name = f"Level_{level}"
                export_frame.to_excel(writer, index=False, sheet_name=sheet_name)
                worksheet = writer.sheets[sheet_name]
                header_font = Font(name="Arial", size=11, bold=True)
                body_font = Font(name="Arial", size=11)
                for row in worksheet.iter_rows():
                    for cell in row:
                        cell.alignment = Alignment(horizontal="left", vertical="center")
                        cell.font = header_font if cell.row == 1 else body_font
                worksheet.column_dimensions["A"].width = 80
                worksheet.column_dimensions["B"].width = 16

    unmapped_counts = {
        int(region_id): int(count)
        for region_id, count in sorted(direct_counts.items())
        if region_id not in mapped_region_ids
    }
    return {
        "output_excel": output_excel,
        "direct_region_count": int(sum(direct_counts.values())),
        "hierarchy_region_count": int(tree_total),
        "unmapped_counts": unmapped_counts,
        "row_count": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(
        description="LSFM main pipeline: preprocessing -> registration -> edge removal -> segmentation -> analysis"
    )
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--sample_dir", help="Root directory of the sample")
    parser.add_argument("--test", action="store_true", help="Run in test mode (quick checks only)")
    parser.add_argument("--skip_registration", action="store_true", help="Skip ANTs registration")
    parser.add_argument(
        "--only_tubule",
        action="store_true",
        help="Skip steps 1-5 and only run vessel reconstruction from existing mask/atlas Zarr",
    )
    parser.add_argument(
        "--only_region_analysis",
        action="store_true",
        help="Skip steps 1-5 and skeletonization; run whole-brain region vessel morphology from existing CSVs",
    )
    parser.add_argument(
        "--progress_file",
        default=None,
        help="Write structured progress JSON for the pipeline harness UI",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Stub run: record every step's command and touch its outputs "
        "without running any algorithm (wiring check for CI/tests)",
    )
    args = parser.parse_args()

    if args.stub:
        _STUB["enabled"] = True
        print("Running Pipeline in STUB mode (commands recorded, nothing executes).")

    if args.test:
        print("Running Pipeline in TEST Mode...")
        run_command(
            f'"{PYTHON_EXE}" -c "from pipeline_modules.segmentation import load_capability_manifest; '
            'import json; print(json.dumps(load_capability_manifest(), ensure_ascii=False)[:200])"',
            "Test 1: Segmentation Module Import Check",
        )
        return

    if not args.sample_dir:
        print("Error: --sample_dir is required.")
        sys.exit(1)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {args.config}")
        print("Please run with --config path/to/config.json or generate one from template.")
        sys.exit(1)

    cfg = load_config(config_path)
    sample_dir = Path(args.sample_dir)
    print_pipeline_banner(sample_dir, config_path)

    # config-level skip flags work like their CLI extra-arg counterparts, so
    # partial run-configs (config_1.json...) can skip stages from the board's
    # one-click start without command-line access
    args.skip_registration = bool(getattr(args, "skip_registration", False)) or bool(cfg.get("skip_registration"))
    for _flag in ("only_tubule", "only_region_analysis"):
        setattr(args, _flag, bool(getattr(args, _flag, False)) or bool(cfg.get(_flag)))

    global _PROGRESS, _STEP_TOTAL
    from pipeline_modules.harness.progress import planned_step_names

    _STEP_TOTAL = len(planned_step_names(cfg))
    if args.progress_file:
        from pipeline_modules.harness.progress import ProgressWriter

        # Export for subprocess CLIs (report_child_units): without this the
        # unit-level progress of every module is silently lost whenever main.py
        # runs outside the worker (manual runs, external drivers).
        os.environ["YIFU_PROGRESS_FILE"] = str(args.progress_file)
        _PROGRESS = ProgressWriter(args.progress_file, step_total=_STEP_TOTAL)
        _PROGRESS.start_run(
            sample_dir=str(sample_dir),
            config_path=str(config_path),
            step_total=_STEP_TOTAL,
        )

    try:
        _run_pipeline(args, cfg, config_path, sample_dir)
        if _STUB["enabled"]:
            summary = {
                "stub": True,
                "command_count": len(_STUB["commands"]),
                "commands": [entry["desc"] for entry in _STUB["commands"]],
            }
            print("STUB_SUMMARY " + json.dumps(summary, ensure_ascii=False))
            return
        if _PROGRESS is not None:
            from pipeline_modules.harness.results import collect_existing_results

            _PROGRESS.finish(collect_existing_results(sample_dir, cfg))
    except (KeyboardInterrupt, SystemExit) as exc:
        failed = not isinstance(exc, SystemExit) or (exc.code not in (0, None))
        if failed:
            _write_incomplete_manifest(cfg, sample_dir, str(exc) or type(exc).__name__)
        if _PROGRESS is not None and failed:
            _PROGRESS.fail(str(exc) or type(exc).__name__)
        raise
    except Exception as exc:
        _write_incomplete_manifest(cfg, sample_dir, f"{type(exc).__name__}: {exc}")
        if _PROGRESS is not None:
            _PROGRESS.fail(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _PROGRESS = None


def _write_incomplete_manifest(cfg, sample_dir, error: str) -> None:
    """Mark a failed/interrupted pipeline run in the sample's manifest so the
    stage-times aggregation (and humans) can tell it never finished."""
    try:
        from pipeline_modules.utils.run_manifest import (
            MANIFEST_STATUS_INCOMPLETE,
            write_run_manifest,
        )

        step = {}
        if _PROGRESS is not None:
            step = {
                "step_index": _PROGRESS.state.get("step_index"),
                "step_name": _PROGRESS.state.get("step_name"),
            }
        write_run_manifest(
            sample_dir,
            module="main_pipeline",
            entrypoint="main",
            inputs={"config": str(cfg.get("project_name") or ""), "sample_dir": str(sample_dir)},
            outputs=[],
            started_at=_RUN_STARTED_AT,
            status=MANIFEST_STATUS_INCOMPLETE,
            extra={"error": str(error)[:500], **step},
        )
    except Exception:
        print("  NOTE: could not write incomplete run manifest (non-fatal)")


def _run_pipeline(args, cfg, config_path, sample_dir):
    from pipeline_modules.harness.progress import PIPELINE_MODE_SPINAL_CORD, pipeline_mode

    if pipeline_mode(cfg) == PIPELINE_MODE_SPINAL_CORD:
        run_spinal_cord_pipeline(args, cfg, config_path, sample_dir)
        return

    # 子进程模块（ANTs_registration 等）直接读 --config 的文件路径，吃不下
    # 部分覆盖块（config_N.json 没有 input 段会 KeyError）：把合并后的有效
    # 配置落盘，统一把这份文件传给子进程
    effective_config_path = sample_dir / "_effective_config.json"
    effective_config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    signal_ch = cfg["input"]["channels"]["signal"]
    reg_ch = cfg["input"]["channels"]["registration"]
    preprocessing_cfg = cfg["preprocessing"]
    zarr_cfg = preprocessing_cfg["zarr"]
    seg_cfg = cfg["segmentation"]
    reg_cfg = cfg["registration"]
    analysis_cfg = cfg["analysis"]
    density_cfg_path = resolve_density_cfg_path(analysis_cfg)
    use_hemisphere_label = bool(analysis_cfg.get("use_hemisphere_label", False))

    if getattr(args, "only_tubule", False) or getattr(args, "only_region_analysis", False):
        skip_reason = (
            "only_region_analysis: using existing skeleton CSVs."
            if getattr(args, "only_region_analysis", False)
            else "only_tubule: using existing intermediates."
        )
        for step_index, title in enumerate(
            [
                "Registration channel downsample",
                "Atlas registration and label outputs",
                "Signal preprocessing and Zarr conversion",
                "Segmentation",
                "Region density analysis",
            ],
            start=1,
        ):
            print_step(step_index, title)
            print_skip(skip_reason)
        mask_zarr_path = sample_dir / f"ch{signal_ch}_mask.zarr"
        warped_label_zarr = sample_dir / "upsampled_atlas_label.zarr"
        if not mask_zarr_path.exists():
            print(f"Error: mask Zarr not found: {mask_zarr_path}")
            sys.exit(1)
        print_step(6, "Vessel network reconstruction and region morphology")
        tubule_cfg = cfg.get("tubule_reconstruction", {})
        if not tubule_cfg.get("enabled"):
            print_skip("Tubule reconstruction disabled (tubule_reconstruction.enabled=false).")
            return
        ensure_tubule_reconstruction(
            sample_dir=sample_dir,
            signal_ch=f"ch{signal_ch}",
            mask_zarr_path=mask_zarr_path,
            tubule_cfg=tubule_cfg,
            input_resolution_xyz=cfg["input"]["resolution_xyz"],
            annotation_zarr_path=warped_label_zarr if warped_label_zarr.exists() else None,
            density_cfg_path=density_cfg_path,
            config_path=config_path,
            skip_skeleton=bool(getattr(args, "only_region_analysis", False)),
        )
        return

    print_step(1, "Registration channel downsample")
    if args.skip_registration:
        print_skip("Registration channel downsample skipped (--skip_registration).")
    else:
        brain_mask_path = ensure_brain_mask_dl(sample_dir, reg_ch, reg_cfg)
        ensure_registration_downsample(
            sample_dir,
            reg_ch,
            cfg["input"]["resolution_xyz"],
            preprocessing_cfg["downsample"]["target_resolution_xyz"],
            brain_mask=brain_mask_path,
            brain_mask_erode=int(reg_cfg.get("brain_mask_erode", 1)),
        )

    print_step(2, "Atlas registration and label outputs")
    warped_label_dir = warped_label_zarr = None
    hemisphere_label_zarr = None
    if use_hemisphere_label and not bool(reg_cfg.get("save_upsampled_label_hemisphere_zarr", False)):
        print(
            "Error: analysis.use_hemisphere_label=true requires "
            "registration.save_upsampled_label_hemisphere_zarr=true."
        )
        sys.exit(1)
    if not args.skip_registration:
        warped_label_dir, warped_label_zarr = ensure_registration_outputs(
            sample_dir, signal_ch, reg_ch, reg_cfg, zarr_cfg, effective_config_path,
        )
        if use_hemisphere_label:
            hemisphere_label_zarr = sample_dir / "atlas_label_hemisphere.zarr"
    else:
        print_skip("Registration skipped (--skip_registration).")
        zarr_path_candidate = sample_dir / "upsampled_atlas_label.zarr"
        dir_path_candidate = sample_dir / "upsampled_atlas_label"
        if zarr_path_candidate.exists():
            warped_label_zarr = zarr_path_candidate
        hemisphere_candidate = sample_dir / "atlas_label_hemisphere.zarr"
        if use_hemisphere_label and hemisphere_candidate.exists():
            hemisphere_label_zarr = hemisphere_candidate
        if directory_has_files(dir_path_candidate):
            warped_label_dir = dir_path_candidate

    if use_hemisphere_label:
        hemisphere_label_zarr = sample_dir / "atlas_label_hemisphere.zarr"
        if warped_label_zarr:
            ensure_hemisphere_label_zarr(warped_label_zarr, hemisphere_label_zarr, zarr_cfg)

    print_step(3, "Signal preprocessing and Zarr conversion")
    esr_cfg = preprocessing_cfg.get("edge_signal_removal", {})
    edge_removal_enabled = esr_cfg.get("apply", False)
    if edge_removal_enabled and warped_label_dir:
        raw_tiff_dir = sample_dir / f"ch{signal_ch}"
        contour_tiff_dir = sample_dir / "ch0"
        prior_dir = sample_dir / "ch0_warped_image"
        clean_tiff_dir = sample_dir / f"ch{signal_ch}_preprocessed"
        clean_zarr_path = sample_dir / f"ch{signal_ch}.zarr"
        cmd = (
            f'"{PYTHON_EXE}" -m pipeline_modules.preprocessing.edge_signal_removal '
            f'--input_dir "{raw_tiff_dir}" '
            f'--contour_dir "{contour_tiff_dir}" '
            f'--output_dir "{clean_tiff_dir}" '
            f'--inward_px {esr_cfg.get("inward_px", 50)} '
            f'--outward_px {esr_cfg.get("outward_px", 0)} '
            f'--prior_dir "{prior_dir}" '
            f'--prior_curve_scale {esr_cfg.get("prior_curve_scale", 1.15)} '
            f'--prior_curve_smooth_sigma {esr_cfg.get("prior_curve_smooth_sigma", 2.0)} '
            f'--brightness_pct {esr_cfg.get("brightness_pct", 90.0)} '
            f'--contour_min_object_area_px {esr_cfg.get("contour_min_object_area_px", 50)} '
            f'--contour_morph_radius_px {esr_cfg.get("contour_morph_radius_px", 2)} '
            f'--contour_dilation_px {esr_cfg.get("contour_dilation_px", 2)} '
            f'--min_area_px {esr_cfg.get("min_area_px", 50)} '
            f'--suppression_weight {esr_cfg.get("suppression_weight", 1.0)} '
            f'--max_workers {esr_cfg.get("max_workers", 8)} '
            "--no_resume"
        )
        run_command(cmd, "3.2 Edge signal removal")
        signal_tiff_dir = clean_tiff_dir
        if clean_zarr_path.exists():
            remove_path(clean_zarr_path)
        zarr_path = ensure_signal_zarr(sample_dir, signal_ch, signal_tiff_dir, zarr_cfg)
    else:
        if edge_removal_enabled:
            print_note("Edge signal removal enabled, but atlas label TIFF is unavailable; using standard preprocessing.")
        print_note("3.1 TIFF preprocessing/enhancement")
        signal_tiff_dir = ensure_signal_tiff_dir(sample_dir, signal_ch, preprocessing_cfg)
        zarr_path = ensure_signal_zarr(sample_dir, signal_ch, signal_tiff_dir, zarr_cfg)

    print_step(4, "Segmentation")
    if seg_cfg["method"] == "spotiflow":
        spotiflow_label_zarr = warped_label_zarr
        if not spotiflow_label_zarr and seg_cfg.get("spotiflow", {}).get("label_zarr"):
            spotiflow_label_zarr = Path(seg_cfg["spotiflow"]["label_zarr"])
            if not spotiflow_label_zarr.is_absolute():
                spotiflow_label_zarr = sample_dir / spotiflow_label_zarr

        points_csv, region_counts_csv, summary_json = ensure_spotiflow_outputs(
            sample_dir,
            signal_ch,
            zarr_path,
            seg_cfg["spotiflow"],
            label_zarr_path=spotiflow_label_zarr if spotiflow_label_zarr and spotiflow_label_zarr.exists() else None,
            density_cfg_path=density_cfg_path,
        )
        print_step(5, "Spotiflow signal count summary")
        print_note(f"Whole-brain points CSV: {points_csv}")
        print_note(f"Summary JSON: {summary_json}")
        if spotiflow_label_zarr and spotiflow_label_zarr.exists():
            print_note(f"Per-region signal counts CSV: {region_counts_csv}")
        else:
            print_skip("Per-region counts skipped (atlas label Zarr unavailable).")
        if not _STUB["enabled"] and Path(region_counts_csv).exists():
            from pipeline_modules.utils.deliverable_paths import brain_distribution_stats_xlsx

            output_excel = brain_distribution_stats_xlsx(sample_dir, f"ch{signal_ch}")
            hierarchy_summary = export_spotiflow_region_count_hierarchy(
                region_counts_csv,
                density_cfg_path,
                output_excel,
            )
            print_note(f"Spotiflow hierarchy Excel: {hierarchy_summary['output_excel']}")
            if hierarchy_summary["unmapped_counts"]:
                unmapped_total = sum(hierarchy_summary["unmapped_counts"].values())
                print_note(
                    "Unmapped region IDs were excluded from hierarchy total: "
                    f"{len(hierarchy_summary['unmapped_counts'])} IDs, {unmapped_total} signals."
                )
        else:
            print_skip("Spotiflow hierarchy Excel skipped (region count CSV unavailable).")
    else:
        mask_zarr_path, _ = ensure_segmentation_outputs(sample_dir, signal_ch, zarr_path, seg_cfg)

        if warped_label_zarr:
            print_step(5, "Region density analysis")
            run_density_analysis(
                sample_dir,
                signal_ch,
                zarr_path,
                mask_zarr_path,
                warped_label_zarr,
                hemisphere_label_zarr,
                zarr_cfg,
                density_cfg_path,
                cfg["input"]["resolution_xyz"],
                hemisphere_only=bool(analysis_cfg.get("hemisphere_only", False)),
                hemisphere_signal_mode=str(analysis_cfg.get("hemisphere_signal_mode", "object")),
            )
        else:
            print_step(5, "Region density analysis")
            print_skip("Density analysis skipped (atlas label Zarr unavailable).")

        print_step(6, "Vessel network reconstruction and region morphology")
        tubule_cfg = cfg.get("tubule_reconstruction", {})
        if tubule_cfg.get("enabled"):
            ensure_tubule_reconstruction(
                sample_dir=sample_dir,
                signal_ch=f"ch{signal_ch}",
                mask_zarr_path=mask_zarr_path,
                tubule_cfg=tubule_cfg,
                input_resolution_xyz=cfg["input"]["resolution_xyz"],
                annotation_zarr_path=warped_label_zarr,
                density_cfg_path=density_cfg_path,
                config_path=config_path,
            )
        else:
            print_skip("Tubule reconstruction disabled (tubule_reconstruction.enabled=false).")

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)


def run_spinal_cord_pipeline(args, cfg, config_path, sample_dir):
    """Spinal-cord mode: preprocessing -> segmentation -> per-vertebra analysis.

    The vertebral-segment labels come from the SpinalJ wizard (run manually per
    sample); brain-specific steps (ANTs atlas registration, brain region
    density, vessel morphology) do not apply in this mode.
    """
    signal_ch = cfg["input"]["channels"]["signal"]
    preprocessing_cfg = cfg["preprocessing"]
    zarr_cfg = preprocessing_cfg["zarr"]
    seg_cfg = cfg["segmentation"]
    if seg_cfg.get("method") == "spotiflow":
        print("Error: mode=spinal_cord requires a mask-based segmentation method (threshold or cfos_unet).")
        sys.exit(1)

    print_step(1, "Signal preprocessing and Zarr conversion")
    signal_tiff_dir = ensure_signal_tiff_dir(sample_dir, signal_ch, preprocessing_cfg)
    zarr_path = ensure_signal_zarr(sample_dir, signal_ch, signal_tiff_dir, zarr_cfg)

    print_step(2, "Segmentation")
    mask_zarr_path, _ = ensure_segmentation_outputs(sample_dir, signal_ch, zarr_path, seg_cfg)

    print_step(3, "Spinal cord per-vertebra signal analysis")
    ensure_spinal_cord_outputs(
        sample_dir=sample_dir,
        signal_ch=signal_ch,
        zarr_path=zarr_path,
        mask_zarr_path=mask_zarr_path,
        spinal_cfg=cfg.get("spinal_cord", {}),
        resolution_xyz=cfg["input"]["resolution_xyz"],
    )

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
