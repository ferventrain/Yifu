"""Blockwise full-sample inference for an immutable lsa_dl model version.

The ROI prediction path in workbench.py is exact per block; this runner applies
the same normalization and inference settings to every grid block and writes
one full-shape uint8 foreground mask.  It is resumable and records a JSON
status/manifest next to the output zarr.

Default tissue screening uses the low-resolution overview: only blocks with
max overview intensity >= the chosen overview percentile are inferred; skipped
blocks remain fill_value=0. Pass --screen-percentile 0 to infer all blocks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .workbench import DeepWorkbench

RUNNER = "lsa_dl_full_inference"
RUNNER_VERSION = 1


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _screen_blocks(wb: DeepWorkbench, preview: Path, *, percentile: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import zarr
    from ..lsa.core import spec_for_indices

    grid = wb.grid
    nz, ny, nx = (int(v) for v in grid.grid_shape)
    full_z, full_y, full_x = (int(v) for v in grid.full_shape_zyx)
    overview_path = preview / f"{wb.channel}.zarr" / "0"
    info: dict[str, Any] = {
        "preview_zarr": str(overview_path),
        "percentile": float(percentile),
        "total_blocks": int(nz * ny * nx),
    }
    if percentile <= 0:
        plan = []
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    spec = spec_for_indices(grid, (iz, iy, ix))
                    if spec is not None:
                        plan.append({"key": iz * ny * nx + iy * nx + ix, "indices": [iz, iy, ix], "bounds": spec["core_bbox_zyx"]})
        info.update({"screened": False, "selected_blocks": len(plan)})
        return plan, info
    if not overview_path.is_dir():
        raise FileNotFoundError(f"overview preview not found: {overview_path}")
    ov = np.asarray(zarr.open_array(str(overview_path), mode="r")[:], dtype=np.float32)
    pz, py, px = (int(v) for v in ov.shape)
    stride_z = max(1, pz // 8)
    stride_y = max(1, py // 32)
    stride_x = max(1, px // 32)
    sample = ov[::stride_z, ::stride_y, ::stride_x]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("overview has no finite values")
    threshold = float(np.percentile(sample, float(percentile)))
    info.update({"threshold": threshold, "screened": True})
    plan = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                spec = spec_for_indices(grid, (iz, iy, ix))
                if spec is None:
                    continue
                (z0, z1), (y0, y1), (x0, x1) = spec["core_bbox_zyx"]
                oz0 = max(0, int(np.floor(z0 * pz / max(1, full_z))))
                oz1 = min(pz, max(oz0 + 1, int(np.ceil(z1 * pz / max(1, full_z)))))
                oy0 = max(0, int(np.floor(y0 * py / max(1, full_y))))
                oy1 = min(py, max(oy0 + 1, int(np.ceil(y1 * py / max(1, full_y)))))
                ox0 = max(0, int(np.floor(x0 * px / max(1, full_x))))
                ox1 = min(px, max(ox0 + 1, int(np.ceil(x1 * px / max(1, full_x)))))
                block = ov[oz0:oz1, oy0:oy1, ox0:ox1]
                if block.size and np.isfinite(block).any() and float(np.nanmax(block)) >= threshold:
                    plan.append({"key": iz * ny * nx + iy * nx + ix, "indices": [iz, iy, ix], "bounds": spec["core_bbox_zyx"]})
    info["selected_blocks"] = len(plan)
    del ov
    return plan, info


def _make_output(path: Path, shape: tuple[int, int, int]) -> Any:
    import zarr
    from numcodecs import Blosc
    return zarr.open_array(
        str(path), mode="w", zarr_format=2, shape=shape, chunks=(32, 512, 512), dtype="uint8",
        fill_value=0, compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE),
    )


def _configure_model(wb: DeepWorkbench, version: str, device: str, settings: dict[str, Any]) -> Any:
    import torch
    model = wb._load_model(version, device)
    if settings.get("bn_inference_mode", "batch") == "batch":
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.momentum = 0.0
    else:
        model.eval()
    return model


def run(args: argparse.Namespace) -> int:
    import torch
    from monai.inferers import SlidingWindowInferer

    workspace = Path(args.workspace)
    full_root = Path(args.full_root)
    wb = DeepWorkbench(workspace, full_root, channel=args.channel, device=args.device)
    state = wb.state
    version = args.version or state.get("active_version")
    if not version or version not in state.get("versions", {}):
        raise SystemExit(f"unknown version: {version!r}")
    meta = state["versions"][version]
    cfg = meta.get("model_config") or wb.model_config
    settings = wb._inference_settings(cfg)
    if args.screen_percentile < 0 or args.screen_percentile >= 100:
        raise SystemExit("--screen-percentile must be 0 (off) or in (0,100)")
    out_dir = Path(args.output_dir) if args.output_dir else (wb.root / "full_predictions" / version)
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = out_dir / f"{wb.channel}_foreground_mask.zarr"
    status_path = out_dir / f"{wb.channel}_foreground_mask.status.json"
    print(f"[{_now()}] planning blocks: version={version} channel={wb.channel} screen={args.screen_percentile}", flush=True)
    plan, screen = _screen_blocks(wb, Path(args.preview_root), percentile=float(args.screen_percentile))
    print(f"[{_now()}] plan selected={len(plan)}/{screen['total_blocks']} threshold={screen.get('threshold')}", flush=True)
    if args.dry_run:
        return 0
    model_sha = _sha256(wb.root / "versions" / version / "model.pt")
    signature = {
        "schema": 1, "runner": RUNNER, "runner_version": RUNNER_VERSION,
        "version": version, "channel": wb.channel, "device": str(args.device),
        "full_shape_zyx": list(wb.grid.full_shape_zyx),
        "grid_shape": list(wb.grid.grid_shape),
        "block_shape_zyx": list(wb.grid.block_shape_zyx),
        "model_sha256": model_sha, "threshold": float(cfg.get("threshold", 0.5)),
        "inference_settings": settings, "screening": screen,
    }
    if status_path.is_file() and zarr_path.is_dir() and not args.overwrite:
        old = json.loads(status_path.read_text(encoding="utf-8"))
        for k, v in signature.items():
            if old.get(k) != v:
                raise SystemExit(f"existing status signature mismatch on {k}; pass --overwrite to restart")
        status = old
        completed = set(int(v) for v in status.get("completed_blocks", []))
        print(f"[{_now()}] resuming: completed={len(completed)}/{len(plan)}", flush=True)
    else:
        if zarr_path.exists():
            import shutil
            shutil.rmtree(zarr_path)
        _make_output(zarr_path, tuple(wb.grid.full_shape_zyx))
        completed = set()
        status = {
            **signature, "created_at": _now(), "output_zarr": str(zarr_path),
            "output_shape_zyx": list(wb.grid.full_shape_zyx), "output_dtype": "uint8",
            "output_chunk_zyx": [32, 512, 512],
            "mask_meaning": {"0": "not foreground", "1": "predicted foreground (class 1)"},
            "completed_blocks": [], "total_plan": len(plan), "status": "running",
        }
        _atomic_json(status_path, status)
    if len(completed) >= len(plan):
        status.update({"status": "done", "updated_at": _now(), "completed_blocks": sorted(completed)})
        _atomic_json(status_path, status)
        print(f"[{_now()}] already done: {len(completed)} blocks", flush=True)
        return 0

    factor = int(np.prod([int(s) for s in cfg.get("strides", wb.model_config["strides"])]))
    model = _configure_model(wb, version, args.device, settings)
    za = __import__("zarr").open_array(str(zarr_path), mode="r+")
    t_start = time.time()
    last_save = time.time()
    processed = 0
    try:
        for bi, item in enumerate(plan):
            key = int(item["key"])
            if key in completed:
                continue
            bounds = tuple(tuple(int(x) for x in ax) for ax in item["bounds"])
            raw = wb._normalize_volume(wb._read_raw_core(wb.full_root, wb.channel, bounds))
            shape = raw.shape
            context = []
            for n, p in zip(shape, settings["context_pad_zyx"]):
                p = max(0, int(p))
                p = min(p, max(0, int(n) - 1))
                context.append(p)
            if any(context):
                raw = np.pad(raw, [(p, p) for p in context], mode=settings["context_pad_mode"])
            pads = [0 if n % factor == 0 else factor - n % factor for n in raw.shape]
            if any(pads):
                raw = np.pad(raw, [(0, p) for p in pads], mode="edge")
            z, y, x = raw.shape
            z_window = z if settings["full_z_window"] else min(z, 32)
            win = (min(z, z_window), min(y, 64), min(x, 64))
            win = tuple(max(factor, (int(v) // factor) * factor) for v in win)
            inferer = SlidingWindowInferer(roi_size=win, sw_batch_size=1, overlap=0.25, mode="gaussian")
            with torch.inference_mode():
                probs = torch.sigmoid(inferer(torch.from_numpy(raw)[None, None].to(args.device), model))
            pred = (probs[0, 0].detach().to("cpu").numpy() >= float(settings["threshold"])).astype(np.uint8)
            z0, y0, x0 = context
            pred = pred[z0: z0 + shape[0], y0: y0 + shape[1], x0: x0 + shape[2]]
            (bz0, bz1), (by0, by1), (bx0, bx1) = bounds
            za[bz0:bz1, by0:by1, bx0:bx1] = pred
            completed.add(key)
            processed += 1
            now = time.time()
            if processed % 5 == 0 or now - last_save > 20:
                status.update({
                    "updated_at": _now(), "completed_blocks": sorted(completed),
                    "completed_count": len(completed), "elapsed_sec": round(now - t_start, 1),
                    "last_indices": item["indices"],
                })
                _atomic_json(status_path, status)
                last_save = now
            if processed == 1 or processed % 20 == 0:
                elapsed = now - t_start
                rate = processed / max(elapsed, 1e-6)
                remain = (len(plan) - len(completed)) / max(rate, 1e-6)
                print(
                    f"[{_now()}] PROGRESS {len(completed)}/{len(plan)} block={item['indices']} "
                    f"rate={rate:.2f}/s eta={remain/60:.1f}min",
                    flush=True,
                )
    finally:
        status.update({
            "updated_at": _now(), "completed_blocks": sorted(completed),
            "completed_count": len(completed), "elapsed_sec": round(time.time() - t_start, 1),
            "status": "done" if len(completed) >= len(plan) else "interrupted",
        })
        _atomic_json(status_path, status)
        try:
            del model
            torch.cuda.empty_cache()
        except Exception:
            pass
    print(f"[{_now()}] finished status={status['status']} completed={len(completed)}/{len(plan)}", flush=True)
    return 0 if len(completed) >= len(plan) else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--full-root", required=True)
    ap.add_argument("--preview-root", required=True)
    ap.add_argument("--channel", default="ch1")
    ap.add_argument("--version", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--screen-percentile", type=float, default=99.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
