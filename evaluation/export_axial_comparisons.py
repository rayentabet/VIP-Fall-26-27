"""Export six-panel axial lesion comparisons from a completed model run.

Discover every patient folder in test_predictions and export six-panel axial
PNGs for the union of ground-truth and predicted lesion-containing slices.
"""

from pathlib import Path
import csv
import os
import json

# ---------------- Settings: configurable result and input paths.
PROJECT_ROOT = Path(os.environ.get("VIP_RESULTS_ROOT", "results"))
PREDICTIONS_ROOT = Path(os.environ.get("VIP_PREDICTIONS_ROOT", str(PROJECT_ROOT / "training_best_params/test_predictions")))
FLAIR_ROOT = Path(os.environ.get("VIP_BRAIN_ROOT", "data/brain_extraction"))
OUTPUT_ROOT = Path(os.environ.get("VIP_QC_ROOT", str(PROJECT_ROOT / "checks")))
AXIAL_SLICES = 512
# pad_to_512: retain native axial slices and center-pad with blank slices to 512.
# require_native_512: refuse volumes that do not already have 512 axial planes.
GRID_MODE = "pad_to_512"
# Ascending slice numbers go from inferior (bottom) to superior (top).
# Change to superior_to_inferior only if that is your professor's slice order.
SLICE_ORDER = "inferior_to_superior"
DPI = 120
# These are exporter review thresholds, not clinical registration standards.
# Small qform/sform differences remain visible as warnings. Their allowed size
# is capped at 0.01 mm AND 1% of the smallest voxel dimension.
QFORM_SFORM_REVIEW_MM = 0.001
QFORM_SFORM_MAX_MM = 0.01
QFORM_SFORM_MAX_VOXEL_FRACTION = 0.01

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, rows, fields):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def same_grid(first, second):
    return (first.shape == second.shape and
            np.allclose(first.affine, second.affine, atol=1e-4, rtol=0))


class AlignmentError(ValueError):
    """The input headers do not establish a consistent shared slice grid."""


def load_image(path):
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D NIfTI, got {image.shape}: {path}")
    if (not np.isfinite(image.affine).all() or
            abs(np.linalg.det(image.affine[:3, :3])) < 1e-10):
        raise ValueError(f"Invalid spatial affine: {path}")
    return image


def read_data(image, name):
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise ValueError(f"NaN or infinite values in {name}")
    return data


def mask_image(image, name):
    data = read_data(image, name)
    if np.any(data < 0) or not np.allclose(data, np.rint(data), atol=1e-5, rtol=0):
        raise ValueError(f"{name} must contain nonnegative integer mask labels, not probabilities")
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    return nib.Nifti1Image((data > 0).astype(np.uint8), image.affine, header)


def validate_flair_geometry(images):
    """Allow the integer zero-padding used by this project's training pipeline.

    Affines describe physical correspondence. This does not register scans or
    establish that their anatomy is correctly registered.
    """
    first, second = images["baseline"], images["followup"]
    if not same_grid(first, second):
        raise ValueError("FLAIR 1 and FLAIR 2 must already share the same registered voxel grid")
    reference = images["prediction"]
    canonical_ref = nib.as_closest_canonical(reference)
    canonical_flair = nib.as_closest_canonical(first)
    transform = np.linalg.solve(canonical_ref.affine, canonical_flair.affine)
    offset = transform[:3, 3]
    if (not np.allclose(transform[:3, :3], np.eye(3), atol=1e-4, rtol=0) or
            not np.allclose(offset, np.rint(offset), atol=1e-3, rtol=0)):
        raise ValueError("FLAIR and saved masks are not the same grid or an integer-padded version; "
                         "check preprocessing/registration before comparing")
    offset = np.rint(offset).astype(int)
    if np.any(offset < 0) or np.any(offset + canonical_flair.shape > np.array(canonical_ref.shape)):
        raise ValueError("FLAIR field of view extends outside the saved prediction grid")
    expected_offset = (np.array(canonical_ref.shape) - canonical_flair.shape) // 2
    if not np.array_equal(offset, expected_offset):
        raise ValueError(f"FLAIR position differs from expected centered training padding: "
                         f"observed offset {offset.tolist()}, expected {expected_offset.tolist()}")
    units = {img.header.get_xyzt_units()[0] for img in images.values()}
    if len(units) != 1:
        raise ValueError(f"NIfTI spatial units disagree: {sorted(units)}")
    return offset.tolist()


def compare_header_transforms(image, qform, sform):
    """Classify within-file qform/sform disagreement without changing geometry."""
    corners = np.array([[x, y, z] for x in (0, image.shape[0] - 1)
                        for y in (0, image.shape[1] - 1) for z in (0, image.shape[2] - 1)])
    disagreement = float(np.max(np.linalg.norm(
        nib.affines.apply_affine(qform, corners) - nib.affines.apply_affine(sform, corners), axis=1)))
    units = image.header.get_xyzt_units()[0]
    mm_per_unit = {"meter": 1000.0, "mm": 1.0, "micron": .001}.get(units)
    if mm_per_unit is None:
        # Without known units, retain the previous strict native-unit check.
        limit = review_limit = .001
    else:
        smallest_voxel_mm = float(nib.affines.voxel_sizes(image.affine).min() * mm_per_unit)
        limit_mm = min(QFORM_SFORM_MAX_MM,
                       QFORM_SFORM_MAX_VOXEL_FRACTION * smallest_voxel_mm)
        limit = limit_mm / mm_per_unit
        review_limit = min(QFORM_SFORM_REVIEW_MM, limit_mm) / mm_per_unit
    classification = "error" if disagreement > limit else "warning" if disagreement > review_limit else "match"
    return {"classification": classification, "max_corner_disagreement": disagreement,
            "spatial_units": units, "review_threshold": review_limit,
            "error_threshold": limit,
            "max_corner_disagreement_mm": disagreement * mm_per_unit if mm_per_unit is not None else None,
            "max_voxel_fraction": QFORM_SFORM_MAX_VOXEL_FRACTION,
            "selected_transform": "sform"}


def inspect_alignment(images):
    """Check metadata before reading masks or exporting any comparison image.

    A pass establishes header-based spatial correspondence, not anatomical
    registration accuracy or proof that the file belongs to the named patient.
    """
    report = {"status": "not_checked", "checks": [], "issues": [], "inputs": {},
              "limitation": "Headers cannot detect misregistered anatomy or wrongly labeled files "
                            "when their stored geometry is identical"}

    def check(name, passed, message):
        report["checks"].append({"check": name, "passed": bool(passed), "message": message})
        if not passed:
            report["issues"].append({"severity": "error", "check": name, "message": message})

    for name, image in images.items():
        canonical = nib.as_closest_canonical(image)
        qform, qcode = image.get_qform(coded=True)
        sform, scode = image.get_sform(coded=True)
        report["inputs"][name] = {
            "shape": list(image.shape), "axis_codes": list(nib.aff2axcodes(image.affine)),
            "voxel_spacing": nib.affines.voxel_sizes(image.affine).tolist(),
            "spatial_units": image.header.get_xyzt_units()[0],
            "affine": image.affine.tolist(), "qform_code": int(qcode), "sform_code": int(scode),
            "canonical_shape": list(canonical.shape), "canonical_affine": canonical.affine.tolist()}
        check(f"{name}:spatial_transform", bool(qcode or scode),
              f"{name}: qform code={qcode}, sform code={scode}; at least one coded spatial transform is required")
        if qcode and scode:
            comparison = compare_header_transforms(image, qform, sform)
            report["inputs"][name]["qform_sform_comparison"] = comparison
            message = (f"{name}: qform/sform maximum corner disagreement="
                       f"{comparison['max_corner_disagreement']:.6g} {comparison['spatial_units']}; "
                       f"error limit={comparison['error_threshold']:.6g}; "
                       f"review threshold={comparison['review_threshold']:.6g}")
            check(f"{name}:qform_sform", comparison["classification"] != "error", message)
            if comparison["classification"] == "warning":
                report["issues"].append({"severity": "warning", "check": f"{name}:qform_sform",
                                         "message": message + ". Small header difference: retaining the "
                                         "existing sform; cross-file grid checks are unchanged"})
        spacing_matches = np.allclose(image.header.get_zooms()[:3],
                                      nib.affines.voxel_sizes(image.affine), rtol=1e-4, atol=1e-5)
        check(f"{name}:voxel_spacing", spacing_matches,
              f"{name}: header spacing {list(image.header.get_zooms()[:3])} versus "
              f"affine spacing {nib.affines.voxel_sizes(image.affine).tolist()}")
    units = {image.header.get_xyzt_units()[0] for image in images.values()}
    check("spatial_units", len(units) == 1, f"NIfTI spatial units: {sorted(units)}")
    if "unknown" in units:
        report["issues"].append({"severity": "warning", "check": "unknown_spatial_units",
                                 "message": "At least one input has unspecified spatial units; "
                                            "physical units need manual confirmation"})
    reference = images["prediction"]
    for name in ("ground_truth", "probability"):
        check(f"prediction_vs_{name}", same_grid(reference, images[name]),
              f"Saved {name} and prediction must share their original grid "
              "(shape, spacing, orientation, and physical origin)")
    try:
        report["flair_padding_offset"] = validate_flair_geometry(images)
        check("flair_vs_masks", True, "Both FLAIRs match the saved masks after expected integer training padding")
    except ValueError as error:
        check("flair_vs_masks", False, str(error))
    view_geometry = native_plane_geometry(reference)
    report["view_geometry"] = view_geometry
    if view_geometry["oblique"]:
        report["issues"].append({
            "severity": "warning", "check": "native_oblique_view",
            "message": (f"Native axial slice plane is tilted "
                        f"{view_geometry['tilt_from_anatomical_axial_degrees']:.3f} degrees; "
                        "native planes are preserved without interpolation. Shared obliquity "
                        "alone is not a cross-file alignment mismatch")})
    try:
        shape, affine, padding = make_axial_grid(reference)
        report["output_grid"] = {"shape": list(shape), "affine": affine.tolist(), "padding": list(padding)}
        check("axial_grid", True, "512-plane native axial view uses reordering and blank padding only; "
              "original slice tilt is retained")
    except ValueError as error:
        check("axial_grid", False, str(error))
    report["status"] = ("failed" if any(i["severity"] == "error" for i in report["issues"])
                        else "passed_with_warnings" if report["issues"] else "passed")
    return report


def native_plane_geometry(reference):
    """Describe the preserved plane; canonical ordering does not remove tilt."""
    affine = nib.as_closest_canonical(reference).affine
    normal = np.cross(affine[:3, 0], affine[:3, 1])
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal *= -1
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
    oblique = not np.allclose(normal, (0, 0, 1), atol=1e-5, rtol=0)
    return {"plane": "native axial (oblique)" if oblique else "native axial",
            "oblique": oblique, "tilt_from_anatomical_axial_degrees": tilt,
            "plane_normal_world_ras": normal.tolist(),
            "in_plane_voxel_spacing": nib.affines.voxel_sizes(affine)[:2].tolist(),
            "anatomical_axial_reslicing": False}


def grid_placement(image, target):
    """Return the exact canonical-array offset into the common output grid."""
    image = nib.as_closest_canonical(image)
    shape, affine = target
    transform = np.linalg.solve(affine, image.affine)
    offset = np.rint(transform[:3, 3]).astype(int)
    if not (np.allclose(transform[:3, :3], np.eye(3), atol=1e-5, rtol=0) and
            np.allclose(transform[:3, 3], offset, atol=1e-3, rtol=0) and
            np.all(offset >= 0) and np.all(offset + image.shape <= np.asarray(shape))):
        raise AlignmentError("Input cannot be placed on the output grid using integer padding only")
    return {"canonical_shape": list(image.shape), "offset_in_output": offset.tolist()}


def make_axial_grid(reference):
    """Preserve native slice planes, including tilt, and center-pad to 512."""
    if GRID_MODE not in ("pad_to_512", "require_native_512"):
        raise ValueError(f"Unknown GRID_MODE: {GRID_MODE}")
    if AXIAL_SLICES != 512:
        raise ValueError("This export uses exactly 512 axial planes")
    if SLICE_ORDER not in ("inferior_to_superior", "superior_to_inferior"):
        raise ValueError(f"Unknown SLICE_ORDER: {SLICE_ORDER}")
    canonical = nib.as_closest_canonical(reference)
    affine = canonical.affine.copy()
    shape = np.asarray(canonical.shape)
    if GRID_MODE == "require_native_512":
        if shape[2] != 512:
            raise ValueError(f"Requires 512 existing native axial planes; canonical shape is "
                             f"{tuple(shape)}")
    if shape[2] > 512:
        raise ValueError("More than 512 native axial slices: padding cannot reduce the count. "
                         "No cropping or resampling is performed")
    before = int((512 - shape[2]) // 2)
    after = int(512 - shape[2] - before)
    # Shift the grid origin so every real voxel keeps its physical coordinate.
    affine[:3, 3] -= affine[:3, 2] * before
    shape[2] = 512
    return tuple(int(n) for n in shape), affine, (before, after)


def sample(image, target, is_mask=False, probability=False):
    image = nib.as_closest_canonical(image)
    shape, affine = target
    data = read_data(image, "input volume")
    if probability:
        if data.min() < -1e-6 or data.max() > 1 + 1e-6:
            raise ValueError("prob_map must contain probabilities in [0, 1], not logits")
        data = np.clip(data, 0, 1)
    if image.shape != shape or not np.allclose(image.affine, affine, atol=1e-6, rtol=0):
        offset = grid_placement(image, target)["offset_in_output"]
        # Reproduce integer training padding exactly, without interpolation.
        result = np.zeros(shape, dtype=np.float32)
        result[tuple(slice(int(start), int(start + size))
                     for start, size in zip(offset, image.shape))] = data
        data = result
    return data > 0 if is_mask else data


def display_limits(data):
    values = data[data != 0]
    if not values.size:
        return 0.0, 1.0
    lower, upper = np.percentile(values, [1, 99])
    if upper <= lower:
        lower, upper = float(values.min()), float(values.max())
    return (float(lower), float(upper)) if upper > lower else (float(lower) - 1, float(upper) + 1)


def rgba_mask(mask, color, alpha=0.7):
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[mask] = (*color, alpha)
    return rgba


def render_slice(volumes, z, number, patient_id, dice, windows, destination, padding, aspect=1,
                 view_geometry=None):
    # Closest-RAS native view: right toward image left, anterior toward image top.
    planes = {key: np.fliplr(value[:, :, z].T) for key, value in volumes.items()}
    gt, pred = planes["ground_truth"], planes["prediction"]
    fig, axes = plt.subplots(1, 6, figsize=(26, 5.2), facecolor="white")
    titles = ["Baseline FLAIR", "Follow-up FLAIR", "Ground truth",
              "Prediction", "Overlay\nGreen = GT, Red = Pred, Yellow = Both",
              "Prediction probability"]
    try:
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=11)
            ax.set_facecolor("black")
            ax.set_axis_off()
        axes[0].imshow(planes["baseline"], cmap="gray", origin="lower",
                       vmin=windows[0][0], vmax=windows[0][1], interpolation="nearest")
        for ax in axes[1:5]:
            ax.imshow(planes["followup"], cmap="gray", origin="lower",
                      vmin=windows[1][0], vmax=windows[1][1], interpolation="nearest")
        axes[2].imshow(rgba_mask(gt, (0, 1, 0)), origin="lower", interpolation="nearest")
        axes[3].imshow(rgba_mask(pred, (1, 0, 0)), origin="lower", interpolation="nearest")
        combined = rgba_mask(gt, (0, 1, 0))
        combined[pred] = (1, 0, 0, .7)
        combined[gt & pred] = (1, 1, 0, .8)
        axes[4].imshow(combined, origin="lower", interpolation="nearest")
        heat = axes[5].imshow(planes["probability"], cmap="hot", vmin=0, vmax=1,
                              origin="lower", interpolation="nearest")
        fig.colorbar(heat, ax=axes[5], fraction=.045, pad=.03, ticks=[0, .2, .4, .6, .8, 1])
        # Preserve physical image proportions, including anisotropic in-plane voxels.
        for ax in axes:
            ax.set_aspect(aspect)
        plane_label = (view_geometry or {}).get("plane", "native axial").capitalize()
        fig.suptitle(f"Test patient {patient_id} | {plane_label} slice {number:03d} / 511 | "
                     f"GT vs Prediction | Full volume Dice = {dice:.4f}", fontsize=13)
        grid_label = (f"512-plane grid | blank padding: {padding[0]} before, {padding[1]} after"
                      if any(padding) else "512-plane native grid (RAS order)")
        tilt_note = (f" | native tilt {view_geometry['tilt_from_anatomical_axial_degrees']:.2f} degrees"
                     if view_geometry and view_geometry["oblique"] else "")
        fig.text(.5, .018, f"{grid_label}{tilt_note} | zero-based | {SLICE_ORDER.replace('_', ' ')} | "
                 "Native view: right toward image left", ha="center", fontsize=9)
        fig.subplots_adjust(left=.015, right=.985, bottom=.08, top=.83, wspace=.16)
        temporary = destination.with_name(destination.name + ".partial")
        fig.savefig(temporary, format="png", dpi=DPI, facecolor="white")
        temporary.replace(destination)
    finally:
        plt.close(fig)


def process_patient(patient_id, paths):
    destination = OUTPUT_ROOT / patient_id
    destination.mkdir(parents=True, exist_ok=True)
    incomplete = destination / "EXPORT_INCOMPLETE.txt"
    incomplete.write_text("Export in progress, failed, or interrupted; see run_summary.json.\n")
    alignment_path = destination / "alignment_report.json"
    atomic_json(alignment_path, {"patient_id": patient_id, "status": "not_checked", "issues": []})
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required NIfTI files: " + "; ".join(missing))
    images = {key: load_image(path) for key, path in paths.items()}
    reference = images["prediction"]
    alignment = inspect_alignment(images)
    alignment["patient_id"] = patient_id
    alignment["paths"] = {key: str(path) for key, path in paths.items()}
    atomic_json(alignment_path, alignment)
    if alignment["status"] == "failed":
        raise AlignmentError("; ".join(i["message"] for i in alignment["issues"] if i["severity"] == "error"))
    padding_offset = alignment["flair_padding_offset"]
    gt_image = mask_image(images["ground_truth"], "ground_truth")
    pred_image = mask_image(reference, "prediction")
    gt = np.asarray(gt_image.dataobj, dtype=bool)
    pred = np.asarray(pred_image.dataobj, dtype=bool)
    denominator = int(gt.sum()) + int(pred.sum())
    # Dice is measured on the SAVED original masks, before adding blank slices.
    dice = 2 * int(np.count_nonzero(gt & pred)) / denominator if denominator else 1.0
    del gt, pred
    shape, affine, padding = make_axial_grid(reference)
    source_axial_count = nib.as_closest_canonical(reference).shape[2]
    target = (shape, affine)
    placements = {key: grid_placement(image, target) for key, image in images.items()}
    alignment["placements_in_common_grid"] = placements
    atomic_json(alignment_path, alignment)
    volumes = {
        "baseline": sample(images["baseline"], target),
        "followup": sample(images["followup"], target),
        "ground_truth": sample(gt_image, target, is_mask=True),
        "prediction": sample(pred_image, target, is_mask=True),
        "probability": sample(images["probability"], target, probability=True),
    }
    windows = [display_limits(volumes[key]) for key in ("baseline", "followup")]
    gt_counts = volumes["ground_truth"].sum(axis=(0, 1))
    pred_counts = volumes["prediction"].sum(axis=(0, 1))
    rows = []
    spacing = nib.affines.voxel_sizes(affine)
    aspect = float(spacing[1] / spacing[0])
    view_geometry = alignment["view_geometry"]
    for number in range(512):
        z = number if SLICE_ORDER == "inferior_to_superior" else 511 - number
        g, p = int(gt_counts[z]), int(pred_counts[z])
        selected = bool(g or p)
        filename = f"axial_slice_{number:03d}.png" if selected else ""
        source_z = z - padding[0]
        is_padding = not 0 <= source_z < source_axial_count
        source_indices = {}
        for name, placement in placements.items():
            native_z = z - placement["offset_in_output"][2]
            source_indices[f"{name}_source_axial_slice"] = (
                int(native_z) if 0 <= native_z < placement["canonical_shape"][2] else None)
        # An oblique plane has no single world-z coordinate. Record a point at
        # its origin and center; its common normal is stored in the JSON report.
        origin = nib.affines.apply_affine(affine, (0, 0, z))
        center = nib.affines.apply_affine(affine, ((shape[0] - 1) / 2, (shape[1] - 1) / 2, z))
        rows.append({"slice": number, "grid_z_index": z, **source_indices,
                     "source_axial_slice": None if is_padding else int(source_z),
                     "is_padding": is_padding,
                     **{f"plane_origin_world_{axis}": float(value) for axis, value in zip("xyz", origin)},
                     **{f"plane_center_world_{axis}": float(value) for axis, value in zip("xyz", center)},
                     "gt_voxels": g, "prediction_voxels": p,
                     "presence": "both" if g and p else "gt_only" if g else "prediction_only" if p else "neither",
                     "exported": selected, "filename": filename})
        if selected:
            render_slice(volumes, z, number, patient_id, dice, windows,
                         destination / filename, padding, aspect=aspect, view_geometry=view_geometry)
        if number % 64 == 0:
            print(f"  {patient_id}: checked {number + 1}/512 planes", flush=True)
    # Remove only this exporter's stale images after a successful rerun.
    keep = {row["filename"] for row in rows if row["exported"]}
    for previous in destination.glob("axial_slice_[0-9][0-9][0-9].png"):
        if previous.name not in keep:
            previous.unlink()
    atomic_csv(destination / "slice_index.csv", rows, list(rows[0]))
    metadata = {
        "patient_id": patient_id, "status": "complete", "exported_slices": len(keep),
        "full_volume_dice_original_grid": dice, "empty_masks_dice_convention": 1.0,
        "grid_mode": GRID_MODE, "resampled": False, "slice_order": SLICE_ORDER,
        "axial_padding_before": padding[0], "axial_padding_after": padding[1],
        "source_axial_slice_convention": "zero-based canonical RAS, inferior to superior",
        "display": "closest-RAS native view; right toward image left; original obliquity retained",
        "view_geometry": view_geometry,
        "spatial_units": reference.header.get_xyzt_units()[0],
        "output_grid_shape": list(shape), "output_grid_affine": affine.tolist(),
        "source_prediction_canonical_shape": list(nib.as_closest_canonical(reference).shape),
        "flair_padding_offset_in_canonical_prediction_grid": padding_offset,
        "alignment_status": alignment["status"], "placements_in_common_grid": placements,
        "interpolation": "none; axis reordering and zero-padding only",
        "professor_slice_match": "Unverified: requires their grid, padding placement and slice order",
        "sources": {key: {"path": str(paths[key]), "shape": list(image.shape),
                           "axis_codes": list(nib.aff2axcodes(image.affine)),
                           "affine": image.affine.tolist()} for key, image in images.items()},
        "slices": rows,
    }
    atomic_json(destination / "slice_index.json", metadata)
    (destination / "README.txt").write_text(
        f"Patient {patient_id}: {len(keep)} lesion-containing axial slice images.\n"
        "Open axial_slice_000.png etc. in numeric order; missing numbers have neither mask.\n"
        "Each PNG: baseline FLAIR, follow-up FLAIR, GT, prediction, overlay, probability.\n"
        "Green = GT; red = prediction; yellow = overlap.\n"
        "slice_index.csv includes all 512 planes, including negative planes, for adjacent-slice review.\n"
        "GT-only means GT exists somewhere on the slice and prediction is entirely absent;\n"
        "'both' does not imply every lesion on that slice was detected.\n"
        "Native slices and voxel spacing are preserved. Blank axial slices are center-padded to 512.\n"
        "source_axial_slice maps output indices to the saved mask's canonical RAS axial indices.\n"
        "Padding rows have no source index. No interpolation or duplicated anatomy is used.\n"
        "Each modality's source slice index is recorded; all panels share the same physical plane.\n"
        "Native obliquity is retained and flagged as a review note, not as a cross-file alignment error.\n"
        "CSV origin/center coordinates and the JSON plane normal describe the shared slice plane.\n"
        "alignment_report.json documents geometry checks. Header checks cannot prove anatomical registration.\n"
        "Professor's slice matching also depends on padding placement and slice direction.\n"
        + ("Both masks are empty: no PNGs were needed.\n" if not keep else ""), encoding="utf-8")
    incomplete.unlink()
    return {"patient_id": patient_id, "status": "complete", "exported_slices": len(keep),
            "full_volume_dice": dice, "resampled": False,
            "axial_padding_before": padding[0], "axial_padding_after": padding[1],
            "output_folder": str(destination)}


def patient_paths(patient_id):
    prediction_dir = PREDICTIONS_ROOT / patient_id
    flair_dir = FLAIR_ROOT / patient_id
    return {"baseline": flair_dir / "flair1_brain.nii.gz",
            "followup": flair_dir / "flair2_brain.nii.gz",
            "ground_truth": prediction_dir / "ground_truth.nii.gz",
            "prediction": prediction_dir / "pred_mask.nii.gz",
            "probability": prediction_dir / "prob_map.nii.gz"}


def main():
    if not PREDICTIONS_ROOT.is_dir():
        raise FileNotFoundError(f"Prediction folder not found: {PREDICTIONS_ROOT}")
    # Output must be separate from both input directory trees.
    for source in (PREDICTIONS_ROOT, FLAIR_ROOT):
        output, source = OUTPUT_ROOT.resolve(), source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("OUTPUT_ROOT must be separate from both source directory trees")
    patient_ids = sorted(p.name for p in PREDICTIONS_ROOT.iterdir()
                         if p.is_dir() and not p.name.startswith((".", "_")))
    if not patient_ids:
        raise RuntimeError("No patient folders found in test_predictions")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT_ROOT / "patient_ids.json", patient_ids)
    inventory = [{"patient_id": pid, "kind": key, "path": str(path), "exists": path.is_file()}
                 for pid in patient_ids for key, path in patient_paths(pid).items()]
    atomic_csv(OUTPUT_ROOT / "input_inventory.csv", inventory,
               ["patient_id", "kind", "path", "exists"])
    print(f"Found {len(patient_ids)} patient folders: {', '.join(patient_ids)}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Grid: {GRID_MODE}; slices 0-511; order: {SLICE_ORDER}.")
    print("Native slices retained; blank slices center-padded to 512; no interpolation.")
    print("Professor's exact slice numbering also depends on their padding placement and slice order.")
    summary = {"status": "running", "patient_ids": patient_ids, "patients": []}
    atomic_json(OUTPUT_ROOT / "run_summary.json", summary)
    flag_rows = []
    flag_fields = ["patient_id", "alignment_status", "severity", "check", "message"]
    atomic_csv(OUTPUT_ROOT / "alignment_flags.csv", flag_rows, flag_fields)
    for index, patient_id in enumerate(patient_ids, start=1):
        print(f"\n[{index}/{len(patient_ids)}] Patient {patient_id}", flush=True)
        try:
            result = process_patient(patient_id, patient_paths(patient_id))
            print(f"  Saved {result['exported_slices']} images: {result['output_folder']}")
        except Exception as error:
            result = {"patient_id": patient_id, "status": "failed",
                      "error": f"{type(error).__name__}: {error}"}
            report_path = OUTPUT_ROOT / patient_id / "alignment_report.json"
            report = json.loads(report_path.read_text())
            if report["status"] == "not_checked" or (
                    isinstance(error, AlignmentError) and report["status"] != "failed"):
                report["issues"].append({
                    "severity": "error",
                    "check": "common_grid_placement" if isinstance(error, AlignmentError) else "input_files",
                    "message": result["error"]})
                if isinstance(error, AlignmentError):
                    report["status"] = "failed"
                atomic_json(report_path, report)
            print(f"  FAILED: {result['error']}", flush=True)
        report_path = OUTPUT_ROOT / patient_id / "alignment_report.json"
        report = json.loads(report_path.read_text())
        result["alignment_status"] = report["status"]
        result["alignment_report"] = str(report_path)
        result["alignment_issues"] = report["issues"]
        for issue in report["issues"]:
            flag_rows.append({"patient_id": patient_id, "alignment_status": report["status"], **issue})
            if issue["severity"] == "warning":
                print(f"  REVIEW FLAG: {issue['message']}", flush=True)
        atomic_csv(OUTPUT_ROOT / "alignment_flags.csv", flag_rows, flag_fields)
        summary["patients"].append(result)
        atomic_json(OUTPUT_ROOT / "run_summary.json", summary)
    failures = [p for p in summary["patients"] if p["status"] == "failed"]
    summary["status"] = "complete_with_errors" if failures else "complete"
    summary["completed_patients"] = len(patient_ids) - len(failures)
    summary["failed_patients"] = len(failures)
    atomic_json(OUTPUT_ROOT / "run_summary.json", summary)
    print(f"\nFinished: {summary['completed_patients']}/{len(patient_ids)} patients; "
          f"{sum(p.get('exported_slices', 0) for p in summary['patients'])} images.")
    if failures:
        print("Failed IDs: " + ", ".join(p["patient_id"] for p in failures))
        print("Details: alignment_flags.csv, per-patient alignment_report.json, and run_summary.json.")
        print("Fix flagged inputs and rerun; no images are generated for patients failing alignment checks.")
    print(f"Open patient folders here: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
