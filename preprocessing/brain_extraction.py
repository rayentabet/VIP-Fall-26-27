"""preprocessing/brain_extraction.py: semester workflow. Configure paths through VIP_* environment variables.
Install requirements.txt before running; GPU training requires CUDA.
"""
import os
from pathlib import Path

# Extract the frozen 47/8/39 cohort, optionally partitioned across processes.
# Uses official FreeSurfer SynthStrip; no registration, cropping, or grid changes.
# Patient outputs are flat: OUTPUT_ROOT/patient_ID/. Session logs are separate.

# ========================= EDIT THESE SETTINGS =========================
# VIP_SESSIONS and VIP_SESSION_INDEX control independent extraction batches.
SESSION_INDEX = int(os.environ.get("VIP_SESSION_INDEX", "1"))
NUMBER_OF_SESSIONS = int(os.environ.get("VIP_SESSIONS", "1"))
ALL_PATIENT_IDS = ['00408990_1', '00419514', '00516779', '00611104', '00713519', '00749499', '00788776', '00827068', '00832617', '00890265', '00890509', '00907490', '00952337', '00967329', '00967939', '01088689', '01092669', '01137872', '01207768', '01227551', '01228144', '01228578', '01267851', '01270947', '01296641', '01339318', '01344041', '01350625', '01356881', '01365320', '01372531', '01383096', '01386182', '01390427', '01397436', '01401875', '01406050_1', '01433180', '01434978', '01463048_2', '01563167', '01581148', '01668999', '01674741_1', '01722254', '01746833', '01853811', '01442531', '01454108', '01458991', '01465573', '01474239', '01476353', '01477668', '01138125', '00960975', '00981157', '01003818', '01019493', '01036141', '01083481', '01135143', '01480045', '01480874', '01514942', '01516594', '01521543', '01521704', '01524439', '01541622', '01551648', '01555356', '01559675', '01563507', '01564957', '01567493', '01579623', '01580142', '01583456', '01583831', '01601823', '01612192', '01613492', '01615097', '01623038', '01637762', '01639037', '01655462', '01661831', '01662717', '01666614', '01677215', '01709318', '01948624']
if SESSION_INDEX not in range(1, NUMBER_OF_SESSIONS + 1):
    raise ValueError("SESSION_INDEX must be between 1 and NUMBER_OF_SESSIONS.")
SESSION_NAME = f"batch_{SESSION_INDEX}_of_{NUMBER_OF_SESSIONS}"
PATIENT_IDS = ALL_PATIENT_IDS[SESSION_INDEX - 1::NUMBER_OF_SESSIONS]
print(f"Session {SESSION_INDEX}: {len(PATIENT_IDS)} patient entries: {PATIENT_IDS}")

# Prefer already N4-corrected inputs when available; this script does not perform N4.
INPUT_MODE = "auto"  # Prefer known N4/preprocessed pairs, otherwise original patient-folder names.
INPUT_ROOT = os.environ.get("VIP_INPUT_ROOT", "data/input")
# For INPUT_MODE="patient_folders", set INPUT_ROOT to your MRI dataset folder.

# GT_ROOT blank: annotations are in the same patient folders as the inputs.
# If INPUT_ROOT is an N4-only cache, set GT_ROOT to your original/aligned annotation root.
GT_ROOT = os.environ.get("VIP_GT_ROOT", "")
GT_FILE_OVERRIDES = {
    "01668999": "Segmentation-label.nii.gz",  # Keep the annotation selected in the training config.
}

OUTPUT_ROOT = os.environ.get("VIP_BRAIN_ROOT", "data/brain_extraction")
USE_GPU = True  # False allows CPU sessions.
BRAIN_BORDER_MM = 1.0  # SynthStrip default; retain CSF (do not use --no-csf).
SKIP_COMPLETED = True

# Optional exact relative filenames for patients whose names are ambiguous.
FILE_OVERRIDES = {
    # "patient_ID": {"flair1": "baseline.nii.gz", "flair2": "followup_to_FLAIR1.nii.gz"},
}
# ======================================================================

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone


def validate_settings():
    if not re.fullmatch(r"[A-Za-z0-9_-]+", SESSION_NAME):
        raise ValueError("SESSION_NAME may contain only letters, numbers, '-' and '_'.")
    if not PATIENT_IDS:
        raise ValueError("Add your patient IDs to PATIENT_IDS at the top before running.")
    if len(PATIENT_IDS) != len(set(PATIENT_IDS)):
        raise ValueError("PATIENT_IDS contains duplicate entries.")
    for patient_id in PATIENT_IDS:
        if not isinstance(patient_id, str) or not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", patient_id):
            raise ValueError(f"Invalid patient folder ID: {patient_id!r}")
    if INPUT_MODE not in ("auto", "n4_cache", "patient_folders"):
        raise ValueError("INPUT_MODE must be auto, n4_cache or patient_folders.")


validate_settings()
if not INPUT_ROOT.strip():
    INPUT_ROOT = input("Folder containing your preprocessed patient folders: ").strip()
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Download the official executable and main model into this runtime only.
TOOL_DIR = Path(os.environ.get("VIP_SYNTHSTRIP_CACHE", "/tmp/vip_synthstrip"))
SCRIPT_URL = "https://raw.githubusercontent.com/freesurfer/freesurfer/dev/mri_synthstrip/mri_synthstrip"
MODEL_URL = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/synthstrip/models/synthstrip.1.pt"
TOOL_PATH = TOOL_DIR / "mri_synthstrip.py"
MODEL_PATH = TOOL_DIR / "synthstrip.1.pt"


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(destination.suffix + ".partial")
    print("Downloading:", url, flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "VIP-SynthStrip-Colab"})
    with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    temporary.replace(destination)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_signature(paths):
    return [{"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in paths]


def resolve_pair(patient_id):
    patient_dir = Path(INPUT_ROOT) / patient_id
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient folder missing: {patient_dir}")
    known_pair = None
    if INPUT_MODE == "auto":
        for first, second in [
            ("flair1_n4.nii.gz", "flair2_aligned_n4.nii.gz"),
            ("FLAIR_1_n4.nii.gz", "FLAIR_2_n4.nii.gz"),
            ("flair1_standardized.nii.gz", "flair2_standardized.nii.gz"),
        ]:
            candidate = [patient_dir / first, patient_dir / second]
            if all(path.is_file() for path in candidate):
                known_pair = candidate
                break
    if patient_id in FILE_OVERRIDES:
        paths = [patient_dir / FILE_OVERRIDES[patient_id][key] for key in ("flair1", "flair2")]
    elif known_pair is not None:
        paths = known_pair
    elif INPUT_MODE == "n4_cache":
        paths = [patient_dir / "flair1_n4.nii.gz", patient_dir / "flair2_aligned_n4.nii.gz"]
    else:
        files = sorted(p for p in patient_dir.iterdir() if p.is_file()
                       and not p.name.startswith(".")
                       and p.name.lower().endswith((".nii", ".nii.gz"))
                       and not p.name.lower().startswith(("segment", "sub_")))
        baseline = [p for p in files if p.name.lower() in
                    ("flair_1.nii", "flair_1.nii.gz", "flair1.nii", "flair1.nii.gz")]
        registered = [p for p in files if "_to_flair1" in p.name.lower()
                      or "_to_flair_1" in p.name.lower()]
        originals = [p for p in files if "_to_" not in p.name.lower()]
        explicit_followup = [p for p in originals if p.name.lower() in
                             ("flair_2.nii", "flair_2.nii.gz", "flair2.nii", "flair2.nii.gz")]
        if len(registered) == 1 and len(baseline) == 1:
            paths = [baseline[0], registered[0]]
        elif len(registered) == 1 and len(originals) in (1, 2):
            paths = [originals[0], registered[0]]
            stem = paths[0].name.lower().removesuffix(".gz").removesuffix(".nii")
            if stem == paths[1].name.lower().split("_to_flair")[0]:
                raise ValueError(f"Missing baseline for {patient_id}; use FILE_OVERRIDES.")
        elif not registered and len(baseline) == len(explicit_followup) == 1:
            paths = [baseline[0], explicit_followup[0]]
            print(f"{patient_id}: extracting native FLAIR pair; alignment is not established.")
        elif not registered and len(originals) == 2:
            paths = originals
            print(f"{patient_id}: assuming dated names sort baseline first; no registration performed.")
        else:
            raise ValueError(f"Ambiguous MRI pair for {patient_id}: {[p.name for p in files]}. "
                             "Specify FILE_OVERRIDES.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}. For N4 mode, run N4 first or choose patient_folders.")
    print(f"{patient_id}: selected {paths[0].name} and {paths[1].name}")
    return paths


def geometry_matches(first, second):
    return first.shape == second.shape and np.allclose(first.affine, second.affine, atol=1e-4)


def verify_and_save(source, mask_path, stripped_path):
    original = nib.load(source)
    inferred = nib.load(mask_path)
    if len(original.shape) != 3 or not geometry_matches(original, inferred):
        raise RuntimeError(f"SynthStrip mask changed the input grid: {source}")
    mask = (inferred.get_fdata(dtype=np.float32) > 0).astype(np.uint8)
    if not mask.any():
        raise RuntimeError(f"Empty brain mask for {source}")
    data = original.get_fdata(dtype=np.float32)
    stripped = np.where(mask != 0, data, 0).astype(np.float32)
    # Explicitly keep the original affine, qform/sform, dimensions, and voxel spacing.
    for path, array, dtype in ((mask_path, mask, np.uint8), (stripped_path, stripped, np.float32)):
        header = original.header.copy()
        header.set_data_dtype(dtype)
        output = nib.Nifti1Image(array, original.affine, header)
        output.set_qform(*original.get_qform(coded=True))
        output.set_sform(*original.get_sform(coded=True))
        nib.save(output, path)
        if not geometry_matches(original, nib.load(path)):
            raise RuntimeError(f"Output geometry mismatch: {path}")
    return original, mask, stripped


def save_qc(original, mask, stripped, destination):
    data = original.get_fdata(dtype=np.float32)
    center = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="black")
    for axis, title in enumerate(("Sagittal", "Coronal", "Axial")):
        image_slice = np.take(data, center[axis], axis=axis).T
        mask_slice = np.take(mask, center[axis], axis=axis).T
        brain_slice = np.take(stripped, center[axis], axis=axis).T
        values = image_slice[np.isfinite(image_slice) & (image_slice != 0)]
        vmin, vmax = np.percentile(values, [1, 99]) if len(values) else (0, 1)
        for row, image in enumerate((image_slice, brain_slice)):
            ax = axes[row, axis]
            ax.imshow(image, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            if row == 0 and mask_slice.any() and not mask_slice.all():
                ax.contour(mask_slice, levels=[0.5], colors=["lime"], linewidths=0.6)
            ax.set_title(title + (" mask outline" if row == 0 else " brain only"), color="white")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(destination, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def publish_file(local, destination):
    temporary = destination.with_name(destination.name + ".partial")
    shutil.copyfile(local, temporary)
    temporary.replace(destination)


def resolve_ground_truth(patient_id):
    """Select the existing annotation; never infer or generate a lesion mask."""
    folder = Path(GT_ROOT.strip() or INPUT_ROOT) / patient_id
    if not folder.is_dir():
        raise FileNotFoundError(f"GT folder missing: {folder}. Set GT_ROOT to the annotation dataset root.")
    override = GT_FILE_OVERRIDES.get(patient_id)
    if override:
        path = folder / override
        if not path.is_file():
            raise FileNotFoundError(f"GT override missing: {path}; edit GT_FILE_OVERRIDES.")
        return path
    candidates = sorted(p for p in folder.iterdir() if p.is_file()
                        and not p.name.startswith(".")
                        and p.name.lower().endswith((".nii", ".nii.gz"))
                        and (p.name.lower().startswith("segment") or
                             p.name.lower() in ("gt.nii", "gt.nii.gz", "gt_new.nii", "gt_new.nii.gz",
                                                "ground_truth.nii", "ground_truth.nii.gz")))
    if len(candidates) == 2 and candidates[1].name == candidates[0].name + ".gz":
        first, second = (nib.load(path) for path in candidates)
        if geometry_matches(first, second) and np.array_equal(
                np.asanyarray(first.dataobj), np.asanyarray(second.dataobj)):
            return candidates[1]
    if len(candidates) != 1:
        raise RuntimeError(f"Need one unambiguous GT for {patient_id}, found {[p.name for p in candidates]}. "
                           "Set GT_ROOT or GT_FILE_OVERRIDES; no annotation will be guessed.")
    return candidates[0]


def ground_truth_details(path, paths):
    annotation = nib.load(path)
    for source in paths:
        if not geometry_matches(nib.load(source), annotation):
            raise RuntimeError(f"GT {path} is not on the same grid as {source}. "
                               "Supply the aligned annotation; copying cannot repair alignment.")
    output_name = "Segmentation-label.nii.gz" if path.name.lower().endswith(".gz") else "Segmentation-label.nii"
    return {"source": str(path), "output_file": output_name,
            "sha256": file_sha256(path), "copied_unchanged": True,
            "grid_matches_both_mris": True}


def process_patient(patient_id, paths, ground_truth_path, tool_hash, model_hash):
    destination = Path(OUTPUT_ROOT) / patient_id
    signature = {"input_mode": INPUT_MODE, "inputs": input_signature(paths),
                 "border_mm": BRAIN_BORDER_MM, "script_sha256": tool_hash,
                 "model_sha256": model_hash}
    gt_details = ground_truth_details(ground_truth_path, paths)
    gt_name = gt_details["output_file"]
    completion = destination / "brain_extraction_report.json"
    required = [f"flair{i}_{suffix}" for i in (1, 2)
                for suffix in ("brain.nii.gz", "brain_mask.nii.gz", "qc.png")]
    if SKIP_COMPLETED and completion.is_file():
        previous = json.loads(completion.read_text())
        if previous.get("signature") == signature and all((destination / n).is_file() for n in required):
            for index, source in enumerate(paths, 1):
                reference = nib.load(source)
                for suffix in ("brain.nii.gz", "brain_mask.nii.gz"):
                    if not geometry_matches(reference, nib.load(destination / f"flair{index}_{suffix}")):
                        raise RuntimeError(f"Invalid previously saved geometry for {patient_id}")
            gt_destination = destination / gt_name
            if not gt_destination.is_file() or file_sha256(gt_destination) != gt_details["sha256"]:
                publish_file(ground_truth_path, gt_destination)
            if file_sha256(gt_destination) != gt_details["sha256"]:
                raise RuntimeError(f"GT copy verification failed for {patient_id}")
            previous["ground_truth"] = gt_details
            temporary_report = completion.with_name(completion.name + ".partial")
            temporary_report.write_text(json.dumps(previous, indent=2))
            temporary_report.replace(completion)
            print("Skipping completed extraction; GT present:", patient_id)
            return {"patient_id": patient_id, "status": "skipped", "output": str(destination)}
    report = {"patient_id": patient_id, "session": SESSION_NAME, "signature": signature,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "registration_performed": False, "n4_performed": False, "images": [],
              "ground_truth": gt_details}
    with tempfile.TemporaryDirectory(prefix=f"synthstrip_{patient_id}_") as work:
        work = Path(work)
        for index, source in enumerate(paths, 1):
            # Copy rather than re-save the input, retaining exact original image/header.
            local_input = work / (f"flair{index}_input.nii.gz" if source.name.endswith('.gz') else f"flair{index}_input.nii")
            shutil.copyfile(source, local_input)
            stripped_path = work / f"flair{index}_brain.nii.gz"
            mask_path = work / f"flair{index}_brain_mask.nii.gz"
            command = [sys.executable, str(TOOL_PATH), "-i", str(local_input),
                       "-m", str(mask_path), "--model", str(MODEL_PATH),
                       "-b", str(BRAIN_BORDER_MM), "-t", "2"]
            if USE_GPU:
                command.append("-g")
            # Official checkpoint may contain metadata needing the legacy torch loader.
            environment = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
            print(f"Extracting {patient_id}, FLAIR {index}", flush=True)
            subprocess.run(command, check=True, env=environment)
            original, mask, stripped = verify_and_save(local_input, mask_path, stripped_path)
            save_qc(original, mask, stripped, work / f"flair{index}_qc.png")
            report["images"].append({"timepoint": index, "source": str(source),
                                     "shape": list(original.shape),
                                     "spacing_mm": nib.affines.voxel_sizes(original.affine).tolist(),
                                     "affine": original.affine.tolist(),
                                     "brain_voxels": int(mask.sum()),
                                     "brain_volume_mm3": float(mask.sum() * abs(np.linalg.det(original.affine[:3, :3]))),
                                     "geometry_preserved": True})
        report["same_grid_between_timepoints"] = geometry_matches(nib.load(paths[0]), nib.load(paths[1]))
        (work / "brain_extraction_report.json").write_text(json.dumps(report, indent=2))
        destination.mkdir(parents=True, exist_ok=True)
        # Publish a completion marker only after MRIs, QC and unchanged GT are saved.
        completion.unlink(missing_ok=True)
        for name in required:
            publish_file(work / name, destination / name)
        publish_file(ground_truth_path, destination / gt_name)
        if file_sha256(destination / gt_name) != gt_details["sha256"]:
            raise RuntimeError(f"GT copy verification failed for {patient_id}")
        publish_file(work / "brain_extraction_report.json", completion)
    return {"patient_id": patient_id, "status": "completed", "output": str(destination)}


def run_batch():
    if USE_GPU and not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime or set USE_GPU=False.")
    # Validate all selected patients before installing/downloading the model.
    selected = [(patient_id, resolve_pair(patient_id), resolve_ground_truth(patient_id))
                for patient_id in PATIENT_IDS]
    for patient_id, paths, gt_path in selected:
        ground_truth_details(gt_path, paths)
    download(SCRIPT_URL, TOOL_PATH)
    download(MODEL_URL, MODEL_PATH)
    tool_hash, model_hash = file_sha256(TOOL_PATH), file_sha256(MODEL_PATH)
    session_dir = Path(OUTPUT_ROOT) / "_session_logs" / SESSION_NAME
    session_dir.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for patient_id, paths, gt_path in selected:
        try:
            result = process_patient(patient_id, paths, gt_path, tool_hash, model_hash)
        except Exception as error:
            result = {"patient_id": patient_id, "status": "failed", "error": str(error)}
            print("FAILED:", patient_id, error, flush=True)
        outcomes.append(result)
        temporary = session_dir / "session_summary.json.partial"
        temporary.write_text(json.dumps(outcomes, indent=2))
        temporary.replace(session_dir / "session_summary.json")
    print("\nSession finished:", session_dir)
    print("Review the flair1_qc.png and flair2_qc.png masks before using these outputs.")
    failures = [r["patient_id"] for r in outcomes if r["status"] == "failed"]
    if failures:
        raise RuntimeError(f"Brain extraction failed for: {failures}. See session_summary.json.")


if __name__ == "__main__":
    run_batch()
