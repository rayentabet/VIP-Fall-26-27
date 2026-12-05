"""siamese/confirm_candidates.py: semester workflow. Configure paths through VIP_* environment variables.
Install requirements.txt before running; GPU training requires CUDA.
"""
import os
from pathlib import Path

# Only change SESSION_INDEX between parallel processes; keep NUMBER_OF_SESSIONS identical.
# 1 session = all nine runs; 3 sessions = three runs each.
# PARALLEL SETTINGS: use identical settings in every process except SESSION_INDEX.
NUMBER_OF_SESSIONS = int(os.environ.get("VIP_SESSIONS", "1"))
SESSION_INDEX = int(os.environ.get("VIP_SESSION_INDEX", "1"))
START_CONFIG = 1  # Completed result.json files are skipped automatically.
END_CONFIG = None  # None means through the last configuration (72).


import sys
import subprocess

# Brain-extraction setup was completed separately; no ANIMA download is needed here.
from pathlib import Path
import os
import subprocess


import os
import random
import shutil
import subprocess
import tempfile
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# --- Configuration and patient splits ---

PROJECT_ROOT = str(Path.cwd())

# Flat patient folders saved by the parallel brain-extraction script.
PATIENTS_DIR = os.environ.get("VIP_BRAIN_ROOT", "data/brain_extraction")
DATA_ROOT = PATIENTS_DIR

# Frozen assumed 47/8/39 cohort; see config/patient_split.json for assignment provenance.
TRAIN_IDS = [
    "00408990_1", "00419514", "00516779", "00611104", "00713519",
    "00749499", "00788776", "00827068", "00832617", "00890265",
    "00890509", "00907490", "00952337", "00967329", "00967939",
    "01088689", "01092669", "01137872", "01207768", "01227551",
    "01228144", "01228578", "01267851", "01270947", "01296641",
    "01339318", "01344041", "01350625", "01356881", "01365320",
    "01372531", "01383096", "01386182", "01390427", "01397436",
    "01401875", "01406050_1", "01433180", "01434978", "01463048_2",
    "01563167", "01581148", "01668999", "01674741_1", "01722254",
    "01746833", "01853811",
]

# Original validation/test cohorts are intentionally not included.

# Original validation/test cohorts are intentionally not included.

TRAIN_PATIENT_COUNT = len(TRAIN_IDS)
VAL_PATIENT_COUNT = 0
TEST_PATIENT_COUNT = 0
SPLIT_SEED = None  # No random split: the exact lists above are used.
EXCLUDED_PATIENT_IDS = set()
EXPECTED_PATIENT_COUNT = len(TRAIN_IDS)

# This patient has two conflicting masks. The requested cohort keeps it and
# explicitly selects the compressed annotation.
SEGMENTATION_FILE_OVERRIDES = {
    "01668999": "Segmentation-label.nii.gz",
}

# Brain-extracted inputs are loaded directly, then intensity-normalized.
USE_N4_PREPROCESSING = False  # Load extracted images directly; do not reuse the pre-extraction N4 cache.

RUN_OUTPUT_DIR = os.environ.get("VIP_RESULTS_ROOT", "results")
SUMMARY_FIG_DIR_NAME = "_summary_figures_2p5d"
USE_VOXEL_STANDARDIZATION = False  # Keep RUN1 native grids and memory footprint.
TARGET_VOXEL_SPACING = (1.0, 1.0, 1.0)  # mm; None retains baseline spacing
NORMALIZE_TO_TARGET_SHAPE = True
TARGET_SHAPE = (326, 256, 256)  # RUN1 padding target; native grids, no RAS resampling.

PATCH = 64
STRIDE = 32
NEIGHBOR_RADIUS = 1
STACK_DEPTH = 2 * NEIGHBOR_RADIUS + 1

PRED_THRESHOLD = 0.6
THRESHOLD_CANDIDATES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
EPOCHS = 200
VALIDATE_EVERY = 1
EARLY_STOPPING_PATIENCE = 8  # consecutive epochs without a new best validation loss
EARLY_STOPPING_MIN_DELTA = 1e-4
NUM_MODELS = 5
TRAINING_SEED = 42
BATCH_SIZE = 8
BASE_CHANNELS = 32
LR = 3e-4
SHOW_INDIVIDUAL_CONTOURS = False

TVERSKY_ALPHA = 0.8  # false-positive penalty
TVERSKY_BETA = 0.2   # false-negative penalty
TVERSKY_WEIGHT = 0.7
BCE_WEIGHT = 0.3
BCE_POS_WEIGHT = 1.0

# --- Already brain-extracted input configuration ---


# --- Data loading and preprocessing ---

def load_nii(path):
    """Load a NIfTI image and return its metadata object and float32 voxel array."""
    image = nib.load(path)
    volume = image.get_fdata(dtype=np.float32)
    return image, volume


def get_segmentation_path(patient_dir):
    """Ignore metadata and accept duplicates with the same binary lesion mask."""
    patient_id = os.path.basename(os.path.normpath(patient_dir))
    override_name = SEGMENTATION_FILE_OVERRIDES.get(patient_id)
    if override_name:
        override_path = os.path.join(patient_dir, override_name)
        if not os.path.isfile(override_path):
            raise FileNotFoundError(
                f"Configured segmentation override is missing: {override_path}"
            )
        return override_path

    candidates = sorted(
        os.path.join(patient_dir, filename)
        for filename in os.listdir(patient_dir)
        if not filename.startswith(".")
        and filename.lower().startswith("segment")
        and filename.lower().endswith((".nii", ".nii.gz"))
        and os.path.isfile(os.path.join(patient_dir, filename))
    )
    if not candidates:
        raise FileNotFoundError(f"No segmentation found in {patient_dir}")
    if len(candidates) == 2 and candidates[1] == candidates[0] + ".gz":
        first, second = (nib.load(path) for path in candidates)
        if (first.shape == second.shape
                and np.allclose(first.affine, second.affine, atol=1e-4)
                and np.array_equal(np.asanyarray(first.dataobj) > 0,
                                   np.asanyarray(second.dataobj) > 0)):
            return candidates[1]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Conflicting segmentation files in {patient_dir}: {candidates}. "
            "Choose the correct annotation; duplicates are accepted only when "
            "their binary lesion masks are identical."
        )
    return candidates[0]


def normalize_nonzero_intensity(vol):
    """Z-score nonzero foreground voxels while leaving background at zero."""
    foreground_mask = vol != 0
    if not np.any(foreground_mask):
        raise ValueError("Cannot normalize an empty volume.")
    foreground_values = vol[foreground_mask]
    std = float(foreground_values.std())
    if std < 1e-8:
        raise ValueError("Cannot normalize a volume with constant intensity.")
    normalized = np.zeros_like(vol, dtype=np.float32)
    normalized[foreground_mask] = (
        foreground_values - float(foreground_values.mean())
    ) / std
    return normalized


def pad_to_shape(vol, target_shape, name="volume"):
    """Center-pad a volume with zeros to reach the target shape."""
    if tuple(vol.shape) == tuple(target_shape):
        return vol

    print(f"Padding {name} from {vol.shape} to {target_shape}")
    pads = []
    for cur, tgt in zip(vol.shape, target_shape):
        if cur > tgt:
            raise RuntimeError(
                f"Cannot pad {name} axis from {cur} down to {tgt}. "
                "Increase TARGET_SHAPE."
            )
        total = tgt - cur
        before = total // 2
        after = total - before
        pads.append((before, after))
    return np.pad(vol, pads, mode="constant", constant_values=0)


def get_timepoint_paths(patient_dir):
    """Require the extracted MRI pair; never fall back to raw MRIs or N4 cache."""
    paths = [os.path.join(patient_dir, name)
             for name in ("flair1_brain.nii.gz", "flair2_brain.nii.gz")]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "Missing brain-extracted input(s): " + ", ".join(missing)
            + ". Use the flat brain_extraction/<patient_ID>/ output folders."
        )
    return tuple(paths)


def verify_aligned_geometry(reference_img, other_img, patient_dir, other_name, atol=1e-4):
    """Verify that an image uses the same voxel grid as baseline FLAIR 1."""
    same_shape = tuple(reference_img.shape) == tuple(other_img.shape)
    same_affine = np.allclose(reference_img.affine, other_img.affine, atol=atol)
    if not same_shape or not same_affine:
        raise RuntimeError(
            f"FLAIR 1 and {other_name} are not on the same voxel grid in {patient_dir}. "
            f"Shapes: {reference_img.shape} vs {other_img.shape}; "
            f"affines_equal: {same_affine}. Preprocessing/registration is required."
        )


def pad_image_to_shape(image, target_shape):
    """Center-pad without changing the physical location of existing voxels."""
    data = image.get_fdata(dtype=np.float32)
    padded = pad_to_shape(data, target_shape, "standardized image")
    offsets = (np.asarray(target_shape) - np.asarray(image.shape)) // 2
    affine = image.affine.copy()
    affine[:3, 3] -= affine[:3, :3] @ offsets
    return nib.Nifti1Image(padded, affine)


def load_patient_data(patient_dir, tag):
    """Load brain-extracted MRIs and copied GT, verify, pad, and normalize."""
    t1_path, t2_path = get_timepoint_paths(patient_dir)
    gt_path = get_segmentation_path(patient_dir)

    print(f"\nUsing {tag} patient:")
    print("T1:", t1_path)
    print("T2:", t2_path)
    print("GT:", gt_path)

    input_t1_img = nib.load(t1_path)
    input_t2_img = nib.load(t2_path)
    gt_img = nib.load(gt_path)
    if not USE_VOXEL_STANDARDIZATION:
        verify_aligned_geometry(input_t1_img, input_t2_img, patient_dir, "registered FLAIR 2")
        verify_aligned_geometry(input_t1_img, gt_img, patient_dir, "ground truth")

    t1_img, t2_img = input_t1_img, input_t2_img
    if NORMALIZE_TO_TARGET_SHAPE:
        t1_img = pad_image_to_shape(t1_img, TARGET_SHAPE)
        t2_img = pad_image_to_shape(t2_img, TARGET_SHAPE)
        gt_img = pad_image_to_shape(gt_img, TARGET_SHAPE)
    t1_raw = t1_img.get_fdata(dtype=np.float32)
    t2_raw = t2_img.get_fdata(dtype=np.float32)
    gt_raw = gt_img.get_fdata(dtype=np.float32)
    verify_aligned_geometry(t1_img, t2_img, patient_dir, "final FLAIR 2")
    verify_aligned_geometry(t1_img, gt_img, patient_dir, "final segmentation")

    gt = (gt_raw > 0).astype(np.uint8)

    t1 = normalize_nonzero_intensity(t1_raw)
    t2 = normalize_nonzero_intensity(t2_raw)

    print("Shapes:", t1.shape, t2.shape, gt.shape)
    print("New-lesion voxels:", int(gt.sum()))

    return {
        "patient_dir": patient_dir,
        "t1_path": t1_path,
        "t2_path": t2_path,
        "gt_path": gt_path,
        "t1": t1,
        "t2": t2,
        "gt": gt,
    }


# CELL 2: DATASET, MODEL, TRAINING, EVALUATION, AND REPORTING

def build_patch_index(gt):
    """Separate sagittal patch coordinates into lesion and non-lesion groups."""
    X, Y, Z = gt.shape
    pos, neg = [], []
    for x in range(X):
        g = gt[x, :, :]
        for y0 in range(0, Y - PATCH + 1, STRIDE):
            for z0 in range(0, Z - PATCH + 1, STRIDE):
                patch_gt = g[y0:y0 + PATCH, z0:z0 + PATCH]
                if np.any(patch_gt):
                    pos.append((x, y0, z0))
                else:
                    neg.append((x, y0, z0))
    return pos, neg


def extract_sagittal_stack(vol, center_x, y0, z0):
    """Extract a 2.5D sagittal patch stack around one center slice."""
    xs = [
        int(np.clip(center_x + offset, 0, vol.shape[0] - 1))
        for offset in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1)
    ]
    return np.stack(
        [vol[x, y0:y0 + PATCH, z0:z0 + PATCH] for x in xs],
        axis=0,
    ).astype(np.float32)


def random_affine_pair_2d(t1, t2, y, max_deg=10, max_trans=0.05, max_scale=0.1):
    """Apply the same random affine transform to both timepoints and the target."""
    x = torch.cat([t1, t2], dim=0)
    c, h, w = x.shape
    device = x.device

    angle = (torch.rand(1, device=device) * 2 - 1) * max_deg
    tx = (torch.rand(1, device=device) * 2 - 1) * max_trans
    ty = (torch.rand(1, device=device) * 2 - 1) * max_trans
    scale = 1.0 + (torch.rand(1, device=device) * 2 - 1) * max_scale

    theta = torch.zeros((1, 2, 3), device=device)
    rad = angle * np.pi / 180.0
    cos = torch.cos(rad) * scale
    sin = torch.sin(rad) * scale
    theta[0, 0, 0] = cos
    theta[0, 0, 1] = -sin
    theta[0, 1, 0] = sin
    theta[0, 1, 1] = cos
    theta[0, 0, 2] = tx * 2
    theta[0, 1, 2] = ty * 2

    grid_x = F.affine_grid(theta, size=(1, c, h, w), align_corners=False)
    x_aug = F.grid_sample(
        x.unsqueeze(0),
        grid_x,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0]

    grid_y = F.affine_grid(theta, size=(1, 1, h, w), align_corners=False)
    y_aug = F.grid_sample(
        y.unsqueeze(0),
        grid_y,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[0]

    return x_aug[:STACK_DEPTH], x_aug[STACK_DEPTH:], y_aug


class PatchDataset(Dataset):
    """Sample patch type, then an eligible patient, then a random patch."""

    def __init__(self, patient_data, pos_coords, neg_coords, augment=True):
        self.patient_data = patient_data
        self.pos_coords = pos_coords
        self.neg_coords = neg_coords
        self.augment = augment
        self.rng = random.Random(TRAINING_SEED)
        self.positive_by_patient = self._group_by_patient(pos_coords)
        self.negative_by_patient = self._group_by_patient(neg_coords)
        self.n = min(len(pos_coords), len(neg_coords))
        if self.n == 0:
            raise RuntimeError("Need both positive and negative patches for balanced training.")

    @staticmethod
    def _group_by_patient(coords):
        grouped = {}
        for coord in coords:
            grouped.setdefault(coord[0], []).append(coord)
        return grouped

    def set_epoch(self, model_index, epoch):
        # Different draws each epoch/member; repeatable across identical runs.
        self.rng.seed(TRAINING_SEED + model_index * 100000 + epoch)

    def _sample_coordinate(self, positive):
        grouped = self.positive_by_patient if positive else self.negative_by_patient
        patient_idx = self.rng.choice(tuple(grouped))
        return self.rng.choice(grouped[patient_idx])

    def __len__(self):
        return 2 * self.n

    def __getitem__(self, idx):
        # Exactly n positive and n negative examples per complete epoch.
        # Sampling within each type is with replacement.
        patient_idx, x, y0, z0 = self._sample_coordinate(idx < self.n)

        pdata = self.patient_data[patient_idx]
        t1_stack = extract_sagittal_stack(pdata["t1"], x, y0, z0)
        t2_stack = extract_sagittal_stack(pdata["t2"], x, y0, z0)
        gt_patch = (pdata["gt"][x, y0:y0 + PATCH, z0:z0 + PATCH] > 0).astype(np.float32)

        t1_t = torch.from_numpy(t1_stack)
        t2_t = torch.from_numpy(t2_stack)
        y_t = torch.from_numpy(gt_patch[None, ...])

        if self.augment:
            t1_t, t2_t, y_t = random_affine_pair_2d(t1_t, t2_t, y_t)

        return t1_t, t2_t, y_t

# --- Siamese 2.5D U-Net architecture ---

class ResidualConvBlock(nn.Module):
    """Apply two normalized convolutions with a residual shortcut."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


class SharedEncoder2D(nn.Module):
    """Extract multi-scale features using the encoder shared by both timepoints."""

    def __init__(self, in_channels=3, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ResidualConvBlock(in_channels, base)
        self.enc2 = ResidualConvBlock(base, base * 2)
        self.enc3 = ResidualConvBlock(base * 2, base * 4)
        self.bottleneck = ResidualConvBlock(base * 4, base * 8)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        return e1, e2, e3, b


class FeatureFuse(nn.Module):
    """Fuse two timepoint features and their signed and absolute differences."""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            ResidualConvBlock(channels, channels),
        )

    def forward(self, t1_feat, t2_feat):
        diff = t2_feat - t1_feat
        abs_diff = torch.abs(diff)
        return self.net(torch.cat([t1_feat, t2_feat, diff, abs_diff], dim=1))


class SiameseLongitudinalUNet2p5D(nn.Module):
    """Segment longitudinal changes by fusing two shared-encoder feature streams."""

    def __init__(self, in_channels=3, base=32):
        super().__init__()
        self.encoder = SharedEncoder2D(in_channels=in_channels, base=base)

        self.fuse1 = FeatureFuse(base)
        self.fuse2 = FeatureFuse(base * 2)
        self.fuse3 = FeatureFuse(base * 4)
        self.fuse_b = FeatureFuse(base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ResidualConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(base * 2, base)

        self.out = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, t1_stack, t2_stack):
        t1_e1, t1_e2, t1_e3, t1_b = self.encoder(t1_stack)
        t2_e1, t2_e2, t2_e3, t2_b = self.encoder(t2_stack)

        s1 = self.fuse1(t1_e1, t2_e1)
        s2 = self.fuse2(t1_e2, t2_e2)
        s3 = self.fuse3(t1_e3, t2_e3)
        sb = self.fuse_b(t1_b, t2_b)

        d3 = self.up3(sb)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))
        return self.out(d1)

# --- Losses, inference, and validation ---

def tversky_loss(logits, targets, alpha=0.7, beta=0.3, eps=1e-6):
    """Calculate soft Tversky loss with configurable FP and FN penalties."""
    probs = torch.sigmoid(logits)
    targets = targets.float()

    dims = (1, 2, 3)
    tp = (probs * targets).sum(dim=dims)
    fp = (probs * (1 - targets)).sum(dim=dims)
    fn = ((1 - probs) * targets).sum(dim=dims)

    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1 - score.mean()


def segmentation_loss(logits, targets):
    """Combine Tversky and binary cross-entropy segmentation losses."""
    tv = tversky_loss(logits, targets, alpha=TVERSKY_ALPHA, beta=TVERSKY_BETA)
    bce = F.binary_cross_entropy_with_logits(
        logits, targets.float(),
        pos_weight=torch.tensor(BCE_POS_WEIGHT, device=logits.device, dtype=logits.dtype),
    )
    return TVERSKY_WEIGHT * tv + BCE_WEIGHT * bce


def predict_probability_map(model, patient_data, device, batch_size=BATCH_SIZE):
    """Reconstruct a full-volume probability map from overlapping patch predictions."""
    model.eval()
    t1 = patient_data["t1"]
    t2 = patient_data["t2"]
    X, Y, Z = t1.shape
    prob_sum = np.zeros((X, Y, Z), dtype=np.float32)
    count_sum = np.zeros((X, Y, Z), dtype=np.float32)
    coords = [
        (x, y0, z0)
        for x in range(X)
        for y0 in range(0, Y - PATCH + 1, STRIDE)
        for z0 in range(0, Z - PATCH + 1, STRIDE)
    ]

    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            batch_coords = coords[start:start + batch_size]
            t1_batch = torch.from_numpy(
                np.stack(
                    [extract_sagittal_stack(t1, x, y0, z0) for x, y0, z0 in batch_coords]
                )
            ).to(device)
            t2_batch = torch.from_numpy(
                np.stack(
                    [extract_sagittal_stack(t2, x, y0, z0) for x, y0, z0 in batch_coords]
                )
            ).to(device)

            batch_probs = torch.sigmoid(model(t1_batch, t2_batch))[:, 0].cpu().numpy()
            for (x, y0, z0), patch_probs in zip(batch_coords, batch_probs):
                prob_sum[x, y0:y0 + PATCH, z0:z0 + PATCH] += patch_probs
                count_sum[x, y0:y0 + PATCH, z0:z0 + PATCH] += 1.0

    if np.any(count_sum == 0):
        raise RuntimeError(
            "Sliding-window settings do not cover the complete volume. "
            "Adjust PATCH, STRIDE, or TARGET_SHAPE."
        )
    return prob_sum / count_sum


# --- Test metrics and visualization ---


def threshold_metrics(prob_map, gt, threshold):
    """Calculate binary segmentation metrics at one probability threshold."""
    pred = (prob_map >= threshold).astype(np.uint8)
    gt = gt.astype(np.uint8)
    tp = int((pred & gt).sum())
    fp = int((pred & (1 - gt)).sum())
    fn = int(((1 - pred) & gt).sum())
    tn = int(((1 - pred) & (1 - gt)).sum())
    eps = 1e-8
    return {
        "threshold": threshold,
        "dice": (2 * tp) / (2 * tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "sensitivity": tp / (tp + fn + eps),
        "specificity": tn / (tn + fp + eps),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pred_voxels": int(pred.sum()),
        "gt_voxels": int(gt.sum()),
    }

# --- Training, testing, and reporting pipeline ---


def create_training_loader(train_data):
    """Build balanced patch coordinates and return the training DataLoader."""
    positive, negative = [], []
    for patient_index, pdata in enumerate(train_data):
        patient_positive, patient_negative = build_patch_index(pdata["gt"])
        positive.extend((patient_index, *coord) for coord in patient_positive)
        negative.extend((patient_index, *coord) for coord in patient_negative)
        print(
            f"TRAIN {patient_index + 1} patches -> "
            f"Pos: {len(patient_positive)} Neg: {len(patient_negative)}"
        )

    print("Total train patches -> Pos:", len(positive), "Neg:", len(negative))
    dataset = PatchDataset(train_data, positive, negative, augment=True)
    generator = torch.Generator().manual_seed(TRAINING_SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)

    t1_batch, t2_batch, target_batch = next(iter(loader))
    assert t1_batch.shape[1:] == (STACK_DEPTH, PATCH, PATCH)
    assert t2_batch.shape[1:] == (STACK_DEPTH, PATCH, PATCH)
    assert target_batch.shape[1:] == (1, PATCH, PATCH)
    print("Batch shapes:", t1_batch.shape, t2_batch.shape, target_batch.shape)
    return loader


class FixedValidationPatchDataset(PatchDataset):
    """Fixed, unaugmented coordinates: validation loss is comparable across checks."""

    def __init__(self, patient_data, coords):
        self.patient_data = patient_data
        self.coords = coords
        self.augment = False

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        patient_idx, x, y0, z0 = self.coords[idx]
        pdata = self.patient_data[patient_idx]
        t1 = torch.from_numpy(extract_sagittal_stack(pdata["t1"], x, y0, z0))
        t2 = torch.from_numpy(extract_sagittal_stack(pdata["t2"], x, y0, z0))
        target = torch.from_numpy(
            pdata["gt"][x, y0:y0 + PATCH, z0:z0 + PATCH].astype(np.float32)[None]
        )
        return t1, t2, target


def create_validation_loss_loaders(patient_data):
    """Use up to 128 positive and 128 negative patches per patient, sampled once."""
    loaders = []
    for patient_index, pdata in enumerate(patient_data):
        positive, negative = build_patch_index(pdata["gt"])
        rng = random.Random(TRAINING_SEED + patient_index)
        coords = [(0, *coord) for pool in (positive, negative)
                  for coord in rng.sample(pool, min(128, len(pool)))]
        if not coords:
            raise RuntimeError(f"No validation patches for {pdata['patient_dir']}")
        dataset = FixedValidationPatchDataset([pdata], coords)
        loaders.append(DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False))
    return loaders


def validation_patch_loss(model, loaders, device):
    """Average the configured loss per patient on fixed patches; no augmentation."""
    model.eval()
    patient_losses = []
    with torch.no_grad():
        for loader in loaders:
            total, count = 0.0, 0
            for t1, t2, target in loader:
                size = len(target)
                loss = segmentation_loss(model(t1.to(device), t2.to(device)), target.to(device))
                total += float(loss.item()) * size
                count += size
            patient_losses.append(total / count)
    value = float(np.mean(patient_losses))
    if not np.isfinite(value):
        raise RuntimeError("Non-finite validation loss; run stopped.")
    return value


# GRID SEARCH: all fitting and scoring patients come exclusively from TRAIN_IDS.
import csv
import gc
import json
from itertools import product
from pathlib import Path

LR_VALUES = [1e-4, 3e-4]
TVERSKY_VALUES = [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3), (0.8, 0.2)]
TVERSKY_WEIGHT_VALUES = [0.5, 0.7, 0.9]
BCE_POS_WEIGHT_VALUES = [1, 2, 4]
GRID_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
GRID_MAX_EPOCHS = 200
INTERNAL_SCORING_PATIENTS = 10
SEARCH_DIR = Path(RUN_OUTPUT_DIR) / "grid_search_brain_extracted"
SESSION_DIR = SEARCH_DIR / "_sessions" / f"session_{SESSION_INDEX}_of_{NUMBER_OF_SESSIONS}"


def assigned_configurations(configs):
    """Retain global IDs while assigning disjoint configurations to runtimes."""
    if (isinstance(NUMBER_OF_SESSIONS, bool) or not isinstance(NUMBER_OF_SESSIONS, int)
            or NUMBER_OF_SESSIONS < 1):
        raise ValueError("NUMBER_OF_SESSIONS must be a positive integer.")
    if (isinstance(SESSION_INDEX, bool) or not isinstance(SESSION_INDEX, int)
            or not 1 <= SESSION_INDEX <= NUMBER_OF_SESSIONS):
        raise ValueError("SESSION_INDEX must be between 1 and NUMBER_OF_SESSIONS.")
    last = len(configs) if END_CONFIG is None else END_CONFIG
    if (isinstance(START_CONFIG, bool) or not isinstance(START_CONFIG, int)
            or isinstance(last, bool) or not isinstance(last, int)
            or not 1 <= START_CONFIG <= last <= len(configs)):
        raise ValueError("Invalid START_CONFIG / END_CONFIG range.")
    return [(index, config) for index, config in enumerate(configs, 1)
            if START_CONFIG <= index <= last
            and (index - START_CONFIG) % NUMBER_OF_SESSIONS == SESSION_INDEX - 1]


def save_checkpoint_with_local_backup(payload, destination):
    """Keep a runtime-local checkpoint even if the output filesystem becomes unavailable."""
    destination = Path(destination)
    local_dir = Path(os.environ.get("VIP_CHECKPOINT_BACKUP", "/tmp/vip_checkpoint_backup")) / Path(RUN_OUTPUT_DIR).name / destination.parent.name
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / destination.name
    temporary = local_path.with_suffix(local_path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(local_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        remote_temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(local_path, remote_temporary)
        remote_temporary.replace(destination)
    except OSError as error:
        print(f"WARNING: Output checkpoint copy failed: {error}. Local backup: {local_path}", flush=True)
    return str(local_path)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def internal_training_split(patient_ids):
    grouped = {}
    for patient_id in patient_ids:
        grouped.setdefault(patient_id.split("_", 1)[0], []).append(patient_id)
    identities = sorted(grouped)
    random.Random(TRAINING_SEED).shuffle(identities)
    if len(identities) <= INTERNAL_SCORING_PATIENTS:
        raise ValueError("Not enough training patients for internal fitting/scoring.")
    scoring_bases = set(identities[:INTERNAL_SCORING_PATIENTS])
    fit_ids = [pid for pid in patient_ids if pid.split("_", 1)[0] not in scoring_bases]
    score_ids = [pid for pid in patient_ids if pid.split("_", 1)[0] in scoring_bases]
    return fit_ids, score_ids


def train_grid_configuration(config, fit_loader, loss_loaders, device, run_dir, run_seed):
    global LR, TVERSKY_ALPHA, TVERSKY_BETA, TVERSKY_WEIGHT, BCE_WEIGHT, BCE_POS_WEIGHT
    LR = config["lr"]
    TVERSKY_ALPHA, TVERSKY_BETA = config["alpha"], config["beta"]
    TVERSKY_WEIGHT = config["tversky_weight"]
    BCE_WEIGHT = 1.0 - TVERSKY_WEIGHT
    BCE_POS_WEIGHT = config["bce_pos_weight"]
    # Identical initialization, shuffle, augmentation, and patch seeds per configuration.
    seed = run_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    fit_loader.generator.manual_seed(seed)
    model = SiameseLongitudinalUNet2p5D(STACK_DEPTH, BASE_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2,
        threshold=EARLY_STOPPING_MIN_DELTA, threshold_mode="abs", min_lr=1e-6,
    )
    best_loss, stale_checks, best_epoch = float("inf"), 0, 0
    best_state, local_checkpoint = None, None
    history = []
    checkpoint = run_dir / "best_model.pt"
    for epoch in range(1, GRID_MAX_EPOCHS + 1):
        fit_loader.dataset.set_epoch(seed - TRAINING_SEED, epoch)
        model.train()
        total, count = 0.0, 0
        for t1, t2, target in fit_loader:
            optimizer.zero_grad()
            loss = segmentation_loss(model(t1.to(device), t2.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss: {config}")
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(target)
            count += len(target)
        row = {"epoch": epoch, "train_loss": total / count,
               "validation_loss": None, "lr": optimizer.param_groups[0]["lr"]}
        if epoch % VALIDATE_EVERY == 0 or epoch == GRID_MAX_EPOCHS:
            val_loss = validation_patch_loss(model, loss_loaders, device)
            row["validation_loss"] = val_loss
            if val_loss < best_loss - EARLY_STOPPING_MIN_DELTA:
                best_loss, stale_checks, best_epoch = val_loss, 0, epoch
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                local_checkpoint = save_checkpoint_with_local_backup(
                    {"state_dict": best_state, "config": config, "epoch": epoch,
                     "validation_loss": val_loss}, checkpoint)
            else:
                stale_checks += 1
            scheduler.step(val_loss)
            print(f"Epoch {epoch}: training loss={row['train_loss']:.5f}, "
                  f"internal validation loss={val_loss:.5f}, stale checks={stale_checks}/8")
        else:
            print(f"Epoch {epoch}: training loss={row['train_loss']:.5f}")
        history.append(row)
        atomic_json(run_dir / "history.json", history)
        if stale_checks >= EARLY_STOPPING_PATIENCE:
            break
    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was produced.")
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                   "trained_epochs": len(history), "local_checkpoint": local_checkpoint}


def score_grid_model(model, score_data, device):
    details = []
    for pdata in score_data:
        probability = predict_probability_map(model, pdata, device)
        for threshold in GRID_THRESHOLDS:
            metrics = threshold_metrics(probability, pdata["gt"], threshold)
            # Explicit convention: correct empty masks have Dice=1.
            # Sensitivity is undefined for an empty annotation.
            if metrics["gt_voxels"] == 0:
                metrics["dice"] = 1.0 if metrics["pred_voxels"] == 0 else 0.0
                metrics["sensitivity"] = None
            details.append({"patient_id": Path(pdata["patient_dir"]).name, **metrics})
        del probability
    summaries = []
    for threshold in GRID_THRESHOLDS:
        rows = [r for r in details if r["threshold"] == threshold]
        lesion_rows = [r for r in rows if r["gt_voxels"] > 0]
        summaries.append({
            "threshold": threshold,
            "mean_dice": float(np.mean([r["dice"] for r in rows])),
            "mean_precision": float(np.mean([r["precision"] for r in rows])),
            "mean_sensitivity": (float(np.mean([r["sensitivity"] for r in lesion_rows]))
                                 if lesion_rows else None),
            "zero_overlap_lesion_patients": sum(r["tp"] == 0 for r in lesion_rows),
            "total_fp": sum(r["fp"] for r in rows),
            "total_fn": sum(r["fn"] for r in rows),
            "lesion_positive_patients": len(lesion_rows),
            "scoring_patient_count": len(rows),
        })
    return details, summaries



# Candidate thresholds were selected from the completed original grid and remain fixed.
CANDIDATES = [
    {"run_id": "config_055", "threshold": .3,
     "config": {"lr": .0003, "alpha": .7, "beta": .3, "tversky_weight": .5, "bce_pos_weight": 1}},
    {"run_id": "config_018", "threshold": .5,
     "config": {"lr": .0001, "alpha": .5, "beta": .5, "tversky_weight": .9, "bce_pos_weight": 4}},
    {"run_id": "config_042", "threshold": .7,
     "config": {"lr": .0003, "alpha": .3, "beta": .7, "tversky_weight": .7, "bce_pos_weight": 4}},
]
RUN_SEEDS = [43, 44, 45]  # 43 reproduces the original grid's training seed.
CONFIRM_ROOT = Path(RUN_OUTPUT_DIR) / "candidate_confirmation_3_seeds"


def confirmation_jobs():
    if type(NUMBER_OF_SESSIONS) is not int or NUMBER_OF_SESSIONS < 1:
        raise ValueError("NUMBER_OF_SESSIONS must be a positive integer.")
    if type(SESSION_INDEX) is not int or not 1 <= SESSION_INDEX <= NUMBER_OF_SESSIONS:
        raise ValueError("Invalid SESSION_INDEX.")
    return [(candidate, seed) for candidate in CANDIDATES for seed in RUN_SEEDS]


def collect_confirmation(manifest):
    rows = []
    for candidate, seed in confirmation_jobs():
        path = CONFIRM_ROOT / f"{candidate['run_id']}_seed_{seed}" / "result.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record["experiment"] != manifest or record["candidate"] != candidate or record["seed"] != seed:
            raise RuntimeError(f"Mismatched saved result: {path}")
        rows.append({"run_id": candidate["run_id"], "seed": seed,
                     "threshold": candidate["threshold"], **record["training"], **record["summary"]})
    session = CONFIRM_ROOT / "_sessions" / f"session_{SESSION_INDEX}_of_{NUMBER_OF_SESSIONS}"
    session.mkdir(parents=True, exist_ok=True)
    def write_csv(path, values):
        if not values:
            return
        temporary = path.with_suffix(".partial.csv")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        temporary.replace(path)
    write_csv(session / "per_seed_results.csv", rows)
    summaries = []
    for candidate in CANDIDATES:
        runs = [row for row in rows if row["run_id"] == candidate["run_id"]]
        if not runs:
            continue
        row = {"run_id": candidate["run_id"], **candidate["config"],
               "threshold": candidate["threshold"], "completed_seeds": len(runs)}
        for metric in ("mean_dice", "mean_precision", "mean_sensitivity", "zero_overlap_lesion_patients", "total_fp", "total_fn"):
            values = [float(run[metric]) for run in runs if run[metric] is not None]
            row[metric + "_across_seeds"] = float(np.mean(values)) if values else None
            row[metric + "_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summaries.append(row)
    summaries.sort(key=lambda row: -row["mean_dice_across_seeds"])
    write_csv(session / "candidate_summary.csv", summaries)
    print(f"Completed {len(rows)}/9 runs. Seed SD describes training variability, not patient uncertainty.")
    for row in summaries:
        sd = row["mean_dice_seed_sd"]
        print(row["run_id"], f"seeds={row['completed_seeds']}/3",
              f"Dice={row['mean_dice_across_seeds']:.4f}",
              f"seed SD={sd:.4f}" if sd is not None else "seed SD=pending",
              f"sensitivity={row['mean_sensitivity_across_seeds']:.4f}",
              f"mean zero-overlap patients={row['zero_overlap_lesion_patients_across_seeds']:.2f}/10")
    if len(rows) == 9:
        # Each session writes its own files, so parallel writers cannot overwrite each other.
        print("FINAL comparison saved:", session / "candidate_summary.csv")
    else:
        print("PROVISIONAL comparison. Rerun this cell after all sessions finish to collect all nine.")


def run_confirmation():
    global GRID_THRESHOLDS
    jobs = confirmation_jobs()
    fit_ids, score_ids = internal_training_split(TRAIN_IDS)  # fixed seed 42, never changed
    manifests = [SEARCH_DIR / "experiment.json", *sorted((SEARCH_DIR / "_sessions").glob("*/experiment.json"))]
    existing = [json.loads(path.read_text()) for path in manifests if path.exists()]
    if not existing:
        raise RuntimeError("Original experiment.json not found. Preserve the original grid folder in RUN2.")
    original = existing[0]
    if any(item != original for item in existing):
        raise RuntimeError("Original grid manifests disagree; resolve before comparing candidates.")
    expected = {"dataset": os.path.abspath(DATA_ROOT), "fit_ids": fit_ids, "score_ids": score_ids,
                "seed": TRAINING_SEED, "max_epochs": GRID_MAX_EPOCHS, "validate_every": VALIDATE_EVERY,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE, "min_delta": EARLY_STOPPING_MIN_DELTA,
                "validation_patches_per_type_per_patient": 128, "base_channels": BASE_CHANNELS,
                "batch_size": BATCH_SIZE, "patch": PATCH, "stride": STRIDE,
                "neighbor_radius": NEIGHBOR_RADIUS, "target_shape": list(TARGET_SHAPE),
                "n4": USE_N4_PREPROCESSING, "voxel_standardization": USE_VOXEL_STANDARDIZATION}
    for key, value in expected.items():
        if original.get(key) != value:
            raise RuntimeError(f"Original experiment mismatch: {key}. Do not change the split/preprocessing.")
    for candidate in CANDIDATES:
        index = int(candidate["run_id"].split("_")[1]) - 1
        if original["configs"][index] != candidate["config"]:
            raise RuntimeError("Candidate differs from original grid.")
    manifest = {"original_experiment": original, "candidates": CANDIDATES, "seeds": RUN_SEEDS,
                "method": "fixed patient split, fixed validation patches, paired training seeds, fixed candidate thresholds"}
    CONFIRM_ROOT.mkdir(parents=True, exist_ok=True)
    assigned = [(c, seed) for i, (c, seed) in enumerate(jobs)
                if i % NUMBER_OF_SESSIONS == SESSION_INDEX - 1]
    pending = []
    for candidate, seed in assigned:
        directory = CONFIRM_ROOT / f"{candidate['run_id']}_seed_{seed}"
        result = directory / "result.json"
        if result.exists():
            record = json.loads(result.read_text())
            if record["experiment"] != manifest or record["candidate"] != candidate or record["seed"] != seed:
                raise RuntimeError(f"Incompatible existing result: {result}")
            print("Skipping completed", directory.name)
        else:
            pending.append((candidate, seed, directory))
    print(f"Session {SESSION_INDEX}/{NUMBER_OF_SESSIONS}: {len(pending)} pending runs.")
    collect_confirmation(manifest)
    if not pending:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime.")
    # Only the frozen 37 fit / 10 internal-scoring patients are opened.
    # External validation and test cohorts are never loaded.
    fit_data = [load_patient_data(os.path.join(DATA_ROOT, pid), "CONFIRM FIT") for pid in fit_ids]
    score_data = [load_patient_data(os.path.join(DATA_ROOT, pid), "CONFIRM SCORE") for pid in score_ids]
    fit_loader = create_training_loader(fit_data)
    loss_loaders = create_validation_loss_loaders(score_data)  # built once using fixed seed 42
    for candidate, seed, directory in pending:
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "experiment.json", manifest)
        print("\nSTART", directory.name, candidate)
        model, training = train_grid_configuration(candidate["config"], fit_loader, loss_loaders, "cuda", directory, seed)
        GRID_THRESHOLDS = [candidate["threshold"]]  # no retuning thresholds separately per seed
        details, summaries = score_grid_model(model, score_data, "cuda")
        atomic_json(directory / "result.json", {"experiment": manifest, "candidate": candidate,
                    "seed": seed, "training": training, "summary": summaries[0], "patient_metrics": details})
        del model
        gc.collect()
        torch.cuda.empty_cache()
        collect_confirmation(manifest)
    print("Session complete. After all workers finish, rerun this script to collect the final comparison.")


if __name__ == "__main__":
    run_confirmation()
