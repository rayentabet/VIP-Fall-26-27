"""baseline/grid_search.py: semester workflow. Configure paths through VIP_* environment variables.
Install requirements.txt before running; GPU training requires CUDA.
"""
import os
from pathlib import Path

# ONE GPU COLAB CELL: published six-channel baseline; training-only tuning.
# No BEST_PARAMS to fill: all 72 configurations and six thresholds are searched.
# Early stopping: six consecutive epochs without a new best internal validation loss.
# Uses the same 37/10 internal split within the frozen 47 training entries.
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
EARLY_STOPPING_PATIENCE = 6  # consecutive epochs without a new best validation loss
EARLY_STOPPING_MIN_DELTA = 1e-4
NUM_MODELS = 5
TRAINING_SEED = 42
BATCH_SIZE = 8
# Retain the published model's fixed feature widths.
BASE_CHANNELS = 64
MODEL_NAME = "avesta2023_unet_2p5d_early_concat_6ch"
MODEL_SOURCE_URL = "https://github.com/Aneja-Lab-Yale/Aneja-Lab-Public-3D2D-Segmentation/blob/f232123c6effe00f448d2e2c8568194e48c8f855/unet_model_2d.py"
MODEL_SOURCE_SHA256 = "e1763d387b94f134d8b433937a16ad784e5899d88d0f24a073040462622258ff"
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

# --- Published baseline architecture: Avesta et al., Bioengineering 2023 ---
# Paper: https://doi.org/10.3390/bioengineering10020181
# Upstream model developed by Arman Avesta, Aneja Lab, Yale School of Medicine.
# Pinned source: https://github.com/Aneja-Lab-Yale/Aneja-Lab-Public-3D2D-Segmentation/blob/f232123c6effe00f448d2e2c8568194e48c8f855/unet_model_2d.py
# The upstream classes below are unchanged; the wrapper adapts input and logits.
# The authors' standalone torchsummary demo is omitted from this Python export.

# 2D 2.5D 3D Segmentation Project
# Aneja Lab | Yale School of Medicine
# Developed by Arman Avesta, MD
# Created (3/30/22)
# Updated (11/5/22)

# --------------------------------------------------- Imports -----------------------------------------------------

import torch
from torch import nn
from torch.nn.functional import pad


# ------------------------------------------------- UNet2D model ---------------------------------------------

class UNet2D(nn.Module):
    """
    This class defines the architecture of the UNet
    """

    def __init__(self, Ci=1, Co=1, xpad=True):
        """
        Inputs:
            - Ci: number of input channels into the UNet
            - Co: number of output channels out of the UNet
            - xpad: if the input size is not 2^n in all dimensions, set xpad to True.
        """
        super().__init__()

        # Downsampling limb of UNet:
        self.left1 = Doubleconv(Ci, 64)
        self.left2 = DownDoubleconv(64, 128)
        self.left3 = DownDoubleconv(128, 256)
        self.left4 = DownDoubleconv(256, 512)

        # Bottleneck of UNet:
        self.bottom = DownDoubleconv(512, 1024)

        # Upsampling limb of UNet:
        # the units are numbered in reverse to match the corresponding downsampling units
        self.right4 = UpConcatDoubleconv(1024, 512, xpad)
        self.right3 = UpConcatDoubleconv(512, 256, xpad)
        self.right2 = UpConcatDoubleconv(256, 128, xpad)
        self.right1 = UpConcatDoubleconv(128, 64, xpad)

        self.out = Outconv(64, Co)


    def forward(self, x):
        """
        Input:
            - x: UNet input; type: torch tensor; dimensions: [B, Ci, H, W]
        Output:
            - UNet output; type: torch tensor; dimensions: output[B, Co, H, W]
        Dimensions explained:
            - 'i' and 'o' subscripts repsectively mean inputs and outputs.
            - C: channels
            - H: height
            - W: width
        """
        # Downsampling limb of UNet:
        x1 = self.left1(x)
        x2 = self.left2(x1)
        x3 = self.left3(x2)
        x4 = self.left4(x3)

        # Bottleneck of UNet:
        x = self.bottom(x4)

        # Upsampling limb of UNet:
        x = self.right4(x4, x)
        x = self.right3(x3, x)
        x = self.right2(x2, x)
        x = self.right1(x1, x)

        return self.out(x)


# -------------------------------------------------- UNet units ------------------------------------------------

class Doubleconv(nn.Module):
    """
    DoubleConvolution units in the UNet
    """

    def __init__(self, Ci, Co):
        """
        Inputs:
            - Ci: number of input channels into the DoubleConvolution unit
            - Co: number of output channels out of the DoubleConvolution unit
        """
        super().__init__()
        self.doubleconv = nn.Sequential(
            nn.Conv2d(Ci, Co, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(Co),
            nn.ReLU(inplace=True),
            nn.Conv2d(Co, Co, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(Co),
            nn.ReLU(inplace=True))

    def forward(self, x):
        """
        Input:
        - x: torch tensor; dimensions: [B, Ci, Hi, Wi]
        Output:
             - return: x --> conv2d --> batch_norm --> ReLU --> conv2d --> batch_norm --> ReLU --> output
                dimensions: [B, Co, Ho, Wo]
        """
        return self.doubleconv(x)

# ........................................................................................................

class DownDoubleconv(nn.Module):
    """
    Units in the left side of the UNet:
    Down-sample using MaxPool2d --> then DoubleConvolution
    """

    def __init__(self, Ci, Co):
        """
        Inputs:
            - Ci: number of input channels into the DownDoubleconv unit
            - Co: number of output channels out of the DownDoubleconv unit
        """
        super().__init__()
        self.maxpool_doubleconv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            Doubleconv(Ci, Co))


    def forward(self, x):
        """
        Input:
            - x: torch tensor; dimensions: x[batch, channels, H, W]
        Output:
            - return: x --> maxpool2d --> DoubleConv Unit --> output
        """
        return self.maxpool_doubleconv(x)

# ........................................................................................................

class UpConcatDoubleconv(nn.Module):
    """
    Units in the right side of the UNet:
    Up-scale using ConvTranspose2d --> Concatenate the bottom and horizontal channels --> DoubleConvolution
    """

    def __init__(self, Ci, Co, xpad=True, up_mode='transposed'):
        """
        Inputs:
            - Ci: number of input channels into the Up unit
            - Co: number of output channels out of the Up unit
            - xpad: set this to False only if the input H/W dimensions are all powers of two. Otherwise set
                            this to True.
            - up_mode: default is 'transposed'. Set this to 'trilinear' if you want trilinear interpolation
                            instead (but interpolation would make the network slow).
        """
        super().__init__()
        self.xpad = xpad
        self.up_mode = up_mode

        if self.up_mode == 'transposed':
            self.up = nn.ConvTranspose2d(Ci, Co, kernel_size=2, stride=2)
        else:
            self.up = nn.Upsample(scale_factor=2, mode=self.up_mode, align_corners=True)

        self.doubleconv = Doubleconv(Ci, Co)


    def forward(self, x1, x2):
        """
        Inputs:
            - x1: skip-connection from the downsampling limb of U-Net; dimensions: [B, C1, H1, W1]
            - x2: from the lower-level upsampling limb of U-Net; dimensions: [B, C2, H2, W2]
        Output:
            - return: up-scale x2 --> concatenate(x1, x2) --> DoubleConv Unit --> output
        """
        x2 = self.up(x2)

        if self.xpad:
            # If H2 or W2 are smaller than H1 or W1, pad x2 so that its size matches x1.
            B1, C1, H1, W1 = x1.shape
            B2, C2, H2, W2 = x2.shape
            assert B1 == B2
            diffH, diffW = H1 - H2, W1 - W2
            x2 = pad(x2, [diffW // 2, diffW - diffW // 2,
                          diffH // 2, diffH - diffH // 2])

        # Concatenate x1 and x2:
        x = torch.cat([x1, x2], dim=1)

        # Return double convolution of the concatenated tensor:
        return self.doubleconv(x)

# ........................................................................................................

class Outconv(nn.Module):
    """
    Output unit in the UNet
    """

    def __init__(self, Ci, Co):
        """
        Inputs:
            - Ci: number of input channels into the final output unit
            - Co: number of output channels out of the entire UNet
        """
        super().__init__()
        self.conv_sigmoid = nn.Sequential(
            nn.Conv2d(Ci, Co, kernel_size=1),
            nn.Sigmoid())

    def forward(self, x):
        return self.conv_sigmoid(x)

class BaselineUNet2p5D(nn.Module):
    """Published U-Net with early concatenation of two longitudinal slice stacks.

    Channels: first[x-1], first[x], first[x+1], followup[x-1],
    followup[x], followup[x+1]. Predict the center-slice new-lesion logits.
    """

    def __init__(self, in_channels=6):
        super().__init__()
        if in_channels != 2 * STACK_DEPTH:
            raise ValueError("Input channels must equal twice STACK_DEPTH.")
        self.channels_per_timepoint = STACK_DEPTH
        self.unet = UNet2D(Ci=in_channels, Co=1, xpad=True)
        # The upstream model returns probabilities. Our existing BCEWithLogits
        # loss and inference already handle sigmoid, so return raw logits here.
        self.unet.out.conv_sigmoid[1] = nn.Identity()

    def forward(self, first_stack, followup_stack):
        if (first_stack.ndim != 4 or first_stack.shape != followup_stack.shape
                or first_stack.shape[1] != self.channels_per_timepoint):
            raise ValueError("Expected matching [batch, STACK_DEPTH, height, width] inputs.")
        return self.unet(torch.cat([first_stack, followup_stack], dim=1))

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
SEARCH_DIR = Path(RUN_OUTPUT_DIR) / "baseline" / "grid_search"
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
    local_dir = Path(os.environ.get("VIP_CHECKPOINT_BACKUP", "/tmp/vip_checkpoint_backup")) / "baseline_grid_search" / destination.parent.name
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


def train_grid_configuration(config, fit_loader, loss_loaders, device, run_dir):
    global LR, TVERSKY_ALPHA, TVERSKY_BETA, TVERSKY_WEIGHT, BCE_WEIGHT, BCE_POS_WEIGHT
    LR = config["lr"]
    TVERSKY_ALPHA, TVERSKY_BETA = config["alpha"], config["beta"]
    TVERSKY_WEIGHT = config["tversky_weight"]
    BCE_WEIGHT = 1.0 - TVERSKY_WEIGHT
    BCE_POS_WEIGHT = config["bce_pos_weight"]
    # Identical initialization, shuffle, augmentation, and patch seeds per configuration.
    seed = TRAINING_SEED + 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    fit_loader.generator.manual_seed(seed)
    model = BaselineUNet2p5D(in_channels=2 * STACK_DEPTH).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Baseline parameters: {parameter_count:,}", flush=True)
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
        fit_loader.dataset.set_epoch(1, epoch)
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
                     "validation_loss": val_loss, "architecture": MODEL_NAME,
                     "parameter_count": parameter_count}, checkpoint)
            else:
                stale_checks += 1
            scheduler.step(val_loss)
            print(f"Epoch {epoch}: training loss={row['train_loss']:.5f}, "
                  f"internal validation loss={val_loss:.5f}, stale checks={stale_checks}/{EARLY_STOPPING_PATIENCE}", flush=True)
        else:
            print(f"Epoch {epoch}: training loss={row['train_loss']:.5f}")
        history.append(row)
        atomic_json(run_dir / "history.json", history)
        if stale_checks >= EARLY_STOPPING_PATIENCE:
            print(f"Early stop at epoch {epoch}: restoring epoch {best_epoch}.", flush=True)
            break
    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was produced.")
    model.load_state_dict(best_state)
    return model, {"architecture": MODEL_NAME, "parameter_count": parameter_count,
                   "best_epoch": best_epoch, "best_validation_loss": best_loss,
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


def write_search_tables(results):
    rows = [{"run_id": r["run_id"], **r["config"], **r["training"], **metrics}
            for r in results for metrics in r["threshold_summary"]]
    rows.sort(key=lambda r: (r["mean_dice"], r["mean_sensitivity"] or 0,
                             -r["total_fp"]), reverse=True)
    if not rows:
        return
    temporary = SESSION_DIR / "summary.csv.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(SESSION_DIR / "summary.csv")
    atomic_json(SESSION_DIR / "best_parameters.json", rows[0])
    print("Best completed result:", rows[0])


def run_training_only_grid_search():
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime in Colab before running.")
    fit_ids, score_ids = internal_training_split(TRAIN_IDS)
    configs = [{"lr": lr, "alpha": alpha, "beta": beta,
                "tversky_weight": weight, "bce_pos_weight": pos_weight}
               for lr, (alpha, beta), weight, pos_weight in product(
                   LR_VALUES, TVERSKY_VALUES, TVERSKY_WEIGHT_VALUES, BCE_POS_WEIGHT_VALUES)]
    assigned = assigned_configurations(configs)
    print(f"Session {SESSION_INDEX}/{NUMBER_OF_SESSIONS}: global configuration IDs {[i for i, _ in assigned]}")
    if not assigned:
        print("No configurations assigned to this session.")
        return
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 3, "architecture": MODEL_NAME,
                "model_source_url": MODEL_SOURCE_URL, "model_source_sha256": MODEL_SOURCE_SHA256,
                "input_channels": 2 * STACK_DEPTH, "train_ids": TRAIN_IDS,
                "input_layout": "brain-extracted pair and unchanged copied GT",
                "normalization": "nonzero foreground z-score",
                "dataset": os.path.abspath(DATA_ROOT),
                "fit_ids": fit_ids, "score_ids": score_ids, "configs": configs,
                "thresholds": GRID_THRESHOLDS, "seed": TRAINING_SEED,
                "max_epochs": GRID_MAX_EPOCHS, "validate_every": VALIDATE_EVERY,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "min_delta": EARLY_STOPPING_MIN_DELTA,
                "validation_patches_per_type_per_patient": 128,
                "base_channels": BASE_CHANNELS, "batch_size": BATCH_SIZE,
                "patch": PATCH, "stride": STRIDE, "neighbor_radius": NEIGHBOR_RADIUS,
                "target_shape": list(TARGET_SHAPE), "n4": USE_N4_PREPROCESSING,
                "voxel_standardization": USE_VOXEL_STANDARDIZATION,
                "target_voxel_spacing": list(TARGET_VOXEL_SPACING) if TARGET_VOXEL_SPACING else None,
                "scheduler": {"factor": 0.5, "patience": 2, "min_lr": 1e-6},
                "selection": "mean internal-scoring Dice; empty/empty Dice=1"}
    # Read the old single-session manifest if present, but never overwrite it concurrently.
    for manifest_path in (SEARCH_DIR / "experiment.json", SESSION_DIR / "experiment.json"):
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("This output folder contains a different experiment. "
                               "Keep the original grid/split/settings or choose a new SEARCH_DIR.")
    atomic_json(SESSION_DIR / "experiment.json", manifest)
    atomic_json(SESSION_DIR / "assignment.json", {
        "session_index": SESSION_INDEX, "number_of_sessions": NUMBER_OF_SESSIONS,
        "start_config": START_CONFIG, "end_config": END_CONFIG,
        "global_config_ids": [index for index, _ in assigned]})
    print(f"Training-only search: {len(fit_ids)} fitting / {len(score_ids)} scoring folders")
    print(f"{len(configs)} configurations; {len(GRID_THRESHOLDS)} thresholds each")
    print("Fitting IDs:", fit_ids)
    print("Scoring IDs:", score_ids)
    # Only TRAIN_IDS-derived folders are opened; original validation/test are never loaded.
    directories = {pid: os.path.join(DATA_ROOT, pid) for pid in fit_ids + score_ids}
    input_errors = []
    for pid, directory in directories.items():
        try:
            if not os.path.isdir(directory):
                raise FileNotFoundError(f"Missing patient output folder: {directory}")
            first_path, second_path = get_timepoint_paths(directory)
            gt_path = get_segmentation_path(directory)
            first, second, annotation = [nib.load(path) for path in (first_path, second_path, gt_path)]
            for image in (first, second, annotation):
                if len(image.shape) != 3:
                    raise ValueError(f"Expected 3D input, found {image.shape}")
            verify_aligned_geometry(first, second, directory, "extracted FLAIR 2")
            verify_aligned_geometry(first, annotation, directory, "copied ground truth")
            if NORMALIZE_TO_TARGET_SHAPE and any(n > t for n, t in zip(first.shape, TARGET_SHAPE)):
                raise ValueError(f"Image shape {first.shape} exceeds RUN1 padding target {TARGET_SHAPE}")
        except (OSError, ValueError, RuntimeError) as error:
            input_errors.append(f"{pid}: {error}")
    if input_errors:
        raise RuntimeError("Brain-extracted training input checks failed:\n" + "\n".join(input_errors))
    print(f"PASS: {len(directories)} training-only folders have both extracted MRIs, matching GT and valid shapes.")
    completed = []
    pending = []
    for index, config in assigned:
        run_id = f"config_{index:03d}"
        result_path = SEARCH_DIR / run_id / "result.json"
        if result_path.exists():
            record = json.loads(result_path.read_text())
            if record["config"] != config:
                raise RuntimeError(f"Configuration mismatch in {result_path}")
            completed.append(record)
        else:
            pending.append((run_id, config))
    write_search_tables(completed)
    if not pending:
        print("All assigned configurations already completed:", SESSION_DIR / "summary.csv")
        return
    fit_data = [load_patient_data(directories[pid], "GRID FIT") for pid in fit_ids]
    score_data = [load_patient_data(directories[pid], "GRID SCORE") for pid in score_ids]
    fit_loader = create_training_loader(fit_data)
    loss_loaders = create_validation_loss_loaders(score_data)
    for run_id, config in pending:
        print("\nStarting", run_id, config)
        run_dir = SEARCH_DIR / run_id
        run_dir.mkdir(exist_ok=True)
        model, training = train_grid_configuration(config, fit_loader, loss_loaders, "cuda", run_dir)
        details, summary = score_grid_model(model, score_data, "cuda")
        record = {"run_id": run_id, "config": config, "training": training,
                  "patient_metrics": details, "threshold_summary": summary}
        atomic_json(run_dir / "result.json", record)
        completed.append(record)
        write_search_tables(completed)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print("Session complete. Results:", SESSION_DIR / "summary.csv")
    print("After all sessions finish, run collect_grid_search.py to merge every completed result.")


if __name__ == "__main__":
    run_training_only_grid_search()
