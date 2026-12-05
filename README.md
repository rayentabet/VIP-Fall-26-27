# Longitudinal multiple-sclerosis lesion segmentation

Semester implementation of a Siamese 2.5D U-Net for new-lesion segmentation
from paired FLAIR MRI scans, with an adapted published U-Net baseline.
This repository contains one Python script for each workflow, without duplicate
notebooks. Run commands from the repository root.

## Repository contents

| File | Purpose |
|---|---|
| `preprocessing/brain_extraction.py` | SynthStrip extraction of both FLAIR timepoints; QC images, masks, reports, and unchanged annotation copies |
| `siamese/train_test.py` | Siamese architecture, patch sampling, training, ensemble inference, test metrics, NIfTI exports, and contour summaries |
| `siamese/grid_search.py` | Training-only hyperparameter search |
| `siamese/collect_search.py` | Combine search sessions and rank configurations/thresholds |
| `siamese/confirm_candidates.py` | Optional three-candidate, three-seed confirmation experiment |
| `baseline/train_test.py` | Published U-Net architecture, final training and testing using the baseline's own tuned parameters |
| `baseline/grid_search.py` | Baseline hyperparameter search with the same search grid |
| `baseline/collect_search.py` | Collect baseline search results and verify search completeness |
| `evaluation/export_axial_comparisons.py` | Export six-panel lesion slices with MRI, GT, prediction, overlap, and probability views |
| `compare_results.py` | Paired comparison of final test metrics on the frozen 39 test patients |
| `config/patient_split.json` | Exact frozen patient-folder assignment |
| `config/selected_siamese.json` | Confirmed Siamese configuration and selection provenance |
| `baseline/PROVENANCE.md` | Publication, upstream source, adaptations, and comparison limitations |
| `SOURCE_MANIFEST.json` | Original workspace scripts, source hashes, and export hashes |

Historical notebooks, duplicate exports, interrupted-run repair utilities, pilot
batch variants, MRI data, model weights, and generated results are omitted.
The model and numerical pipeline blocks are preserved from the semester scripts.
The comparison utility was added during repository preparation; it is not a
previously executed semester experiment.

## Setup

Use Python 3.10 or newer, a CUDA-capable PyTorch environment for model training,
and sufficient system RAM for the padded patient volumes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependencies are not pinned: the original Colab environment did not provide a
complete version lock. Record `python -m pip freeze` with any new experiment.
These scripts do not install dependencies or mount Google Drive automatically.
The extraction script downloads the official SynthStrip executable and model at
runtime and records their hashes. Its upstream `dev` URL is not version-pinned;
retain the downloaded files and hashes when archiving an experiment.

## Data and paths

Set paths before running, or use the defaults shown below:

```bash
export VIP_INPUT_ROOT="$PWD/data/input"
export VIP_BRAIN_ROOT="$PWD/data/brain_extraction"
export VIP_RESULTS_ROOT="$PWD/results"
# Optional: use a separate source for aligned lesion annotations.
# export VIP_GT_ROOT="/path/to/annotations"
```

`VIP_INPUT_ROOT` contains one folder per patient entry. The extraction script
prefers known N4-corrected filename pairs and supports original scan naming;
review its selected paths and use `FILE_OVERRIDES` for ambiguous names.
The follow-up scan must already be registered to baseline, and the annotation
must be aligned. This export does not perform registration or N4 correction.

The training/search scripts read this flat layout:

```text
data/brain_extraction/<patient_ID>/
    flair1_brain.nii.gz
    flair2_brain.nii.gz
    Segmentation-label.nii.gz
```

The annotation loader also accepts supported uncompressed filenames.
The existing explicit annotation choice for `01668999` is retained.
Folder IDs, including leading zeros and visit suffixes, must match the frozen
assignment. Native volume dimensions must fit the padding target.

## Preprocessing and model inputs

1. Apply SynthStrip separately to baseline and follow-up FLAIR. Preserve each
   scan's voxel grid, affine, and intensities within the brain mask; save QC.
2. Copy the aligned annotation unchanged and verify input geometry.
3. Center-pad both scans and the annotation to **326 × 256 × 256 voxels**.
4. Normalize each FLAIR independently with nonzero-foreground z-scores, leaving
   background zero. Convert the annotation to a binary mask with `> 0`.
5. Extract sagittal **64 × 64 patches**, stride **32**, with three adjacent
   slices per timepoint. Predict the lesion mask for the center slice.

Voxel spacing remains native to each scan: **there is no common 1 mm isotropic
resampling**. The fixed target is a voxel count, not a physical voxel size.
Training balances lesion-positive and negative patch sampling and applies the
same random affine augmentation to both timepoints and the annotation.

## Patient split

The frozen cohort has **47 training / 8 validation / 39 test entries**. Related
visit folders do not cross splits. This assignment was reconstructed by
agreement for the current experiments; it is not claimed to recover RUN1's
historical assignment exactly. Exact lists are in `config/patient_split.json`
and are embedded in the standalone model workflows.

Hyperparameter tuning uses only the 47 training entries: **37 fitting / 10
internal scoring**. Final training uses all 47 fitting entries, with the external
8 validation entries controlling early stopping. The 39 test entries are scored
after training, with the selected threshold fixed.

## Architectures

### Siamese 2.5D U-Net

Two `[B, 3, 64, 64]` inputs pass through one shared encoder. Feature widths are
**32 / 64 / 128 / 256**, with three max-pooling steps. At each scale, concatenate
`F1`, `F2`, `F2-F1`, and `abs(F2-F1)`, then apply a 1×1 convolution,
InstanceNorm, ReLU, and a residual block. The decoder uses transposed
convolutions, fused skip concatenations, and residual blocks at widths
**128 / 64 / 32**. Each residual block has two 3×3 convolutions with InstanceNorm
and a shortcut. A final 1×1 convolution produces one-channel logits.

### Baseline

The adapted Avesta et al. U-Net concatenates the two three-slice stacks into one
six-channel input. It has four downsampling steps, feature widths
**64 / 128 / 256 / 512 / 1024**, BatchNorm/ReLU double-convolution blocks,
transposed-convolution upsampling, and concatenated skip connections. Its output
sigmoid is replaced with identity because the shared training loss expects
logits; inference applies sigmoid once.

This compares complete architectures: depth, width, normalization, and fusion
all differ. It is not a controlled ablation of Siamese fusion alone.

## Hyperparameter search and confirmed selection

| Parameter | Search values |
|---|---|
| Learning rate | 0.0001, 0.0003 |
| Tversky `(alpha, beta)` | (0.3, 0.7), (0.5, 0.5), (0.7, 0.3), (0.8, 0.2) |
| Tversky loss weight | 0.5, 0.7, 0.9 |
| BCE positive-class weight | 1, 2, 4 |
| Prediction threshold | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7 |

There are **72 trained configurations**, each scored at six thresholds.
Loss is `w * Tversky + (1-w) * BCEWithLogits`; alpha penalizes false positives
and beta penalizes false negatives. Rank by mean patient Dice on the 10 internal
scoring patients, then sensitivity, then fewer false-positive voxels.
Validation loss controls checkpoint selection within a configuration.

The confirmed final Siamese parameters match **config_055**:

```json
{"lr": 0.0003, "alpha": 0.7, "beta": 0.3,
 "tversky_weight": 0.5, "bce_pos_weight": 1, "threshold": 0.3}
```

Threshold **0.30** belongs to that search selection and is frozen for testing.
Earlier notes selecting `config_018` are superseded; that candidate is paired
with threshold 0.50 in the confirmation script. The final parameter values were
confirmed from a user-supplied experiment-manifest excerpt. The complete original
search CSV and final checkpoints are not bundled, so this export does not claim
to independently reproduce their historical scores or verify the historical
output folder name. `training_best_params` is the final script's default folder.
The baseline must use its own completed tuning output; its winner is not assumed.

Common settings: batch size **8**, maximum **200 epochs**, Adam, patch size **64**,
stride **32**. The final Siamese run has base width **32**, **five ensemble
members**, and base seed **42** (member seeds follow the implementation).
Siamese tuning uses training seed **43** and a fixed internal split seed **42**.
Siamese tuning early-stopping patience is **8**; final Siamese training and both
baseline workflows use **6**, checked every epoch with minimum improvement
**0.0001**. Learning-rate reduction has factor **0.5**, patience **2**, and minimum
learning rate **0.000001**. Base width stays fixed during each search.

## Run the workflows

```bash
# 1. Extract brains; inspect the saved QC before model training.
python preprocessing/brain_extraction.py

# 2. Tune and collect the Siamese model.
python siamese/grid_search.py
python siamese/collect_search.py

# 3. Final Siamese training/testing with the confirmed config_055 settings.
python siamese/train_test.py

# 4. Tune the baseline, collect its winner, then train/test.
python baseline/grid_search.py
python baseline/collect_search.py
python baseline/train_test.py

# 5. Compare completed test runs.
python compare_results.py \
  --siamese "$VIP_RESULTS_ROOT/training_best_params/test_metrics.csv" \
  --baseline "$VIP_RESULTS_ROOT/baseline/final_training/test_metrics.csv" \
  --output "$VIP_RESULTS_ROOT/comparison"
```

The Siamese final script intentionally records the confirmed semester parameters
at the top rather than automatically following a newly collected winner. For a
new experiment, update `BEST_PARAMS` from its own search and change `RUN_NAME`.
The baseline final script requires its collector's complete-search marker.
The Siamese collector reports missing configurations and labels partial rankings
provisional; wait for all 72 before using a newly generated selection.

For independent search/extraction workers, set `VIP_SESSIONS` to the same count
in every process and set `VIP_SESSION_INDEX` to a distinct 1-based index. Defaults
are one process covering all jobs. Run collectors after workers finish. Do not
run overlapping assignments simultaneously. Completed configurations are skipped;
incomplete training configurations restart from the beginning.

Optional: run `python siamese/confirm_candidates.py` after the original Siamese
search. It retrains config_055/0.30, config_018/0.50, and config_042/0.70 with
seeds 43/44/45, holding the split and candidate thresholds fixed. This script's
presence does not establish that confirmation was completed or changed the final
selection.

## Outputs and comparison

Final runs save manifests, checkpoints, histories, `test_metrics.csv`,
`test_summary.json`, per-patient NIfTI predictions/probabilities/ground truth,
and contour figures. Test Dice is computed per patient; patient means are not
pooled voxel Dice. Empty GT and empty prediction give Dice 1; empty GT with a
nonempty prediction gives Dice 0. Sensitivity is undefined for empty GT.

`compare_results.py` requires exactly the same frozen 39 test IDs, rejects
mismatched annotation voxel counts, preserves leading zeros, and writes paired
metrics plus aggregate means. Deltas mean **Siamese minus baseline**. It reports
lesion-positive Dice separately and excludes undefined sensitivity from its
mean. Matching counts alone do not prove matching annotation geometry; use the
same source annotations and inspect saved overlays. The tool compares supplied
metrics; it does not retrain models or compute statistical significance.

Optional visual review: `python evaluation/export_axial_comparisons.py` exports
six-panel PNGs for slices with a lesion in GT or prediction. It preserves native
spacing and adds blank axial planes to reach 512; this is display padding, not
training resampling. It retains oblique native planes and records alignment
checks and slice mappings. Set `VIP_PREDICTIONS_ROOT` and `VIP_QC_ROOT` to export
a different final run to its own QC directory. Default inputs are the Siamese
`training_best_params/test_predictions` folder.

## Attribution

Baseline: Avesta et al., *Comparing 3D, 2.5D, and 2D Approaches to Brain Image
Auto-Segmentation*, Bioengineering 2023, 10(2), 181.
https://doi.org/10.3390/bioengineering10020181
See `baseline/PROVENANCE.md` for the upstream commit and adaptations. Embedded
upstream author headers are retained; no repository-wide license is assigned
by this export.

Brain extraction: Hoopes et al., *SynthStrip: Skull-Stripping for Any Brain
Image*, NeuroImage (2022). https://doi.org/10.1016/j.neuroimage.2022.119474
Official implementation: https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/

## Export validation

See `VALIDATION.md` for the local checks and their limits. This folder is an
export prepared from the active semester scripts; full GPU training and actual
patient inference have not been rerun during repository preparation.
