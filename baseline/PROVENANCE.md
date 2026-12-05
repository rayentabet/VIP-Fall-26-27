# Published 2.5D U-Net baseline

The current tuning, collection and final training workflow is described in
[README.md](../README.md). Only the final workflow is included in this export.

The baseline uses the exact ordered `TRAIN_IDS`, `VAL_IDS` and `TEST_IDS` from
the semester Siamese workflow: 47 / 8 / 39 entries.
It also preserves the annotation override for `01668999`, the brain-extracted
FLAIR paths, native-grid padding, normalization, 64 × 64 patches, sampling,
augmentation, loss, scheduler, early stopping and overlapping-patch inference.
First-scan inputs are named `t1` in this pipeline; that variable means the first
FLAIR time point, not the T1 MRI modality.

Input order is first FLAIR `[x−1, x, x+1]`, then follow-up FLAIR
`[x−1, x, x+1]`. The tensors are concatenated into `[B, 6, 64, 64]` immediately
before a single encoder. The output is `[B, 1, 64, 64]` center-slice new-lesion
logits. There is no Siamese encoder or explicit difference-feature fusion.

Results are written to
`$VIP_RESULTS_ROOT/baseline/`, including the split and
model provenance in `experiment.json`, member parameter counts, checkpoints,
loss histories, patient metrics, NIfTI predictions and contour summaries.
Test patients are used for scoring only after all members finish training.
The prediction threshold must be selected without test results and is fixed
throughout testing. If separately tuning the baseline, use only training/internal
validation data and the same search budget as the Siamese model.

## Publication and implementation

Avesta et al., **Comparing 3D, 2.5D, and 2D Approaches to Brain Image
Auto-Segmentation**, Bioengineering 2023, 10(2), 181.
[Paper](https://doi.org/10.3390/bioengineering10020181).

The authors' `UNet2D` and supporting model classes are embedded unchanged in
the Colab script, with their author header retained. The standalone
`torchsummary` demo is omitted. The upstream source is identified below; embedded author headers are retained.

- Repository: https://github.com/Aneja-Lab-Yale/Aneja-Lab-Public-3D2D-Segmentation
- Commit: `f232123c6effe00f448d2e2c8568194e48c8f855`
- Original file SHA256: `e1763d387b94f134d8b433937a16ad784e5899d88d0f24a073040462622258ff`

Adaptations: six input channels instead of the paper's five single-scan slices;
one binary output; the wrapper replaces the final sigmoid with `Identity`
because the local loss expects logits and inference applies sigmoid once;
and the local longitudinal data/training/evaluation pipeline is reused.
This is an **adapted published baseline**, not a reproduction of the paper's
dataset, training protocol or scores. No pretrained weights are used.

The published architecture keeps four downsampling stages, BatchNorm, and
feature widths 64/128/256/512/1024. The current Siamese model uses three
downsampling stages, InstanceNorm and base width 32. Thus this experiment
compares complete architectures. To isolate the value of the fusion module,
an additional ablation should preserve your encoder/decoder and change only
the fusion inputs. Model size and runtime should also be reported.

## Verification

Verified exact split/annotation-override equality with the active Siamese script
and `config/patient_split.json`, unchanged upstream model classes, and identical
Python/notebook contents. CPU synthetic checks passed for channel ordering,
loss and gradients to both time points, upstream probability equivalence, one
training/validation epoch, checkpoint restoration, full-volume patch inference
and NIfTI export. The adapted model has 31,039,361 trainable parameters.
No full GPU experiment or real-patient evaluation was run locally.
