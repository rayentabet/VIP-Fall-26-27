# Export validation

Repository preparation checks completed on 2026-12-05:

- All 11 Python files compile without syntax errors.
- All exported model class syntax trees match their source scripts exactly.
- Embedded train/validation/test lists match `config/patient_split.json`: 47/8/39.
  Base patient identities do not overlap across groups.
- Search grids, candidate definitions, padding target, and early-stopping
  patience match the source scripts.
- Enumerating the 72 configurations confirms that index 055 matches the final
  selected Siamese parameters. The final script matches `selected_siamese.json`.
- Four synthetic comparison tests pass: patient pairing irrespective of row
  order, undefined sensitivity handling, and rejection of incomplete cohorts,
  duplicate patients, or different annotation voxel counts.
- Axial exporter geometry/rendering functions are preserved from the source;
  no real-patient image export was rerun during repository preparation.

Run the comparison checks from the repository root:

```bash
python -m unittest discover -s tests -v
```

The preparation environment has no PyTorch/NumPy/NiBabel installation, so model
forward passes, GPU training, SynthStrip inference, and real-patient evaluation
were not rerun. Earlier source-workspace checks are described in the baseline
provenance notes and do not constitute newly executed export tests.

Export changes: remove Colab mounting and automatic pip installation; replace
workspace paths with environment-configurable paths; default worker count to
one; preserve the original computational blocks; fill the confirmed Siamese
parameters; add main guards to workflow calls; save extraction QC images without
notebook-only display; add paired result comparison, metadata, and documentation.
Original source hashes and exported workflow hashes are in SOURCE_MANIFEST.json.
