"""Compare paired test_metrics.csv exports from the two final model runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

METRICS = ("dice", "precision", "sensitivity", "specificity")


def read_metrics(path):
    rows = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"patient_id", "gt_voxels", *METRICS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {required - set(reader.fieldnames or [])}")
        for row in reader:
            pid = row["patient_id"]
            if not pid or pid in rows:
                raise ValueError(f"{path}: empty or duplicate patient ID: {pid!r}")
            values = {"gt_voxels": int(row["gt_voxels"])}
            if values["gt_voxels"] < 0:
                raise ValueError(f"{path}: negative ground-truth count for {pid}")
            for key in METRICS:
                value = row[key].strip()
                number = float(value) if value else None
                if number is not None and (not math.isfinite(number) or not 0 <= number <= 1):
                    raise ValueError(f"{path}: invalid {key} for {pid}")
                if number is None and (key != "sensitivity" or values["gt_voxels"] > 0):
                    raise ValueError(f"{path}: missing {key} for {pid}")
                values[key] = number
            rows[pid] = values
    if not rows:
        raise ValueError(f"{path}: no patient results")
    return rows


def compare(siamese_path, baseline_path, output):
    siamese, baseline = read_metrics(siamese_path), read_metrics(baseline_path)
    expected = set(json.loads((Path(__file__).parent / "config/patient_split.json").read_text())["test_ids"])
    if set(siamese) != expected or set(baseline) != expected:
        raise ValueError("Both files must contain exactly the frozen 39 test patient IDs.")
    paired = []
    for pid in sorted(expected):
        left, right = siamese[pid], baseline[pid]
        if left["gt_voxels"] != right["gt_voxels"]:
            raise ValueError(f"Ground-truth voxel counts differ for {pid}")
        row = {"patient_id": pid, "gt_voxels": left["gt_voxels"]}
        for key in METRICS:
            a, b = left[key], right[key]
            row.update({f"siamese_{key}": a, f"baseline_{key}": b,
                        f"delta_{key}": a-b if a is not None and b is not None else None})
        paired.append(row)
    summary = {"patient_count": len(paired), "delta_direction": "siamese minus baseline",
               "sources": {"siamese": str(siamese_path), "baseline": str(baseline_path)}}
    for key in METRICS:
        valid = [row for row in paired if row[f"delta_{key}"] is not None]
        summary[key] = {"patient_count": len(valid), **{
            name: mean(row[f"{name}_{key}"] for row in valid) if valid else None
            for name in ("siamese", "baseline", "delta")}}
    summary["lesion_positive_mean_dice"] = {
        name: mean(row[f"{name}_dice"] for row in paired if row["gt_voxels"] > 0)
        if any(row["gt_voxels"] > 0 for row in paired) else None
        for name in ("siamese", "baseline", "delta")}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired_test_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    (output / "comparison_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--siamese", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/comparison"))
    args = parser.parse_args()
    compare(args.siamese, args.baseline, args.output)
