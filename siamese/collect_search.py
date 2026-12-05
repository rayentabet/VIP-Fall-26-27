"""siamese/collect_search.py: semester workflow. Configure paths through VIP_* environment variables.
Install requirements.txt before running; GPU training requires CUDA.
"""
import os
from pathlib import Path

# Collects old single-session results and new parallel results without retraining.
from pathlib import Path
import csv
import json

SEARCH_DIR = Path(str(Path(os.environ.get("VIP_RESULTS_ROOT", "results")) / "grid_search_brain_extracted"))


def collect_results(search_dir):
    manifests = ([search_dir / "experiment.json"] if (search_dir / "experiment.json").exists() else [])
    manifests += sorted((search_dir / "_sessions").glob("*/experiment.json"))
    if not manifests:
        raise FileNotFoundError("No experiment manifests found. Check SEARCH_DIR.")
    manifest = json.loads(manifests[0].read_text())
    for path in manifests[1:]:
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError(f"Different experiment settings found in {path}; do not combine them.")
    completed, missing = [], []
    for index, config in enumerate(manifest["configs"], 1):
        run_id = f"config_{index:03d}"
        result_path = search_dir / run_id / "result.json"
        if not result_path.exists():
            missing.append(run_id)
            continue
        result = json.loads(result_path.read_text())
        if result["config"] != config or result["run_id"] != run_id:
            raise RuntimeError(f"Configuration mismatch: {result_path}")
        completed.append(result)
    rows = [{"run_id": result["run_id"], **result["config"], **result["training"], **metrics}
            for result in completed for metrics in result["threshold_summary"]]
    rows.sort(key=lambda row: (row["mean_dice"], row["mean_sensitivity"] or 0, -row["total_fp"]), reverse=True)
    print(f"Completed: {len(completed)}/{len(manifest['configs'])} configurations.")
    if missing:
        print("Missing/incomplete:", ", ".join(missing))
    if not rows:
        print("No completed scoring results to collect yet.")
        return
    temporary = search_dir / "summary.csv.collecting"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(search_dir / "summary.csv")
    temporary = search_dir / "best_parameters.json.collecting"
    temporary.write_text(json.dumps(rows[0], indent=2, allow_nan=False))
    temporary.replace(search_dir / "best_parameters.json")
    print("Best completed result:", rows[0])
    print("Combined table:", search_dir / "summary.csv")
    if missing:
        print("This ranking is provisional until the missing configurations finish.")
    return rows


if __name__ == "__main__":
    collect_results(SEARCH_DIR)
