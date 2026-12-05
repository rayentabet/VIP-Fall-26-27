"""Checks for paired cohort comparison; uses synthetic CSVs only."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_results import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ids = json.loads((Path(__file__).resolve().parents[1] / 'config/patient_split.json').read_text())['test_ids']

    def write(self, filename, dice, reverse=False, missing=False, mismatch=False, duplicate=False):
        ids = self.ids[::-1] if reverse else self.ids[:]
        if missing:
            ids.pop()
        if duplicate:
            ids.append(ids[0])
        path = self.root / filename
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['patient_id','gt_voxels','dice','precision','sensitivity','specificity'])
            writer.writeheader()
            for pid in ids:
                empty = pid == self.ids[0]
                writer.writerow(dict(patient_id=pid, gt_voxels=0 if empty else (11 if mismatch else 10),
                    dice=1 if empty else dice, precision=.8, sensitivity='' if empty else .6, specificity=.99))
        return path

    def test_pairs_by_id_and_omits_undefined_sensitivity(self):
        a, b = self.write('a.csv', .8), self.write('b.csv', .5, reverse=True)
        with contextlib.redirect_stdout(io.StringIO()):
            result = compare(a, b, self.root/'comparison')
        self.assertEqual(result['patient_count'], 39)
        self.assertEqual(result['sensitivity']['patient_count'], 38)
        self.assertAlmostEqual(result['lesion_positive_mean_dice']['delta'], .3)
        with (self.root/'comparison/paired_test_metrics.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({r['patient_id'] for r in rows}, set(self.ids))
        self.assertTrue(all(r['patient_id'].startswith('0') for r in rows))

    def test_rejects_incomplete_cohort(self):
        with self.assertRaisesRegex(ValueError, '39 test patient IDs'):
            compare(self.write('a.csv', .8), self.write('b.csv', .5, missing=True), self.root/'out')

    def test_rejects_different_annotations(self):
        with self.assertRaisesRegex(ValueError, 'voxel counts differ'):
            compare(self.write('a.csv', .8), self.write('b.csv', .5, mismatch=True), self.root/'out')

    def test_rejects_duplicate_patient(self):
        with self.assertRaisesRegex(ValueError, 'duplicate patient'):
            compare(self.write('a.csv', .8), self.write('b.csv', .5, duplicate=True), self.root/'out')


if __name__ == '__main__':
    unittest.main()
