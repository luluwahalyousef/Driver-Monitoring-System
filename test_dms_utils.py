import math
import tempfile
import unittest
from pathlib import Path

from dms_utils import audit_dataset, boundary_excess, class_f1, macro_f1, read_label, corrected_copy

class TestUtilities(unittest.TestCase):
    def test_f1(self):
        self.assertEqual(class_f1([0, 1], [0, 1]), [0, 1])
        self.assertAlmostEqual(macro_f1([.9,.1],[.1,.9]), .18)
        self.assertAlmostEqual(macro_f1([.9141,.8399,.8674,.8977,.9425],
                                       [.9371,.7723,.7087,.9708,.9011]), .8729, places=4)
    def test_annotation(self):
        self.assertEqual(read_label("4 0.5 0.5 1 1"), (4,.5,.5,1.,1.))
        with self.assertRaises(ValueError):
            read_label("5 0.5 0.5 1 1")
        with self.assertRaises(ValueError):
            read_label("1 nan .5 1 1")
        self.assertAlmostEqual(boundary_excess(.9,.5,.4,.5), .1)
    def test_readonly_audit_and_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "data"
            for split in ("train", "valid", "test"):
                (source/split/"images").mkdir(parents=True)
                (source/split/"labels").mkdir()
                (source/split/"images"/"sample.jpg").write_bytes(b"identical")
                (source/split/"labels"/"sample.txt").write_text("2 .9 .5 .4 .5\n")
            summary, counts, duplicates = audit_dataset(source, exact_duplicates=True)
            self.assertEqual(sum(s["annotations"] for s in summary), 3)
            self.assertEqual(len(duplicates), 2)
            self.assertEqual(sum(s["strict_boundary_overshoot"] for s in summary), 3)
            original = (source/"train"/"labels"/"sample.txt").read_bytes()
            self.assertEqual(corrected_copy(source, base/"copy"), 3)
            self.assertEqual((source/"train"/"labels"/"sample.txt").read_bytes(), original)
            cleaned, _, _ = audit_dataset(base/"copy")
            self.assertEqual(sum(s["boundary_beyond_tolerance"] for s in cleaned), 0)
            with self.assertRaises(ValueError):
                corrected_copy(source, source)

if __name__ == "__main__":
    unittest.main()

