from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
from main import samples, transform, train


class TestSolar(unittest.TestCase):
    def test_tensor(self):
        self.assertEqual(tuple(transform()(Image.new("RGB", (50, 40))).shape), (3, 224, 224))

    def test_split_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples(root)
            (root / "test/clear").rename(root / "test/other")
            with self.assertRaises(ValueError):
                train(root, root, 1, True)