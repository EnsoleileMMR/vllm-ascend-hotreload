import tempfile
import unittest
from pathlib import Path
from vllm_ascend_hotreload.api.link_triton import bundle

class Linker(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.write("entry","from .helper import middle\nABI,LEVEL=1,'L1'\ndef invoke(x):return middle(x)")
        self.write("helper","from .leaf import leaf\ndef middle(x):return leaf(x)")
        self.write("leaf","def leaf(x):return x")

    def write(self,name,source):
        (self.root/(name+".py")).write_text(source)

    def test_transitive(self):
        first=bundle(self.root)
        self.write("unused","def extra(x):return 0")
        self.assertEqual(first,bundle(self.root))
        self.write("leaf","def leaf(x):return 2*x")
        self.assertNotEqual(first,bundle(self.root))
    def test_cycle(self):
        self.write("leaf","from .entry import invoke")
        with self.assertRaises(ValueError):bundle(self.root)
    def test_boundaries(self):
        for s in ["from ..a import leaf","from .leaf import *","import sys","from .leaf import leaf as middle",
                  "def middle(x):\n    import torch\n    return x","from .leaf import absent"]:
            self.write("helper",s)
            with self.assertRaises(ValueError):bundle(self.root)

if __name__=="__main__":unittest.main()
