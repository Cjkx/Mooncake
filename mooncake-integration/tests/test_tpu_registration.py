import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import engine


class TensorStub:
    def __init__(self, chip, addr):
        self.device = SimpleNamespace(type="tpu", index=chip)
        self.nbytes = 4096
        self.addr = addr

    def data_ptr(self):
        return self.addr

    def is_contiguous(self):
        return True


class TpuRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.te = engine.TransferEngine()

    def test_conflicting_chip_rejected_before_registration(self):
        for chip in (1, 8, 31, 32, 63):
            addr = (chip << 58) | 0x1A0000000
            self.assertEqual(self.te.register_tpu_memory(addr, 4096, 0), -1)

    @patch.dict(sys.modules, {"torch": SimpleNamespace(Tensor=TensorStub)})
    def test_device_index_is_optional(self):
        tensor = TensorStub(None, (8 << 58) | 0x1A0000000)
        # Stop after address extraction without requiring initialized hardware.
        tensor.nbytes = 0
        for device in (SimpleNamespace(type="tpu"), tensor.device):
            tensor.device = device
            with self.assertRaisesRegex(ValueError, "nonempty contiguous"):
                self.te.register_tpu_memory(tensor)

    @patch.dict(sys.modules, {"torch": SimpleNamespace(Tensor=TensorStub)})
    def test_invalid_tensor_rejected_before_registration(self):
        tensor = TensorStub(1, 0x1A0000000)
        with self.assertRaises(ValueError):
            self.te.register_tpu_memory(tensor)
        with self.assertRaises(ValueError):
            self.te.unregister_memory(tensor)
        tensor.device.index = 0
        tensor.nbytes = 0
        with self.assertRaises(ValueError):
            self.te.register_tpu_memory(tensor)
        tensor.nbytes = 4096
        tensor.is_contiguous = lambda: False
        with self.assertRaises(ValueError):
            self.te.register_tpu_memory(tensor)
        tensor.device.type = "cpu"
        with self.assertRaises(TypeError):
            self.te.register_tpu_memory(tensor)


if __name__ == "__main__":
    unittest.main()
