"""BF16 packing, batched tails and FP32-storage matrix gradients."""
import struct

import pytest

from openassembler.build import generate
from openassembler.emu.machine import Launch, Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.modelfront.kernels_tensor_bf16 import pack
from openassembler.modelfront.precision import BF16_MATH
from openassembler.ptx.parse import parse_module
from tests.backend_harness import listing


@pytest.mark.parametrize("transpose", [False, True])
def test_bf16_pack_rounding_and_zero_padding(transpose):
    # Includes both tie directions, BF16 subnormals, signed zeros and NaNs.
    matrix = [[0x00000000, 0x80000000, 0x00008000, 0x00008001, 0x00018000],
              [0x3f808000, 0x3f818000, 0xbf808001, 0x7f7f7fff, 0x7f7f8000],
              [0x7fc12345, 0xff800001, 0x7f800000, 0xff800000, 0x00018001]]
    rounded = [[0x0000, 0x8000, 0x0000, 0x0001, 0x0002],
               [0x3f80, 0x3f82, 0xbf81, 0x7f7f, 0x7f80],
               [0x7fc0, 0xffc0, 0x7f80, 0xff80, 0x0002]]
    expected = list(zip(*rounded)) if transpose else rounded
    source, output = 0x100000, 0x200000
    stage = pack((3, 5), (7, 8), transpose, "input", "output")
    code, labels, *_ = generate(parse_module(stage.ptx).kernels[stage.name], "sm_80", "opt")
    memory = Memory()
    memory.write_bytes(source, struct.pack("<15I", *(value for row in matrix for value in row)))
    memory.write_bytes(output - 8, b"\xa5" * 128)
    Machine(load_listing(listing(code, labels)),
            Launch(block=(128, 1, 1), grid=tuple(stage.launch["grid"]),
                   params=struct.pack("<QQ", source, output), poison=0xDEADBEEF), memory).run()
    for i in range(7):
        for j in range(8):
            want = expected[i][j] if i < len(expected) and j < len(expected[i]) else 0
            assert memory.read(output + (i * 8 + j) * 2, 2) == want
    assert memory.read(output - 8, 8) == memory.read(output + 112, 8) == 0xa5a5a5a5a5a5a5a5


def test_bf16_odd_batched_products_and_gradients_use_rounded_operands():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import prepare, tensor_recipes
    from openassembler.modelfront.reference import CPUReference

    torch.manual_seed(212)
    a, b = torch.randn(35, 65, 67), torch.randn(35, 67, 71)
    dy = torch.randn(35, 65, 71)

    class Matmul(torch.nn.Module):
        def forward(self, a, b):
            return a @ b

    plan = capture_model(Matmul(), (a, b), math_mode=BF16_MATH)
    prepare(plan)
    assert plan["contract"]["matrix_operand_dtype"] == "bf16"
    for recipe in tensor_recipes(plan).values():
        stage, = (stage for stage in recipe.stages if stage.gemm_plan is not None)
        assert stage.gemm_plan.dtype == "bf16" and stage.launch["grid"][2] == 35
    ref = CPUReference(plan, {})
    out, = plan["outputs"]
    q = lambda x: x.bfloat16().float()
    torch.testing.assert_close(ref.forward((a, b))[out], q(a) @ q(b), rtol=0, atol=0)
    grads = ref.backward({out: dy})["inputs"]
    torch.testing.assert_close(grads["a"], q(dy) @ q(b).transpose(-2, -1), rtol=0, atol=0)
    torch.testing.assert_close(grads["b"], q(a).transpose(-2, -1) @ q(dy), rtol=0, atol=0)
