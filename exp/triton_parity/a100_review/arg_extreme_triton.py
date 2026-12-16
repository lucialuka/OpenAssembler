"""Direct Triton index reductions with stable ordering for tied values."""
import triton
import triton.language as tl


@triton.jit
def _select(source, output, width: tl.constexpr, stride: tl.constexpr,
            tile: tl.constexpr, tiles: tl.constexpr, maximum: tl.constexpr):
    fiber = tl.program_id(0)
    part = tl.program_id(1)
    index = part * tile + tl.arange(0, tile)
    base = fiber // stride * width * stride + fiber % stride
    values = tl.load(source + base + index * stride, index < width, other=0)
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(values == 0, 0, bits).to(tl.uint32)
    ordered = bits ^ tl.where(bits >> 31, 0xffffffff, 0x80000000).to(tl.uint32)
    if not maximum:
        ordered = ~ordered
    ordered = tl.where(values != values, 0xffffffff, ordered).to(tl.uint32)
    best = tl.max(tl.where(index < width, ordered, 0), 0).to(tl.uint32)
    chosen = tl.min(tl.where((index < width) & (ordered == best), index, 0x7fffffff), 0)
    if tiles == 1:
        tl.store(output + fiber, chosen.to(tl.int64))
    else:
        packed = (best.to(tl.uint64) << 32) | (~chosen.to(tl.uint32)).to(tl.uint64)
        tl.store(output + fiber * tiles + part, packed.to(tl.int64, bitcast=True))


@triton.jit
def _finish(winners, output, tiles: tl.constexpr, block: tl.constexpr):
    fiber = tl.program_id(0)
    indices = tl.arange(0, block)
    packed = tl.load(winners + fiber * tiles + indices, indices < tiles, other=0).to(tl.uint64, bitcast=True)
    best = tl.max(packed, 0)
    tl.store(output + fiber, (~best.to(tl.uint32)).to(tl.int64))


def select(source, output, winners, fibers, width, stride, maximum):
    tiles = 1 if winners is None else winners.shape[-1]
    tile = triton.next_power_of_2(width) if winners is None else 1024
    _select[(fibers, tiles)](source, output if winners is None else winners, width, stride, tile, tiles,
                             maximum, num_warps=4 if tile <= 2048 else 8)
    if winners is not None:
        _finish[(fibers,)](winners, output, tiles, triton.next_power_of_2(tiles), num_warps=4)
    return output
