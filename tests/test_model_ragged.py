"""Independent eager/autograd controls and complete ragged input obligations."""
import copy
import pytest

torch = pytest.importorskip('torch')
from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference


class Bags(torch.nn.Module):
    def __init__(self, mode='mean', last=True, functional=False, **options):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(7, 5, mode=mode, include_last_offset=last, **options)
        self.functional = functional

    def forward(self, indices, offsets):
        if self.functional:
            return torch.nn.functional.embedding_bag(input=indices, weight=self.emb.weight, offsets=offsets,
                mode=self.emb.mode, include_last_offset=self.emb.include_last_offset)
        return self.emb(indices, offsets)


@pytest.mark.parametrize('mode', ['sum', 'mean'])
@pytest.mark.parametrize('last', [False, True])
@pytest.mark.parametrize('functional', [False, True])
@pytest.mark.parametrize('views,reuse', [(False, False), (False, True), (True, False), (True, True)])
def test_bag_outputs_and_all_weight_gradients(mode, last, functional, views, reuse):
    torch.manual_seed(97)
    model = Bags(mode, last, functional)
    ids = torch.tensor([1, 1, 6, 1, 6])
    offsets = torch.tensor([0, 0, 2, 2, 5, 5] if last else [0, 0, 2, 2, 5])
    plan = optimize_plan(capture_model(model, (ids, offsets)), storage_views=views, reuse_storage=reuse)
    prepare(plan)
    reference = CPUReference(plan, extract_weights(model, plan))
    output = reference.forward((ids, offsets))[plan['outputs'][0]]
    expected = model(ids, offsets)
    torch.testing.assert_close(output, expected.detach())
    seed = torch.randn_like(expected)
    expected.backward(seed)
    gradients = reference.backward({plan['outputs'][0]: seed})
    assert gradients['inputs'] == {}
    torch.testing.assert_close(gradients['parameters']['parameter:emb.weight'], model.emb.weight.grad)
    assert torch.count_nonzero(output[[0, 2, 4]]) == 0
    assert torch.count_nonzero(gradients['parameters']['parameter:emb.weight'][[0, 2, 3, 4, 5]]) == 0


def test_weight_reuse_accumulates_complete_gradients():
    class Reused(Bags):
        def forward(self, indices, offsets):
            return self.emb(indices, offsets) + self.emb(indices, offsets) * 2
    model = Reused()
    ids, offsets = torch.tensor([1, 1, 6]), torch.tensor([0, 0, 2, 3])
    plan = capture_model(model, (ids, offsets)); prepare(plan)
    assert len(plan['ragged_domains']) == len(plan['index_domains']) == 1
    reference = CPUReference(plan, extract_weights(model, plan))
    actual = reference.forward((ids, offsets)); expected = model(ids, offsets)
    seed = torch.randn_like(expected); expected.backward(seed)
    gradients = reference.backward({plan['outputs'][0]: seed})
    torch.testing.assert_close(actual[plan['outputs'][0]], expected.detach())
    torch.testing.assert_close(gradients['parameters']['parameter:emb.weight'], model.emb.weight.grad)


@pytest.mark.parametrize('mode', ['sum', 'mean'])
@pytest.mark.parametrize('last', [False, True])
def test_functional_positional_arguments(mode, last):
    class Positional(Bags):
        def forward(self, indices, offsets):
            return torch.nn.functional.embedding_bag(indices, self.emb.weight, offsets, None, 2, False, mode, False, None, last, None)
    model = Positional(mode, last)
    ids = torch.tensor([1, 1, 6]); offsets = torch.tensor([0, 1, 3] if last else [0, 1])
    plan = capture_model(model, (ids, offsets)); prepare(plan)
    assert plan['steps'][0]['attrs'] == {'mode': mode, 'include_last_offset': last}
    reference = CPUReference(plan, extract_weights(model, plan))
    torch.testing.assert_close(reference.forward((ids, offsets))[plan['outputs'][0]], model(ids, offsets).detach())


@pytest.mark.parametrize('mutation', ['remove', 'tokens', 'last', 'name', 'index_remove', 'index_upper'])
def test_domains_cannot_be_removed_or_forged(mutation):
    plan = capture_model(Bags(), (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))
    if mutation == 'remove': del plan['ragged_domains']
    elif mutation == 'tokens': plan['ragged_domains'][0]['tokens'] += 1
    elif mutation == 'last': plan['ragged_domains'][0]['include_last_offset'] = False
    elif mutation == 'name': plan['ragged_domains'][0]['offsets'] = 'indices'
    elif mutation == 'index_remove': del plan['index_domains']
    else: plan['index_domains'][0]['upper'] += 1
    with pytest.raises(ValueError, match='domains'): prepare(plan)


@pytest.mark.parametrize('offsets', [[1, 2, 3], [0, -1, 3], [0, 4, 3], [0, 2, 1], [0, 1, 2], [0, 2**32, 3]])
def test_runtime_rejects_offsets_before_allocation_or_native_launch(offsets):
    from openassembler.modelfront.runtime import Runtime
    plan = capture_model(Bags(), (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))
    rt = Runtime.__new__(Runtime)
    rt.plan, rt._tape = plan, None
    rt.weights = extract_weights(Bags(), plan)
    rt._check = lambda *args: 'cuda:0'
    rt._initialize = lambda *args: pytest.fail('invalid inputs initialized or launched native runtime')
    with pytest.raises(ValueError, match='offsets'):
        rt.forward({'indices': torch.tensor([1, 6, 1]), 'offsets': torch.tensor(offsets)})


@pytest.mark.parametrize('ids', [[-1, 1, 1], [7, 1, 1], [2**32+1, 1, 1]])
def test_runtime_checks_full_int64_indices(ids):
    from openassembler.modelfront.runtime import Runtime
    model = Bags(); plan = capture_model(model, (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))
    rt = Runtime.__new__(Runtime); rt.plan, rt._tape = plan, None
    rt.weights = extract_weights(model, plan); rt._check = lambda *args: 'cuda:0'
    rt._initialize = lambda *args: pytest.fail('invalid indices initialized runtime')
    with pytest.raises(ValueError, match='embedding index'):
        rt.forward({'indices': torch.tensor(ids), 'offsets': torch.tensor([0, 2, 3])})


def test_graph_replay_rejects_ragged_plans(tmp_path):
    # Replay bypasses Runtime.forward, the only place bag offsets are validated.
    from openassembler.modelfront.replay import TrainingReplay
    plan = capture_model(Bags(), (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))
    with pytest.raises(ValueError, match='EmbeddingBag offsets require direct execution'):
        TrainingReplay(plan, {}, tmp_path, {}, None)


@pytest.mark.parametrize('options', [{'mode': 'max'}, {'padding_idx': 0}, {'sparse': True},
                                     {'scale_grad_by_freq': True}, {'max_norm': 1.0}])
def test_unsupported_semantics_reject(options):
    with pytest.raises(ModelGraphError, match='EmbeddingBag|mutation during capture'):
        capture_model(Bags(**options), (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))


@pytest.mark.parametrize('mutation', ['index_dtype', 'offset_dtype', 'rank', 'shape', 'last', 'mode', 'extra'])
@pytest.mark.parametrize('op', ['embedding_bag', 'embedding_bag_grad'])
def test_kernel_contract_rejects_invalid_metadata(op, mutation):
    inputs = [{'shape': [3], 'dtype': 'i64'}, {'shape': [3], 'dtype': 'i64'}, {'shape': [7, 5] if op=='embedding_bag' else [2, 5]}]
    output = {'shape': [2, 5] if op=='embedding_bag' else [7, 5]}
    attrs = {'mode': 'mean', 'include_last_offset': True}
    if mutation == 'index_dtype': inputs[0]['dtype'] = 'f32'
    elif mutation == 'offset_dtype': inputs[1]['dtype'] = 'f32'
    elif mutation == 'rank': inputs[0]['shape'] = [1, 3]
    elif mutation == 'shape': (output if op=='embedding_bag' else inputs[2])['shape'] = [3, 5]
    elif mutation == 'last': attrs['include_last_offset'] = 1
    elif mutation == 'mode': attrs['mode'] = 'max'
    else: attrs['padding_idx'] = 0
    with pytest.raises(ValueError): emit_kernel(op, inputs, output, attrs)


@pytest.mark.parametrize('mode', ['sum', 'mean'])
def test_variable_length_ragged_batches_forward_and_backward(mode):
    torch.manual_seed(11)
    model = Bags(mode=mode, last=True)
    cap_ids = torch.tensor([1, 1, 6, 1, 6])
    cap_off = torch.tensor([0, 0, 2, 2, 5, 5])
    plan = optimize_plan(capture_model(model, (cap_ids, cap_off)), storage_views=True, reuse_storage=False)
    prepare(plan)
    ref = CPUReference(plan, extract_weights(model, plan))

    batches = [
        (torch.tensor([0, 2, 4, 6, 2, 1, 5, 3], dtype=torch.int64), torch.tensor([0, 2, 5, 5, 7, 8])),
        (torch.tensor([3, 5], dtype=torch.int64), torch.tensor([0, 1, 1, 2, 2, 2])),
        (torch.empty(0, dtype=torch.int64), torch.zeros(6, dtype=torch.int64)),
    ]
    for ids, off in batches:
        model.zero_grad(set_to_none=True)
        out = ref.forward((ids, off))[plan['outputs'][0]]
        exp = model(ids, off)
        torch.testing.assert_close(out, exp.detach())
        seed = torch.randn_like(exp)
        exp.backward(seed)
        grads = ref.backward({plan['outputs'][0]: seed})
        torch.testing.assert_close(grads['parameters']['parameter:emb.weight'], model.emb.weight.grad)


def test_runtime_variable_length_ragged_validation():
    from openassembler.modelfront.kernels_ragged import validate_offsets
    from openassembler.modelfront.runtime import Runtime

    class FakeCudaTensor:
        def __init__(self, real):
            self._real = real
            self.is_cuda = True
            self.dtype = real.dtype
            self.ndim = real.ndim
            self.shape = real.shape
            self.device = torch.device('cuda:0')
            self._cont = real.is_contiguous()
            self._ptr = 8

        def is_contiguous(self):
            return self._cont

        def data_ptr(self):
            return self._ptr

    model = Bags(mode='mean', last=True)
    plan = capture_model(model, (torch.tensor([1, 6, 1]), torch.tensor([0, 2, 3])))
    rt = Runtime.__new__(Runtime)
    rt.plan, rt._device = plan, torch.device('cuda:0')

    # Accepts different 1D lengths for ragged indices
    rt._check_layout(FakeCudaTensor(torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)), plan['inputs'][0], 'indices')
    rt._check_layout(FakeCudaTensor(torch.empty(0, dtype=torch.int64)), plan['inputs'][0], 'indices')
    # Rejects 2D or wrong dtype
    with pytest.raises(ValueError, match='contiguous 1D CUDA i64'):
        rt._check_layout(FakeCudaTensor(torch.zeros((1, 3), dtype=torch.int64)), plan['inputs'][0], 'indices')
    with pytest.raises(ValueError, match='contiguous 1D CUDA i64'):
        rt._check_layout(FakeCudaTensor(torch.zeros(4, dtype=torch.float32)), plan['inputs'][0], 'indices')

    # Offsets are validated against runtime indices length (2), not capture length (3)
    with pytest.raises(ValueError, match='within \\[0, 2\\]'):
        validate_offsets(plan, {'indices': torch.tensor([1, 2]), 'offsets': torch.tensor([0, 2, 3])})
    validate_offsets(plan, {'indices': torch.tensor([1, 2, 3, 4, 5]), 'offsets': torch.tensor([0, 2, 5])})


@pytest.mark.parametrize("mode,last", [("sum", False), ("mean", True)])
@pytest.mark.parametrize("tokens", [[], [3, 33, 3, 1, 0] * 8])
def test_tiled_gradient_matches_scalar_in_token_order(mode, last, tokens):
    import struct
    from openassembler.modelfront.kernels_ragged import _tiled_bag_gradient
    from tests.test_model_kernels import run

    # Exercise row/column tails, empty bags and a bag with more than 32 tokens.
    offsets = [0, 0, min(36, len(tokens))]
    if last:
        offsets.append(len(tokens))
    def words(values):
        return list(struct.unpack(f"<{2 * len(values)}f", struct.pack(f"<{len(values)}q", *values)))
    attrs = {"mode": mode, "include_last_offset": last}
    shapes = ((17,), (len(offsets),), (3, 35))  # Runtime token count differs from capture.
    specs = [dict(shape=shape, dtype=dtype) for shape, dtype in zip(shapes, ("i64", "i64", "f32"))]
    out = (34, 35)
    data = [words(tokens), words(offsets), [((i * 17) % 13 - 5) * .1 for i in range(105)]]
    scalar = emit_kernel("embedding_bag_grad", specs, {"shape": out}, attrs)
    tiled = _tiled_bag_gradient(shapes, out, attrs)
    assert run(tiled, data) == run(scalar, data)


def test_large_capture_selects_tiled_gradient_with_dynamic_count_abi():
    attrs = {"mode": "mean", "include_last_offset": True}
    inputs = [{"shape": [4000], "dtype": "i64"}, {"shape": [257], "dtype": "i64"},
              {"shape": [256, 80], "dtype": "f32"}]
    kernel = emit_kernel("embedding_bag_grad", inputs, {"shape": [16384, 80]}, attrs)
    assert kernel.threads == 32
    assert kernel.grid == (1536, 1, 1)
    assert ".param .u32 tokens" in kernel.ptx


@pytest.mark.parametrize("last", [False, True])
def test_cli_examples_follow_embedding_bag_offset_contract(last):
    from openassembler.modelfront.kernels_ragged import validate_offsets
    from openassembler.modelfront.worker import _examples

    model = Bags(last=last)
    offsets = torch.tensor([0, 1, 8] if last else [0, 1])
    tokens = torch.zeros(8, dtype=torch.int64)
    plan = capture_model(model, (tokens, offsets))
    config = {"input_shapes": [[8], list(offsets.shape)], "input_dtypes": ["i64", "i64"],
              "input_ranges": [[0, 10], [0, 1]], "seed": 7}
    for iteration in range(3):
        ids, offsets = _examples(config, iteration, plan=plan)
        assert int(ids.max()) < model.emb.num_embeddings
        assert int(offsets[0]) == 0
        if last:
            assert int(offsets[-1]) == ids.numel()
        validate_offsets(plan, {"indices": ids, "offsets": offsets})
        assert torch.isfinite(model(ids, offsets)).all()
