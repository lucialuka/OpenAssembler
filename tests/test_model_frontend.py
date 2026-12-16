"""Native model repository routing and transport ownership."""
import json
from pathlib import Path

import pytest

from openassembler.cli import main
from openassembler.modelfront.frontend import ModelError, load_config, resolve_model_output
from openassembler.repository import select_frontend


@pytest.mark.parametrize(
    'suggestion, error',
    [
        ({'input_dtypes': ['bool']}, None),
        ({'entrypoint': '../Outside.py'}, 'outside the inspected Python files'),
        ({'factory': 'missing'}, 'factory is missing'),
        ({'build_backend': 'ssh'}, 'unsupported fields'),
        ({'input_shapes': [[5, 0]]}, 'positive integer shapes'),
    ],
)
def test_nemotron_assists_incomplete_discovery(tmp_path, monkeypatch, suggestion, error):
    from openassembler.modelfront import discovery_assistant, frontend

    (tmp_path / 'model.py').write_text(
        'import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x\n'
        '\ndef recorded_inference():\n    batch = torch.zeros((5, 8), dtype=torch.bool)\n    return invoke(Model, batch)\n'
        '\ndef invoke(factory, values):\n    return factory()(values)\n'
    )
    (tmp_path / '.env').write_text('SECRET=not-in-request\n')
    (tmp_path / 'dataset.csv').write_text('private,data\n')
    with pytest.raises(ModelError, match='cannot infer'):
        load_config(tmp_path)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, limit):
            proposal = {'entrypoint': 'model.py', 'factory': 'Model', 'input_shapes': [[5, 8]], **suggestion}
            return json.dumps({'choices': [{'message': {'content': json.dumps(proposal)}}]}).encode()

    def respond(request, timeout):
        assert request.full_url == discovery_assistant.ENDPOINT
        evidence = json.loads(json.loads(request.data)['messages'][1]['content'])
        assert set(evidence['python_excerpts']) == {'model.py'}
        return Response()

    monkeypatch.setenv('NVIDIA_API_KEY', 'test-key')
    monkeypatch.setattr(discovery_assistant, 'urlopen', respond)
    if error:
        with pytest.raises(ModelError, match=error):
            frontend._load_config(tmp_path, discovery_assistant='nemotron')
    else:
        stages = []
        config, report = frontend._load_config(tmp_path, discovery_assistant='nemotron', progress=stages.append)
        assert config['input_shapes'] == [[5, 8]] and config['input_dtypes'] == ['bool']
        assert report['assistance']['provider'] == 'nvidia'
        assert stages[1].startswith('Connecting to NVIDIA Nemotron')
        assert stages[-1].startswith('Validating input shapes')
        with pytest.raises(ModelError, match='cannot infer'):
            frontend.compile_model_repository(tmp_path, tmp_path / 'out', dry_run=True,
                                              discovery_assistant='nemotron')


def test_ollama_assisted_discovery_repairs_a_conflicting_proposal(tmp_path, monkeypatch):
    from openassembler.modelfront import discovery_assistant, frontend

    (tmp_path / 'model.py').write_text(
        'import torch\nclass Model(torch.nn.Module):\n'
        '    def __init__(self, width):\n        super().__init__()\n        self.fc = torch.nn.Linear(width, 2)\n'
        '    def forward(self, x):\n        return self.fc(x)\n'
        + '# Irrelevant details that span the head excerpt.\n' * 200
        + 'def deployment():\n    sizes = (13,)\n    batch = torch.ones(7, 13)\n    return invoke(Model, sizes, batch)\n'
        '\ndef invoke(factory, sizes, batch):\n    return factory(*sizes)(batch)\n'
    )
    (tmp_path / '.env').write_text('API_KEY=not-for-discovery')
    evidence_seen = []

    def respond(endpoint, payload, *, headers=None):
        assert endpoint == discovery_assistant.OLLAMA_ENDPOINT
        assert headers is None and payload['format'] == discovery_assistant._SCHEMA
        evidence = json.loads(payload['messages'][1]['content'])
        assert len(payload['messages'][1]['content']) <= 6400
        assert set(evidence['python_excerpts']) == {'model.py'}
        excerpt = evidence['python_excerpts']['model.py']
        assert 'return invoke(Model, sizes, batch)' in excerpt
        assert excerpt.count('Irrelevant details') < 15
        evidence_seen.append(evidence)
        observed = next(item for item in evidence['tensor_evidence'] if item['name'] == 'batch')
        proposal = {'entrypoint': 'model.py', 'factory': 'Model', 'input_refs': [observed['id']]}
        if len(evidence_seen) == 2:
            assert 'signature' in evidence['local_validation']
            proposal['factory_args'] = [13]
        return {'message': {'content': json.dumps(proposal)}, 'prompt_eval_count': 240, 'eval_count': 35}

    monkeypatch.setattr(discovery_assistant, '_send', respond)
    stages = []
    config, report = frontend._load_config(tmp_path, discovery_assistant='ollama', progress=stages.append)
    assert (config['factory_args'], config['input_shapes']) == ([13], [[7, 13]])
    attempts = report['assistance']['attempts']
    assert [attempt['result'] for attempt in attempts] == ['constructor_signature', 'accepted']
    assert attempts[-1]['prompt_tokens'] == 240
    assert any(stage.startswith('Retrying Ollama') for stage in stages)


@pytest.mark.parametrize('source', [
    'class Model(torch.nn.Module):\n    def forward(self, x): return x.relu()\n',
    'class Model(torch.nn.Module):\n    def forward(self, x): return x.relu()\n'
    'class Other(torch.nn.Module):\n    def forward(self, x): return x.square()\n'
    'small = Model()\nlarge = Other()\n'
    'small(torch.ones(2, 6))\nlarge(torch.ones(3, 7))\n',
])
def test_ollama_discovery_keeps_local_abstentions(tmp_path, monkeypatch, source):
    from openassembler.modelfront import discovery_assistant, frontend

    (tmp_path / 'model.py').write_text('import torch\n' + source)
    monkeypatch.setattr(discovery_assistant, '_send', lambda *a, **k: pytest.fail('unexpected network call'))
    with pytest.raises(ModelError, match='did not establish a unique model contract'):
        frontend._load_config(tmp_path, discovery_assistant='ollama')


def repository(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'model.py').write_text('def create_model(): pass\n')
    (root / 'openassembler.toml').write_text('[model]\nentrypoint="model.py"\ninput_shapes=[[17,8]]\n')
    return root


def test_configured_model_auto_routes_to_oa_without_torch_import(tmp_path):
    root = repository(tmp_path)
    assert select_frontend(root, root / 'output', 'auto')[0] == 'model'
    assert select_frontend(root, root / 'output', 'torch')[0] == 'model'
    assert select_frontend(root, root / 'output', 'native')[0] == 'native'
    assert load_config(root)['math'] == 'fp32'


@pytest.mark.parametrize('backend', ['modal', 'training-a100', 'local'])
def test_model_dry_run_is_read_only_and_native_on_each_transport(tmp_path, capsys, backend):
    root = repository(tmp_path)
    assert main(['cnr', str(root), '--backend', backend, '--verify', '--dry-run']) == 0
    output = capsys.readouterr().out
    assert 'OA GPU code only' in output and 'nothing was run' in output
    assert not (root / 'output').exists()


@pytest.mark.parametrize('frontend', ['triton', 'inductor'])
def test_vendor_frontends_reject_before_any_work(tmp_path, frontend, capsys):
    root = repository(tmp_path)
    assert main(['compile', str(root), '--frontend', frontend]) == 1
    assert 'disabled' in capsys.readouterr().err
    assert not (root / 'output').exists()


def test_legacy_torch_application_cannot_reach_inductor(tmp_path, monkeypatch, capsys):
    root = repository(tmp_path)
    (root / 'openassembler.toml').write_text('[application]\nfrontend="torch"\nentrypoint="model.py"\n')
    import openassembler.torchfront.frontend as old
    monkeypatch.setattr(old, 'compile_application', lambda *a, **k: pytest.fail('vendor compiler invoked'))
    assert main(['compile', str(root), '--frontend', 'torch', '--backend', 'modal']) == 1
    assert 'legacy Inductor' in capsys.readouterr().err


def test_vendor_kernel_fallback_rejects(tmp_path, capsys):
    source = tmp_path / 'kernel.ptx'
    source.write_text('.version 8.7\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n')
    assert main(['compile', str(source), '--fallback', 'ptxas', '--dry-run']) == 1
    assert 'fallback is disabled' in capsys.readouterr().err


def test_model_config_rejects_precision_and_path_escape(tmp_path):
    root = repository(tmp_path)
    (root / 'openassembler.toml').write_text('[model]\nentrypoint="../private.py"\ninput_shapes=[[17,8]]\n')
    with pytest.raises(ModelError, match='inside the repository'):
        load_config(root)
    (root / 'openassembler.toml').write_text('[model]\nentrypoint="model.py"\ninput_shapes=[[17,8]]\nmath="fp16"\n')
    with pytest.raises(ModelError, match='fp32'):
        load_config(root)


def test_model_output_does_not_select_another_repository(tmp_path):
    source = repository(tmp_path)
    out = source / 'output'
    out.mkdir()
    (out / 'model.json').write_text(json.dumps({'source_root': '/another/repository'}))
    with pytest.raises(ModelError, match='another source'):
        resolve_model_output(source)


def test_remote_compiler_bundle_contains_native_dispatch_tables():
    from openassembler.transport import runtime_files
    files = runtime_files(native=True)
    assert 'openassembler/kernels/sm80_gemm_dispatch.json' in files
    assert 'openassembler/kernels/sm80_rowwise_dispatch.json' in files
    assert 'openassembler/backend/ptxas_fragments.json' in files


@pytest.mark.parametrize('value', ['true', '1'])
def test_storage_reuse_is_an_explicit_boolean_model_contract(tmp_path, value):
    root = repository(tmp_path)
    assert load_config(root)['reuse_storage'] is False
    path = root / 'openassembler.toml'
    path.write_text(path.read_text() + 'reuse_storage=' + value + chr(10))
    if value == 'true':
        assert load_config(root)['reuse_storage'] is True
    else:
        with pytest.raises(ModelError, match='reuse_storage'):
            load_config(root)


@pytest.mark.parametrize('settings,valid', [
    ('mode="training"\nexecution="cuda_graph"\nsass_listings=false\n', True),
    ('execution="inductor"\n', False), ('execution="cuda_graph"\n', False),
    ('sass_listings=1\n', False)])
def test_model_replay_and_listing_policies_are_explicit(tmp_path, settings, valid):
    root = repository(tmp_path)
    path = root/'openassembler.toml'
    path.write_text(path.read_text()+settings)
    if valid:
        config = load_config(root)
        assert config['execution'] == 'cuda_graph' and config['sass_listings'] is False
    else:
        with pytest.raises(ModelError):
            load_config(root)


@pytest.mark.parametrize('action', ['compile', 'run'])
def test_ssh_transports_frozen_recipe_contracts_for_both_actions(tmp_path, monkeypatch, action):
    import io
    import zipfile
    from openassembler.modelfront import frontend
    sent = []

    def remote(host, req, res, raw, module, budget):
        assert host == 'a100-test'
        assert module == 'openassembler.modelfront.worker'
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            sent.extend(archive.namelist())
        res.write_text(json.dumps({'passed': True}))

    monkeypatch.setattr(frontend, 'ssh_request', remote)
    result = frontend._request({'action': action},
                               {'build_backend': 'ssh', 'build_host': 'a100-test', 'budget': 900})
    assert result['passed'] is True
    assert 'openassembler/kernels/sm80_gemm_dispatch.json' in sent
    assert 'openassembler/backend/ptxas_fragments.json' in sent


def test_deployment_archive_excludes_reference_and_untracked_modules(tmp_path, monkeypatch):
    from openassembler.modelfront.frontend import deployment_files, export_model
    from openassembler.modelfront import runtime
    from openassembler.torchfront.archive import unpack
    ledger = {'cubin': 'native/cubin/owned.cubin', 'tensor_kernels': {
        'tensor': {'module': 'native_tensor/tensor/native.cubin'}}}
    plan = {'parameters': [{'name': 'w'}]}
    monkeypatch.setattr(runtime, 'validate_bundle', lambda root: (plan, ledger, b'oa'))
    files = {'plan.json': '{}', 'native-ledger.json': '{}', 'model.json': '{}',
             'weights.json': json.dumps({'w': {'path': 'weights/w.bin'}}),
             'weights/w.bin': 'data', 'native/cubin/owned.cubin': 'oa',
             'native_tensor/tensor/native.cubin': 'oa-tensor',
             'model-source.zip': 'cpu-source', 'native/cubin/untracked.cubin': 'vendor',
             'native_tensor/tensor/reference.cubin': 'vendor-reference',
             'native/.build/reference/owned.cubin': 'vendor-reference', 'source.ptx': 'ptx'}
    for name, value in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    deployed = deployment_files(tmp_path)
    assert not any('reference' in name or 'untracked' in name or name.endswith('.ptx') for name in deployed)
    assert 'model-source.zip' not in deployed
    assert deployment_files(tmp_path, verification=True)['model-source.zip'] == b'cpu-source'
    destination = export_model(tmp_path, tmp_path / 'deployment.zip')
    unpack(destination.read_bytes(), tmp_path / 'unpacked')
    assert json.loads((tmp_path / 'unpacked/model-artifacts.json').read_text())['schema'] == 1


def test_model_cli_no_sass_preserves_native_dispatch(tmp_path, monkeypatch):
    import openassembler.modelfront.frontend as frontend
    root = repository(tmp_path)
    calls = []
    monkeypatch.setattr(frontend, 'compile_model_repository', lambda *args, **opts: calls.append(opts) or 0)
    assert main(['compile', str(root), '--no-sass', '--backend', 'modal']) == 0
    assert calls[0]['no_sass'] is True


def test_example_batches_discover_inputs_and_stay_out_of_model_source(tmp_path, monkeypatch):
    import base64
    import io
    import zipfile
    from openassembler.modelfront import frontend
    from openassembler.modelfront.example_batches import load_batches

    np = pytest.importorskip('numpy')
    root = tmp_path / 'repo'
    root.mkdir()
    (root / 'model.py').write_text(
        'import torch\nclass Model(torch.nn.Module):\n'
        '    def forward(self, tokens, mask):\n        return tokens.masked_fill(mask, 0)\n')
    example = root / 'example.npz'
    tokens = np.array([[3, 7, 5]], dtype=np.int64)
    np.savez(example, input_0=tokens, input_1=tokens == 3)

    def capture(request, config):
        assert config['input_shapes'] == [[1, 3], [1, 3]]
        assert config['input_dtypes'] == ['i64', 'bool']
        batches = load_batches([base64.b64decode(raw) for raw in request['example_batches']])
        np.testing.assert_array_equal(batches[0].inputs[0], tokens)
        np.testing.assert_array_equal(batches[0].inputs[1], tokens == 3)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(request['source']))) as source:
            assert source.namelist() == ['model.py']
        raise ModelError('test intercepted worker request')

    monkeypatch.setattr(frontend, '_request', capture)
    assert main(['compile', str(root), '--example-batch', str(example), '--dry-run']) == 0
    assert not (root / 'output').exists()
    assert main(['compile', str(root), '--example-batch', str(example)]) == 1
    assert not (root / 'output' / 'model.json').exists()


def test_discovery_uses_signed_example_index_ranges(tmp_path):
    (tmp_path / 'model.py').write_text(
        'import torch\nclass Model(torch.nn.Module):\n'
        '    def forward(self, features, positions):\n        return features[:, positions]\n'
        'example_inputs = (torch.randn(2, 17, 4), torch.randint(-17, 17, (9,)))\n'
    )
    config = load_config(tmp_path)
    assert config['input_shapes'] == [[2, 17, 4], [9]]
    assert config['input_dtypes'] == ['f32', 'i64']
    assert config['input_ranges'][1] == [-17, 17]


@pytest.mark.parametrize('invalid', ['missing input', 'object', 'different shape'])
def test_example_batch_rejects_malformed_or_inconsistent_arrays(invalid):
    import io
    from openassembler.modelfront.example_batches import load_batches

    np = pytest.importorskip('numpy')

    def archive(**arrays):
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        return stream.getvalue()

    valid = archive(input_0=np.ones((2, 3), dtype=np.float32))
    bad = {
        'missing input': archive(input_1=np.ones(2, dtype=np.float32)),
        'object': archive(input_0=np.array(['unsafe-to-unpickle'], dtype=object)),
        'different shape': archive(input_0=np.ones((3, 2), dtype=np.float32)),
    }
    with pytest.raises(ValueError, match='example batch 2'):
        load_batches([valid, bad[invalid]])
