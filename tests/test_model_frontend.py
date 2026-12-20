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
        ({"ranked_ids": [0]}, None),
        ({"ranked_ids": [0], "entrypoint": "../Outside.py"}, "invalid Nemotron ranking"),
        ({"ranked_ids": [0], "factory": "missing"}, "invalid Nemotron ranking"),
        ({"ranked_ids": [0], "build_backend": "ssh"}, "invalid Nemotron ranking"),
        ({"ranked_ids": [0], "input_shapes": [[5, 0]]}, "invalid Nemotron ranking"),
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
            proposal = suggestion
            return json.dumps({'choices': [{'message': {'content': json.dumps(proposal)}}]}).encode()

    def respond(request, timeout):
        assert request.full_url == discovery_assistant.ENDPOINT
        evidence = json.loads(json.loads(request.data)['messages'][1]['content'])
        assert 'python_excerpts' not in evidence and 'symbols' not in evidence
        assert evidence['choices'][0]['dtypes'] == ['bool']
        assert evidence['choices'][0]['shapes'] == [[5, 8]]
        assert b'not-in-request' not in request.data and b'recorded_inference' not in request.data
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


def test_ollama_request_bypasses_system_proxy(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from openassembler.modelfront import discovery_assistant

    class OllamaHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            response = json.dumps({'received': payload}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('no_proxy', '')
    with HTTPServer(('127.0.0.1', 0), OllamaHandler) as server:
        server.timeout = 3
        endpoint = f'http://127.0.0.1:{server.server_port}/api/chat'
        monkeypatch.setattr(discovery_assistant, 'OLLAMA_ENDPOINT', endpoint)
        with ThreadPoolExecutor(max_workers=1) as pool:
            served = pool.submit(server.handle_request)
            assert discovery_assistant._send(endpoint, {'model': 'local'}) == {'received': {'model': 'local'}}
            served.result(timeout=3)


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


@pytest.mark.parametrize('mode', ['rich', 'plain', 'quiet'])
def test_compile_dry_run_progress_modes(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('TERM', 'xterm-256color')
    root = repository(tmp_path)
    assert main(['compile', str(root), '--dry-run', '--progress', mode]) == 0
    captured = capsys.readouterr()
    assert 'OA GPU code only' in captured.out
    assert 'nothing was run' in captured.out
    assert '▄' not in captured.out + captured.err
    assert not (root / 'output').exists()
    if mode == 'quiet':
        assert captured.err == ''
    elif mode == 'plain':
        assert '\033' not in captured.err
        assert '\r' not in captured.err
        assert '[✓]' in captured.err
        assert 'Validating shapes' in captured.err
    else:
        assert '╭─' in captured.err and '╰' in captured.err
        assert '✓' in captured.err
        assert '\033[?25h' in captured.err


@pytest.mark.parametrize('case_name', ['02_cnn_image_classifier', '05_layers_and_masks'])
@pytest.mark.parametrize('assist_mode', ['local', 'hybrid'])
def test_compile_discovery_assistant_local_and_hybrid_on_testcases(
    tmp_path, monkeypatch, capsys, case_name, assist_mode
):
    import base64
    import shutil
    from openassembler.modelfront import frontend, runtime
    from openassembler.torchfront.archive import pack

    pytest.importorskip('torch')
    monkeypatch.delenv('NVIDIA_API_KEY', raising=False)
    monkeypatch.setenv('OPENASSEMBLER_ENV_FILE', '')
    monkeypatch.setenv('OPENASSEMBLER_DISCOVERY_CACHE', '0')

    src_case = Path(__file__).resolve().parent.parent / 'testcases' / case_name
    dst = tmp_path / case_name
    shutil.copytree(src_case, dst)
    (dst / 'openassembler.toml').unlink()

    # 1. Dry run stays read-only and resolves offline without NVIDIA_API_KEY
    assert main([
        'compile', str(dst), '--discovery-assistant', assist_mode, '--dry-run', '--progress', 'plain'
    ]) == 0
    captured = capsys.readouterr()
    assert 'native model:' in captured.out
    assert 'auto-discovered' in captured.out
    assert 'nothing was run' in captured.out
    assert '▄' not in captured.out + captured.err
    assert '\033' not in captured.err
    assert not (dst / 'output').exists()

    # 2. Full compile path with stubbed worker publishes inferred contract & provenance
    seen = []

    def fake_request(body, config):
        seen.append((body, config))
        metadata = {k: body[k] for k in ('source_root', 'source_digest', 'config')}
        metadata.update(schema=1, backend='openassembler')
        files = {
            'plan.json': b'{}',
            'native-ledger.json': b'{}',
            'model.json': json.dumps(metadata).encode(),
        }
        return {'report': {'passed': True}, 'artifacts': base64.b64encode(pack(files)).decode()}

    monkeypatch.setattr(frontend, '_request', fake_request)
    monkeypatch.setattr(runtime, 'validate_bundle', lambda p: None)
    assert main([
        'compile', str(dst), '--discovery-assistant', assist_mode, '--backend', 'local', '--progress', 'quiet'
    ]) == 0
    captured_full = capsys.readouterr()
    assert captured_full.err == ''
    assert len(seen) == 1
    cfg = seen[0][1]
    if case_name == '05_layers_and_masks':
        assert cfg['input_dtypes'] == ['f32', 'bool']
    assert (dst / 'output' / 'inferred-openassembler.toml').is_file()
    disc_json = json.loads((dst / 'output' / 'model-discovery.json').read_text())
    assert disc_json['ready'] is True
    assert disc_json['assistance']['provider'] == 'local_ml'


def test_compile_custom_ops_detail_shown_in_validate_stage(tmp_path, monkeypatch, capsys):
    import shutil

    pytest.importorskip('torch')
    monkeypatch.delenv('NVIDIA_API_KEY', raising=False)
    monkeypatch.setenv('OPENASSEMBLER_ENV_FILE', '')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.setenv('OPENASSEMBLER_DISCOVERY_CACHE', '0')

    src_case = Path(__file__).resolve().parent.parent / 'testcases' / '04_custom_kernels_in_model'
    dst = tmp_path / '04_custom_kernels_in_model'
    shutil.copytree(src_case, dst)
    (dst / 'openassembler.toml').unlink()

    assert main([
        'compile', str(dst), '--discovery-assistant', 'local',
        '--backend', 'modal', '--dry-run', '--progress', 'plain',
    ]) == 0
    plain_cap = capsys.readouterr()
    assert 'custom_ops=swiglu' in plain_cap.err
    assert '▄' not in plain_cap.out + plain_cap.err
    assert '\033' not in plain_cap.err

    assert main([
        'compile', str(dst), '--discovery-assistant', 'local',
        '--backend', 'modal', '--dry-run', '--progress', 'rich',
    ]) == 0
    rich_cap = capsys.readouterr()
    assert 'custom_ops=swiglu' in rich_cap.err
    assert '▄' not in rich_cap.out + rich_cap.err
    assert '\033[?25h' in rich_cap.err


def test_request_live_streams_worker_stages_and_preserves_failure_diagnostics(tmp_path, monkeypatch, capsys):
    import io
    import subprocess
    from openassembler.modelfront import frontend
    from openassembler.ui.progress import StageTracker

    # Unknown discovery assistant is rejected clearly
    with pytest.raises(ModelError, match='discovery assistant must be one of'):
        frontend._load_config(tmp_path, discovery_assistant='unknown_provider')

    # compile_stage delegates to active tracker and falls back to stderr when inactive
    buf = io.StringIO()
    with StageTracker(mode='plain', stream=buf) as tr:
        with frontend._use_tracker(tr):
            frontend.compile_stage('Scanning the repository to select a compiler frontend')
    assert '[✓] Scanning repository' in buf.getvalue()
    frontend.compile_stage('fallback stage message')
    assert '[openassembler] fallback stage message' in capsys.readouterr().err

    # Live Popen streaming of @@OA_STAGE@@ lines into StageTracker
    stage_lines = [
        '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking sources","state":"running"}\n',
        '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking sources","state":"done","detail":"2 file(s)","ms":12.0}\n',
        'worker info log line\n',
        '@@OA_STAGE@@ {"id":"codegen","label":"Assembling SM80 kernels","state":"running"}\n',
        '@@OA_STAGE@@ {"id":"codegen","label":"Assembling SM80 kernels","state":"done","detail":"4 kernel(s)","ms":45.0}\n',
    ]

    class FakePopen:
        def __init__(self, cmd, *, returncode=0, lines=(), write_result=True):
            self.stdout = io.StringIO(''.join(lines))
            self._rc = returncode
            res_idx = cmd.index('--result') + 1
            if write_result:
                Path(cmd[res_idx]).write_text(json.dumps({'passed': True, 'ok': True}))

        def wait(self, timeout=None):
            return self._rc

        def poll(self):
            return self._rc

        def kill(self):
            pass

    monkeypatch.setattr(
        subprocess,
        'Popen',
        lambda cmd, **kw: FakePopen(cmd, returncode=0, lines=stage_lines, write_result=True),
    )
    stream_buf = io.StringIO()
    with StageTracker(mode='plain', stream=stream_buf) as tracker:
        res = frontend._request(
            {'action': 'compile', 'progress': True},
            {'build_backend': 'local', 'budget': 60},
            tracker=tracker,
        )
    assert res == {'passed': True, 'ok': True}
    rendered = stream_buf.getvalue()
    assert '[✓] Unpacking sources' in rendered
    assert '[✓] Assembling SM80 kernels' in rendered
    assert '▄' not in rendered
    assert tracker._by_id['worker'].state == 'done'
    assert tracker._by_id['codegen'].state == 'done'

    # Nonzero exit without result.json retains non-stage diagnostic output
    fail_lines = [
        '@@OA_STAGE@@ {"id":"capture","label":"Capturing FX graph","state":"running"}\n',
        'RuntimeError: worker crash diagnostic detail\n',
    ]
    monkeypatch.setattr(
        subprocess,
        'Popen',
        lambda cmd, **kw: FakePopen(cmd, returncode=1, lines=fail_lines, write_result=False),
    )
    fail_buf = io.StringIO()
    with pytest.raises(ModelError, match='worker crash diagnostic detail'):
        with StageTracker(mode='plain', stream=fail_buf) as tracker:
            frontend._request(
                {'action': 'compile', 'progress': True},
                {'build_backend': 'local', 'budget': 60},
                tracker=tracker,
            )


def test_compile_reuses_external_model_config_without_discovery(tmp_path, monkeypatch):
    from openassembler.modelfront import discovery_assistant, frontend

    source = tmp_path / "repo"
    source.mkdir()
    (source / "network.py").write_text(
        "import torch\nclass Net(torch.nn.Module):\n"
        "    def __init__(self, width):\n        super().__init__()\n"
        "        self.proj = torch.nn.Linear(width, 2)\n"
        "    def forward(self, x): return self.proj(x)\n"
    )
    contract = tmp_path / "verified.toml"
    contract.write_text(
        '[model]\nentrypoint="network.py"\nfactory="Net"\ninput_shapes=[[3,5]]\nfactory_args=[5]\n'
    )
    contacted = []
    monkeypatch.setattr(discovery_assistant, 'assist', lambda *a, **k: pytest.fail("ran discovery"))

    def capture(request, config):
        contacted.append("worker")
        assert config["input_shapes"] == [[3, 5]] and config["factory_args"] == [5]
        from zipfile import ZipFile
        from io import BytesIO
        import base64

        with ZipFile(BytesIO(base64.b64decode(request["source"]))) as blob:
            assert blob.namelist() == ["network.py"]
        raise ModelError("test intercepted worker request")

    monkeypatch.setattr(frontend, "_request", capture)
    assert main(["compile", str(source), "--model-config", str(contract),
                 "--out-dir", str(tmp_path / "output"), "--discovery-assistant", "nemotron",
                 "--progress", "quiet"]) == 1
    assert contacted == ["worker"]
    assert sorted(p.name for p in source.iterdir()) == ["network.py"]


def test_explicit_model_config_has_no_missing_file_fallback(tmp_path):
    root = repository(tmp_path)
    with pytest.raises(ModelError, match="--model-config requires an existing TOML file"):
        load_config(root, model_config=tmp_path / "absent.toml")
