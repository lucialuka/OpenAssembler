"""Identical native model worker for Modal and the local/SSH entrypoint."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import modal

app = modal.App('openassembler-native-model')
image = modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.12').pip_install(
    'torch==2.7.1', index_url='https://download.pytorch.org/whl/cu128').pip_install('numpy', 'einops')
# Packages the model imports (openassembler.modelfront.requirements), passed by the client.
_extra = [x for x in __import__('os').environ.get('OA_MODEL_PIP', '').split('\n') if x.strip()]
if _extra:
    image = image.pip_install(*_extra)


@app.function(image=image, gpu='A100-40GB', timeout=1860, max_containers=1)
def process(request_text: str, compiler: dict[str, bytes], chunk_bytes: int):
    import os
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory(prefix='oa-native-model-') as d:
        root = Path(d)
        for name, data in compiler.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (root / 'env/cuda.sh').chmod(0o700)
        req, res = root / 'request.json', root / 'result.json'
        req.write_text(request_text)
        artifact_path = root / 'artifacts.zip'
        subprocess.run([sys.executable, '-m', 'openassembler.modelfront.worker',
                        '--request', str(req), '--result', str(res), '--artifact-output', str(artifact_path)],
                       cwd=d, env=dict(os.environ, PYTHONPATH=d), check=True)
        response = res.read_text()
        yield response
        if "artifact_transfer" in json.loads(response):
            with artifact_path.open("rb") as stream:
                while chunk := stream.read(chunk_bytes):
                    yield chunk


@app.local_entrypoint()
def main(request: str, result: str, gpu: str = 'A100-40GB', budget: float = 900):
    from openassembler.modelfront.artifact_archive import TRANSFER_CHUNK_BYTES, TRANSFER_PROGRESS_BYTES, receive_artifacts
    from openassembler.transport import runtime_files
    from openassembler.ui.progress import emit_worker_stage

    result_path = Path(result)
    chunks = process.with_options(gpu=gpu, timeout=math.ceil(budget) + 60).remote_gen(
        Path(request).read_text(), runtime_files(native=True), TRANSFER_CHUNK_BYTES)
    info_text = next(chunks)
    info = json.loads(info_text)
    if transfer := info.get('artifact_transfer'):
        start = time.monotonic()
        label = 'Transferring native model artifacts'
        emit_worker_stage('transfer', label, 'running', detail=f"{transfer['bytes'] / 2**20:.1f} MiB")
        transferred = 0

        def progress(received, total):
            nonlocal transferred
            if received - transferred >= TRANSFER_PROGRESS_BYTES:
                transferred = received
                emit_worker_stage('transfer', label, 'running',
                                  detail=f'{received / 2**20:.0f} / {total / 2**20:.0f} MiB')

        receive_artifacts(chunks, result_path.with_name('artifacts.zip'), transfer, progress=progress)
        emit_worker_stage('transfer', label, 'done', ms=(time.monotonic()-start)*1000)
    else:
        # Exhaust the remote generator before acknowledging a successful run.
        if next(chunks, None) is not None:
            raise ValueError('unexpected native artifact transfer')
    result_path.write_text(info_text)
