"""Optional assisted discovery facade (delegating to ``discovery_harness``).

Preserves the historical ``discovery_assistant`` public symbols (``ENDPOINT``,
``DEFAULT_MODEL``, ``AssistError``, ``urlopen``, ``_call``, ``_evidence_paths``,
``assist``) for backwards compatibility while routing through the 3-gate
compiler-grounded CEGIS harness (``local``, ``nemotron``, ``hybrid``).
"""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .discovery_harness import (
    ALLOWED_CONTRACT_FIELDS as _FIELDS,
    ASSIST_MODES,
    _HARNESS_INSTRUCTIONS as _INSTRUCTIONS,
    discover_with_harness,
    extract_json_payload,
)

ENDPOINT = 'https://integrate.api.nvidia.com/v1/chat/completions'
DEFAULT_MODEL = 'nvidia/nemotron-3.5-lightning-30b-a3b'


class AssistError(ValueError):
    pass


def _call(key, model, evidence):
    endpoint = os.environ.get('OPENASSEMBLER_NEMOTRON_ENDPOINT', ENDPOINT)
    payload = {'model': model, 'messages': [
        {'role': 'system', 'content': _INSTRUCTIONS},
        {'role': 'user', 'content': json.dumps(evidence)},
    ], 'max_tokens': 1536, 'temperature': 0, 'stream': False}
    request = Request(endpoint, json.dumps(payload).encode(), method='POST',
                      headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json',
                               'Accept': 'application/json'})
    try:
        with urlopen(request, timeout=45) as response:
            envelope = json.loads(response.read(256 * 1024))
        return extract_json_payload(envelope['choices'][0]['message']['content'])
    except HTTPError as exc:
        raise AssistError(f'NVIDIA API returned HTTP {exc.code}') from None
    except (URLError, TimeoutError, OSError):
        raise AssistError('could not reach the NVIDIA API within the request timeout') from None
    except (KeyError, IndexError, ValueError, TypeError, RecursionError):
        raise AssistError('NVIDIA API did not return a valid JSON model contract') from None


def _evidence_paths(root, files, report, entry):
    sources = {p.relative_to(root).as_posix(): p for p in files if p.suffix == '.py'}
    candidates = report.get('candidates', []) if isinstance(report, dict) else []
    preferred = [entry, *(item['entrypoint'] for item in candidates if isinstance(item, dict) and 'entrypoint' in item)]
    remaining = sorted(sources, key=lambda name: (
        sources[name].stem not in {'main', 'model', 'models', 'network', 'train', 'training'}, name))
    chosen = [name for name in dict.fromkeys([*preferred, *remaining]) if name in sources]
    return sources, chosen[:8]


def assist(
    root,
    files,
    report,
    *,
    entrypoint=None,
    input_shapes=None,
    progress=None,
    provider='nemotron',
    max_rounds=3,
    use_local_preflight=True,
    use_cache=True,
    call_fn=None,
):
    return discover_with_harness(
        root,
        files,
        report,
        provider=provider,
        entrypoint=entrypoint,
        input_shapes=input_shapes,
        progress=progress,
        max_rounds=max_rounds,
        use_local_preflight=use_local_preflight,
        use_cache=use_cache,
        call_fn=call_fn,
    )
