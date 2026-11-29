"""Retain whole-stack performance envelopes without rewriting earlier studies."""
from hashlib import sha256
import json
from pathlib import Path
import shutil


def main():
    here = Path(__file__).resolve().parent
    evidence = here/'evidence'
    records = []
    for run in sorted((here/'runs').iterdir()):
        if not run.name.startswith(('cnn-', 'matrix-')) or not (run/'result.json').is_file():
            continue
        target = evidence/(run.name+'.json')
        shutil.copyfile(run/'result.json', target)
        result = json.loads(target.read_text())
        archive = run/'artifacts.zip'
        records.append({'result': str(target.relative_to(here)), 'sha256': sha256(target.read_bytes()).hexdigest(),
                        'passed': result['result']['passed'], 'returncode': result['returncode'],
                        'archive': {'path': str(archive.relative_to(here)), 'sha256': sha256(archive.read_bytes()).hexdigest(),
                                    'bytes': archive.stat().st_size}})
    for name in ('whole-stack-improvements-suite.log', 'cnn-matrix-focused.log', 'whole-stack-docs-check.log'):
        source = Path('output/kernel-research')/name
        if source.is_file():
            target = evidence/name
            shutil.copyfile(source, target)
            records.append({'result': str(target.relative_to(here)), 'sha256': sha256(target.read_bytes()).hexdigest()})
    for name in ('whole-stack-perf-audit-20261128.json', 'whole-stack-perf-validation-20261128.json'):
        path = evidence/name
        if path.is_file():records.append({'result': str(path.relative_to(here)), 'sha256': sha256(path.read_bytes()).hexdigest()})
    manifest = here/'whole_stack_source/manifest.json'
    records.append({'result': str(manifest.relative_to(here)), 'sha256': sha256(manifest.read_bytes()).hexdigest()})
    output = evidence/'whole-stack-perf-20261128.json'
    output.write_text(json.dumps({'schema': 1, 'records': records,
                                  'scope': 'All CNN/matrix envelopes, including preliminary timings. Authoritative runs are selected in RESULTS.md. Raw archives remain under ignored runs.'}, indent=2)+'\n')
    print(output)


if __name__ == '__main__':main()
