"""Retain the original first rejection at both unchanged report scales."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests/whole_stack_tests')]
from cases import case_config, model_case
from openassembler.modelfront.graph import capture_model, ModelGraphError
rows = []
for scale in ('small', 'standard'):
    _, model, inputs, _ = model_case(case_config('ragged_recommender', scale))
    try:
        capture_model(model, inputs)
    except ModelGraphError as error:
        rows.append(dict(scale=scale, rejection=str(error)))
    else: raise AssertionError('baseline unexpectedly accepted')
(HERE/'baseline-rejections.json').write_text(json.dumps(rows, indent=2)+'\n')
print('Retained', len(rows), 'original model rejections')
