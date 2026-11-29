"""Reproduce unchanged whole-stack graph/CE boundaries before implementation."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'tests/whole_stack_tests')]
import torch
from cases import model_case,case_config
from openassembler.modelfront.graph import capture_model
from openassembler.modelfront.kernels import prepare
rows=[]
for name in ('gated_forecaster','geometric_attention','causal_decoder','ragged_recommender'):
 for scale in ('small','standard'):
  _,model,inputs,_=model_case(case_config(name,scale))
  try:prepare(capture_model(model,inputs));error=None
  except Exception as exc:error=str(exc)
  assert error,(name,scale)
  rows.append(dict(repo=name,scale=scale,error=error))
(HERE/'baseline.json').write_text(json.dumps(dict(passed=True,results=rows,report_sha256=hashlib.sha256((ROOT/'tests/whole_stack_tests/report.md').read_bytes()).hexdigest()),indent=2)+'\n')
print('Retained eight original source rejections')
