"""Independent autograd checks and unchanged whole-stack source capture."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE),str(ROOT/'tests/whole_stack_tests')]
from install_candidate import install
install()
import torch
from openassembler.modelfront.graph import capture_model,extract_weights
from openassembler.modelfront.kernels import prepare
from openassembler.modelfront.reference import CPUReference
from cases import model_case,case_config
from coverage_probes import Operation

def compare(model,inputs):
 inputs=tuple(x.detach().clone().requires_grad_(x.dtype==torch.float32) for x in inputs)
 plan=capture_model(model,inputs);prepare(plan)
 ref=CPUReference(plan,extract_weights(model,plan));actual=ref.forward(inputs);expected=model(*inputs)
 outputs=expected if isinstance(expected,tuple) else (expected,)
 seeds=[torch.randn_like(x) for x in outputs]
 torch.autograd.backward(outputs,seeds)
 gradients=ref.backward(dict(zip(plan['outputs'],seeds)))
 for name,want in zip(plan['outputs'],outputs):torch.testing.assert_close(actual[name],want)
 for spec,x in zip(plan['inputs'],inputs):
  if x.grad is not None:torch.testing.assert_close(gradients['inputs'][spec['name']],x.grad,rtol=2e-4,atol=2e-5)
 for spec in plan['parameters']:
  p=dict(model.named_parameters())[spec['target']]
  if p.grad is not None:torch.testing.assert_close(gradients['parameters'][spec['name']],p.grad,rtol=2e-4,atol=2e-5)
 return plan

if __name__=='__main__':
 torch.set_num_threads(1);torch.manual_seed(281126);rows=[]
 for name in ('subtract','divide','negate','square_method','rsqrt','sqrt','silu','chunk','split','strided_slice'):
  compare(Operation(name),(torch.linspace(.1,1,96).reshape(3,32),));rows.append(dict(name=name,passed=True))
 for name in ('gated_forecaster','geometric_attention','causal_decoder'):
  for scale in ('small','standard'):
   _,model,inputs,_=model_case(case_config(name,scale))
   try:plan=compare(model,inputs);error=None
   except Exception as exc:error=str(exc)
   rows.append(dict(name=name+'/'+scale,passed=error is None,error=error));print(name,scale,error or 'passed',flush=True)
 (HERE/'candidate-cpu.json').write_text(json.dumps(dict(passed=all(r['passed'] for r in rows),results=rows,source_hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [*(HERE/('candidate-'+name+'.py')for name in ('graph','kernels','reference')),HERE/'kernels_coverage.py',Path(__file__)]}),indent=2)+'\n')
 print('operator cases',10)
