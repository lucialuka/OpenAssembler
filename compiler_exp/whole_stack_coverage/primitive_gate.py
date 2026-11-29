"""Supplement the completed six-model training matrix with primitive edge cases."""
import json,sys
from pathlib import Path
import torch
from openassembler.modelfront.graph import capture_model,extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.runtime import Runtime
sys.path.insert(0,str(Path('tests/whole_stack_tests').resolve()))
from coverage_probes import Operation

class SplitKeyword(torch.nn.Module):
    def forward(self,x):return x.split(split_size=7,dim=-1)


def run(root):
    root=Path(root);root.mkdir(exist_ok=True);torch.set_num_threads(1);torch.manual_seed(281126)
    checks=[];raw={};error=None
    def check(actual,expected,name):
        a,b=actual.detach().cpu().clone(),expected.detach().cpu().clone();close=torch.isclose(a,b,rtol=2e-4,atol=2e-5)
        row=dict(name=name,passed=bool(close.all()),elements=a.numel(),max_abs=float((a-b).abs().max()));checks.append(row);raw[name]=dict(actual=a,expected=b);assert row['passed'],row
    try:
        for name in ('subtract','divide','negate','square_method','sqrt','rsqrt','silu','chunk','split','strided_slice','split_keyword'):
            model=SplitKeyword()if name=='split_keyword'else Operation(name);x=torch.linspace(.1,1,96).reshape(3,32).requires_grad_();plan=capture_model(model,(x,));folder=root/('primitive-'+name)
            build_bundle(plan,{},folder,sass_listings=False,cache=False);rt=Runtime.load(folder)
            try:
                expected=model(x);outputs=expected if isinstance(expected,tuple)else(expected,);seeds=[torch.randn_like(y)for y in outputs];torch.autograd.backward(outputs,seeds)
                gpu={plan['inputs'][0]['name']:x.detach().cuda()};rt.forward(gpu);rt.poison_workspace();actual=rt.forward(gpu,require_tape=True);grad=rt.backward(dict(zip(plan['outputs'],[y.cuda()for y in seeds])))
                for index,(key,value)in enumerate(zip(plan['outputs'],outputs)):check(actual[key],value,'primitive/'+name+'/output/'+str(index))
                check(grad['inputs'][plan['inputs'][0]['name']],x.grad,'primitive/'+name+'/gradient');rt.check_canaries()
            finally:rt.close()
        for width in (1025,8193):
            x=torch.sin(torch.arange(3*width,dtype=torch.float32)).reshape(3,width).requires_grad_();plan=capture_model(torch.nn.Identity(),(x,));plan['loss']='cross_entropy';folder=root/('ce-'+str(width))
            build_bundle(plan,{},folder,sass_listings=False,cache=False);rt=Runtime.load(folder)
            try:
                labels=torch.tensor([0,width//2,width-1],dtype=torch.int64);loss=torch.nn.functional.cross_entropy(x,labels);loss.backward()
                value=rt.train_step({plan['inputs'][0]['name']:x.detach().cuda()},labels.cuda());check(value['loss'],loss,'ce/'+str(width)+'/loss');check(value['gradients']['inputs'][plan['inputs'][0]['name']],x.grad,'ce/'+str(width)+'/gradient');rt.check_canaries()
            finally:rt.close()
    except Exception as exc:error=dict(type=type(exc).__name__,message=str(exc))
    torch.save(raw,root/'tensors.pt');report=dict(passed=error is None,error=error,checks=checks,rtol=2e-4,atol=2e-5,device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report
