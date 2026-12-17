"""Graph algebra/indexing semantics diagnosed by the independent whole-stack suite."""
import pytest

torch = pytest.importorskip('torch')
from openassembler.modelfront.graph import capture_model,extract_weights,ModelGraphError
from openassembler.modelfront.kernels import prepare,emit_kernel
from openassembler.modelfront.reference import CPUReference
from openassembler.modelfront.optimization import optimize_plan

class Expression(torch.nn.Module):
    def __init__(self,expression):
        super().__init__()
        self.expression=expression
    def forward(self,x,y):
        return eval(self.expression,{'torch':torch},{'x':x,'y':y})

@pytest.mark.parametrize('expression',[
    'x-y','y-x','x-2.0','2.0-x','x/y','2.0/x','x/2.0','-x','x.square()',
    'torch.sqrt(x)','x.rsqrt()','torch.nn.functional.silu(x)',
    'x.unbind(1)', 'torch.unbind(input=x,dim=-1)', 'torch.unbind(y)',
    'torch.chunk(x,3,-1)','x.split([1,2,2],dim=-1)',
    'x[:,None,:,::2]','x[...,1]','x[1,...]','x[0,1,2]',
    'x[...,1:4:2]','x[:,-2:,::-1]', 'x[torch.tensor([-2, 1, -2])]',
])
@pytest.mark.parametrize('views,reuse',[(False,False),(True,True)])
def test_algebra_and_basic_indexing_against_autograd(expression,views,reuse):
    x=(torch.arange(30,dtype=torch.float32).reshape(2,3,5)/32+.5).requires_grad_()
    y=(torch.arange(5,dtype=torch.float32)/16+1).requires_grad_()
    model=Expression(expression)
    if '::-1' in expression:
        with pytest.raises(ModelGraphError):capture_model(model,(x,y))
        return
    plan=optimize_plan(capture_model(model,(x,y)),storage_views=views,reuse_storage=reuse)
    prepare(plan)
    reference=CPUReference(plan,extract_weights(model,plan))
    actual=reference.forward((x,y));outputs=model(x,y)
    outputs=outputs if isinstance(outputs,tuple) else (outputs,)
    seeds=tuple(torch.arange(t.numel(),dtype=torch.float32).reshape(t.shape)/13+.125 for t in outputs)
    torch.autograd.backward(outputs,seeds)
    gradients=reference.backward(dict(zip(plan['outputs'],seeds)))
    for name,value in zip(plan['outputs'],outputs):torch.testing.assert_close(actual[name],value)
    for spec,value in zip(plan['inputs'],(x,y)):
        if value.grad is not None:torch.testing.assert_close(gradients['inputs'][spec['name']],value.grad)

@pytest.mark.parametrize('expression',[
    'x[torch.tensor([1]), torch.tensor([2])]', 'x[True]', 'x[:,:,0:0]', 'x[:,:,::0]',
    'torch.nn.functional.silu(x,inplace=True)', 'torch.div(x,y,rounding_mode="floor")',
    'x.div(y, rounding_mode="trunc")',
])
def test_unsupported_index_and_effect_boundaries(expression):
    with pytest.raises(ModelGraphError):
        capture_model(Expression(expression),(torch.ones(2,3,5),torch.ones(5)))

@pytest.mark.parametrize('op',['sqrt','rsqrt','divide','basic_slice','basic_slice_backward','ce_rows','ce_grad'])
def test_bad_saved_kernel_contracts_reject(op):
    with pytest.raises(ValueError):emit_kernel(op,[{'shape':[3],'dtype':'i64'}],{'shape':[3]},{'invalid':True})

@pytest.mark.parametrize('width',[1025,2048,4096,8193])
def test_large_vocabulary_cross_entropy_contract(width):
    for op in ('ce_rows','ce_grad'):
        kernel=emit_kernel(op,[{'shape':[3,width]},{'shape':[3],'dtype':'i64'}],{'shape':[3]if op=='ce_rows'else[3,width]})
        assert kernel.ptx.count('shfl.sync.bfly')==10
        assert kernel.threads==128 and kernel.grid==(1,1,1)

@pytest.mark.parametrize('expression',[
    'x.chunk(4,-1)', 'x.split(2,-1)', 'x.split([1,1,3],-1)',
    '(x[:,1:,:]+x[:,1:,:]).sum()', 'x[None,...]',
])
def test_partial_split_and_reused_slices(expression):
    x=torch.linspace(.25,1,30).reshape(2,3,5).requires_grad_()
    model=Expression(expression);plan=capture_model(model,(x,torch.ones(5)))
    prepare(plan);ref=CPUReference(plan,extract_weights(model,plan));actual=ref.forward((x,torch.ones(5)))
    expected=model(x,torch.ones(5));outputs=expected if isinstance(expected,tuple)else(expected,)
    seeds=tuple(torch.ones_like(value)for value in outputs);torch.autograd.backward(outputs,seeds)
    gradients=ref.backward(dict(zip(plan['outputs'],seeds)))
    for name,value in zip(plan['outputs'],outputs):torch.testing.assert_close(actual[name],value)
    torch.testing.assert_close(gradients['inputs']['x'],x.grad)


def test_literal_string_output_cannot_acquire_a_tensor_role():
    class Bad(torch.nn.Module):
        def forward(self,x):return 'x'
    with pytest.raises(ModelGraphError):capture_model(Bad(),(torch.ones(2,3),))


def test_split_keyword_route():
    class Split(torch.nn.Module):
        def forward(self,x):return x.split(split_size=2,dim=-1)
    plan=capture_model(Split(),(torch.ones(2,5),))
    assert len(plan['outputs'])==3


def test_unbind_output_limit_and_rejected_types():
    with pytest.raises(ModelGraphError, match="at most 256"):
        capture_model(Expression("x.unbind(0)"), (torch.ones(257, 1), torch.ones(1)))
    with pytest.raises(ModelGraphError, match="FP32"):
        capture_model(Expression("x.unbind(0)"), (torch.ones(3, 2, dtype=torch.int64), torch.ones(1)))
