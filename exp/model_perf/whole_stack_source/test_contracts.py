"""CPU corpus checks; GPU acceptance is in gpu_worker.py, not mocked here."""
import pytest
torch = pytest.importorskip('torch')
from cases import CONFIG,case_config,model_case,kernel_cases,loss_fn,optimizer

@pytest.mark.parametrize('name',[row['repo'] for row in CONFIG['cases']])
@pytest.mark.parametrize('scale',['small','standard'])
def test_original_training_and_custom_derivatives(name,scale):
    config=case_config(name,scale)
    module,model,inputs,target=model_case(config)
    opt=optimizer(config,model)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        prediction=model(*inputs);loss=loss_fn(config,prediction,target);loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
    cases=list(kernel_cases(config))
    assert cases
    for case in cases:
        assert all(torch.isfinite(v).all() for v in case['expected'].values())
    # Independent autograd check for each supplied analytic backward.
    by_name={case['name']:case for case in cases}
    if name=='residual_regression':
        c=by_name['residual_relu_backward'];x,r,dy=c['arguments'][:3]
        x=x.double().requires_grad_();r=r.double().requires_grad_()
        grads=torch.autograd.grad(torch.relu(x+r),(x,r),dy.double())
        torch.testing.assert_close(grads[0],c['expected']['dx']);torch.testing.assert_close(grads[1],c['expected']['dr'])
    elif name=='cnn_energy':
        c=by_name['energy_pool_backward'];x,dy=c['arguments'][:2];x=x.double().requires_grad_()
        grad=torch.autograd.grad(x.square().mean(1),x,dy.double())[0]
        torch.testing.assert_close(grad,c['expected']['dx'])
    elif name=='gated_forecaster':
        c=by_name['swiglu_backward'];x,dy=c['arguments'][:2];x=x.double().requires_grad_();g,v=x.chunk(2,-1)
        grad=torch.autograd.grad(torch.nn.functional.silu(g)*v,x,dy.double())[0]
        torch.testing.assert_close(grad,c['expected']['dp'])
    elif name=='ragged_recommender':
        c=by_name['bag_mean_backward'];indices,offsets,dy=c['arguments'][:3]
        table=by_name['bag_mean']['arguments'][0].double().requires_grad_()
        y=torch.nn.functional.embedding_bag(indices,table,offsets,mode='mean',include_last_offset=True)
        grad=torch.autograd.grad(y,table,dy.double())[0]
        torch.testing.assert_close(grad,c['expected']['dtable'])
