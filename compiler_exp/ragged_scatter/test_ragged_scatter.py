"""Reduction policy, complete native region planning and precise numerical domain."""
import copy
import pytest

torch=pytest.importorskip('torch')
from openassembler.modelfront.graph import capture_model
from openassembler.modelfront.kernels import prepare
from openassembler.modelfront.optimization import optimize_plan
from tests.test_model_ragged import Bags


@pytest.mark.parametrize('deterministic',[False,True])
@pytest.mark.parametrize('views,reuse',[(False,False),(False,True),(True,False),(True,True)])
def test_complete_backward_region_and_captured_policy(deterministic,views,reuse):
    previous=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        plan=optimize_plan(capture_model(Bags(),(torch.tensor([1,1,6]),torch.tensor([0,0,2,3]))),storage_views=views,reuse_storage=reuse)
        assert plan['ragged_gradient']==('deterministic'if deterministic else'auto_cas')
        if not deterministic:plan['ragged_gradient']='scatter_cas'
        _,steps,kernels=prepare(plan)
        backward=[step for step in steps if step['phase']=='backward']
        if deterministic:
            assert not any(step.get('region')for step in backward)
        else:
            region=[step for step in backward if step.get('region')=='embedding_bag_grad']
            assert len(region)==2 and region[0]['kernel']=='fill'
            assert region[0]['output']==region[1]['output']
            assert region[0]['attrs']=={'value':0.0}
            scatter=kernels[region[1]['entry']]
            assert scatter.op=='embedding_bag_scatter_cas'
            assert 'atom.global.cas.b32' in scatter.ptx and 'add.rn.f32' in scatter.ptx
            assert 'atom.global.add.f32' not in scatter.ptx
    finally:torch.use_deterministic_algorithms(previous)


def test_old_persisted_plan_retains_deterministic_native_gradient():
    plan=capture_model(Bags(),(torch.tensor([1,1,6]),torch.tensor([0,2,3])))
    del plan['ragged_gradient']
    _,steps,kernels=prepare(plan)
    assert not any(step.get('region')for step in steps)
    assert any(kernel.op=='embedding_bag_grad'for kernel in kernels.values())


@pytest.mark.parametrize('policy',['atomic',True,{},None])
def test_invalid_reduction_policy_rejects(policy):
    plan=capture_model(Bags(),(torch.tensor([1,1,6]),torch.tensor([0,2,3])))
    plan['ragged_gradient']=policy
    with pytest.raises(ValueError,match='ragged gradient'):prepare(plan)


@pytest.mark.parametrize('tokens,table,selected',[(3,[7,5],False),(256,[2048,48],False),(4096,[16384,80],True),
                                               (2048,[8192,64],True),(2047,[8192,64],False)])
def test_conservative_automatic_work_threshold(tokens,table,selected):
    from openassembler.modelfront.kernels_ragged import scatter_selected
    assert scatter_selected('auto_cas',{'shape':[tokens]},{'shape':table})is selected
    assert scatter_selected('deterministic',{'shape':[tokens]},{'shape':table})is False
    assert scatter_selected('scatter_cas',{'shape':[tokens]},{'shape':table})is True
