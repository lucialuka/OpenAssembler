"""Stage complete zero/scatter regions while preserving existing saved plans."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
FILES=('graph.py','kernels.py','kernels_ragged.py')


def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def main():
    (HERE/'baseline').mkdir(exist_ok=True)
    sources={}
    for name in FILES:
        data=(ROOT/'openassembler/modelfront'/name).read_bytes();path=HERE/'baseline'/name
        if path.exists():assert path.read_bytes()==data,name
        else:path.write_bytes(data)
        sources[name]=data.decode()
    text=sources['graph.py']
    text=replace(text,'            emit("embedding_bag", [x, offsets, w], name, attrs)', '''            # Capture the reduction policy. Old persisted plans keep their
            # original deterministic kernel; new plans make concurrency explicit.
            plan["ragged_gradient"] = "deterministic" if torch.are_deterministic_algorithms_enabled() else "auto_cas"
            emit("embedding_bag", [x, offsets, w], name, attrs)''')
    sources['graph.py']=text
    text=sources['kernels.py']
    text=replace(text,"    if type(plan.get('optimizer_fusion',False)) is not bool", '''    ragged_gradient = plan.get('ragged_gradient', 'deterministic')
    if ragged_gradient not in ('deterministic', 'auto_cas', 'scatter_cas'):
        raise ValueError('unsupported ragged gradient accumulation policy')
    if type(plan.get('optimizer_fusion',False)) is not bool''')
    text=replace(text,'            kernel = emit_kernel(step["kernel"], [specs[x] for x in names], specs[output], step.get("attrs"))', '''            from .kernels_ragged import scatter_selected
            if step["kernel"] == "embedding_bag_grad" and scatter_selected(ragged_gradient, specs[names[0]], specs[output]):
                from .kernels_ragged import emit_scatter_kernel
                kernel = emit_scatter_kernel([specs[x] for x in names], specs[output], step.get("attrs"))
                zero = emit_kernel("fill", [], specs[output], {"value": 0.0})
                kernels[zero.name] = zero
                # Both launches own one logical output lifetime. The zero fill
                # runs on the same bound stream before any scatter update.
                steps.append({"kernel": "fill", "inputs": [], "output": output, "attrs": {"value": 0.0},
                              "phase": phase, "entry": zero.name, "region": "embedding_bag_grad"})
                kernels[kernel.name] = kernel
                steps.append({**step, "phase": phase, "entry": kernel.name, "region": "embedding_bag_grad"})
                available.add(output)
                continue
            kernel = emit_kernel(step["kernel"], [specs[x] for x in names], specs[output], step.get("attrs"))''')
    sources['kernels.py']=text
    text=sources['kernels_ragged.py']
    text += '\n\n'+(HERE/'scatter.py').read_text()
    sources['kernels_ragged.py']=text
    for name,text in sources.items():(HERE/('candidate-'+name)).write_text(text)
    (HERE/'baseline.json').write_text(json.dumps({name:hashlib.sha256((HERE/'baseline'/name).read_bytes()).hexdigest()for name in FILES},indent=2)+'\n')


if __name__=='__main__':main()
