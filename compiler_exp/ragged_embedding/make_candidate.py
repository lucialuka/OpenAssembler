"""Construct an isolated EmbeddingBag candidate from the current production tree."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ('graph', 'kernels', 'reference', 'runtime')


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main():
    baseline = HERE / 'baseline'
    baseline.mkdir(exist_ok=True)
    sources = {}
    for name in FILES:
        path = ROOT / 'openassembler/modelfront' / (name + '.py')
        data = path.read_bytes()
        if (baseline / path.name).exists():
            assert (baseline / path.name).read_bytes() == data, 'production changed since baseline'
        else:
            (baseline / path.name).write_bytes(data)
        sources[name] = data.decode()
    text = sources['graph']
    text = replace(text, 'functional.embedding: "embedding",', 'functional.embedding_bag: "embedding_bag", functional.embedding: "embedding",')
    text = replace(text, 'torch.nn.LayerNorm, torch.nn.Embedding)', 'torch.nn.LayerNorm, torch.nn.Embedding, torch.nn.EmbeddingBag)')
    text = replace(text, 'op = ("embedding" if', 'op = ("embedding_bag" if isinstance(module, torch.nn.EmbeddingBag) else\n              "embedding" if')
    text = replace(text, '        elif op == "embedding":\n            x = tensor', '''        elif op == "embedding_bag":
            get = lambda i, k, default=None: node.args[i] if len(node.args)>i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            if module is not None:
                w = parameter(node.target + ".weight", node)
                offsets = get(1, "offsets")
                mode, last = module.mode, module.include_last_offset
                unsupported = (module.max_norm is not None or module.sparse or module.scale_grad_by_freq
                               or module.padding_idx is not None or get(2, "per_sample_weights") is not None)
            else:
                w = tensor(get(1, "weight"), node)
                offsets = get(2, "offsets")
                mode, last = get(6, "mode", "mean"), get(9, "include_last_offset", False)
                unsupported = (get(3, "max_norm") is not None or get(7, "sparse", False)
                               or get(5, "scale_grad_by_freq", False) or get(10, "padding_idx") is not None
                               or get(8, "per_sample_weights") is not None)
            if unsupported or mode not in ("sum", "mean") or type(last) is not bool or offsets is None:
                fail(node, "EmbeddingBag requires 1D int64 indices/offsets, sum/mean, dense gradients, no padding, max_norm, frequency scaling or per-sample weights")
            offsets = tensor(offsets, node)
            attrs = {"mode": mode, "include_last_offset": last}
            from .kernels_ragged import emit_ragged_kernel, ragged_domains
            try:
                emit_ragged_kernel("embedding_bag", [plan["buffers"][v] for v in (x, offsets, w)], plan["buffers"][name], attrs)
            except ValueError as error:
                fail(node, str(error))
            if x not in {v["name"] for v in plan["inputs"]} or offsets not in {v["name"] for v in plan["inputs"]}:
                fail(node, "EmbeddingBag indices and offsets must be external validated inputs")
            emit("embedding_bag", [x, offsets, w], name, attrs)
            domain = {"name": x, "lower": 0, "upper": plan["buffers"][w]["shape"][0]}
            if domain not in plan.setdefault("index_domains", []): plan["index_domains"].append(domain)
            plan["ragged_domains"] = ragged_domains(plan, plan["buffers"])
        elif op == "embedding":
            x = tensor''')
    text = replace(text, '        elif op == "embedding":\n            accumulate', '''        elif op == "embedding_bag":
            accumulate(args[2], emit("embedding_bag_grad", [args[0],args[1],dy], shapes[2], attrs))
        elif op == "embedding":
            accumulate''')
    sources['graph'] = text
    text = sources['kernels']
    anchor = '    from .kernels_semantics import'
    assert text.count(anchor) == 1
    text = text.replace(anchor, '''    from .kernels_ragged import RAGGED_OPS, emit_ragged_kernel
    if op in RAGGED_OPS:
        return emit_ragged_kernel(op, inputs, output, attrs)
''' + anchor)
    text = replace(text, "if step.get('kernel')=='embedding':\n            index,weight=step['inputs']", "if step.get('kernel') in ('embedding','embedding_bag'):\n            index,weight=step['inputs'][0],step['inputs'][-1]")
    text = replace(text, "    if plan.get('index_domains',[])!=expected_domains:raise ValueError('embedding index domains differ from executable graph')", """    if plan.get('index_domains',[])!=expected_domains:raise ValueError('embedding index domains differ from executable graph')
    from .kernels_ragged import ragged_domains
    if plan.get('ragged_domains', []) != ragged_domains(plan, specs):
        raise ValueError('EmbeddingBag offset domains differ from executable graph')""")
    sources['kernels'] = text
    text = sources['reference']
    text = replace(text, '            elif op == "embedding_grad":', '''            elif op == "embedding_bag":
                result = torch.nn.functional.embedding_bag(xs[0], xs[2], xs[1], **attrs)
            elif op == "embedding_bag_grad":
                result = torch.zeros(dims)
                for bag in range(xs[2].shape[0]):
                    begin = int(xs[1][bag])
                    end = int(xs[1][bag+1]) if bag+1 < xs[1].numel() else xs[0].numel()
                    if end > begin:
                        seed = xs[2][bag] / (end-begin) if attrs["mode"] == "mean" else xs[2][bag]
                        result.index_add_(0, xs[0][begin:end], seed.expand(end-begin, -1))
            elif op == "embedding_grad":''')
    sources['reference'] = text
    text = sources['runtime']
    text = replace(text, '        self._initialize(next(iter(devices)))', '''        from .kernels_ragged import validate_offsets
        validate_offsets(self.plan, values)
        self._initialize(next(iter(devices)))''')
    sources['runtime'] = text
    for name, text in sources.items():
        (HERE / ('candidate-' + name + '.py')).write_text(text)
    (HERE / 'baseline.json').write_text(json.dumps({'source_hashes': {name: hashlib.sha256((baseline / (name+'.py')).read_bytes()).hexdigest() for name in FILES}}, indent=2)+'\n')


if __name__ == '__main__':
    main()
