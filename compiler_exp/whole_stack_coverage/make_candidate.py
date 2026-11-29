"""Stage graph algebra and basic indexing on frozen production source."""
from pathlib import Path
HERE=Path(__file__).resolve().parent

def once(s,old,new):
    assert s.count(old)==1,(old,s.count(old))
    return s.replace(old,new)

s=(HERE/'baseline/kernels.py').read_text()
s=once(s,'    from .kernels_semantics import SEMANTIC_OPS, emit_semantic_kernel', '''    from .kernels_coverage import COVERAGE_OPS, emit_coverage_kernel, emit_wide_cross_entropy
    if op in ("ce_rows", "ce_grad") and inputs and len(inputs[0].get("shape",[]))==2 and inputs[0]["shape"][1]>1024:
        return emit_wide_cross_entropy(op,inputs,output,attrs)
    if op in COVERAGE_OPS:
        return emit_coverage_kernel(op, inputs, output, attrs)
    from .kernels_semantics import SEMANTIC_OPS, emit_semantic_kernel''')
(HERE/'candidate-kernels.py').write_text(s)
s=(HERE/'baseline/reference.py').read_text()
s=once(s,'            elif op == "copy":', '''            elif op in ("sqrt", "rsqrt"):
                result = getattr(torch, op)(xs[0])
            elif op == "divide":
                result = xs[0] / xs[1]
            elif op in ("basic_slice", "basic_slice_backward"):
                index = tuple(None if item is None else item if type(item) is int else
                              slice(item[0], item[0]+item[1]*item[2], item[1]) for item in attrs["index"])
                if op == "basic_slice":
                    result = xs[0][index].contiguous().clone()
                else:
                    result = torch.zeros(dims, dtype=torch.float32)
                    result[index] = xs[0]
            elif op == "copy":''')
(HERE/'candidate-reference.py').write_text(s)
s=(HERE/'baseline/graph.py').read_text()
s=once(s,'        operator.add: "add", torch.add: "add", operator.mul: "mul", torch.mul: "mul",','''        operator.add: "add", torch.add: "add", operator.mul: "mul", torch.mul: "mul",
        operator.sub: "sub", torch.sub: "sub", operator.truediv: "divide", torch.div: "divide",
        operator.neg: "neg", torch.neg: "neg", torch.square: "square",
        torch.sqrt: "sqrt", torch.rsqrt: "rsqrt", functional.silu: "silu",
        torch.chunk: "chunk", torch.split: "split",''')
s=once(s,'torch.nn.Conv2d, torch.nn.ReLU,','torch.nn.Conv2d, torch.nn.SiLU, torch.nn.ReLU,')
s=once(s,'    methods = {"relu",','    methods = {"sub", "div", "neg", "square", "sqrt", "rsqrt", "chunk", "split", "relu",')
s=once(s,'              "relu" if isinstance(module, torch.nn.ReLU) else','              "silu" if isinstance(module, torch.nn.SiLU) else\n              "relu" if isinstance(module, torch.nn.ReLU) else')
s=once(s,'        if isinstance(value, torch.fx.Node):\n            name = tensor(value, value)', '''        if isinstance(value, torch.fx.Node):
            resolved = resolve(value)
            if isinstance(resolved, (tuple, list)):
                parts = []
                for item in resolved:
                    if not isinstance(item,str) or item not in plan["buffers"]:
                        raise ModelGraphError("model output tuple must contain captured tensors")
                    if item not in plan["outputs"]:
                        plan["outputs"].append(item)
                    parts.append({"tensor": item})
                return {"tuple": parts}
            name = tensor(value, value)''')
s=once(s,'''            if isinstance(source, str):
                fail(node, "tensor slicing/indexing is unsupported")''','''            if isinstance(source, str):
                from .kernels_coverage import normalize_index
                if plan["buffers"][source]["dtype"] != "f32":
                    fail(node, "basic tensor slicing requires FP32 input")
                try:
                    selected, index = normalize_index(plan["buffers"][source]["shape"], node.args[1])
                except ValueError as error:
                    fail(node, str(error))
                name = buffer(node.name, selected)
                emit("basic_slice", [source], name, {"index": index})
                values[node] = name
                continue''')
needle='''        dims = shape(node)
        name = buffer(node.name, dims)'''
s=once(s,needle,'''        if op in ("chunk", "split"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("tensor")), node)
            full = plan["buffers"][x]["shape"]
            if plan["buffers"][x]["dtype"] != "f32" or not 1 <= len(full) <= 4:
                fail(node, "chunk/split requires FP32 rank one through four")
            axis = resolve(node.args[2] if len(node.args)>2 else node.kwargs.get("dim",0))
            if type(axis) is not int or not -len(full)<=axis<len(full):
                fail(node, "chunk/split dimension must be static and in range")
            axis %= len(full)
            amount = resolve(node.args[1] if len(node.args)>1 else node.kwargs.get("chunks" if op=="chunk" else "split_size_or_sections", node.kwargs.get("split_size")))
            if op == "chunk":
                if type(amount) is not int or amount<=0:
                    fail(node, "chunks must be a positive static integer")
                size = (full[axis]+amount-1)//amount
                sizes = [min(size,full[axis]-start) for start in range(0,full[axis],size)]
            elif type(amount) is int and amount>0:
                sizes = [min(amount,full[axis]-start) for start in range(0,full[axis],amount)]
            elif isinstance(amount,(tuple,list)) and all(type(n) is int and n>0 for n in amount) and sum(amount)==full[axis]:
                sizes = amount
            else:
                fail(node, "split sizes must be positive static integers covering the dimension")
            from .kernels_coverage import normalize_index
            parts, start = [], 0
            for length in sizes:
                key = tuple(slice(start,start+length) if i==axis else slice(None) for i in range(len(full)))
                selected, index = normalize_index(full,key)
                parts.append(emit("basic_slice",[x],fresh("split",selected),{"index":index}))
                start += length
            values[node] = tuple(parts)
            continue
        dims = shape(node)
        name = buffer(node.name, dims)''')
needle='''        if op == "conv2d":'''
s=once(s,needle,'''        if op in ("neg", "square", "sqrt", "rsqrt", "silu"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if plan["buffers"][x]["dtype"]!="f32" or node.kwargs.get("out") is not None:
                fail(node, "algebra requires FP32 input without out= mutation")
            if op == "neg":
                emit("mul",[x],name,{"scalar":-1.0})
            elif op == "square":
                emit("mul",[x,x],name)
            elif op == "silu":
                if (node.kwargs.get("inplace",False) or len(node.args)>1 and node.args[1]
                        or isinstance(module,torch.nn.SiLU) and module.inplace):
                    fail(node, "in-place SiLU is unsupported")
                sigmoid = emit("sigmoid",[x],fresh("silu_sigmoid",dims))
                emit("mul",[x,sigmoid],name)
            else:
                emit(op,[x],name)
            values[node] = name
            continue
        if op in ("sub", "divide", "div"):
            if len(node.args)>2 or set(node.kwargs)-{"input","other","alpha","out","rounding_mode"}:
                fail(node, "unsupported algebra argument")
            if node.kwargs.get("out") is not None or node.kwargs.get("rounding_mode") is not None:
                fail(node, "algebra out= and rounded division are unsupported")
            lhs = resolve(node.args[0] if node.args else node.kwargs.get("input"))
            rhs = resolve(node.args[1] if len(node.args)>1 else node.kwargs.get("other"))
            def operand(value, label):
                if isinstance(value,str) and value in plan["buffers"]:
                    if plan["buffers"][value]["dtype"]!="f32":
                        fail(node, "algebra requires FP32 tensor operands")
                    return value
                return emit("fill",[],fresh(label,[]),{"value":scalar(value,node)})
            left, right = operand(lhs,"left"), operand(rhs,"right")
            if op == "sub":
                alpha = scalar(node.kwargs.get("alpha",1),node)
                right = emit("mul",[right],fresh("negative",plan["buffers"][right]["shape"]),{"scalar":-alpha})
                emit("broadcast_add",[left,right],name)
            else:
                expanded = [emit("broadcast_to",[value],fresh("divide_operand",dims)) if plan["buffers"][value]["shape"]!=dims else value for value in (left,right)]
                emit("divide",expanded,name)
            values[node] = name
            continue
        if op == "conv2d":''')
needle='''        elif op == "copy":'''
s=once(s,needle,'''        elif op == "basic_slice":
            accumulate(args[0],emit("basic_slice_backward",[dy],shapes[0],attrs))
        elif op == "divide":
            accumulate(args[0],emit("divide",[dy,args[1]],shapes[0]))
            scaled = emit("mul",[dy,out],shapes[0])
            divided = emit("divide",[scaled,args[1]],shapes[1])
            accumulate(args[1],emit("mul",[divided],shapes[1],{"scalar":-1.0}))
        elif op in ("sqrt", "rsqrt"):
            if op == "sqrt":
                divided = emit("divide",[dy,out],shapes[0])
                accumulate(args[0],emit("mul",[divided],shapes[0],{"scalar":0.5}))
            else:
                squared = emit("mul",[out,out],shapes[0])
                cubed = emit("mul",[squared,out],shapes[0])
                scaled = emit("mul",[cubed,dy],shapes[0])
                accumulate(args[0],emit("mul",[scaled],shapes[0],{"scalar":-0.5}))
        elif op == "fill":
            pass
        elif op == "copy":''')
(HERE/'candidate-graph.py').write_text(s)
