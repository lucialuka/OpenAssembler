"""Stage native wide conversion/unary and global FP32 atomic candidates."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MAPPING = {'openassembler/backend/ra.py': 'ra.py', 'openassembler/backend/contracts.py': 'contracts.py',
           'openassembler/backend/compile.py': 'compile.py', 'openassembler/ptx/semantics.py': 'semantics.py'}


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main():
    (HERE/'baseline').mkdir(exist_ok=True)
    sources = {}
    for name, short in MAPPING.items():
        data = (ROOT/name).read_bytes(); old = HERE/'baseline'/short
        if old.exists(): assert old.read_bytes() == data, name
        else: old.write_bytes(data)
        sources[short] = data.decode()
    text = sources['contracts.py']
    text = replace(text, "for t in ('b32','pred'): add('not',t,2)", "for t in ('b32','b64','pred'): add('not',t,2)\n    add('neg','s64',2)\n    for rounding,src in product(('rn','rz'),('s64','u64')): add('cvt',rounding+'.f32.'+src,2)")
    text = replace(text, "for dtype in ('u32','s32'):\n            add('atom',prefix+'add.'+dtype,3)", "for dtype in ('u32','s32','f32'):\n            add('atom',prefix+'add.'+dtype,3)")
    text = replace(text, "        if (returning and not isinstance(a[0],Var) or not isinstance(address,Addr)\n                or address.off % 4 or any(not isinstance(value,(Var,ImmI)) for value in sources)):\n            raise ContractError(f'{name}: requires a register result, naturally aligned address and scalar integer sources')", """        floating = ins.mods[-1] == 'f32'
        valid_sources = all(isinstance(value,Var) or
                            (isinstance(value,ImmF) and value.width == 32 if floating else isinstance(value,ImmI))
                            for value in sources)
        if (returning and not isinstance(a[0],Var) or not isinstance(address,Addr)
                or address.off % 4 or not valid_sources):
            raise ContractError(f'{name}: requires a register result, naturally aligned address and scalar {"FP32" if floating else "integer"} sources')""")
    text = replace(text, "    if ins.op in ('shl','shr')", """    if ins.op == 'cvt' and ins.mods[-2:] in (('f32','s64'),('f32','u64')) and not isinstance(a[1],(Var,ImmI)):
        raise ContractError(f'{name}: requires an integer source register or literal')
    if ins.op in ('shl','shr')""")
    sources['contracts.py'] = text
    text = sources['ra.py']
    anchor = '        if op == "cvt" and len(m) == 2 and all(x in ("s32", "u32", "s64", "u64") for x in m):'
    text = replace(text, anchor, '''        if op == "cvt" and m[-2:] in (("f32","s64"),("f32","u64")):
            source = self.wide(self.operand64(a[1]))
            result = self.new()
            suffix = ".RZ" if m[0] == "rz" else ""
            self.emit(f"I2F.{m[-1].upper()}{suffix} {{d0}}, {{s0}}", [result], [source], var_lat=True)
            self.bind(a[0].name, result)
            return
        if t in ("b64","s64") and op in ("not","neg"):
            source = self.operand64(a[1])
            inverted = (self.new(), self.new())
            for destination, value in zip(inverted, source):
                self.emit("LOP3.LUT {d0}, {s0}, RZ, RZ, 0x0f, !PT", [destination], [value])
            if op == "not":
                self.bind(a[0].name, inverted)
            else:
                low, high, carry = self.new(), self.new(), self.newp()
                self.emit("IADD3 {d0}, {p0}, {s0}, 0x1, RZ", [low,carry], [inverted[0]])
                self.emit("IADD3.X {d0}, {s0}, RZ, RZ, {q0}, !PT", [high], [inverted[1],(carry,False)])
                self.bind(a[0].name, (low,high))
            return
''' + anchor)
    text = replace(text, '        """Only admitted GPU-scope relaxed 32-bit integer RMW/reduction forms."""', '        """Admitted integer RMW/reductions and GPU-relaxed global FP32 addition."""')
    text = replace(text, '        if returning:\n            result = self.new()\n            if shared:', '''        floating = ins.mods[-1] == "f32"
        if returning or floating:
            result = self.new()
            if floating:
                self.emit(f"ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, {{d0}}, [{{s0}}.64{offset}], {{s1}}",
                          [result], [base,*values], var_lat=True, side=True)
            elif shared:''')
    text = replace(text, '            self.bind(ins.args[0].name, result)\n            if semantics', '            if returning:\n                self.bind(ins.args[0].name, result)\n            if semantics')
    sources['ra.py'] = text
    text = sources['compile.py']
    text = replace(text, '        rbar = take() if _opname(o.text) in MEM_ASYNC and o.reads else 7', '''        head = o.text.split()[1 if o.text.startswith("@") else 0]
        wide_conversion = head.startswith("I2F.") and bool(set(head.split(".")) & {"S64","U64"})
        rbar = take() if (_opname(o.text) in MEM_ASYNC or wide_conversion) and o.reads else 7''')
    sources['compile.py'] = text
    text = sources['semantics.py']
    text = replace(text, '    if is_float(t):\n        raise NotModeled("float atomics")\n    args = list(ins.args)', '    args = list(ins.args)')
    text = replace(text, '    bv = it.get(ln, b, n)\n    so, sb', '''    bv = it.get(ln, b, n)
    if is_float(t):
        if t != "f32" or ins.mods not in (("global","add","f32"),("relaxed","gpu","global","add","f32")):
            raise NotModeled("float atomics outside global add.f32")
        # PTX global FP32 atomic addition rounds to nearest and flushes
        # subnormal inputs/results to signed zero. The old return is raw bits.
        value = fp.add(fp.decode(old,fp.F32,ftz=True),fp.decode(bv,fp.F32,ftz=True),"RN")
        mem.write(addr,4,fp.encode(value,fp.F32,"RN",ftz=True))
        if d is not None: it.put(ln,d,old,32)
        return
    so, sb''')
    sources['semantics.py'] = text
    for name, text in sources.items(): (HERE/('candidate-'+name)).write_text(text)
    (HERE/'baseline.json').write_text(json.dumps({name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in MAPPING},indent=2)+'\n')


if __name__ == '__main__': main()
