"""Independent A100 OA/ptxas controls and unchanged CUDA ragged backward regions."""
import ctypes as C
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import torch

from fixtures import cases,inputs,check,GRID,THREADS,N,LANES,CHOICE,GUARD
from openassembler import build
from openassembler.gpu.cuda_driver import Driver
from openassembler.native_ownership import validate


def sha(data): return hashlib.sha256(data).hexdigest()


def binaries(source,entry,folder,levels):
    results=[]
    for level in levels:
        out=folder/level
        result=build.compile_paths(source,out,build.Options(opt_level=level))
        assert result.rc==0,result
        manifest=json.loads((out/'manifest.json').read_text()); record=manifest['entries'][0]
        assert any(kernel['name']==entry for kernel in record['kernels'])
        native=(out/record['cubin']).read_bytes(); validate(record,native)
        results.append(('oa-'+level,native))
        if level==levels[0]: results.append(('ptxas',(out/record['reference']).read_bytes()))
    return results


def run(root):
    root=Path(root);root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    driver=Driver();driver.open();device=asdict(driver.info())
    assert device['cc']=='8.0' and 'A100' in device['name']
    rows=[];error=None
    try:
        for case in cases():
            folder=root/case['name'];folder.mkdir(exist_ok=True)
            source=folder/'source.ptx';source.write_text(case['source'])
            for compiler,binary in binaries(source,case['entry'],folder,('safe','mined','sched','opt')):
                module=driver.load(binary)
                try:
                    fn=driver.function(module,case['entry'])
                    for mode in ((0,1)if case['kind']=='atomic' else(0,)):
                        for seed in (1,2):
                            for count in (0,N,LANES):
                                before=inputs(case,seed,mode)
                                pointers={name:driver.alloc(len(data)+512)for name,data in before.items()}
                                try:
                                    for name,data in before.items(): driver.htod(pointers[name],GUARD+data+GUARD)
                                    names=('output','state','input')if case['kind']=='atomic' else('output','input')
                                    args=[C.c_uint64(pointers[name]+256)for name in names]+[C.c_uint32(count)]
                                    args += [C.c_uint32(mode)]if case['kind']=='atomic' else[C.c_uint64(CHOICE)]
                                    driver.launch(fn,GRID,(THREADS,1,1),args)
                                    raw={name:driver.dtoh(pointers[name],len(data)+512)for name,data in before.items()}
                                    assert all(data[:256]==data[-256:]==GUARD for data in raw.values())
                                    actual={name:data[256:-256]for name,data in raw.items()}
                                    prefix=folder/compiler/f'{mode}-{seed}-{count}';prefix.mkdir(parents=True,exist_ok=True)
                                    for name,data in raw.items():
                                        (prefix/(name+'.bin')).write_bytes(data)
                                        (prefix/('before-'+name+'.bin')).write_bytes(GUARD+before[name]+GUARD)
                                    validation=check(case,before,actual,n=count,mode=mode)
                                    rows.append(dict(name=case['name'],kind='scalar',compiler=compiler,n=count,seed=seed,mode=mode,
                                                     cubin_sha256=sha(binary),resources=driver.func_attrs(fn),guards=True,
                                                     output_hashes={name:sha(data)for name,data in raw.items()},**validation))
                                finally:
                                    for pointer in pointers.values(): driver.free(pointer)
                finally: driver.unload(module)
            print(case['name'],'passed',flush=True)
        # Preserve original CUDA text and the diagnostic run's original PTX.
        # Offsets and indices remain int64. Output initialization is included in
        # every complete region and every duplicate contributes to the gradient.
        for source_kind in ('cu','ptx'):
            source=Path('corpus')/('original.'+source_kind)
            folder=root/('original-'+source_kind);folder.mkdir(exist_ok=True)
            controls=binaries(source,'bag_mean_backward',folder,('safe','opt'))
            for compiler,binary in controls:
                module=driver.load(binary)
                try:
                    fn=driver.function(module,'bag_mean_backward')
                    for scale,bags,vocab,width,max_length in [('small',37,2048,48,11),('standard',256,16384,80,31)]:
                        for seed in (6103,6104):
                            generator=torch.Generator().manual_seed(seed)
                            lengths=torch.randint(1,max_length+1,(bags,),generator=generator)
                            offsets=torch.cat((torch.zeros(1,dtype=torch.int64),lengths.cumsum(0)))
                            indices=torch.randint(vocab,(int(offsets[-1]),),generator=generator);indices[::3]=7
                            dy=torch.randn(bags,width,generator=generator)*.25
                            expected=torch.zeros(vocab,width,dtype=torch.float64)
                            for bag in range(bags):
                                ids=indices[offsets[bag]:offsets[bag+1]]
                                expected.index_add_(0,ids,dy[bag].double().expand(len(ids),width)/len(ids))
                            before=dict(indices=struct.pack('<'+'q'*len(indices),*indices.tolist()),
                                        offsets=struct.pack('<'+'q'*len(offsets),*offsets.tolist()),
                                        dy=struct.pack('<'+'f'*dy.numel(),*dy.flatten().tolist()),
                                        dtable=bytes(vocab*width*4))
                            pointers={name:driver.alloc(len(data)+512)for name,data in before.items()}
                            try:
                                for name,data in before.items(): driver.htod(pointers[name],GUARD+data+GUARD)
                                args=[C.c_uint64(pointers[name]+256)for name in ('indices','offsets','dy','dtable')]
                                driver.launch(fn,((bags*width+127)//128,1,1),(128,1,1),args+[C.c_int32(bags*width),C.c_int32(width)])
                                raw={name:driver.dtoh(pointers[name],len(data)+512)for name,data in before.items()}
                                assert all(data[:256]==data[-256:]==GUARD for data in raw.values())
                                assert all(raw[name][256:-256]==before[name]for name in ('indices','offsets','dy'))
                                actual=torch.tensor(struct.unpack('<'+'f'*(vocab*width),raw['dtable'][256:-256])).reshape(vocab,width)
                                torch.testing.assert_close(actual.double(),expected,rtol=2e-4,atol=2e-5)
                                prefix=folder/compiler/(scale+'-'+str(seed));prefix.mkdir(parents=True,exist_ok=True)
                                for name,data in raw.items():
                                    (prefix/(name+'.bin')).write_bytes(data)
                                    (prefix/('before-'+name+'.bin')).write_bytes(GUARD+before[name]+GUARD)
                                torch.save(expected,prefix/'expected.pt')
                                rows.append(dict(name='original-'+source_kind,kind='original-region',compiler=compiler,scale=scale,
                                                 seed=seed,vocab=vocab,width=width,bags=bags,guards=True,inputs_unchanged=True,
                                                 output_initialized=True,passed=True,elements=vocab*width,
                                                 max_abs=float((actual.double()-expected).abs().max()),
                                                 cubin_sha256=sha(binary),resources=driver.func_attrs(fn),
                                                 output_hashes={name:sha(data)for name,data in raw.items()}))
                            finally:
                                for pointer in pointers.values():driver.free(pointer)
                finally:driver.unload(module)
            print('original',source_kind,'passed',flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:driver.close()
    report=dict(passed=error is None and len(rows)==414,error=error,results=rows,device=device,python=sys.version,
                nvcc=subprocess.check_output(['nvcc','--version'],text=True),rtol=2e-4,atol=2e-5)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError(error or ('wrong row count',len(rows)))
