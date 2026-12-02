"""Independently recheck hardware bytes, original regions and all native encodings."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]


def sha(data):return hashlib.sha256(data).hexdigest()


def run(report_path,output,candidate):
    if candidate:
        from install_candidate import install
        install()
    import torch
    from fixtures import cases,inputs,check,GUARD
    from openassembler import build
    from openassembler.ptx.parse import parse_module
    from openassembler.container.cubin import text_words,regcount
    result=json.loads(report_path.read_text());report=result['report']
    assert result['returncode']==0 and report['passed'] and report['error']is None
    assert len(report['results'])==414
    assert sum(row['kind']=='original-region'for row in report['results'])==24
    mapping={'openassembler/backend/ra.py':'candidate-ra.py','openassembler/backend/contracts.py':'candidate-contracts.py',
             'openassembler/backend/compile.py':'candidate-compile.py','openassembler/ptx/semantics.py':'candidate-semantics.py'}
    for name,local in mapping.items():
        assert sha((HERE/local if candidate else ROOT/name).read_bytes())==result['source_hashes'][name],name
    archive_path=HERE/result['archive']['path'];assert sha(archive_path.read_bytes())==result['archive']['sha256']
    native=[];checks=[]
    with zipfile.ZipFile(archive_path)as archive:
        for name,digest in result['source_hashes'].items():assert sha(archive.read(name))==digest,name
        fixtures={case['name']:case for case in cases()}
        for row in report['results']:
            assert row['passed']and row['guards']
            if row['kind']=='scalar':
                case=fixtures[row['name']]
                prefix=f"work/{row['name']}/{row['compiler']}/{row['mode']}-{row['seed']}-{row['n']}/"
                before=inputs(case,row['seed'],row['mode'])
                raw={name:archive.read(prefix+name+'.bin')for name in before}
                for name,data in raw.items():
                    assert sha(data)==row['output_hashes'][name]
                    assert data[:256]==data[-256:]==GUARD
                    assert archive.read(prefix+'before-'+name+'.bin')==GUARD+before[name]+GUARD
                assert check(case,before,{name:data[256:-256]for name,data in raw.items()},row['n'],row['mode'])['passed']
            else:
                prefix=f"work/{row['name']}/{row['compiler']}/{row['scale']}-{row['seed']}/"
                names=('indices','offsets','dy','dtable')
                raw={name:archive.read(prefix+name+'.bin')for name in names}
                for name,data in raw.items():
                    assert sha(data)==row['output_hashes'][name]
                    assert data[:256]==data[-256:]==GUARD
                    if name!='dtable':assert data==archive.read(prefix+'before-'+name+'.bin')
                    else:assert archive.read(prefix+'before-'+name+'.bin')==GUARD+bytes(row['elements']*4)+GUARD
                def unpack(data,kind):return struct.unpack('<'+kind*((len(data)-512)//struct.calcsize(kind)),data[256:-256])
                ids=torch.tensor(unpack(raw['indices'],'q'));offsets=unpack(raw['offsets'],'q')
                dy=torch.tensor(unpack(raw['dy'],'f'),dtype=torch.float64).reshape(row['bags'],row['width'])
                expected=torch.zeros(row['vocab'],row['width'],dtype=torch.float64)
                for bag in range(row['bags']):
                    selected=ids[offsets[bag]:offsets[bag+1]]
                    expected.index_add_(0,selected,dy[bag].expand(len(selected),-1)/len(selected))
                retained=torch.load(io.BytesIO(archive.read(prefix+'expected.pt')),map_location='cpu',weights_only=True)
                assert torch.equal(expected,retained)
                actual=torch.tensor(unpack(raw['dtable'],'f'),dtype=torch.float64).reshape_as(expected)
                torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
                assert row['inputs_unchanged']and row['output_initialized']
            checks.append({key:row[key]for key in ('name','compiler','seed','kind')})
        for name in sorted(name for name in archive.namelist()if name.startswith('work/')and name.endswith('/manifest.json')):
            folder=name.removesuffix('manifest.json');level=folder.strip('/').split('/')[-1]
            manifest=json.loads(archive.read(name));entry=manifest['entries'][0]
            source=archive.read(folder+entry['ptx']);module=parse_module(source.decode())
            binary=archive.read(folder+entry['cubin'])
            for contract in entry['kernels']:
                key=contract['name'];_,_,words,_,registers=build.generate(module.kernels[key],'sm_80',level)
                assert words==text_words(binary,key),(folder,key)
                assert registers==regcount(binary,key)
                native.append(dict(folder=folder,name=key,registers=registers,words_sha256=sha(b''.join(word.to_bytes(16,'little')for word in words)),passed=True))
        assert len(native)==40
        for suffix in ('cu','ptx'):assert archive.read('corpus/original.'+suffix)==(HERE/'corpus'/('original.'+suffix)).read_bytes()
    proof=dict(passed=True,backend='candidate'if candidate else'production',hardware_checks=len(checks),original_region_checks=24,
               report=report_path.name,report_sha256=sha(report_path.read_bytes()),archive_sha256=result['archive']['sha256'],
               source_hashes={name:sha((HERE/local if candidate else ROOT/name).read_bytes())for name,local in mapping.items()},
               native_comparisons=native,script_sha256=sha(Path(__file__).read_bytes()))
    output.write_text(json.dumps(proof,indent=2)+'\n')
    print('Passed',len(checks),'complete hardware checks and',len(native),'exact native comparisons')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--candidate',action='store_true')
    args=parser.parse_args();run(args.report,args.output,args.candidate)
