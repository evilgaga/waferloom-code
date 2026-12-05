"""Replay generated routing/instructions with half storage and per-FMA half rounding.
CPU reference only; device results must come from store_device.npy.
"""
from pathlib import Path
import sys,json,types,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'compiler'),str(ROOT)]
import interp_numpy

def reference(package, fused=True):
    src=Path(interp_numpy.__file__).read_text()
    old='store = {pe: np.zeros(maxstore, np.float32) for pe in tables}'
    assert old in src
    src=src.replace(old, 'store = {pe: np.zeros(maxstore, np.float16) for pe in tables}')
    old='def axpy(r, c, v): s[a1 + r * N:a1 + (r + 1) * N] += v * s[a3 + c * N:a3 + (c + 1) * N]'
    new='def axpy(r, c, v):\n                        dst=s[a1+r*N:a1+(r+1)*N]\n                        x=s[a3+c*N:a3+(c+1)*N]\n                        product=np.float64(v)*x.astype(np.float64)\n                        if not FUSED and op % 2 == 0: product=product.astype(np.float16).astype(np.float64)\n                        dst[:]=(dst.astype(np.float64)+product).astype(np.float16)'
    assert old in src; src=src.replace(old,new)
    src=src.replace('(p + store[pe][off:off + words]).astype(np.float32)', '(p + store[pe][off:off + words]).astype(np.float16)')
    mod=types.ModuleType('half_reference');mod.__file__=interp_numpy.__file__;mod.FUSED=fused
    exec(compile(src,mod.__file__,'exec'),mod.__dict__)
    routes=json.loads((package/'routes.json').read_text())
    tbl={((int(k.split(',')[0]),int(k.split(',')[1])),int(k.split(',')[2])):(frozenset(v[0]),frozenset(v[1])) for k,v in routes.items()}
    mod.fabsim.route_table=lambda f:tbl
    initial={k:np.array(v,np.float16) for k,v in json.loads((package/'initial_store.json').read_text()).items()}
    return mod.run(str(package),8,8,object(),initial)

def validate(package):
    actual=np.load(package/'store_device.npy')
    expected=json.loads((package/'expected_store.json').read_text())
    refs=[reference(package,fused=x) for x in (True,False)]
    got_all=[];target_all=[];ref_all=[[],[]]
    for key,blocks in expected.items():
        pe=tuple(map(int,key.split(',')))
        for _,(off,values) in blocks.items():
            target=np.array([np.nan if v is None else v for v in values],np.float64);m=np.isfinite(target)
            got_all.extend(actual[pe][off:off+len(values)][m]);target_all.extend(target[m])
            for i,ref in enumerate(refs):ref_all[i].extend(ref[pe][off:off+len(values)][m])
    got=np.array(got_all,np.float64);want=np.array(target_all,np.float64)
    errors=[float(np.max(np.abs(got-np.array(r,np.float64)))) for r in ref_all]
    mismatches=[int(np.count_nonzero(got != np.array(r,np.float64))) for r in ref_all]
    result=dict(checked=len(got),finite=bool(np.isfinite(got).all()),max_abs_vs_f32=float(np.max(np.abs(got-want))),relative_l2_vs_f32=float(np.linalg.norm(got-want)/np.linalg.norm(want)),max_abs_vs_half_fma=errors[0],max_abs_vs_half_split_scalar=errors[1],mismatches_vs_half_fma=mismatches[0],mismatches_vs_half_split_scalar=mismatches[1],reference_source_sha256=hashlib.sha256(Path(interp_numpy.__file__).read_bytes()).hexdigest())
    result['pass']=result['finite'] and min(mismatches)==0
    (package/'validation_fp16.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if not result['pass']:raise SystemExit(1)
if __name__=='__main__':validate(Path(sys.argv[1]).resolve())
