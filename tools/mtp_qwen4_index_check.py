from pathlib import Path
import argparse, ast, hashlib, json, itertools, math
import numpy as np
import torch
import torch.nn.functional as F

parser=argparse.ArgumentParser(description="Check Qwen4 packed MTP index weights and rewind behavior against Transformers.")
parser.add_argument("--mtp-dir",type=Path,required=True,help="DACAN MTP directory with dense.txt and dense.bin")
parser.add_argument("--reference",type=Path,required=True,help="official modeling_qwen4_moe.py")
parser.add_argument("--json",type=Path,help="optional result file")
args=parser.parse_args()
torch.set_num_threads(3)
tree = ast.parse(args.reference.read_text(encoding="utf-8"))
names = {"select_topk_indices", "select_compression_indices"}
pure = ast.Module(body=[node for node in tree.body if getattr(node, "name", "") in names], type_ignores=[])
refns = {"torch":torch, "F":F}
exec(compile(pure, "Qwen4-official-selector", "exec"), refns)

index={}
for line in (args.mtp_dir/"dense.txt").read_text().splitlines():
    name,kind,rows,cols,offset,size=line.split()
    index[name]=(kind,int(rows),int(cols),int(offset),int(size))

def weight(name,kind,rows,cols,dtype):
    fmt,r,c,off,size=index["self_attn.indexer."+name+".weight"]
    assert (fmt,r,c)==(kind,rows,cols)
    with (args.mtp_dir/"dense.bin").open("rb") as f:
        f.seek(off)
        data=f.read(size)
        assert len(data)==size
    return np.frombuffer(data,dtype=dtype)

raw=weight("index_qk_proj","q8_0",640,2048,"u1").reshape(640,64,34)
scales = np.ascontiguousarray(raw[:,:,:2]).view('<f2').astype('f4')
W = (raw[:,:,2:].view('i1').astype('f4')*scales).reshape(640,2048)
k_norm = weight("k_layernorm","f32",1,128,"<f4")
q_norm = weight("q_layernorm","f32",1,128,"<f4")
rng = np.random.default_rng(35872)
bank = rng.normal(size=(151,2048)).astype('f4')
selectors = rng.integers(0,len(bank),size=8220)
fused = bank @ W.T
q, k = (bank @ W[:512].T).reshape(-1,4,128), bank @ W[512:].T
np.testing.assert_allclose(q.reshape(len(bank),-1), fused[:,:512], atol=2e-6,rtol=1e-5)
np.testing.assert_allclose(k, fused[:,512:], atol=2e-6,rtol=1e-5)

def norm(x,gamma):
    return x * (1.0/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)) * gamma

def rope(x,pos):
    r=x.copy()
    theta=np.asarray(pos,dtype='f8').reshape(-1,1)*np.power(1e7,-np.arange(32,dtype='f8')/32)
    c=np.cos(theta).astype('f4');s=np.sin(theta).astype('f4')
    r[:,:32]=x[:,:32]*c-x[:,32:64]*s
    r[:,32:64]=x[:,32:64]*c+x[:,:32]*s
    return r

def append(hist,raw,pos):
    n=len(raw); hist[pos:pos+n]=raw.astype('f2').astype('f4')
    ends=np.arange(pos+((3-pos)%4),pos+n,4)
    if len(ends):
        values=hist[ends-3]+hist[ends-2]+hist[ends-1]+hist[ends]
        hist[ends]=rope(norm(values*.25,k_norm),ends-3)

def selected(hist,n,last):
    full=n//4; Q=rope(norm(q[last],q_norm),np.full(4,n-1));K=hist[3:n:4]
    scores=np.maximum(Q @ K.T,0).sum(axis=0)/math.sqrt(128)
    groups=np.argsort(-scores,kind='stable')[:512]
    ids=np.sort(np.r_[(groups[:,None]*4+np.arange(4)).reshape(-1),np.arange(full*4,n)])
    return ids,scores,Q

tie_events=[]
original_topk=refns["select_topk_indices"]
def check(hist,n,ids_bank):
    last=ids_bank[n-1];ids,scores,Q=selected(hist,n,last)
    full=n//4;rows=fused[ids_bank[:full*4],512:].astype('f2').astype('f4')
    independent=rope(norm(rows.reshape(-1,4,128).mean(axis=1),k_norm),np.arange(full)*4)
    np.testing.assert_array_equal(hist[3:n:4],independent)
    sc=torch.relu(torch.from_numpy(independent) @ torch.from_numpy(Q.T)).sum(dim=1)/math.sqrt(128)
    mask=torch.arange(n+1,dtype=torch.int64).view(1,-1)
    oracle=refns["select_compression_indices"](sc.view(1,1,-1),mask,2048,4)
    oracle=oracle[oracle>=0].sort().values.numpy()
    if not np.array_equal(ids,oracle):
        mine=set((ids[ids<4*full]//4).tolist()); theirs=set((oracle[oracle<4*full]//4).tolist())
        changed=sorted(mine^theirs); swapped=sc[changed].numpy()
        assert changed and np.ptp(swapped)==0.0, (n,changed,swapped)
        tie_events.append({'n':n,'tied_groups_exchanged':len(changed)//2,'score':float(swapped[0])})
    refns["select_topk_indices"]=lambda x,budget: original_topk(x,budget,deterministic=True)
    stable=refns["select_compression_indices"](sc.view(1,1,-1),mask,2048,4)
    refns["select_topk_indices"]=original_topk
    np.testing.assert_array_equal(ids,stable[stable>=0].sort().values.numpy())
    assert len(ids)==min(512,full)*4+n%4
    return ids

nmax=8195
rawkeys=k[selectors[:nmax]]
hist=np.full((nmax,128),np.nan,dtype='f4')
pos=0
for width in itertools.cycle([1,3,6,127,254,2051]):
    if pos>=nmax:break
    end=min(nmax,pos+width); append(hist,rawkeys[pos:end],pos);pos=end
sizes={}
for n in (33,2047,2048,2049,2050,2051,2052,2053,2054,2055,8192,8193,8194,8195):
    out=check(hist,n,selectors)
    sizes[str(n)]={'reference_and_indexed':len(out),'previous_mtp_dense':n,'previous_target':min(n,2051)}
allids=check(hist,8192,selectors)
unselected=np.setdiff1d(np.arange(8192),allids)
# Identical flat Q/K attention, V=1 for excluded positions, 0 otherwise.
# This intentionally isolates the mask, not a model-quality or speed measurement.
v=np.ones(8192);v[allids]=0
mask_difference={'removed':len(unselected),'dense_mean':float(v.mean()),'selected_mean':float(v[allids].mean())}
rewinds=0
for start in (2048,2049,2050,2051,8184,8185,8186,8187):
    n=start+7
    changed=selectors.copy()
    changed[start:n]=(changed[start:n]+31)%len(bank)
    dirty=hist.copy()
    append(dirty,k[changed[start:n]],start)
    check(dirty,n,changed)
    parked=np.full_like(hist,np.nan);parked[:start]=hist[:start]
    append(parked,k[changed[start:n]],start)
    np.testing.assert_array_equal(dirty[:n],parked[:n]);check(parked,n,changed);rewinds+=1
doc={'backend':'CPU, real packed Q8_0 indexer/norms; synthetic activations; official upstream selection function',
     'cases':sizes,'unstable_topk_exact_ties':tie_events,'rewind_and_park_roundtrips':rewinds,'mask_control':mask_difference}
doc['reference_sha256']=hashlib.sha256(args.reference.read_bytes()).hexdigest()
if args.json: args.json.write_text(json.dumps(doc,indent=2),encoding='utf-8')
print(json.dumps(doc))
