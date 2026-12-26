import torch; assert torch.cuda.is_available(), "ROCm required"
"""Read-only local matrix screen. Run after the sole model job has released the GPU."""
import json, math, struct, time, subprocess, threading
from pathlib import Path
from functools import lru_cache
import numpy as np

root = Path("G:/nemochonk_raw")
start = time.monotonic()
done = 0
stop = threading.Event()

def eta():
    while not stop.wait(10):
        elapsed = time.monotonic() - start
        rate = done / elapsed
        left = min(600-elapsed, (12-done)/rate if rate else 600-elapsed)
        left = max(0, int(left))
        end = time.strftime("%H:%M:%S", time.localtime(time.time()+left))
        print(f"[ETA] elapsed={elapsed:.1f}s {rate:.3f} matrices/s remaining {left//60:02}:{left%60:02} est. finish {end}", flush=True)

def guard():
    active = subprocess.check_output(["tasklist.exe","/FI","IMAGENAME eq nemochonk-cli.exe","/NH"])
    if b"nemochonk-cli.exe" in active.lower() or time.monotonic()-start >= 590:
        raise SystemExit("STOP: engine active or time budget exhausted")

@lru_cache(None)
def shard(name):
    f = (root/name).open("rb")
    meta = json.loads(f.read(int.from_bytes(f.read(8),"little")))
    return f, meta, f.tell()

def raw(k):
    f,m,o = shard(index[k])
    a,b = m[k]["data_offsets"]
    f.seek(o+a)
    return np.frombuffer(f.read(b-a),np.uint8)

def read_matrix(e):
    k = e["name"]
    b = raw(k)
    lut = np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
    w = lut[np.stack((b&15,b>>4),-1)].reshape(-1,32)
    w *= np.exp2(raw(k+"_scale").astype(np.float32)[:,None]-127)
    w = w.reshape(e["shape"])
    if ".w2." in k:
        w = w.T
    assert w.shape == (4096,768) and np.isfinite(w).all()
    return torch.from_numpy(w.copy()).cuda()

def packed(e):
    f.seek(e["offset"])
    b = np.frombuffer(f.read(786432),np.uint8)
    s = np.frombuffer(f.read(98304),"<f2").astype(np.float32)
    sh = np.arange(0,8,2,dtype=np.uint8)
    t = ((b.reshape(-1,1,16)>>sh[None,:,None]) if ".w1." in e["name"] else b[:,None]>>sh)&3
    t = t.reshape(-1,64)
    assert t.max()<3
    # Real byte round trip of 12 quintets and a quartet.
    p = np.pad(t,((0,0),(0,1))).reshape(-1,13,5)
    radix = np.array([1,3,9,27,81],np.uint8)
    code = (p*radix).sum(-1,dtype=np.uint8)
    rec = ((code[:,:,None]//radix)%3).reshape(-1,65)[:,:64]
    assert np.array_equal(rec,t)
    scale = torch.from_numpy(s).cuda()[:,None]
    return (torch.from_numpy(rec.copy()).cuda().float()-1)*scale,scale

def correct(w,q,s,k):
    r = w.reshape_as(q)-q
    codes = torch.where(s>0,(32*r/s).round().clamp(-64,63),0)
    d = codes*s/32
    gain = (r.square()-(r-d).square()).reshape(-1,512)
    idx = gain.argsort(dim=1,descending=True,stable=True)[:,:k]
    v = codes.reshape(-1,512).gather(1,idx).long()
    words = idx | ((v & 127)<<9)
    out = q.reshape(-1,512).clone()
    loc = words&511
    amp = ((words>>9)+64)%128-64
    out.scatter_add_(1,loc,amp*s.reshape(-1,8).gather(1,loc//64)/32)
    return out.reshape_as(w)

def rotate(w):
    v = w.contiguous()
    for i in (1,2,4,8,16,32):
        a,b = v.reshape(-1,2,i).unbind(1)
        v = torch.stack((a+b,a-b),1)
    return v.reshape_as(w)/8

def b_proxy(w,wide):
    # Product 4D codebook, K=64 or 256. No learned centroids.
    z = rotate(w).reshape(-1,128)
    scale = z.square().mean(1,keepdim=True).sqrt().half().float()
    a = z.abs()
    mag = torch.where(a>0.9815988*scale,1.5104176,0.45278004)
    if not wide:
        mag.reshape(-1,4)[:,2:] = 0.79788456
    return rotate((z.sign().masked_fill(z==0,1)*mag*scale).reshape_as(w))

def d_proxy(w):
    z = w.reshape(-1,64)
    scale = (z.abs().amax(1,keepdim=True)/3).half().float()
    return (torch.where(scale>0,(z/scale).round().clamp(-3,3),0)*scale).reshape_as(w)

def screen(e):
    w = read_matrix(e)
    hot = e["tier"]=="Vram"
    if hot:
        cases = {"D3_proxy":d_proxy(w)}
    else:
        q,s = packed(e)
        cases = {"E0":q.reshape_as(w),"E2":correct(w,q,s,2),"E3":correct(w,q,s,3),
                 "B_W1wide":b_proxy(w,".w1." in e["name"]),"B_W2wide":b_proxy(w,".w2." in e["name"])}
    signal = w.double().square().sum().item()
    vals = {}
    for name,y in cases.items():
        err = (w.double()-y).square().sum().item()
        assert math.isfinite(err) and err>0
        vals[name]=round(10*math.log10(signal/err),6)
    if not hot:
        assert vals["E3"]>=vals["E2"]>=vals["E0"]
    print(json.dumps(dict(matrix=e["name"],tier=e["tier"],weight_sqnr_db=vals)),flush=True)

if __name__=="__main__":
    guard()
    threading.Thread(target=eta,daemon=True).start()
    index = json.loads((root/"consolidated.safetensors.index.json").read_bytes())["weight_map"]
    with open("models/nemochonk-nano-95b.nchonk","rb") as f:
        assert f.read(12)==b"NCHONK01"+struct.pack("<I",2)
        f.seek(56)
        off,n=struct.unpack("<QQ",f.read(16))
        f.seek(off)
        entries=json.loads(f.read(n))
        for layer in (5,21,43):
            for tier in ("RamCold","Vram"):
                base=f"layers.{layer}.experts."
                pool=[e for e in entries if e["tier"]==tier and e["name"].startswith(base)]
                expert=min(int(e["name"].split(".")[3]) for e in pool)
                for part in ("w1","w2"):
                    guard()
                    screen(next(e for e in pool if e["name"]==f"{base}{expert}.{part}.weight"))
                    done+=1
    stop.set()
    print(f"[measured] matrices={done} elapsed={time.monotonic()-start:.3f}s NLL=unmeasured CPU_ms=unmeasured")
    print("STOP: weight SQNR alone cannot clear the production gate")
