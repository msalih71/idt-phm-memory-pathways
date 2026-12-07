"""Match every NASA IMS Set 3 waveform and timestamp to the four published caches."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import libarchive
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("rar", type=Path, help="3rd_test.rar extracted from IMS.7z")
p.add_argument("deposit", type=Path)
p.add_argument("--out", type=Path, default=Path("results"))
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
root=args.deposit/"historical/IDT_PHM_Research_20261013/cross_dataset"
caches=[pd.read_csv(root/f"inputs/NASA_IMS__set3_bearing{i}.csv") for i in range(1,5)]
columns=["crest_max","impulse_mean","kurtosis_max"]
assert all(len(c)==6324 for c in caches)
rows=[]
with libarchive.file_reader(str(args.rar)) as entries:
    for entry in entries:
        name=entry.pathname
        stamp=name.replace("\\","/").rsplit("/",1)[-1]
        if not re.fullmatch(r"\d{4}(?:\.\d{2}){5}",stamp):
            continue
        blob=b"".join(entry.get_blocks())
        x=np.fromstring(blob,sep=" ",dtype=float).reshape(-1,4)
        assert x.shape==(20480,4), (name,x.shape)
        peak=np.abs(x).max(axis=0)
        crest=peak/np.sqrt(np.mean(x*x,axis=0))
        impulse=peak/np.mean(np.abs(x),axis=0)
        z=x-x.mean(axis=0)
        zz=z*z
        m2=zz.mean(axis=0)
        k=(zz*zz).mean(axis=0)/(m2*m2)
        n=len(x)
        kunbiased=(n-1)/((n-2)*(n-3))*((n+1)*k-3*(n-1))+3
        rows.append((stamp,name,hashlib.sha256(blob).hexdigest(),crest,impulse,k,kunbiased))
        if len(rows)%1000==0:
            print(len(rows),flush=True)
rows.sort(key=lambda r:r[0])
assert len(rows)==6324 and len({r[0] for r in rows})==6324
times=[datetime.strptime(r[0],"%Y.%m.%d.%H.%M.%S") for r in rows]
hours=np.array([(v-times[0]).total_seconds()/3600 for v in times])
pd.DataFrame(dict(member=[r[1] for r in rows],filename=[r[0] for r in rows],elapsed_hours=hours,
                  sha256=[r[2] for r in rows])).to_csv(args.out/"ims_set3_raw_manifest.csv",index=False)
stats=dict(records=len(rows),first=str(times[0]),at_4448=str(times[4447]),last=str(times[-1]),max_abs={})
for index, cache in enumerate(caches,1):
    np.testing.assert_allclose(cache.time_hours,hours,rtol=0,atol=1e-8)
    peak=np.array([r[3][index-1] for r in rows])
    impulse=np.array([r[4][index-1] for r in rows])
    ks=[np.array([r[base][index-1] for r in rows]) for base in (5,6)]
    errors=[np.max(np.abs(k-cache.kurtosis_max)) for k in ks]
    choice=int(np.argmin(errors))
    stats["max_abs"][f"bearing_{index}"]={key:float(np.max(np.abs(v-cache[key]))) for key,v in zip(columns,[peak,impulse,ks[choice]])}
    stats["max_abs"][f"bearing_{index}"]["kurtosis_bias_correction"]=bool(choice)
    np.testing.assert_allclose(cache[columns],np.column_stack([peak,impulse,ks[choice]]),rtol=1e-8,atol=1e-8)
stats["rar_sha256"]=hashlib.file_digest(args.rar.open("rb"),"sha256").hexdigest()
(args.out/"ims_set3_verification.json").write_text(json.dumps(stats,indent=2)+"\n")
print(json.dumps(stats,indent=2))
