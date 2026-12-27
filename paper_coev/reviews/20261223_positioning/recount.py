"""Read-only audit of paired wins after release of P5 results. No new training or test calls."""
from pathlib import Path
import hashlib
import json
import numpy as np

OUT=Path(__file__).resolve().parent
RUN=OUT.parents[1]/"runs/craft_coop_p5"
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def summarize():
    score=read(RUN/"scores.json")
    assert sha(RUN/"test.npy")==read(RUN/"sealed.json")["test"]
    test=np.load(RUN/"test.npy")
    keys=("open1","open2","full2","open3","late3","full3","matched3","cross3")
    trials={key:[] for key in keys}
    ledger=[]
    for parent in range(25101,25117):
        for team in (parent,parent+100):
            loc=RUN/"held"/str(team)/"id"
            data=read(loc/"index.json")
            assert data["stamp"]==sha(RUN/"sealed.json") and data["seed"]==team
            for key in keys:
                entry=data["traces"][key]
                file=loc/entry["file"]
                assert entry["sha"]==sha(file)
                with np.load(file) as rec:
                    f=rec["states"].astype(int)
                    a=rec["actions"]
                assert np.array_equal(f[0,:,:8],test[:,[0,3,1,2],:2].reshape(len(test),8))
                assert np.array_equal(f[0,:,40:42],test[:,4,:2])
                wins=f[-1,:,22].astype(bool)
                assert np.array_equal(wins,(a[:,:,0]==9).any(0)) and wins.sum()==entry["wins"]
                ore=(a[:,:,2]==5).any(0)
                delivered=(a[:,:,2]==8).any(0)
                assert (wins<=delivered).all() and (delivered<=ore).all()
                trials[key].append(ore.astype(int)+delivered+wins)
            for tag in ("open1","full2","full3"):
                stage=read(RUN/str(team)/(tag+".json"))
                assert all(min(batch["actor_delta"])>0 for batch in stage["ledger"])
                ledger.append([team,tag,len(stage["bank"]),sum(len(x["features"])for x in stage["bank"])])
    trials={k:np.stack(z).reshape(16,2,len(test))for k,z in trials.items()}
    out={"source":"post hoc, held ID, no new evaluation","n_pairs":16,"teams":32,"layouts":len(test),
         "stages":{},"comparisons":{},"counts_in_order":["not_mined","mined_not_delivered","delivered_not_forged"]}
    for k,z in trials.items():
        w=int((z==3).sum())
        assert w==score["id"][k]["wins"]
        out["stages"][k]=dict(wins=w,rate=round(100*w/z.size,5),features_mean=np.mean([row[3]for row in ledger if row[1]==k]).item() if k in ["open1","full2","full3"] else None)
    for a,b,key in [("full2","open2",None),("late3","open3",None),
                    ("full3","open3","pre"),("full3","late3","late"),
                    ("full3","matched3",None),("full3","cross3",None)]:
        x,y=trials[a],trials[b]
        gains=np.bincount(y[(x==3)&(y<3)],minlength=3)
        costs=np.bincount(x[(y==3)&(x<3)],minlength=3)
        net=gains-costs
        ds=((x==3).astype(int)-(y==3)).sum((1,2))
        assert np.array_equal(net.sum(),ds.sum())
        if key:
            test_stat=score["primary"][key]
            assert test_stat["saved"]==gains.sum() and test_stat["lost"]==costs.sum()
        out["comparisons"][a+" - "+b]=dict(gains=gains.tolist(),costs=costs.tolist(),net=net.tolist(),
            total_net=int(net.sum()),pp=round(100*net.sum()/x.size,5),positive_pairs=int((ds>0).sum()),
            neutral_pairs=int((ds==0).sum()),negative_pairs=int((ds<0).sum()))
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=="__main__":summarize()
