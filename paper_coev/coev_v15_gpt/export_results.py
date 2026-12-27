"""Export the sealed primary and secondary counts without dependence on torch or log parsing."""
import json,csv,hashlib,re,datetime
from collections import Counter
from pathlib import Path
from .live import REPORT, D as OUT

def require(cond,msg):
    if not cond:raise RuntimeError(msg)

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    path=OUT/"paired_report.json"
    data=read(path)
    seal=read(OUT/"sealed.json")
    primary=read(OUT/"primary_readout.json")
    require(data["seal_sha"]==sha(OUT/"sealed.json"),"seal changed")
    require(primary["by_seed"]=={s:r["primary"] for s,r in data["panels"]["blind_in_dist_300"]["by_seed"].items()},"primary report disagreement")
    require(primary["uncertainty"]==data["panels"]["blind_in_dist_300"]["stats"],"primary interval disagreement")
    hashlist={}
    uniq=games=steps=0
    rows=[]
    outputs=[]
    for panel in sorted(data["panels"]):
        pg=data["panels"][panel]
        totals=Counter()
        nw=Counter()
        counts=Counter()
        for s,rec in pg["by_seed"].items():
            d=OUT/("seed_"+s)
            lock=read(d/"test_lock.json")
            require(sha(d/"test_lock.json")==seal["lock_sha"][s],"changed seed lock")
            raw={}
            for file in (d/"blind"/panel).glob("*.json"):
                x=read(file)
                require(x["lock_sha256"]==seal["lock_sha"][s],"wrong blind provenance")
                require(x["panel_sha256"]==lock["panels"][panel],"panel drift")
                require(len(x["episodes"])==x["n"] and sum(e["won"] for e in x["episodes"])==x["wins"],"game mismatch")
                require(sum(e["ep_len"] for e in x["episodes"])==x["steps"]["test_eval"],"step discrepancy")
                raw[file.stem]=x
                hashlist[str(file.relative_to(OUT))]=sha(file)
                uniq+=1
                games+=x["n"]
                steps+=x["steps"]["test_eval"]
            require(set(raw)=={lock["src_map"][k] for k in rec["wins"]},"missing or extra plan")
            a,b=[raw[lock["src_map"][k]]["episodes"] for k in ("bicoskill_v15_full","decoupled")]
            for x,y in zip(a,b):
                require(all(x[k]==y[k] for k in ("seed","case_id","initial_state_hash","strict_restart")) and x["strict_restart"],"not paired")
                outputs.append(dict(panel=panel,training_seed=s,case_id=x["case_id"],game_seed=x["seed"],
                                    initial_state_hash=x["initial_state_hash"],opening=x["planner_telemetry"]["opening_cell"],
                                    full=int(x["won"]),decoupled=int(y["won"]),difference=int(x["won"])-int(y["won"])))
            for k,v in rec["wins"].items():
                src=lock["src_map"][k]
                x=raw[src]
                require(x["wins"]==v,"bad table entry")
                rows.append(dict(panel=panel,method=k,training_seed=s,wins=v,games=x["n"],
                                 rate_percent=round(v*100/x["n"],3),source_label=src))
                nw[k]+=v
                counts[k]+=x["n"]
        for k,v in nw.items():
            rows.append(dict(panel=panel,method=k,training_seed="ALL",wins=v,games=counts[k],
                             rate_percent=round(v*100/counts[k],3),source_label=""))
    require(len(outputs)==2700,"missing main pairs")
    require(games==29250,"unique game count")
    exits=list((OUT/"logs").glob("*.exit"))
    require(all(f.read_text().strip()=="0" for f in exits),"bad exit")
    require(len(list((OUT/"logs").glob("eval_panel_*.exit")))==15,"missing eval job")
    require(len(list((OUT/"logs").glob("arm_*.exit")))==18,"missing training job")
    write_csv(REPORT/"results.csv",rows)
    write_csv(REPORT/"paired_games.csv",outputs)
    record=dict(at=datetime.datetime.now().astimezone().isoformat(),unique_files=uniq,unique_blind_games=games,native_test_steps=steps,
                full_decoupled_pairs=len(outputs),clean_exit_files=len(exits),primary=primary["pooled"],
                report_sha=sha(path),sealed_sha=sha(OUT/"sealed.json"),sha256=hashlist)
    (REPORT/"verification.json").write_text(json.dumps(record,indent=2,sort_keys=True))
    print({k:v for k,v in record.items() if k!="sha256"})
    for p in [*REPORT.glob("*.md"),OUT/"REPORT.md"]:
        for href in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            require((p.parent/href.split("#")[0]).exists(),f"broken link {p.name}: {href}")

if __name__=="__main__":main()
