from collections import Counter
from paired_outcome import compare,statistics,games
from run_solo import HERE,write

if __name__=='__main__':
    out={}
    for stage,n,modes in (('dev',41,('press','hold','kite','glm','edge')),('fresh',96,('press','edge','learned'))):
        out[stage]={}
        for mode in modes:
            vals=[compare(games(stage,i,'baseline'),games(stage,i,mode),True) for i in range(n)]
            out[stage][mode]=statistics(vals)
            write(HERE/f'{stage}_{mode}_verified_shots.json',vals)
    write(HERE/'first_verified_summary.json',out)
    for stage,values in out.items():
        print(stage,{mode:[v['gained'],v['lost'],v['improved4'],v['worse4'],v['compared_enemy_shots_delta']] for mode,v in values.items()})
