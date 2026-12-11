from study import *
if __name__=='__main__':
 # Register all Stalker-bearing natural opportunities, preserving blind transitions and denominators.
 jobs=[]
 for s,n in [(a, int(sys.argv[2])) for a in sys.argv[1].split(',')]:
    mm=native.read(native.manifest(s))
    for i,ep in enumerate(mm['episodes'][:n],1):
        if ep['episode_config']['team_gen']['ally_team'].count('stalker')>=1:jobs.extend((s,a,i) for a in sys.argv[3].split(','))
 run(jobs,int(sys.argv[4]))
