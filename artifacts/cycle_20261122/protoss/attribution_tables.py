"""Read only the preselected development action ablations and report every tested subset."""
from audit import *
from public import idx,total
if __name__=='__main__':
 s='arch_V';i=16;b='protected_quorum';arms=['wave_press','wave_shoot','wave_one_joint','wave_one_move','wave_one_fire','wave_omit_first','offset_1','offset_2','offset_3','offset_12','offset_13','offset_23','offset_moves','offset_fires','unit_0','unit_3','unit_4','unit_03','unit_04','unit_34']
 result=[]
 for a in arms:
    z=next(c for c in compare(s,a,b,True)['cases'] if c['i']==i);v=fetch(s,a,i);result.append(dict(arm=a,**z,replay=v['replay']))
 control,tr=fetch(s,b,i,True);r=tr[11];front=r['allies']['u3'];target=r['visible_enemies']['e0'];data=dict(scenario=control['sc2_seed'],initial_state=control['initial_state_sha256'],control=control['outcome'],control_replay=control['replay'],first_joint_change_step=11,effective_step=12,helping_actor='u3',target='e0',type=front[0],hp=total(front),cd=front[4],center_distance=math.dist(front[1],target[1]),action='Stop -> move east',evidence=result,scope='Among the eight subsets of the three alternative game commands at step 12, the four that changed u3 won and the four that did not lost, keeping every other decision under the frozen round-one policy. No claim that this directional move helps on other maps.')
 native.write(HERE/'reports'/'three_unit_single_beat.json',data);print([(v['arm'],v['candidate']) for v in result])
