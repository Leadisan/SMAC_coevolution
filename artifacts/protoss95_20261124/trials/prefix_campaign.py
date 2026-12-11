from pathlib import Path
import subprocess,time,sys,os,json
from continue600 import newvalid,play,call,HERE,big,extra,small
def count(prefix,arm):return sum(len(list((d/arm).glob('*/complete.json'))) for d in (HERE/'games').glob(prefix+'[123]'))
panels=small+','+extra+','+big
def main():
    while count('trainbig','screen_orbit')<384 or count('trainbig','forward_model')<384 or count('trainbig','shot_history_safe')<384 or count('trainbig','giant_cover_switch')<384:
        time.sleep(3)
    assert call('expanded600_failures',['hard600.py'])==0
    while count('trainextra','geometry_blend')<144:time.sleep(3)
    assert call('prefix_training',['prefix_fit.py',panels,'prefix_600'])==0
    import run
    name='prefix600_nomination'
    run.n.write(HERE/'freezes'/(name+'.json'),dict(panels={s:run.n.sha(run.n.manifest(s)) for s in newvalid.split(',')},arms={'prefix_600':run.n.sha(run.n.arm_path('prefix_600'))}))
    # An exact replay of each underlying policy already exists on these training scenes;
    # re-run the fitted router here to test that the branch reconstruction matches native SC2.
    play('prefix_parity','train1,train2,train3','prefix_600',4,2)
    assert call('prefix_parity_audit',['prefix_verify.py'])==0
    play('prefix_screen',newvalid,'prefix_600',48,3,name)
    while count('valid600','giant_cover_switch')<144:
        if all(len(list((HERE/'games'/s/'giant_cover_switch').glob('*/complete.json')))==48 for s in newvalid.split(',')):break
        time.sleep(3)
    assert call('prefix_screen_audit',['compare.py',newvalid,'giant_cover_switch','prefix_600'])==0
if __name__=='__main__':main()
