from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
s=(H/'contact_physics.cpp').read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('thread_local int decision_mode=6;', 'thread_local int decision_mode=6;\nthread_local double learned_release[55]={};')
sub('} else if(v.cd<=0.) {','''} else if(v.cd<=0.) {
                if(i<5 && loop<8 && (action==1 || action>=6)) {
                    double p=learned_release[11*i+action];
                    if(p>=0 && p<(sample==0?.35:.70))continue;
                }''')
sub('decision_mode==9 || decision_mode==10 || decision_mode==12','decision_mode==9 || decision_mode==10 || decision_mode==12 || decision_mode==17')
s+='''
extern "C" void set_release_predictions(const double *p){std::copy_n(p,55,learned_release);}
'''
(H/'release_physics.cpp').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(H/'release_physics.cpp'),'-o',str(H/'release_physics.so')],check=True)
