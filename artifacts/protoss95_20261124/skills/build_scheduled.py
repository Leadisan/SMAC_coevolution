from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;s=(H/'contact_physics.cpp').read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
sub('thread_local int decision_mode=6;', 'thread_local int decision_mode=6;\nthread_local double initiation[55]={},end_timer[55]={};')
sub('int other=5-teamstart(i);j=-1;\n                for(int k=other;k<other+5;k++) if(b[k].alive()&&gap(u,b[k])<=.02', '''int other=5-teamstart(i);j=-1;
                double acquisition=(i<5 && loop<8 && initiation[11*i+action]>.70 && decision_mode!=35)?1.40:.02;
                for(int k=other;k<other+5;k++) if(b[k].alive()&&gap(u,b[k])<=acquisition''')
sub('if(g>.02) {\n                approach(v,victim,std::min(g,4*speed[u.type]));\n            } else if(v.cd<=0.) {','''bool scheduled=false,execute=false;
            double timer=0.;
            if(i<5 && loop<8 && (action==1 || action>=6)){
                double p=initiation[11*i+action];
                bool confident=p<.20 || p>.80;
                if(p>=0. && (decision_mode!=34 || confident) && g<1.55){
                    scheduled=true;timer=end_timer[11*i+action];
                    bool next=(timer>cooldown[u.type]-4.);
                    execute=p>=(sample?.70:.35) && (loop==4)==next;
                    if(decision_mode==35 && g>.02)execute=false;
                }
            }
            if(g>.02 && !execute) {
                if(action!=1)approach(v,victim,std::min(g,4*speed[u.type]));
            } else if(scheduled?execute:v.cd<=0.) {''')
sub('impact[j]+=volley(u,victim);v.cd=cooldown[u.type];','impact[j]+=volley(u,victim);v.cd=scheduled?timer+(loop==0?4.:0.):cooldown[u.type];')
sub('decision_mode==9 || decision_mode==10 || decision_mode==12','decision_mode==9 || decision_mode==10 || decision_mode==12 || decision_mode>=33')
s+='\nextern "C" void set_first_beat(const double*p,const double*t){std::copy_n(p,55,initiation);std::copy_n(t,55,end_timer);}\n'
(H/'scheduled_physics.cpp').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(H/'scheduled_physics.cpp'),'-o',str(H/'scheduled_physics.so')],check=True)
