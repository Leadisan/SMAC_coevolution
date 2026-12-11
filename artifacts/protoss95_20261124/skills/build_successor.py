from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;s=(H/'contact_physics.cpp').read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
sub('double projected(const Board &initial', '''#include "successor_features.inc"
#include "successor_model.inc"
int predict_successor(const Board& b,int a,int last){
    if(!b[a].alive())return 0;
    const auto&u=b[a];int best=-1;double best_score=-1e9,second=-1e9;
    for(int c=1;c<11;c++){
        if(c>=6 && (!b[c-1].alive() || distance(u,b[c-1])>(u.type==1?2.:reach[u.type])+.001))continue;
        if(c<6 && c>1) {
            double x=u.x+2*((c==4)-(c==5)),y=u.y+2*((c==2)-(c==3));
            if(x<.5||y<.5||x>31.5||y>31.5)continue;
        }
        double f[successor_width];successor_features(b,a,c,last,f);
        double q=successor_score(f);
        if(q>best_score){second=best_score;best=c;best_score=q;}else if(q>second)second=q;
    }
    if(decision_mode==44 && best_score-second<.8)return -1;
    return best;
}
double projected(const Board &initial''')
sub('Board b=initial; int focus[n];','Board b=initial; Plan follow_policy=plan; int focus[n];')
sub('Board next=b; const int tick=loop/4;', '''if(loop>0 && loop%8==0){
            for(int a=0;a<5;a++) {
                bool active=b[a].alive() && (decision_mode!=42 || loop==8)
                         && (decision_mode!=45 || sample==0);
                follow_policy[a]=active?predict_successor(b,a,follow_policy[a]):-1;
            }
        }
        Board next=b; const int tick=loop/4;''')
sub('int action=i<5&&loop<8?plan[i]:-1;','int action=i<5?follow_policy[i]:-1;')
sub('decision_mode==9 || decision_mode==10 || decision_mode==12','decision_mode==9 || decision_mode==10 || decision_mode==12 || decision_mode>=42')
(H/'successor_physics.cpp').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(H/'successor_physics.cpp'),'-o',str(H/'successor_physics.so')],check=True)
