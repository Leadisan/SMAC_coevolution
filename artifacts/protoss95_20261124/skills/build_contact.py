"""Add the GLM round-three terminal feature to an otherwise identical native physics evaluator."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
weight=abs(json.loads((HERE/'contact_fit.json').read_text())['deployed_weight'])
src=(HERE/'native_physics.cpp').read_text()
def sub(src,a,b):
    assert src.count(a)==1
    return src.replace(a,b)
src=sub(src,'thread_local int decision_mode=6;', '''thread_local int decision_mode=6;
thread_local int recovering[5]={};
double contact_margin(const Board& at_start,const Board& end) {
    int ally=-1,enemy=-1; double closest=1e9;
    for(int i=0;i<5;i++) if(end[i].alive()) for(int j=5;j<10;j++) {
        if(!end[j].alive())continue;
        auto d=distance(end[i],end[j]);
        if(d<closest){ally=i;enemy=j;closest=d;}
    }
    if(ally<0)return 0.;
    double margin=0;
    for(int i=0;i<5;i++) {
        if(end[i].alive() && end[i].type==2 && end[i].cd<=8 && gap(end[i],end[enemy])<=.02)margin++;
    }
    for(int j=5;j<10;j++) {
        if(end[j].alive() && gap(end[j],end[ally])<=.02)margin--;
    }
    double change=end[ally].shield-at_start[ally].shield;
    return margin+(change<-.05?-1.:((change>.05 || recovering[ally])?1.:0.));
}''')
src=sub(src,'return .7*value(b)+.3*mid;', '''double terminal=.7*value(b)+.3*mid;
    if(decision_mode==9 || decision_mode==10 || decision_mode==12){
        double term=contact_margin(initial,b);
        terminal+=(decision_mode==10?-1.:1.)*'''+str(weight)+'''*term;
    }
    return terminal;''')
src=sub(src,'int length=mode==1?40:32;', 'int length=(mode==11||mode==12)?56:(mode==1?40:32);')
src+='\nextern "C" void set_observed_recovery(const int* src){std::copy_n(src,5,recovering);}\n'
(HERE/'contact_physics.cpp').write_text(src)
