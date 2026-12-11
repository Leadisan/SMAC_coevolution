"""Rebuild the short-horizon model with measured delayed impact and automatic target acquisition."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
src=(HERE/'combat.cpp').read_text()
def change(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
change('double projected(const Board', '''thread_local int decision_mode=6;
thread_local int observed_shots[5]={-1,-1,-1,-1,-1};
double projected(const Board''')
change('double mid=0;', '''double mid=0.;
    double delayed[3][n]={};
    if(decision_mode==8) {
        for(int a=0;a<5;a++) {
            int j=observed_shots[a];
            if(j>=5 && j<10 && b[a].alive() && b[j].alive())delayed[sample][j]+=.80*volley(b[a],b[j]);
        }
    }''')
change('Board next=b; double dmg[n]={};','''Board next=b; const int tick=loop/4; double* dmg=delayed[tick%3];''')
change('double delta=4*speed[u.type];','''double delta=4*speed[u.type];
                if(decision_mode==7) {
                    const double vx=(action==4)-(action==5),vy=(action==2)-(action==3);
                    double clearance=9.;
                    for(int k=0;k<n;k++) {
                        if(k==i || !b[k].alive())continue;
                        double dx=b[k].x-u.x,dy=b[k].y-u.y;
                        double along=dx*vx+dy*vy,across=std::abs(dx*vy-dy*vx);
                        double combined=radius[u.type]+radius[b[k].type];
                        if(along>0 && across<combined)
                            clearance=std::min(clearance,along-std::sqrt(combined*combined-across*across));
                    }
                    if(clearance<.30)delta*=u.type==1?.71:.55;
                }''')
change('if(action==1 && gap(u,b[j])>.02)', 'if(action==1)')
change('dmg[j]+=volley(u,victim);v.cd=cooldown[u.type];','''// A released ranged shot commonly lands in the following native decision window.
                int delay=u.type==1?0:(sample==0?1:2);
                double *impact=delayed[(tick+delay)%3];
                impact[j]+=volley(u,victim);v.cd=cooldown[u.type];''')
change('dmg[k]+=.8*volley(u,b[k]);','impact[k]+=.8*volley(u,b[k]);')
change('separate(next);b=next;','''std::fill_n(dmg,n,0.);
        separate(next);b=next;''')
change('return .7*value(b)+.3*mid;','''for(int k=0;k<n;k++) if(b[k].alive()) {
        double committed=delayed[0][k]+delayed[1][k]+delayed[2][k];
        apply_damage(b[k],.75*committed);
    }
    return .7*value(b)+.3*mid;''')
change('Board b; Plan initial;', 'decision_mode=mode; Board b; Plan initial;')
src+='\nextern "C" void set_observed_shots(const int* src){std::copy_n(src,5,observed_shots);}\n'
(HERE/'native_physics.cpp').write_text(src)
