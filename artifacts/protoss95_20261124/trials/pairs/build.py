"""Extend the public-observation simulator with duration and two-actor action search."""
from pathlib import Path
from subprocess import run
here=Path(__file__).resolve().parent
src=(here.parents[1]/'skills/combat.cpp').read_text()
head=src.split('extern "C"')[0]
head=head.replace('int length,int sample)', 'int length,int sample,int hold)')
head=head.replace('i<5&&loop<8?', 'i<5&&loop<hold?')
head=head.replace('return .7*value(b)+.3*mid;', 'return .80*value(b)+.20*mid;')
body=r'''
extern "C" void select_protoss(const double*raw,const int*mask,const int*orig,const int*follows,
                               int mode,int*orders,double*change) {
    mode-=10;
    Board b; Plan original;
    std::copy_n(orig,5,original.begin());
    for(int i=0;i<10;i++){const double* d=raw+7*i; b[i]={d[0],d[1],d[2],d[3],d[4],(int)d[5]};}
    int hold=mode==2?8:16;
    int horizon=mode==2?32:40;
    double baseline[2];
    for(int sim=0;sim<2;sim++)baseline[sim]=projected(b,original,follows,horizon,sim,hold);
    auto score=[&](const Plan&a) {
        double x=projected(b,a,follows,horizon,0,hold)-baseline[0];
        double y=projected(b,a,follows,horizon,1,hold)-baseline[1];
        if(mode==1)return .7*std::min(x,y)+.15*(x+y);
        return .41*(x+y)+.18*std::min(x,y);
    };
    bool active[5]={};int num=0;
    for(int i=0;i<5;i++){if(!b[i].alive())continue;
        for(int j=5;j<10;j++){if(b[j].alive() && std::min(gap(b[i],b[j]),gap(b[j],b[i]))<2.1){active[i]=true;break;}}
        num+=active[i];
    }
    Plan best=original;double value=0;
    auto legal=[&](int i,int cmd){
        if(!mask[i*11+cmd])return false;
        if(cmd>=2 && cmd<=5 && original[i]>=6 && b[i].cd<=4 &&
            b[original[i]-1].alive() && gap(b[i],b[original[i]-1])<=.05 &&
            b[original[i]-1].total()<=volley(b[i],b[original[i]-1])+2) return false;
        return true;
    };
    if(num){
        double prof[5][11];
        for(int i=0;i<5;i++)std::fill_n(prof[i],11,-1e9);
        for(int i=0;i<5;i++){if(!active[i])continue;
            for(int cmd=1;cmd<=10;cmd++){if(!legal(i,cmd)||original[i]==cmd)continue;
                Plan t=original;t[i]=cmd;double v=score(t)-1;
                prof[i][cmd]=v;
                if(v>value){value=v;best=t;}
            }
        }
        // A more distant new target may need two simultaneous shots before its value is visible.
        for(int j=5;j<10;j++){if(!b[j].alive())continue;
            int cmd=1+j;Plan t=original;int used=0;
            for(int i=0;i<5;i++)if(active[i] && original[i]!=cmd && legal(i,cmd) && gap(b[i],b[j])<.4){t[i]=cmd;used++;}
            if(used>=2){
                double v=score(t)-1.8*used;if(v>value){value=v;best=t;}
            }
        }
        int ranked[5][3];
        for(int i=0;i<5;i++){std::fill_n(ranked[i],3,-1);if(!active[i])continue;
            for(int j=0;j<3;j++){
                int k=std::max_element(prof[i]+1,prof[i]+11)-prof[i];
                if(prof[i][k]<-18)break;
                ranked[i][j]=k;prof[i][k]=-1e9;
            }
        }
        for(int a=0;a<5;a++)for(int i=0;i<3;i++){int ca=ranked[a][i];if(ca<0)break;
            for(int other=a+1;other<5;other++)for(int j=0;j<3;j++){int cb=ranked[other][j];if(cb<0)break;
                Plan t=original;t[a]=ca;t[other]=cb;
                double v=score(t)-3.6;
                if(v>value){value=v;best=t;}
            }
        }
    }
    double bound=mode==1?13.:mode==2?13.:11.;
    if(value<bound){value=0.;best=original;}
    std::copy_n(best.begin(),5,orders);*change=value;
}
'''
out=here/'pair_model.cpp';out.write_text(head+body)
run(['g++','-O3','-std=c++17','-fPIC','-shared',str(out),'-o',str(here/'pair_model.so')],check=True)
