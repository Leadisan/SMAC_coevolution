"""Expose execution costs, release threshold and horizon for paired natural-game policy search."""
from pathlib import Path
import subprocess,tempfile
HERE=Path(__file__).resolve().parent;H=HERE.parent
original=(H/'trials/clock/clock_model.cpp').read_text()
def swap(a,b):
    global original
    assert original.count(a)==1,a;original=original.replace(a,b)
swap('double value(const Board &b) {',(H/'value/geometry.inc').read_text()+'''
thread_local int horizon=32;
thread_local double gate=16,switch_cost=1.75,ready_cost=0;
double reference_value(const Board &b) {''')
i=original.index('void separate(Board &b)')
original=original[:i]+'''
double value(const Board &b){
    if(mix_value<=0.)return reference_value(b);
    auto f=relative_features(b);double z=0;
    for(int k=0;k<width;k++)z+=weights[k]*f[k];
    return (1.-mix_value)*reference_value(b)+mix_value*90.*z;
}
extern "C" void set_weights(const double *w,const double *p){
    std::copy_n(w,width,weights.begin());
    mix_value=p[0];horizon=(int)p[1];gate=p[2];switch_cost=p[3];ready_cost=p[4];
}
'''+original[i:]
swap('int length=(mode==3?40:32);','int length=horizon;')
swap('double threshold=mode==3?11.:16.;','double threshold=gate;')
swap('double s=score(joint)-1.75*changed;','double s=score(joint)-switch_cost*changed;')
swap('Plan a=initial;a[i]=cmd;double s=score(a);','''Plan a=initial;a[i]=cmd;double s=score(a);
            if(initial[i]>=6 && cmd<6 && b[i].cd<=8 && gap(b[i],b[initial[i]-1])<=.02)s-=ready_cost;''')
with tempfile.TemporaryDirectory(dir=HERE) as t:
    p=Path(t)/'search.cpp';p.write_text(original);subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(p),'-o',str(HERE/'search.so')],check=True)
