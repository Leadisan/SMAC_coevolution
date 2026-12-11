"""Attach the same fitted terminal value to the public-damage clock simulator."""
from pathlib import Path
import tempfile,subprocess
here=Path(__file__).resolve().parent
old=(here.parent/'trials/clock/clock_model.cpp').read_text()
assert old.count('double value(const Board &b) {')==1
old=old.replace('double value(const Board &b) {',(here/'geometry.inc').read_text()+'\ndouble original_value(const Board &b) {')
i=old.index('void separate(Board &b)')
wrapper="""
extern "C" void set_mix(const double* w,double lambda){
    std::copy_n(w,width,weights.begin());mix_value=lambda;
}
double value(const Board &b){
    if(mix_value<=0.)return original_value(b);
    auto f=relative_features(b);double advantage=0;
    for(int k=0;k<width;k++)advantage+=weights[k]*f[k];
    return (1.-mix_value)*original_value(b)+mix_value*90.*advantage;
}
"""
with tempfile.TemporaryDirectory(dir=here) as d:
    p=Path(d)/'clock_value.cpp';p.write_text(old[:i]+wrapper+old[i:])
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(p),'-o',str(here/'clock_value.so')],check=True)
