from pathlib import Path
import tempfile,subprocess
here=Path(__file__).resolve().parent
original=(here.parent/'skills/combat.cpp').read_text()
assert original.count('double value(const Board &b) {')==1
original=original.replace('double value(const Board &b) {',(here/'geometry.inc').read_text()+'\ndouble original_value(const Board &b) {')
i=original.index('void separate(Board &b)')
original=original[:i]+'''
double value(const Board &b){
    double prior=original_value(b);
    if(mix_value<=0.) return prior;
    auto f=relative_features(b);double ans=0.;
    for(int j=0;j<width;++j)ans+=weights[j]*f[j];
    return (1.-mix_value)*prior+mix_value*logit_scale*ans;
}
extern "C" void evaluate_public(const double *raw,double *out){
    Board b;
    for(int i=0;i<n;++i){auto p=raw+i*7;b[i]={p[0],p[1],p[2],p[3],p[4],(int)p[5]};}
    auto f=relative_features(b);std::copy_n(f.begin(),width,out);
}
extern "C" void configure_value(const double *params,double scale,double mix){
    std::copy_n(params,width,weights.begin());logit_scale=scale;mix_value=mix;
}
'''+original[i:]
with tempfile.TemporaryDirectory(dir=here) as d:
    p=Path(d)/'planner.cpp';p.write_text(original)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(p),'-o',str(here/'planner.so')],check=True)
