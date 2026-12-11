from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
src=(H/'contact_physics.cpp').read_text()
def change(old,new):
    global src
    assert src.count(old)==1,old
    src=src.replace(old,new)
change('double projected(const Board &initial', '#include "continuation_features.inc"\nthread_local Plan original_actions{};\ndouble projected(const Board &initial')
change('Board b=initial; int focus[n];','Board b=initial; Plan continuation{};std::fill(continuation.begin(),continuation.end(),-1); int focus[n];')
change('Board next=b; const int tick=loop/4;', '''if(loop>=8 && loop%8==0){
            std::fill(continuation.begin(),continuation.end(),-1);
            if(loop<=16){
                for(int a=0;a<5;a++){
                    if(!b[a].alive())continue;
                    int cmd=decision_mode==15?plan[a]:original_actions[a];
                    double threshold=sample==0?.65:.82;
                    if(repeat_score(b,a,cmd,loop/8)>=threshold)continuation[a]=cmd;
                }
            }
        }
        Board next=b; const int tick=loop/4;''')
change('int action=i<5&&loop<8?plan[i]:-1;', 'int action=i<5?(loop<8?plan[i]:continuation[i]):-1;')
change('decision_mode==9 || decision_mode==10 || decision_mode==12','decision_mode==9 || decision_mode==10 || decision_mode==12 || decision_mode==14 || decision_mode==15')
change('Plan initial;std::copy_n(orig,5,initial.begin());','Plan initial;std::copy_n(orig,5,initial.begin());original_actions=initial;')
(H/'continuation_physics.cpp').write_text(src)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(H/'continuation_physics.cpp'),'-o',str(H/'continuation_physics.so')],check=True)
