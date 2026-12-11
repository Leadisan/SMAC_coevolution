from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
s=(H/'contact_physics.cpp').read_text()
def swap(a,b):
    global s
    assert s.count(a)==1
    s=s.replace(a,b)
swap('double projected(const Board &initial','#include "escort_orders.inc"\ndouble projected(const Board &initial')
swap('Board b=initial; int focus[n];','Board b=initial; Plan dynamic=plan; int focus[n];')
swap('Board next=b; const int tick=loop/4;','''if(hero>=0 && loop>0 && loop<contract && loop%8==0){
            Plan fallback{};
            for(int a=0;a<5;a++){
                if(!b[a].alive()){fallback[a]=0;continue;}
                int t=target(b,a,false,sample);fallback[a]=t>=5 && accept_order(b,a,t+1,nullptr)?t+1:1;
            }
            dynamic=escort(b,fallback,follows,hero,mark,coverage,nullptr);
        }
        Board next=b; const int tick=loop/4;''')
swap('int action=i<5&&loop<8?plan[i]:-1;','int action=i<5 && (loop<8 || (hero>=0 && loop<contract))?dynamic[i]:-1;')
s+='\n'+(H/'escort_search.inc').read_text()
(H/'escort_physics.cpp').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(H/'escort_physics.cpp'),'-o',str(H/'escort_physics.so')],check=True)
