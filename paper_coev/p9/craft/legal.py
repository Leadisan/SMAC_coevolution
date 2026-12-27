from common4 import *

def legal_at(f):
    def col(i):return f[...,i]>0
    wood,iron,fw,mi,cut,win,rw,ri=map(col,range(17,25))
    bench,mw,pick,req,fc=map(col,range(45,50))
    ready,mobile=map(col,(53,54))
    need=~(mw|pick)
    recipient=req&need
    z=np.zeros_like(win)
    u=~z
    def row(move,harvest,extra):
        return np.stack([u]+[move]*4+[harvest]+extra,-1)
    m=np.stack([row(u,col(13)&~cut,[~wood&~rw,~iron&~ri,z,wood&iron&col(16),wood&recipient,z]),
                row(~fc&ready,col(14)&~fc&ready,[z,z,rw&fw&~wood,z,fw&recipient,z]),
                row(~mi&~iron&mobile,col(15)&~mi&~iron&pick,[need&~req,z,ri&mi&~iron,z,z,mw&~pick&bench])],-2)
    m[...,1:]&=~win[...,None,None]
    return m
