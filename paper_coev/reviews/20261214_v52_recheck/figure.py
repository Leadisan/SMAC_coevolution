"""Draw a vector results chart directly from the locked experiment's paired statistics."""
from pathlib import Path
from html import escape
import json
import ctypes as ct

P = Path(__file__).resolve().parent
r = json.loads((P/"../../runs/v52r_paired_1520/results.json").read_text())
wins = r["groups"]["all"]["wins"]
rep = json.loads((P/"../../runs/v52r_stage2_check_1530/results.json").read_text())
ink, sub, rule, main, second = "#112d43", "#4e6575", "#d7e1e7", "#007869", "#475d9e"
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1560" height="938" viewBox="0 0 1560 938" role="img" aria-labelledby="title desc">',
         '<title id="title">BiCoSkill 等预算续训，300 个配对开局的胜率与差分</title>',
         '<desc id="desc">两边都允许选择版本时，指导课程 222 胜，固定课程 187 胜。指导课程内选版效应与交互项区间含零。</desc>',
         '<rect width="1560" height="938" fill="white"/>']


def label(x,y,value,size=22,color=ink,bold=False,anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x1,y1,x2,y2,color=rule,width=1.5,dash=""):
    pattern = 'stroke-dasharray="6 6"' if dash else ''
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" {pattern}/>')


def dot(x,y,color,rad=9,square=False):
    if square:
        parts.append(f'<rect x="{x-rad}" y="{y-rad}" width="{rad*2}" height="{rad*2}" fill="{color}"/>')
    else:
        parts.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{color}"/>')


def diff(x):
    return f"{x:+.2f}".replace("-","−")


label(62,60,"BiCoSkill    /    V5.2R",23,main,True)
label(1498,60,"SMACv2    ·    5v5    /    300 个配对开局",21,sub,False,"end")
line(62,82,1498,82,ink,2)
label(62,148,"允许上层选择技能版本时，LLM 指导的训练课程多赢 35 局",44,ink,True)
label(63,196,"两支共享首轮权重，第二、三轮逐轮匹配训练种子与步数。每支总计 398,792 个训练环境步。",24,sub)
line(62,229,1498,229)
label(62,282,"A    两种训练课程的整局胜率",27,ink,True)
label(700,282,"B    配对胜率差及 95% 区间",27,ink,True)
label(1498,282,"单位为百分点",19,sub,False,"end")
line(653,257,653,738)
def yy(p):
    return 662 - (p-60)*19
for v in [60,65,70,75]:
    y=yy(v)
    label(119,y+7,f"{v}%",18,sub,False,"end")
    line(135,y,601,y)
for k,c,labeltext in [("fixed",second,"固定课程"),("guided",main,"指导课程")]:
    x1,x2=227,493
    w1,w2 = [wins[k+"_"+s] for s in ("latest","route")]
    y1,y2 = yy(w1/3),yy(w2/3)
    line(x1,y1,x2,y2,c,4)
    for x,y,w in [(x1,y1,w1),(x2,y2,w2)]:
        dot(x,y,c,9,k=="fixed")
        label(x,y-24,f"{w/3:.1f}%  ·  {w} 胜",21,c,True,"middle")
    label(358,(y1+y2)/2+59,labeltext,21,c,True,"middle")
label(227,710,"强制用第三版",21,ink,True,"middle")
label(493,710,"上层选择版本",21,ink,True,"middle")
def xx(v):
    return 975+(v+10)*10.8
for tick in (-10,0,10,20):
    x = xx(tick)
    line(x,331,x,678,"#93a7b5" if tick==0 else rule,2 if tick==0 else 1,tick!=0)
    label(x,710,("+" if tick>0 else "")+str(tick).replace("-","−"),18,sub,False,"middle")
rows=[
    ("允许选版，比较两种课程","主比较 1",r["tests"]["guided_route_vs_fixed_route"],main),
    ("指导课程，选版与第三版","主比较 2",r["tests"]["guided_route_vs_guided_latest"],main),
    ("固定课程，选版与第三版","探索比较",r["tests"]["fixed_route_vs_fixed_latest"],second),
    ("课程与选版的交互项","探索比较",r["groups"]["all"]["interaction"],ink)]
for i,(name,tag,d,c) in enumerate(rows):
    y=364+92*i
    lo,hi = d["paired_ci95_pp"]
    label(701,y-2,name,20,ink,True)
    extra = f'    Holm p = {d["holm_2"]:.4f}' if "holm_2" in d else ""
    label(701,y+27,tag+extra,17,sub)
    line(xx(lo),y,xx(hi),y,c,4)
    for v in (lo,hi):
        line(xx(v),y-8,xx(v),y+8,c,2.5)
    dot(xx(d["pp"]),y,c,8,i>1)
    label(1495,y-2,diff(d["pp"]),24,c,True,"end")
    label(1495,y+26,f'[{diff(lo)}, {diff(hi)}]',18,sub,False,"end")
line(62,752,1498,752,ink,2)
label(62,800,"指导分支在所有开局选择第二版。固定分支在 83 局选择第一版，另 217 局选择第三版。",22,ink,True)
label(62,847,f"独立诊断    /    另取 300 个开局，双方都用第二版时，指导课程 {rep['wins']['guided']} 胜，固定课程 {rep['wins']['fixed']} 胜，差 {diff(rep['all']['pp'])} 个百分点（p = {rep['all']['p']:.3f}）。",22,ink)
label(62,897,"两项主比较采用双侧精确 McNemar 检验及 Holm 校正。区间按开局配对重采样 50,000 次，不含重新训练的方差。",20,sub)
parts.append("</svg>")
name = P/"V52R"
data = ("\n".join(parts)+"\n").encode()
name.with_suffix(".svg").write_bytes(data)


def fn(lib,symbol,ret,*args):
    f = getattr(lib,symbol)
    f.restype, f.argtypes = ret, args
    return f


def render():
    # Render the vector chart for print and preview using the system SVG backend.
    sv = ct.CDLL("librsvg-2.so.2")
    ca = ct.CDLL("libcairo.so.2")
    ptr, integer, string, real = ct.c_void_p,ct.c_int,ct.c_char_p,ct.c_double
    svg = fn(sv,"rsvg_handle_new_from_data",ptr,string,ct.c_size_t,ptr)(data,len(data),None)
    if not svg:
        raise ValueError("invalid SVG")
    for filetype,scale in (("pdf",.6),("png",1.)):
        path = str(name.with_suffix("."+filetype)).encode()
        if filetype=="pdf":
            surface = fn(ca,"cairo_pdf_surface_create",ptr,string,real,real)(path,1560*scale,938*scale)
        else:
            surface = fn(ca,"cairo_image_surface_create",ptr,integer,integer,integer)(0,1560,938)
        ctx = fn(ca,"cairo_create",ptr,ptr)(surface)
        fn(ca,"cairo_scale",None,ptr,real,real)(ctx,scale,scale)
        if not fn(sv,"rsvg_handle_render_cairo",integer,ptr,ptr)(svg,ctx):
            raise ValueError("chart rendering failed")
        if filetype=="png":
            if fn(ca,"cairo_surface_write_to_png",integer,ptr,string)(surface,path):
                raise ValueError("PNG write failed")
        else:
            fn(ca,"cairo_show_page",None,ptr)(ctx)
        fn(ca,"cairo_destroy",None,ptr)(ctx)
        fn(ca,"cairo_surface_finish",None,ptr)(surface)
        fn(ca,"cairo_surface_destroy",None,ptr)(surface)


if __name__=="__main__":
    render()
