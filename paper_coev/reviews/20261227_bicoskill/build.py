"""Typeset the review using the locally installed Pandoc + Typst and paper template."""
import os, re, sys
from pathlib import Path
root=Path(__file__).resolve().parent
base=root.parents[1]
sys.path.insert(0,str(base/'.cache/manuscript_libs'))
os.chdir(root)
import pypandoc, typst, pypdfium2 as pdf
from PIL import Image
style=(base/'manuscript/layout.typ').read_text().replace('大语言模型与多智能体技能库的协同演化','团队战术与可学习技能的双向协同演化').replace('论文草稿','论文定位与实验设计').replace('2026.12','2026.12.27')
style+="""
#set document(title:"BiCoSkill | 团队战术与可学习技能的双向协同演化", author:"RSI-STAR")
#set text(size:11.9pt)
#set par(leading:0.96em,spacing:1.37em)
#show heading: set block(above:1.4em,below:1em)
#show heading.where(level:1):set text(size:17pt)
#set enum(spacing:.93em)
#set table(inset:(x:4pt,y:5.8pt))
#show figure.where(kind:table):set text(size:10pt)
#show raw: set text(font:("DejaVu Sans Mono","Noto Sans CJK SC"),size:9pt)
"""
md=(root/'BiCoSkill.md').read_text()
widths=iter([(23,32,45),(30,38,32),(42,29,29),(39,17,17,27),(54,16,10,10,10),(39,22,39),(13,22,22,43)])
def width(_):
    return "columns: ("+",".join(str(n)+'%' for n in next(widths))+"),"
pages=[]
for n,p in enumerate(md.split('<!-- page -->'),1):
    raw=pypandoc.convert_text(p.strip()+'\n','typst',format='markdown-implicit_figures',extra_args=['--wrap=none'])
    raw=re.sub(r'^<[^>\n]+>\n','',raw,flags=re.M)
    raw=re.sub(r'columns: [^\n]+',width,raw)
    pages.append(raw.replace('table.hline(),','table.hline(stroke:0.65pt + teal),'))
s=style+'\n\n'+'\n\n#pagebreak()\n\n'.join(pages)
(base/'.tmp/bicoskill_check.typ').write_text(s)
typst.compile(s.encode(),root=str(root),output=str(root/'BiCoSkill.pdf'))
p=pdf.PdfDocument(root/'BiCoSkill.pdf')
tiles=Image.new('RGB',(5*309,((len(p)+4)//5)*436),'#dce4ed')
for i,pg in enumerate(p):
    t=pg.get_textpage().get_text_range()
    print(i+1,len(t),t[:28].strip(),t[-18:].strip())
    x=pg.render(scale=.505).to_pil()
    tiles.paste(x,(309*(i%5)+4,436*(i//5)+4))
tiles.save(base/'.tmp/bicoskill_check.png')
