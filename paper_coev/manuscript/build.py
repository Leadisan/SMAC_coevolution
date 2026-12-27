"""Build the manuscript and both language versions of Figure 1, entirely offline."""
from pathlib import Path
import json
import os
import re
import sys

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
cache = HERE.parent / ".cache" / "manuscript_libs"
if cache.is_dir():
    sys.path.insert(0, str(cache))
import pypandoc
import typst

WIDTHS = {
    "阶段": [20, 80],
    "方法族": [21, 42, 37],
    "训练期间的干预": [23, 21, 20, 36],
    "方法": [27, 15, 15, 15, 14, 14],
    "目标来源": [25, 14, 14, 15, 13, 19],
    "学习条件": [24, 14, 19, 14, 14, 15],
    "战术来源": [23, 15, 19, 21, 22],
    "轮次": [12, 18, 19, 20, 17, 14],
    "评估情境": [25, 15, 15, 15, 15, 15],
}
EPOCH = 1797070000


def figures():
    for f in sorted(Path("figures").glob("figure1*.svg")):
        src = ('#set page(width:176mm,height:auto,margin:0pt)\n'
               f'#image("{f}",width:100%)').encode()
        typst.compile(src, root=str(HERE), output=str(f.with_suffix(".pdf")), timestamp=EPOCH)
        typst.compile(src, root=str(HERE), output=str(f.with_suffix(".png")),
                      format="png", ppi=252)


def check_sources(source):
    main, refs = source.split("## 参考文献")
    for part in main.split("<!-- page -->"):
        assert "$" not in part.splitlines(), "Use double dollars for display math"
        assert part.count("$$") % 2 == 0, "Unclosed display math"
        assert all(line.count("$") % 2 == 0 for line in part.splitlines()), "Unclosed inline math"
    entries = json.loads(pypandoc.convert_file("references.bib", "csljson", format="biblatex"))
    urls = [e["URL"] for e in entries]
    citations = re.findall(r"\[([0-9]+(?:, [0-9]+)*)\]", main)
    numbers = {int(n) for c in citations for n in c.split(", ")}
    assert numbers == set(range(1, len(entries) + 1))
    assert len(urls) == len(set(urls))
    for n, (url, item) in enumerate(zip(urls, refs.strip().split("\n\n"), strict=True), 1):
        assert item.startswith(f"[{n}] ") and f"]({url})" in item, item
    return urls


def page_markdown(md, urls, page):
    out = pypandoc.convert_text(md, "typst", format="markdown-implicit_figures",
                               extra_args=["--wrap=none"])
    out = re.sub(r"^<[^>\n]+>\n", "", out, flags=re.M)
    out = out.replace('#box(image("figures/figure1.svg"))',
                      '#align(center,image("figures/figure1.svg",width:100%))')
    out = out.replace("table.hline(),", "table.hline(stroke:0.65pt + teal),")
    def widths(match):
        name = match[2]
        if name not in WIDTHS:
            return match[0]
        values = WIDTHS[name]
        assert sum(values) == 100
        return "columns: (" + ", ".join(f"{v}%" for v in values) + ")," + match[1]
    out = re.sub(r"columns: [^\n]+(\n +align: [^\n]+\n +table\.header\(\[([^\]]+)\])",
                 widths, out)
    if "## 参考文献" in md:
        lines = out.strip().split("\n\n")
        split = (len(lines) + 1) // 2
        lines.insert(split, "#pagebreak()\n#text(weight:\"bold\",size:14pt,fill:navy)[参考文献（续）]")
        out = "\n\n".join(lines)
        return ('#set text(size:10.6pt,lang:"en")\n'
                '#set par(leading:0.68em,spacing:1.3em,justify:false,hanging-indent:1.7em)\n'
                + out)
    def citation(match):
        links = ", ".join(f'#link("{urls[int(n)-1]}")[{n}]' for n in match[1].split(", "))
        return r'#box(text(size:9pt,fill:teal)[\[' + links + r'\]])'
    out = re.sub(r"\\\[([0-9]+(?:, [0-9]+)*)\\\]", citation, out)
    if page == 1:
        out = re.sub(r"^= (.+?)\n#emph\[(.+)\]", r"""#align(center)[
#text(font:sans,weight:"bold",size:15.6pt,fill:navy)[\1]\
#v(2pt)
#text(size:11.4pt,fill:teal)[\2]
]""", out)
    if page == 2:
        out = re.sub(r"^#strong\[图 1.+", r"#block(inset:(x:5pt))[#set text(size:9.3pt,fill:soft)\n#set par(leading:0.68em)"+"\n"+r"\g<0>]", out, flags=re.M)
    if "## 6 实验结果" in md or "### 6.3 " in md:
        out = ('#set table(inset:(x:4pt,y:4.2pt))\n'
               '#show figure.where(kind:table): set text(size:9pt)\n'
               '#set par(leading:0.65em,spacing:0.8em)\n' + out)
    return out


def main():
    source = Path("paper.md").read_text()
    urls = check_sources(source)
    figures()
    title = source.splitlines()[0].removeprefix("# ")
    pages = source.split("<!-- page -->")
    doc = Path("layout.typ").read_text() + '\n#set document(title:"' + title + '")\n'
    doc += "\n#pagebreak()\n".join(
        "#[\n" + page_markdown(md.strip(), urls, i) + "\n]"
        for i, md in enumerate(pages, 1))
    typst.compile(doc.encode(), root=str(HERE), output="BiCoSkill.pdf", timestamp=EPOCH)
    print(f"Generated BiCoSkill.pdf with {len(urls)} references and bilingual figures.")


if __name__ == "__main__":
    main()
