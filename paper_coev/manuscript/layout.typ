#let navy = rgb("#153349")
#let teal = rgb("#006d68")
#let soft = rgb("#547081")
#let sans = ("DejaVu Sans", "Noto Sans CJK SC")
#let rule = 0.45pt + rgb("#bcd2d6")
#set page(paper:"a4", margin:(x:20mm,top:21mm,bottom:20mm),
  header: [
    #set text(font:sans, size:8.2pt, fill:soft)
    #text(fill:teal,weight:"bold")[BiCoSkill] #h(5pt) 大语言模型与多智能体技能库的协同演化
    #h(1fr) 论文草稿 #h(4pt) / #h(4pt) 2026.12
    #v(-3pt)
    #line(length:100%,stroke:rule)
  ],
  footer: [
    #line(length:100%,stroke:rule)
    #v(-3pt)
    #set text(font:sans, size:8pt,fill:soft)
    RSI-STAR #h(4pt) / #h(4pt) Cooperative multi-agent learning #h(1fr)
    #context [#counter(page).display() #h(3pt) / #h(3pt) #counter(page).final().first()]
  ])
#set text(font:("Libertinus Serif","Noto Serif CJK SC"),size:11.9pt,lang:"zh",fill:rgb("#172e3b"))
#set par(justify:true,leading:1.00em,spacing:1.57em)
#set enum(indent:0.2em,body-indent:0.55em,spacing:0.9em)
#show heading: set text(font:sans,fill:navy,weight:"bold")
#show heading.where(level:2): set text(size:15.7pt)
#show heading.where(level:3): set text(size:12.6pt,fill:teal)
#show heading: set block(above:1.68em,below:1.07em)
#show strong: set text(fill:navy,weight:"bold")
#show link: set text(fill:teal)
#show math.equation.where(block:true): set text(size:11.6pt)
#show math.equation.where(block:true): set block(above:1em,below:1em)
#set table(stroke:(rest:none,bottom:rule),inset:(x:5pt,y:5.8pt),
  fill:(x,y)=> if y==0 {rgb("#dcedec")} else if calc.even(y) {rgb("#f5f8fa")})
#show table.cell.where(y:0): set text(weight:"bold",fill:navy)
#show figure.where(kind:table): set text(size:9.7pt)
#show figure.where(kind:table): set par(justify:false,leading:0.66em)
#show figure: set block(above:0.94em,below:0.98em)
