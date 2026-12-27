#let fg = rgb("#132b3b")
#let sub = rgb("#465e6a")
#let action = rgb("#00685e")
#let signal = rgb("#9e4226")
#let band = rgb("#e5efed")
#let pale = rgb("#f0f5f5")
#let rule = rgb("#b7c9cd")
#let sans = "DejaVu Sans"
#let serif = "Libertinus Serif"
#let book = json("numbers.json")
#let repository = "https://github.com/kaiwen123-yang/SplatGain"
#let setup(doc) = {
  set document(title:"Joint camera and surface updates for RGB-D Gaussian mapping", author:"SplatGain research project")
  set page(paper:"us-letter", margin:(left:16mm,right:16mm,top:18mm,bottom:17mm),
    header:context [
      #set text(font:sans,size:7.6pt,fill:sub)
      #text(weight:"bold",fill:action)[SPLATGAIN] #h(4pt) / #h(4pt) ROBOTIC MAPPING
      #h(1fr)
      RESEARCH DRAFT #h(5pt) · #h(5pt) DECEMBER 2026
      #v(2pt)
      #line(length:100%,stroke:.6pt+rule)
    ],
    footer:context [
      #line(length:100%,stroke:.6pt+rule)
      #v(2pt)
      #set text(font:sans,fill:sub,size:7.5pt)
      #link(repository)[github.com/kaiwen123-yang/SplatGain]
      #h(1fr) Methods and experimental evidence #h(7pt) / #h(7pt)
      #text(weight:"bold",fill:fg)[#counter(page).display("1")]
    ])
  set text(font:serif, size:10pt,lang:"en",fill:fg)
  set par(leading:.47em,spacing:.68em,justify:true)
  set math.equation(numbering:none)
  show math.equation.where(block:true):set text(size:9.9pt)
  show link: set text(fill:action)
  doc
}

#let section(n,title) = block(width:100%,above:0pt,below:9pt,[
  #set par(justify:false,leading:.35em)
  #text(font:sans,fill:action,weight:"bold",size:10pt)[#n]
  #h(9pt)
  #text(weight:"bold",size:19.4pt,fill:fg)[#title]
])
#let topic(title) = block(above:7pt,below:4pt,[
  #set par(justify:false)
  #text(font:sans,size:9.4pt,fill:action,weight:"bold")[#title]
])
#let small(doc,size:8.1pt,tone:sub) = block(above:3.8pt,below:6.2pt,[
  #set par(justify:false,leading:.44em)
  #text(size:size,font:sans,fill:tone)[#doc]
])
#let twin(a,b) = grid(columns:(1fr,1fr),gutter:6.2mm,a,b)
#let panel(x) = block(width:100%,inset:(x:10pt,y:8pt),fill:pale,above:6pt,below:7pt,[
  #set par(justify:false,leading:.4em)
  #text(size:9.8pt,fill:fg)[#x]
])
#let cite(n) = text(fill:action)[#box[\[#n\]]]
#let path(p,n) = link(repository+"/blob/df7948629c51f340949311223b604a13edf85b40/"+p)[#n]
#let evidence(p,n) = path("results/"+p,n)
#let caption(n,body)=small([#text(weight:"bold",fill:fg)[Fig. #n.] #body])
#let row-image(labels,src)=block(width:100%,above:5pt,below:0pt,[
  #grid(columns:(1fr,1fr,1fr,1fr),gutter:3pt,
        ..labels.map(q=>align(center,text(font:sans,weight:"bold",size:8.3pt,fill:sub,q))))
  #v(2pt)
  #image("visuals/"+src,width:100%)
])

#let gridtable(key,select:none,widths:none,size:8pt,accent:(),ys:3.15pt,xs:3pt) = {
  let record=book.at(key)
  let header=record.head
  let lines=if select==none {record.rows} else {select.map(i=>record.rows.at(i))}
  let head=header.map(h=>text(font:sans,size:size*.96,weight:"bold",fill:fg,h))
  let cellwidths=if widths==none {(1fr,)+range(header.len() - 1).map(k=>auto)} else {widths}
  let content=lines.map(r=>r.enumerate().map(((i,x))=>
    text(font:sans,size:size,weight:if i==0 and accent.contains(r.at(0)) {"bold"} else {"regular"},fill:fg,x)))
  block(above:4pt,below:3pt,width:100%,
    table(columns:cellwidths,
       inset:(x:xs,y:ys),align:(x,y)=>if x==0 {left+horizon} else {right+horizon},
       fill:(x,y)=>if y==0 {band} else if accent.contains(lines.at(y - 1).at(0)) {pale} else {none},
       stroke:none,
       table.hline(stroke:.75pt+action),..head,table.hline(stroke:.45pt+rule),
       ..content.flatten(), table.hline(stroke:.55pt+sub)))
}
#let tabtitle(n,body) = block(above:6pt,below:2pt,[
  #set par(leading:.42em,justify:false)
  #text(font:sans,weight:"bold",size:8.7pt,fill:action)[Table #n]
  #h(4pt)
  #text(font:sans,weight:"bold",size:8.7pt)[#body]
])
#let ref(n,b,url) = block(above:2.9pt,below:0pt,[
  #set par(justify:false,leading:.28em)
  #set text(size:8.5pt)
  #grid(columns:(18pt,1fr),[#link(url)[\[#n\]]],[#b])
])
