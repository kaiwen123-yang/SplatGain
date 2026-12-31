#let ink = rgb("#153541")
#let muted = rgb("#465e69")
#let teal = rgb("#006d62")
#let clay = rgb("#a64027")
#let wash = rgb("#eaf3f1")
#let linecolor = rgb("#cad8d6")
#let sans = "DejaVu Sans"
#let roman = "Libertinus Serif"
#let repo = "https://github.com/kaiwen123-yang/SplatGain"
#let frame = "434d90330f930f36904c8ef5d4e6a442a16afd2a"
#let evidence(file,label) = link(repo+"/blob/"+frame+"/results/v8/"+file)[#label]
#let recent(file,label) = link(repo+"/blob/"+frame+"/results/v9/"+file)[#label]
#let reference(id,label) = link("https://arxiv.org/abs/"+id)[#label]
#let setup(body) = {
  set document(title:"Camera and surface competition in RGB-D Gaussian mapping",author:"SplatGain research project")
  set page(paper:"us-letter",margin:(x:17mm,top:18.5mm,bottom:17.5mm),
    header:context [
      #set text(font:sans,size:7.5pt,fill:muted)
      #text(weight:"bold",fill:teal)[SPLATGAIN] #h(6pt) RGB-D GAUSSIAN MAPPING
      #h(1fr) RESEARCH DRAFT #h(6pt) 01 JAN 2027
      #v(2pt)
      #line(length:100%,stroke:.55pt+linecolor)
    ],
    footer:context [
      #line(length:100%,stroke:.55pt+linecolor)
      #v(3pt)
      #set text(font:sans,size:7.5pt,fill:muted)
      #link(repo)[github.com/kaiwen123-yang/SplatGain] #h(1fr)
      #text(fill:teal)[v8 + v9] #h(6pt) Methods and experimental evidence #h(9pt)
      #text(fill:ink,weight:"bold")[#counter(page).display("1")]
    ])
  set text(font:roman,size:10.9pt,fill:ink,lang:"en")
  set par(justify:true,leading:.58em,spacing:.84em)
  set math.equation(numbering:none)
  show math.equation.where(block:true):set text(size:10.4pt)
  show link:set text(fill:teal)
  body
}
#let title(n,body) = block(width:100%,above:0pt,below:8pt)[
  #set par(justify:false,leading:.36em)
  #text(font:sans,size:9pt,weight:"bold",fill:teal)[#n] #h(6pt)
  #text(size:19pt,weight:"bold")[#body]
]
#let topic(body) = block(above:8pt,below:4.4pt)[
  #set par(justify:false)
  #text(font:sans,size:9.6pt,weight:"bold",fill:ink)[#body]
]
#let twin(left,right) = grid(columns:(1fr,1fr),gutter:6.3mm,left,right)
#let note(body) = block(width:100%,inset:(x:10pt,y:7pt),fill:wash,above:7pt,below:7pt)[
  #set par(justify:false,leading:.5em,spacing:.48em)
  #set text(size:10.4pt)
  #body
]
#let small(body,size:8.1pt) = block(above:4pt,below:6pt)[
  #set par(justify:false,leading:.37em)
  #text(font:sans,size:size,fill:muted)[#body]
]
#let caption(n,body) = small([#text(fill:ink,weight:"bold")[Fig. #n.] #body],size:8pt)
#let head(n,body) = small([#text(fill:ink,weight:"bold")[Table #n.] #body],size:8.2pt)
#let matrix(widths,headers,rows,size:8.1pt) = {
  set text(font:sans,size:size)
  set par(justify:false,leading:.3em)
  table(columns:widths,stroke:none,align:(x,y)=>if x==0 {left} else {right},
    inset:(x:3.5pt,y:4pt),
    fill:(x,y)=>if y==0 {ink} else if calc.rem(y,2)==0 {rgb("#eff4f3")} else {white},
    ..headers.map(s=>text(fill:white,weight:"bold",size:size - .2pt)[#s]),..rows.flatten())
}
#let endline(body) = {
  v(1fr)
  block(width:100%,above:5pt,below:0pt,inset:(x:9pt,y:7pt),stroke:(left:2pt+teal),fill:wash)[
    #set par(justify:false,leading:.36em)
    #set text(size:9.6pt)
    #body
  ]
}
