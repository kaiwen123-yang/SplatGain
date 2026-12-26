#let ink = rgb("#102b44")
#let accent = rgb("#14598b")
#let secondary = rgb("#506273")
#let sea = rgb("#006d64")
#let faint = rgb("#e6f0f6")
#let rule = rgb("#bdcedc")
#let warm = rgb("#984426")
#let sans = "DejaVu Sans"

#let report(body) = {
  set document(title: "SplatGain • Joint pose and surface decisions in RGB-D Gaussian mapping",
               author: "SplatGain research project")
  set text(font: "Libertinus Serif", size: 10.5pt, fill: ink, lang: "en")
  set par(leading: 0.53em, justify: true, spacing: .70em)
  set page(width: 215.9mm, height: 279.4mm, margin: (x: 16.4mm, top: 18.7mm, bottom: 17.5mm),
    header: context [
      #set text(font: sans, size: 8pt, fill: secondary)
      #text(fill: accent, weight: "bold")[SPLATGAIN] #h(4pt) / #h(4pt) ROBOT MAPPING
      #h(1fr) TECHNICAL STUDY #h(3pt) · #h(3pt) 26 DEC 2026
      #v(2.5pt)#line(length: 100%, stroke: .55pt+rule)
    ],
    footer: context [
      #line(length: 100%, stroke: .55pt+rule)
      #v(2pt)
      #set text(font: sans, size: 7.6pt, fill: secondary)
      #link("https://github.com/kaiwen123-yang/SplatGain")[github.com/kaiwen123-yang/SplatGain]
      #h(1fr) Working paper #h(7pt) / #h(7pt) #counter(page).display("1")
    ])
  set math.equation(numbering: none)
  show math.equation.where(block:true): set text(size: 10.2pt)
  show link: set text(fill: accent)
  body
}

#let h1(num,s) = {
  block(width:100%,above:0pt,below:10pt,[
    #text(font:sans,size:10pt,weight:"bold",fill:accent)[#num]
    #h(8pt)
    #text(font:"Libertinus Serif",size:20pt,weight:"bold",fill:ink)[#s]
  ])
}
#let h2(s) = block(above:8pt,below:4pt,[
  #text(font:sans,size:9.5pt,weight:"bold",fill:accent)[#s]
])
#let cap(body) = block(above:4pt,below:7pt,[
  #set par(justify:false,leading:.45em)
  #text(font:sans,size:8pt,fill:secondary)[#body]
])
#let pair(left,right) = grid(columns:(1fr,1fr),gutter:6.5mm,left,right)
#let panel(heading,body) = block(width:100%,fill:faint,inset:(x:11pt,y:8pt),above:9pt,below:9pt,[
  #set par(leading:.43em,justify:false)
  #text(font:sans,fill:accent,size:8.5pt,weight:"bold")[#heading]
  #v(2pt)
  #text(size:10pt,fill:ink)[#body]
])
#let tab(widths,head,..data) = {
  set text(size:9pt)
  let cells = data.pos()
  table(
    columns:widths,
    inset:(x:4pt,y:3.3pt),
    align:(col,row)=> if col==0 {left+horizon} else {right+horizon},
    fill:(col,row)=> if row==0 {faint} else {none},
    stroke:none,
    table.hline(stroke:.65pt+accent),
    ..head.map(it=>text(weight:"bold",fill:ink,it)),
    table.hline(stroke:.4pt+rule),
    ..cells,
    table.hline(stroke:.6pt+accent),
  )
}
#let cite(n) = text(fill:accent)[#box[\[#n\]]]
#let evidence(path) = link("https://github.com/kaiwen123-yang/SplatGain/blob/aa9ad79d00dac6d7644cfbf79991e709913e15b2/results/"+path)[#path]
