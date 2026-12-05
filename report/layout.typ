#set document(title: "When does soft routing improve a decision tree?",
  author: ("Gebreslassie Teklu Reda", "Gilad Sarusi"))
#set page(paper: "a4", margin: (x: 23mm, top: 20mm, bottom: 20mm),
  footer: context align(right, text(size: 9pt, fill: rgb("#58656a"), counter(page).display())))
#set text(font: ("Times New Roman", "Libertinus Serif"), size: 11.5pt, fill: rgb("#182a30"))
#set par(justify: false, leading: 0.52em, spacing: 0.76em)
#set heading(numbering: none)
#show heading.where(level: 1): it => block(above: 0pt, below: 10pt,
  text(size: 21pt, weight: "bold", fill: rgb("#193d48"), it.body))
#show heading.where(level: 2): it => block(above: 11pt, below: 4pt,
  text(size: 14pt, weight: "bold", fill: rgb("#193d48"), it.body))
#set table(stroke: none, inset: (x: 7pt, y: 3pt),
  fill: (x, y) => if y == 0 { rgb("#dbe9ec") } else if calc.even(y) { rgb("#f2f5f6") })
#show table: set text(size: 10.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#show table.hline: set table.hline(stroke: 0.5pt + rgb("#a5b9bc"))
#show math.equation.where(block: true): set block(above: 6pt, below: 6pt)
