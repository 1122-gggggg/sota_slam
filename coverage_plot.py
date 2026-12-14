"""Render the two analytic limits, without a plotting dependency."""
from pathlib import Path
from math import log10
import json

out = Path(__file__).with_name("results")
rows = json.loads((out/"coverage_limit.json").read_text())["rows"]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 463" font-family="Arial, sans-serif">',
       '<title>Conditional risk and the upper bound on joint coverage</title>',
       '<rect width="1000" height="463" fill="white"/>']
ink, grey, red, teal = "#142e42", "#466077", "#b34424", "#006f73"


def label(x,y,t,size=14,anchor="start",color=ink,bold=400):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
               f'text-anchor="{anchor}" font-weight="{bold}">{t}</text>')


def line(x0,y0,x1,y1,color="#dce3e6",style=""):
    svg.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y1}" stroke="{color}" {style}/>')


label(38,35,"How often can a full decision be made?",24,bold=700)
label(38,62,"4 m period   /   0.85 m local noise   /   1.20 m shared drift   /   1% conditional error limit",15,color=grey)
label(38,104,"A    Infimum of conditional error",17,bold=700)
label(529,104,"B    Upper bound on decision probability",17,bold=700)
for side in (0,1):
    left = 88+side*482
    x = lambda m: left + (m-10)*390/50
    y = (lambda v: 365+v*220/70) if side else (lambda v: 365-(v-.96)*220/.14)
    svg.append(f'<rect x="{x(16.5)}" width="{x(48.5)-x(16.5)}" y="145" height="220" fill="#e5f4f3"/>')
    for value in ([-70,-56,-42,-28,-14,0] if side else [.96,.98,1.,1.02,1.04,1.06,1.08,1.10]):
        line(left,y(value),left+390,y(value))
        tick = f'10<tspan dy="-5" font-size="10">{value}</tspan>' if side else f"{value:.2f}%"
        label(left-10,y(value)+4,tick,13,"end",grey)
    for m in [10,17,28,40,48,60]:
        line(x(m),365,x(m),370,grey)
        label(x(m),386,str(m),13,"middle",grey)
    label(left+195,409,"Number of loop closures per decision",14,"middle")
    if not side:
        line(left,y(1.),left+390,y(1.),red,'stroke-dasharray="5 4" stroke-width="1.8"')
        label(x(32),135,"Positive coverage possible",13,"middle",teal)
    else:
        label(x(32),135,"Upper bound below 3 × 10⁻¹⁶",13,"middle",teal)
    pts=[]
    for row in rows:
        m=row["m"]
        if not 10<=m<=60 or (side and not row["feasible"]):
            continue
        value=log10(row["cap"]) if side else row["risk_min"]*100
        pts.append(f"{x(m):.3f},{y(value):.3f}")
        if m in (17,48,20 if side else 28):
            svg.append(f'<circle cx="{x(m)}" cy="{y(value)}" r="3.7" fill="{teal}"/>')
    svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{teal}" stroke-width="2.5"/>')
label(38,444,"Shading marks the feasible group sizes 17–48. Outside this range the coverage limit is zero, omitted on the logarithmic axis.",14,color=grey)
svg.append('</svg>')
(out/"coverage_limit.svg").write_text("\n".join(svg),encoding="utf-8")
