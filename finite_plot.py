"""Rebuild the finite-range comparison from the independent audit JSON."""
from math import log2, log10
from pathlib import Path
import json

out = Path(__file__).with_name("results")
data = json.loads((out/"finite_range.json").read_text(encoding="utf-8"))
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 470" font-family="Arial, sans-serif">',
     '<title>Finite integer decisions below and at the risk floor</title>',
     '<rect width="1080" height="470" fill="white"/>']
ink,muted,blue,amber = '#182d43','#415769','#116e75','#b34723'


def text(x,y,msg,size=14,anchor='start',color=ink,bold=400):
    s.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{msg}</text>')


def line(x1,y1,x2,y2,color='#d8e2e8',style=''):
    s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" {style}/>')


def curve(points,color=blue,shade=False):
    tag = 'polygon' if shade else 'polyline'
    coords = " ".join(f"{x:.3f},{y:.3f}" for x,y in points)
    s.append(f'<{tag} points="{coords}" fill="{("#e1f1f0" if shade else "none")}" stroke="{("none" if shade else color)}" stroke-width="2.2"/>')


text(34,34,"What happens when the candidate range grows?",23,bold=700)
text(34,59,"Gaussian noise SD 0.34 periods    /    integer candidates −L to L    /    conditional error controlled for every candidate",15,color=muted)
text(34,101,"A    Below the floor   ·   1% error limit",17,bold=700)
text(557,101,"B    At the floor   ·   2.578% error limit",17,bold=700)
text(34,125,"Decay rate  −log(V) / L²",14,color=muted)
text(557,125,"Worst-state coverage V   ·   logarithmic scale",14,color=muted)
for right in (False,True):
    x0=616 if right else 82
    x=lambda L:x0+(log2(L)-3)*59
    y=(lambda v:149-log10(v)*51) if right else (lambda v:353-(v-.60)*240)
    rows=[r for r in data["at_floor" if right else "rows"] if r['L']>=8]
    bounds=['lower','upper'] if right else ['rate_lower','rate_upper']
    bands=[[(x(r['L']),y(r[b])) for r in rows] for b in bounds]
    curve(bands[0]+bands[1][::-1],shade=True)
    for v in ([1,.1,.01,.001,.0001] if right else [.6,.8,1,1.2,1.4]):
        line(x0,y(v),x(1024),y(v))
        text(x0-10,y(v)+4,f"{v:g}" if right else f"{v:.1f}",13,"end",muted)
    for L in [8,16,32,64,128,256,512,1024]:
        text(x(L),376,str(L),13,'middle',muted)
    text(x0+207,400,"Candidate radius L",14,"middle")
    for b in bands:
        curve(b)
    if right:
        for r in rows:
            if 'coverage' in r:
                s.append(f'<circle cx="{x(r["L"])}" cy="{y(r["coverage"])}" r="4.3" fill="{amber}" stroke="white" stroke-width="1"/>')
    else:
        rate=data['limit_rate']
        line(x0,y(rate),x(1024),y(rate),amber,'stroke-width="2" stroke-dasharray="6 4"')
        text(x(1024)-4,y(rate)-13,"Limit 1.17742",14,"end",amber,700)
line(34,416,1046,416)
s.append('<rect x="43" y="432" width="26" height="14" fill="#e1f1f0" stroke="#116e75"/>')
text(81,444,"Analytic bounds",14)
line(270,439,304,439,amber,'stroke-width="2" stroke-dasharray="6 4"')
text(315,444,"Predicted limit",14)
s.append(f'<circle cx="569" cy="439" r="4" fill="{amber}"/>')
text(583,444,"Coverage of explicit intervals by direct integration",14)
s.append('</svg>')
(out/'finite_range.svg').write_text("\n".join(s),encoding="utf-8")
