"""Generate a standalone chart from the saved playoff scores."""

import json
from pathlib import Path

import pandas as pd

COLUMNS = [
    "player",
    "map",
    "swing",
    "predicted",
    "rating",
    "rating_proxy",
    "without_swing",
    "match",
]

TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Playoff estimates · OpenRating</title>
<style>
:root{color-scheme:dark;--card:#1b222a;--border:#303945;--foreground:#ebf1f8;--muted-foreground:#a2afbf;--chart-2:#56dbb1;--radius:6px;--font-sans:system-ui,sans-serif}
html{background:#10141a;color:var(--foreground);font:15px/1.5 var(--font-sans)}
main{max-width:860px;margin:6% auto;padding:20px}
a{color:var(--chart-2)}p{color:var(--muted-foreground)}
h1{letter-spacing:-.04em;margin:4px 0}
</style>
<main>
<a href="https://github.com/axel0806/openrating">OpenRating</a>
<h1>How close were the estimates?</h1>
<p>Choose a metric and point to a player score to inspect it. Each dot represents one player on one map. Swing is measured in percentage points per round.</p>
<style>*{box-sizing:border-box}body{margin:0}header,footer{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:13px}header{margin-bottom:10px}select{font:inherit;background:var(--card);border:1px solid var(--border);color:var(--foreground);border-radius:var(--radius);padding:5px 8px}svg{display:block;width:100%;height:288px;overflow:visible}footer{font-size:12px;color:var(--muted-foreground)}#details{font-size:13px;margin:6px 0;min-height:22px;font-variant-numeric:tabular-nums}circle{cursor:pointer}circle:hover{stroke:var(--foreground);stroke-width:2px}svg text{font:11px var(--font-sans);fill:var(--muted-foreground)}</style>
<header><strong>Cologne playoffs · 190 player-map scores</strong><select id="mode" aria-label="Estimate"><option value="3">Round Swing</option><option value="5">Rating with Swing</option><option value="6">Rating without Swing</option></select></header>
<svg role="img" aria-label="Published values horizontally, predictions vertically. The diagonal marks perfect agreement."></svg>
<div id="details" aria-live="polite"></div><footer><span>Dashed line = exact agreement</span><span id="err"></span></footer>
<script>
const data=__DATA__,svg=document.querySelector('svg'),mode=document.querySelector('select'),details=document.querySelector('#details')
function draw(){
 const m=+mode.value,s=m===3,obs=s?2:4,lo=s?-10:0,hi=s?15:2.5,gap=s?5:.5,w=svg.clientWidth-48,h=229,X=x=>36+w*(x-lo)/(hi-lo),Y=y=>19+h-h*(y-lo)/(hi-lo)
 let a='<text x="2" y="10">Estimated '+(s?'(pp)':'rating')+'</text><text x="'+(36+w/2)+'" y="285" text-anchor="middle">Published '+(s?'(pp)':'rating')+'</text>'
 for(let v=lo;v<=hi;v+=gap)a+='<path d="M36 '+Y(v)+'h'+w+' M'+X(v)+' 19v'+h+'" stroke="var(--border)"/><text x="28" y="'+(Y(v)+4)+'" text-anchor="end">'+v+'</text><text x="'+X(v)+'" y="265" text-anchor="middle">'+v+'</text>'
 a+='<path d="M36 248 L'+(36+w)+' 19" fill="none" stroke="var(--foreground)" opacity=".55" stroke-dasharray="4 4"/>'
 let mae=0,worst=0
 data.forEach((d,i)=>{const e=Math.abs(d[m]-d[obs]);mae+=e;if(e>Math.abs(data[worst][m]-data[worst][obs]))worst=i;a+='<circle cx="'+X(d[obs])+'" cy="'+Y(d[m])+'" r="3.6" fill="var(--chart-2)" opacity=".76" data-i="'+i+'"/>'})
 svg.innerHTML=a
 function show(i){const d=data[i];details.textContent=d[0]+' · '+d[1]+' · match '+d[7]+'    /    '+d[obs].toFixed(2)+' published, '+d[m].toFixed(2)+' estimated'+(i===worst?'  (largest miss)':'')}
 show(worst)
 svg.onpointermove=svg.onclick=e=>{if(e.target.dataset.i)show(+e.target.dataset.i)}
 document.querySelector('#err').textContent='Mean absolute error '+(mae/data.length).toFixed(s?2:4)+(s?' pp':'')
}
mode.onchange=draw;window.onresize=draw;draw()
</script>
<p><a href="https://github.com/axel0806/openrating/blob/main/METHODS.md">Read the methodology</a> · <a href="https://github.com/axel0806/openrating/blob/main/playoffs.csv">Inspect all scores and sources</a></p>
</main></html>"""


if __name__ == "__main__":
    frame = pd.read_csv("playoffs.csv")[COLUMNS]
    data = json.dumps(frame.values.tolist(), allow_nan=False).replace("<", "\\u003c")
    Path("explorer.html").write_text(
        TEMPLATE.replace("__DATA__", data) + "\n", encoding="utf-8"
    )
