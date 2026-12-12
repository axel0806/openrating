"""Build the offline before-and-after inspector from the published state table."""

import json
from pathlib import Path

import pandas as pd

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Round Swing · OpenRating</title>
<style>
:root{color-scheme:dark;--card:#161e27;--border:#2a3541;--foreground:#eff6fc;--muted-foreground:#9babbc;--chart-2:#56dbb1;--radius:6px;--font-sans:system-ui,sans-serif}
html{background:#0d1218;color:var(--foreground);font:15px/1.5 var(--font-sans)}
main{max-width:850px;margin:5% auto;padding:16px}
a{color:var(--chart-2)}p{color:var(--muted-foreground)}
h1{letter-spacing:-.04em;margin:4px 0}
</style>
<main><a href="https://github.com/axel0806/openrating">OpenRating</a>
<h1>What was the kill worth?</h1>
<p>Choose a situation to compare the team's chances before and after the kill. The change is the total credit available before splitting it between players.</p>
<!--chart-->
<style>
*{box-sizing:border-box}body{margin:0}section{font-size:13px;font-variant-numeric:tabular-nums}
form{display:flex;gap:8px;align-items:end;flex-wrap:wrap;margin-bottom:16px}label,small{font-size:12px;color:var(--muted-foreground)}
label{flex:1}select{display:block;color:var(--foreground);margin-top:4px;background:var(--card);border:1px solid var(--border);font:inherit;font-size:13px;border-radius:var(--radius);padding:6px 5px;width:100%;min-width:49px}
.line{display:grid;grid-template-columns:74px 1fr 72px;gap:8px;align-items:center;min-height:33px}
.track{height:9px;border-radius:3px;background:var(--border);position:relative}
.seg{position:absolute;background:var(--chart-2);height:9px;border-radius:2px}
.seg:before,.seg:after{content:'';position:absolute;top:-2px;left:-2px;width:3px;height:13px;border-radius:2px;background:var(--foreground)}
.seg:after{left:auto;right:-2px;background:var(--chart-2)}
.line b{text-align:right;font-size:12px;color:var(--chart-2)}
#bars>.line:first-child{color:var(--muted-foreground);font-size:12px;min-height:20px}
.scale{display:flex;justify-content:space-between}
details{border-bottom:1px solid var(--border)}summary{cursor:pointer;list-style:none}summary:hover{color:var(--chart-2)}details div.info{color:var(--muted-foreground);padding:0 0 9px;line-height:1.55;font-size:12px}summary::-webkit-details-marker{display:none}
small{display:block;margin-top:12px;line-height:1.5}
@media(max-width:550px){label{flex-basis:28%}}
</style>
<section><form id="filters">
<label>Kill by<select id="team"><option>T</option><option>CT</option></select></label>
<label>Ts alive<select id="t"></select></label>
<label>CTs alive<select id="ct"></select></label>
<label>Bomb<select id="bomb"><option value="0">Before plant</option><option value="1">Planted</option></select></label>
<label>T buy<select id="tb"></select></label><label>CT buy<select id="cb"></select></label>
</form>
<div id="bars"></div>
<small>White marks the starting win chance. Green shows the gain in percentage points. Select a map to inspect the observed rounds behind the estimates.</small></section>
<script>
const values=__DATA__,maps=['Anubis','Mirage','Dust2','Inferno','Overpass','Ancient','Nuke'],el=id=>document.getElementById(id)
for(let id of ['t','ct']) for(let n=5;n>=1;n--)el(id).add(new Option(n,n))
for(let id of ['tb','cb']) ['Full','Partial','Eco'].forEach((v,i)=>el(id).add(new Option(v,2-i)))
function render(){
 const num=id=>Number(el(id).value),isT=el('team').value==='T',t=num('t'),c=num('ct')
 function state(i,a,b){
   if(!a||!b)return [1,'Model endpoint']
   const [p,n,w]=values[450*i+(a-1)*90+(b-1)*18+num('bomb')*9+num('tb')*3+num('cb')]
   return [isT?p:1-p,n?((isT?w:n-w)+' wins in '+n+' observed rounds'):'No observed rounds']
 }
 const pct=x=>(100*x).toFixed(2)+'%'
 let out='<div class="line"><span>Map</span><span class="scale"><span>0%</span><span>50%</span><span>100%</span></span><span style="text-align:right">Gain</span></div>'
 maps.forEach((name,i)=>{
    const [a,x]=state(i,t,c),[b,y]=state(i,t-Number(!isT),c-Number(isT))
    out+='<details '+(i===1?'open':'')+'><summary><div class="line"><span>'+name+'</span><span class="track"><span class="seg" style="left:'+pct(a)+';width:'+pct(b-a)+'"></span></span><b>+'+((b-a)*100).toFixed(2)+' pp</b></div></summary><div class="info">Before '+pct(a)+' · '+x+'<br>After '+pct(b)+' · '+y+'</div></details>'
 })
 el('bars').innerHTML=out
}
el('filters').onchange=render
render()
</script>
<!--end-->
<p>Estimates use 179 maps in Cologne and Astana. Observed counts are from these two events. HLTV's full reference data are unavailable. The model treats eliminating the final opponent as decisive even after a plant. <a href="https://github.com/axel0806/openrating/blob/main/RESEARCH.md">Methods and limits</a></p></main></html>"""

if __name__ == "__main__":
    df = pd.read_csv("probabilities.csv")
    data = [
        [p, int(n), int(w)] for p, n, w in df[["fitted", "rounds", "t_wins"]].values
    ]
    Path("win_chart.html").write_text(
        PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))) + "\n",
        encoding="utf-8",
    )
