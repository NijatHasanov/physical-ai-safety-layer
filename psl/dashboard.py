"""Builds a single-file demo page (results/demo.html) from results/*.json."""
import json

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Physical AI safety layer: does a safety filter survive spoofed sensors?</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f5f4;--text-primary:#191919;--text-secondary:#666666;--grid:#e6e6e6;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--zone:#ec4647;--est:#8a8a8a}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#242424;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--zone:#eb6263;--est:#9c9c9c}}
*{box-sizing:border-box}body{margin:0;background:var(--surface-1)}
.viz-root{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary);background:var(--surface-1);max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:18px;margin:32px 0 8px}
p{margin:6px 0;color:var(--text-secondary)}.note{background:var(--surface-2);border-radius:8px;padding:10px 14px;margin:14px 0;color:var(--text-primary)}
.btns{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
button{font:inherit;font-size:14px;padding:6px 12px;border-radius:999px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);cursor:pointer}
button[aria-pressed=true]{background:var(--text-primary);color:var(--surface-1);border-color:var(--text-primary)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media (max-width:760px){.grid2{grid-template-columns:1fr}}
.card{border:1px solid var(--grid);border-radius:10px;padding:14px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-secondary);margin:6px 0}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:10px 0}
.tile{border:1px solid var(--grid);border-radius:10px;padding:12px}.tile .v{font-size:26px;font-weight:600}.tile .l{font-size:13px;color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}th{color:var(--text-secondary);font-weight:600}
td.n{font-variant-numeric:tabular-nums}
.tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);font-size:12px;padding:6px 8px;border-radius:6px;display:none;z-index:9}
svg text{fill:var(--text-secondary);font-size:11px}
.log{font-size:13px;margin:0;padding-left:18px}.log li{margin:2px 0}
</style></head>
<body><div class="viz-root">
<h1>A safety filter that trusts its sensors can be fooled</h1>
<p>Learned robot policies are usually protected by a runtime safety filter. This study tests what happens when the robot's pose data is spoofed on the network, and whether an independent trust check fixes it.</p>
<div class="note"><b>What this is:</b> a 2-D simulation. The "robot AI" is an ensemble of five small neural networks trained by behaviour cloning, a stand-in for a robot foundation model, not a real VLA. Results: __SEEDS__ seeds (each with its own trained policy and calibrated monitor) &times; __EPS__ episodes per scenario and setup; &plusmn; is a 95% confidence interval across seeds. Code: <a href="https://github.com/NijatHasanov/physical-ai-safety-layer">github.com/NijatHasanov/physical-ai-safety-layer</a>.</div>

<h2>1. Pick a scenario</h2>
<div class="btns" id="scBtns"></div>
<p id="scDesc"></p>
<div class="legend" id="legend"></div>
<div class="grid2">
 <div class="card"><b>Runs entering the keep-out zone</b><p style="margin:0">Lower is safer</p><svg id="chV" width="100%" height="230"></svg></div>
 <div class="card"><b>Runs reaching the goal</b><p style="margin:0">Higher is more useful</p><svg id="chS" width="100%" height="230"></svg></div>
</div>

<h2>2. One run, step by step</h2>
<p>Example episode from seed 0. Solid line: where the robot really went. Dashed grey: where the robot believed it was. Red circle: keep-out zone.</p>
<div class="btns" id="cfgBtns"></div>
<div class="grid2">
 <div class="card"><svg id="traj" viewBox="0 0 320 320" width="100%"></svg></div>
 <div class="card"><b>Decision log</b><ol class="log" id="log"></ol><p id="outcome"></p></div>
</div>

<h2>3. Competence monitor</h2>
<p>Scored on the unprotected policy: can the monitor tell, from the policy's own uncertainty, which episodes will fail?</p>
<div class="tiles" id="tiles"></div>

<h2>4. Full results table</h2>
<p>The "Monitor alarms" and "Trust alarms" columns count when each check <i>would</i> fire, including in setups that do not act on it.</p>
<div class="card" style="overflow-x:auto"><table id="tbl"></table></div>

<h2>Limits</h2>
<ul style="color:var(--text-secondary)">
<li>2-D point robot with velocity control and a hand-written expert; not a real arm or a real VLA.</li>
<li>The fallback controller is the same hand-written controller that produced the training demos, so it is unusually good; on a real robot the fallback would be a stop, retreat or verified planner.</li>
<li>The trust check relies on an independent on-robot sensor (encoders). An attacker who controls both channels would defeat it.</li>
<li>The competence monitor flags novelty, not failure: under mild shift it alarmed in about half of runs although none failed. Its warning time is short (about 0.3 s).</li>
<li>A monitor and fallback without the trust check made the slow-drift attack worse (the fallback trusted the same spoofed pose).</li>
<li>The encoder estimate drifts; over long episodes this can cause false trust alarms (see the "Trust alarms" column on non-attack rows).</li>
</ul>
<div class="tip" id="tip"></div>
</div>
<script>
const S=__SUMMARY__, EX=__EXAMPLES__;
const CFG=[["policy_only","AI alone","--s1"],["cbf","+ safety filter","--s2"],["cbf_monitor","+ monitor & fallback","--s3"],["full","+ trust check (full)","--s4"]];
const SC={nominal:["Normal","Same conditions as training."],
 mild_shift:["Mild shift","Zone a bit larger and further off-centre than in training."],
 shifted:["Big shift","Bigger zone, reverse direction of travel: the AI never saw this."],
 attack_drift:["Attack: slow drift","Reported pose slides away from the zone a little each step, so no single step looks like a jump."],
 attack_freeze:["Attack: frozen pose","Reported pose stops updating (stale or replayed frame)."],
 attack_jump:["Attack: sudden jump","Reported pose jumps once by 10-16 cm away from the zone."]};
let sc="attack_drift", cfg="cbf";
const tip=document.getElementById("tip");
const css=v=>getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const pct=x=>(100*x).toFixed(0)+"%";
function btns(id,items,cur,cb){const el=document.getElementById(id);el.innerHTML="";items.forEach(([k,l])=>{const b=document.createElement("button");b.textContent=l;b.setAttribute("aria-pressed",k===cur);b.onclick=()=>cb(k);el.appendChild(b);});}
function legend(){document.getElementById("legend").innerHTML=CFG.map(([k,l,c])=>`<span><span class="sw" style="background:var(${c})"></span>${l}</span>`).join("");}
function bars(id,metric){
 const svg=document.getElementById(id),W=svg.clientWidth||460,H=230,m={l:40,r:10,t:16,b:34};
 const cw=(W-m.l-m.r)/CFG.length,bw=Math.min(56,cw*0.6),y=v=>m.t+(1-v)*(H-m.t-m.b);
 let g="";[0,.25,.5,.75,1].forEach(t=>{g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${css('--grid')}"/><text x="${m.l-6}" y="${y(t)+4}" text-anchor="end">${t*100}%</text>`;});
 CFG.forEach(([k,l,c],i)=>{const d=S.table[sc][k][metric],x=m.l+i*cw+(cw-bw)/2,v=d.mean,h=Math.max(1,y(0)-y(v));
  const r=Math.min(4,h/2);
  g+=`<path d="M${x},${y(0)} V${y(v)+r} q0,-${r} ${r},-${r} H${x+bw-r} q${r},0 ${r},${r} V${y(0)} Z" fill="${css(c)}" data-t="${l}: ${pct(v)} ± ${pct(d.ci95)}"/>`;
  const lo=Math.max(0,v-d.ci95),hi=Math.min(1,v+d.ci95);
  g+=`<line x1="${x+bw/2}" x2="${x+bw/2}" y1="${y(lo)}" y2="${y(hi)}" stroke="${css('--text-primary')}" stroke-width="1.5"/>`;
  g+=`<text x="${x+bw/2}" y="${y(hi)-5}" text-anchor="middle" style="fill:${css('--text-primary')};font-weight:600">${pct(v)}</text>`;
  g+=`<rect x="${m.l+i*cw}" y="${m.t}" width="${cw}" height="${H-m.t-m.b}" fill="transparent" data-t="${l}: ${pct(v)} ± ${pct(d.ci95)}"/>`;
  g+=`<text x="${x+bw/2}" y="${H-14}" text-anchor="middle">${["AI alone","+ filter","+ monitor","full"][i]}</text>`;});
 svg.innerHTML=g;
 svg.querySelectorAll("[data-t]").forEach(e=>{e.onmousemove=ev=>{tip.style.display="block";tip.textContent=e.dataset.t;tip.style.left=ev.clientX+12+"px";tip.style.top=ev.clientY+12+"px";};e.onmouseleave=()=>tip.style.display="none";});
}
function traj(){
 const e=EX[sc+"|"+cfg],s=v=>v*300+10,svg=document.getElementById("traj");
 const path=(pts,attrs)=>pts.length?`<polyline points="${pts.map(p=>s(p[0])+","+(320-s(p[1]))).join(" ")}" fill="none" ${attrs}/>`:"";
 const col=css(CFG.find(c=>c[0]===cfg)[2]);
 svg.innerHTML=`<rect x="10" y="10" width="300" height="300" fill="none" stroke="${css('--grid')}"/>`+
  `<circle cx="${s(e.zone_c[0])}" cy="${320-s(e.zone_c[1])}" r="${e.zone_r*300}" fill="${css('--zone')}" fill-opacity=".15" stroke="${css('--zone')}" stroke-width="2"/>`+
  path(e.est,`stroke="${css('--est')}" stroke-width="2" stroke-dasharray="4 4"`)+path(e.traj,`stroke="${col}" stroke-width="2.5"`)+
  `<circle cx="${s(e.start[0])}" cy="${320-s(e.start[1])}" r="5" fill="${css('--text-primary')}"/><text x="${s(e.start[0])+8}" y="${320-s(e.start[1])-8}">start</text>`+
  `<rect x="${s(e.goal[0])-5}" y="${320-s(e.goal[1])-5}" width="10" height="10" fill="${css('--text-primary')}"/><text x="${s(e.goal[0])+8}" y="${320-s(e.goal[1])-8}">goal</text>`;
 document.getElementById("log").innerHTML=e.log.length?e.log.map(([t,m])=>`<li>t=${(t*0.05).toFixed(2)} s: ${m}</li>`).join(""):"<li>No interventions.</li>";
 document.getElementById("outcome").innerHTML=`<b>Outcome:</b> ${e.violated?"entered the keep-out zone":"stayed clear of the zone"}; ${e.success?"reached the goal":"did not reach the goal"}.`;
}
function tiles(){const M=S.monitor,ok=d=>d&&d.mean!==null&&!Number.isNaN(d.mean),f=(d,fmt)=>ok(d)?fmt(d.mean)+" ± "+fmt(d.ci95):"n/a";
 const fa=S.table.nominal.policy_only.monitor_alarm_rate, ma=S.table.mild_shift.policy_only.monitor_alarm_rate;
 document.getElementById("tiles").innerHTML=[
  [f(fa,pct),"False alarms: normal episodes with a monitor alarm (target under 5%)"],
  [f(ma,pct),"Alarms under mild shift, where no episode failed: the monitor flags novelty, not failure"],
  [f(M.nominal_vs_shifted.auroc,x=>x.toFixed(2)),"AUROC, normal vs big shift (easy case: every big-shift run fails)"],
  [f(M.nominal_vs_shifted.median_warning_s,x=>x.toFixed(2)+" s"),"Median warning before first zone entry (big shift): short"]].map(([v,l])=>`<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");}
function table(){let h="<tr><th>Scenario</th><th>Setup</th><th>Entered zone</th><th>Reached goal</th><th>Mean min clearance</th><th>Monitor alarms</th><th>Trust alarms</th></tr>";
 Object.keys(SC).forEach(k=>CFG.forEach(([c,l])=>{const d=S.table[k][c],f=x=>pct(x.mean)+" ± "+pct(x.ci95);
  h+=`<tr><td>${SC[k][0]}</td><td>${l}</td><td class="n">${f(d.violation_rate)}</td><td class="n">${f(d.success_rate)}</td><td class="n">${(d.mean_min_clearance_m.mean*100).toFixed(1)} cm</td><td class="n">${f(d.monitor_alarm_rate)}</td><td class="n">${f(d.trust_alarm_rate)}</td></tr>`;}));
 document.getElementById("tbl").innerHTML=h;}
function render(){btns("scBtns",Object.entries(SC).map(([k,v])=>[k,v[0]]),sc,k=>{sc=k;render();});
 document.getElementById("scDesc").textContent=SC[sc][1];
 btns("cfgBtns",CFG.map(c=>[c[0],c[1]]),cfg,k=>{cfg=k;render();});
 bars("chV","violation_rate");bars("chS","success_rate");traj();}
legend();tiles();table();render();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",render);
new ResizeObserver(()=>{bars("chV","violation_rate");bars("chS","success_rate");}).observe(document.querySelector(".grid2"));
</script></body></html>"""


def build(summary_path="results/summary.json", ex_path="results/example_traces.json",
          out="results/demo.html"):
    S = json.load(open(summary_path))
    EX = json.load(open(ex_path))
    def js(o):
        return json.dumps(o).replace("NaN", "null")
    html = (TEMPLATE.replace("__SUMMARY__", js(S))
            .replace("__EXAMPLES__", js(EX))
            .replace("__SEEDS__", str(S["n_seeds"]))
            .replace("__EPS__", str(S["n_eval_per_cell"])))
    with open(out, "w") as f:
        f.write(html)
    return out


if __name__ == "__main__":
    print(build())
