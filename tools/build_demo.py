"""Build a local, self-contained HTML demo from the static site."""
from pathlib import Path
import base64
ROOT=Path(__file__).resolve().parents[1]
docs=ROOT/'docs'
html=(docs/'index.html').read_text()
model=(docs/'model.js').read_text().replace('export function ','function ')
app=(docs/'app.js').read_text().replace("import {parseWeights,predict} from './model.js';",'')
weights=base64.b64encode((docs/'weights.bin').read_bytes()).decode()
metrics=(docs/'metrics.json').read_text()
loader="const offlineBytes=Uint8Array.from(atob('"+weights+"'),c=>c.charCodeAt(0));"
app=app.replace("const response=await fetch('./weights.bin');if(!response.ok)throw Error('Model unavailable');weights=parseWeights(await response.arrayBuffer());","weights=parseWeights(offlineBytes.buffer);")
app=app.replace("const r=await fetch('./metrics.json');if(r.ok){const m=await r.json();","const r={ok:true};if(r.ok){const m="+metrics+";")
html=html.replace('<script type="module" src="./app.js"></script>','<script type="module">\n'+loader+'\n'+model+'\n'+app+'\n</script>')
(ROOT/'demo.html').write_text(html)
