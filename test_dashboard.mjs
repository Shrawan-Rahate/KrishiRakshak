// Optional Node 20+ check. Real HTTP to a local demo only, with a minimal DOM.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const port = Number(process.argv[2] || 8000);
assert(Number.isInteger(port) && port > 0 && port <= 65535);
const origin = 'http://127.0.0.1:' + port;
let cookie = '', prediction;
const paths = [];
async function local(path, options = {}) {
  assert.match(path, /^\/api\/[a-zA-Z0-9/-]+$/);
  paths.push(path);
  const res = await fetch(origin + path, {...options, redirect:'error',
    headers:{...options.headers, origin, cookie}});
  if (res.headers.has('set-cookie')) cookie = res.headers.get('set-cookie').split(';')[0];
  if (path === '/api/predict' && res.ok) prediction = (await res.clone().json()).prediction;
  return res;
}
const health = await (await local('/api/health')).json();
assert.equal(health.demo_mode, true, 'Start a local Phase 2 demo first');
const post = (path, body) => local(path, {method:'POST', headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)});
const phone = '0000000001';
const requestCode = await post('/api/auth/send-otp', {phone});
assert.notEqual(requestCode.status, 429, 'OTP cooldown active. Wait 30 seconds before retrying.');
assert.equal((await requestCode.json()).delivery, 'simulated');
assert.equal((await post('/api/auth/verify-otp', {phone, otp:phone.slice(-6)})).status, 200);

function element() {
  const selectors = new Map();
  return {
    style:{}, classList:{add(){}, remove(){}, toggle(){}}, children:[],
    querySelectorAll(){return [];}, setAttribute(){}, appendChild(child){this.children.push(child);}, replaceChildren(){this.children=[];},
    querySelector(k){if (!selectors.has(k)) selectors.set(k,element()); return selectors.get(k);}
  };
}
const html = fs.readFileSync('frontend/dashboard.html','utf8');
const ids = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],element()]));
const document = {...element(), getElementById:id=>ids[id], querySelectorAll:()=>[],
  addEventListener(){}, createElement:element};
const context = vm.createContext({document, window:{addEventListener(){}}, localStorage:{removeItem(){}},
  fetch:local, setTimeout});
try {
  for (const [,src,script] of html.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g)) {
    const js = src ? fs.readFileSync('frontend/'+src,'utf8') : script;
    vm.runInContext(js,context);
  }
  await vm.runInContext('initialAnalysis',context);
  assert.ok(prediction);
  assert.equal(paths.filter(p=>p==='/api/predict').length,1);
  const name = id=>ids[id].children[0].querySelector('.pred-nm').textContent;
  assert.equal(name('pest-list'),prediction.pests[0].name);
  assert.equal(name('dis-list'),prediction.diseases[0].name);
  assert.equal(ids['g-val'].textContent,prediction.risk_index.toFixed(1));
  assert.ok(ids['ml-version'].textContent.includes(prediction.model.version));
  assert.equal(ids['sol-grid'].children.length,prediction.treatments.length);
  assert.match(ids['prediction-state'].textContent,/Sample weather.*Random Forest/);
  assert.equal(ids['weather-source'].textContent, 'Sample weather');
  assert.doesNotMatch(html, /LIVE OpenWeatherMap|ML_LOOKUP|TREATMENTS_DB/);
  console.log(prediction.model.version, name('pest-list'), name('dis-list'), ids['g-val'].textContent);
  for (const language of ['hi','mr']) {
    context.setLang(language);
    assert.match(ids['prediction-state'].textContent,/[\u0900-\u097f]/);
  }
  context.setLang('en');
  context.fetch = (path,opts)=>path==='/api/predict' ?
    new Response('{"detail":"Unavailable"}',{status:503}) : local(path,opts);
  await context.fetchFarmer();
  assert.equal(ids['g-val'].textContent,'—');
  assert.equal(ids['pest-list'].textContent,'Model unavailable');
  assert.equal(ids['sol-card'].style.display,'none');
  console.log('Dashboard integration, language switching and failure state passed');
} finally {
  await post('/api/auth/logout',{});
}
