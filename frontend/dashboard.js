async function logout() {
  try {
    await api('auth/logout', {});
    location.replace('login.html');
  } catch (error) { showToast(error.message, 'err'); }
}


const labels = {
  loading: ['Loading analysis…', 'विश्लेषण जारी है…', 'विश्लेषण सुरू आहे…'],
  invalid: ['Check the farmer ID and inputs', 'किसान ID और आँकड़े जाँचें', 'शेतकरी ID आणि माहिती तपासा'],
  unavailable: ['Analysis unavailable', 'विश्लेषण उपलब्ध नहीं है', 'विश्लेषण उपलब्ध नाही'],
  modelError: ['Model unavailable', 'मॉडल उपलब्ध नहीं है', 'मॉडेल उपलब्ध नाही'],
  demo: ['Sample weather', 'नमूना मौसम', 'नमुना हवामान'],
  inferred: ['Random Forest inference', 'रैंडम फॉरेस्ट का अनुमान', 'रँडम फॉरेस्ट अंदाज'],
  index: ['Index, not probability', 'सूचकांक, संभावना नहीं', 'निर्देशांक, संभाव्यता नाही'],
  metrics: ['Holdout accuracy · pest / disease', 'परीक्षण सटीकता · कीट / रोग', 'चाचणी अचूकता · कीड / रोग'],
  empty: ['No matching reference', 'कोई मेल खाता संदर्भ नहीं', 'जुळणारा संदर्भ नाही'],
  days: ['days before harvest', 'कटाई से पहले दिन', 'कापणीपूर्वी दिवस'],
  why: ['Why this prediction?', 'यह अनुमान क्यों?', 'हा अंदाज का आला?'],
  whyGuide: [
    'Start at the model baseline. A plus raises the score and a minus lowers it. Risk uses index points. Pest and disease changes use percentage points.',
    'मॉडल के मूल मान से शुरू करें। प्लस अंक बढ़ाता है और माइनस घटाता है। जोखिम के बदलाव सूचकांक अंकों में और कीट व रोग के बदलाव प्रतिशत अंकों में हैं।',
    'मॉडेलच्या मूळ गुणांपासून सुरुवात करा. अधिक चिन्ह गुण वाढवते आणि वजा चिन्ह घटवते. जोखमीतील बदल निर्देशांक गुणांत आणि कीड व रोगाचे बदल टक्केवारी गुणांत आहेत.'
  ],
  whyNote: [
    'SHAP explains model scores, not causes in the field. Candidates are not diagnoses. The risk index is not a disease probability. Rounded values may differ slightly.',
    'SHAP मॉडल के अंक समझाता है, खेत में होने वाले बदलावों के कारण नहीं। ये संभावित पैटर्न हैं, निदान नहीं। जोखिम सूचकांक रोग की संभावना नहीं है। पूर्णांकन से थोड़ा अंतर हो सकता है।',
    'SHAP मॉडेलचे गुण समजावते, शेतातील बदलांची कारणे नाहीत. हे संभाव्य नमुने आहेत, निदान नाही. जोखीम निर्देशांक रोगाची शक्यता नाही. पूर्णांकनामुळे थोडा फरक पडू शकतो.'
  ],
  whyMissing: ['Explanation unavailable', 'व्याख्या उपलब्ध नहीं है', 'स्पष्टीकरण उपलब्ध नाही'],
  input: ['Input', 'घटक', 'घटक'],
  risk: ['Risk index', 'जोखिम सूचकांक', 'जोखीम निर्देशांक'],
  pest: ['Pest', 'कीट', 'कीड'],
  disease: ['Disease', 'रोग', 'रोग'],
  baseline: ['Model baseline', 'मॉडल का मूल मान', 'मॉडेलचे मूळ गुण'],
  final: ['Final score', 'अंतिम अंक', 'अंतिम गुण'],
  temperature_avg: ['Temperature', 'तापमान', 'तापमान'],
  humidity_avg: ['Humidity', 'नमी', 'आर्द्रता'],
  rainfall_mm: ['Rainfall', 'वर्षा', 'पाऊस'],
  wind_speed: ['Wind speed', 'हवा की गति', 'वाऱ्याचा वेग'],
  crop: ['Crop', 'फसल', 'पीक'],
  soil_type: ['Soil type', 'मिट्टी का प्रकार', 'मातीचा प्रकार'],
  crop_stage: ['Crop stage', 'फसल की अवस्था', 'पिकाची अवस्था'],
  disabled: ['SMS alerts disabled', 'SMS अलर्ट बंद', 'SMS सूचना बंद']
};
const label = key => labels[key][{en:0, hi:1, mr:2}[lang]];
const percent = value => (value * 100).toFixed(1) + '%';
let analysis = {state:'loading'};

async function fetchFarmer() {
  const id = byId('fid-in').value.trim().toUpperCase();
  const button = document.querySelector('.btn-fetch');
  if (button.disabled) return;
  button.disabled = true;
  analysis = {state:'loading'};
  byId('farmer-section').classList.add('hidden');
  renderAnalysis();
  try {
    if (!/^FR[0-9]{5}$/.test(id)) {
      analysis.state = 'invalid';
      return;
    }
    const {farmer} = await api('farmer/' + id);
    renderFarmerCard(farmer, id);
    byId('sb-nm').textContent = id;
    byId('sb-ph').textContent = farmer.mobile;
    byId('sb-av').textContent = id.slice(-2);
    const {weather: w} = await api('weather');
    analysis.weather = w;
    sampleAlerts = w.source === 'demo';
    renderAlerts();
    renderAnalysis();
    const result = await api('predict', {
      farmer_id: id, temperature: w.temperature_avg, humidity: w.humidity_avg,
      rainfall: w.rainfall_mm, wind_speed: w.wind_speed,
      units: {temperature:"°C", humidity:"%", rainfall:"mm", wind_speed:"km/h"},
      crop: farmer.crop, soil_type: farmer.soil_type, crop_stage: farmer.crop_stage
    });
    analysis.result = result.prediction;
    analysis.state = 'inferred';
  } catch (error) {
    analysis.state = [403,422].includes(error.status) ? 'invalid'
      : error.status === 503 && analysis.weather ? 'modelError' : 'unavailable';
  } finally {
    button.disabled = false;
    renderAnalysis();
  }
}

function renderAnalysis() {
  const {state, weather:w, result:r} = analysis;
  renderWhy(r);
  const sample = w?.source === 'demo';
  const source = sample ? label('demo') : 'OpenWeatherMap';
  byId('prediction-state').textContent = [w && source, label(state), label('disabled')].filter(Boolean).join(' · ');
  byId('w-ic').textContent = w?.icon || '—';
  byId('w-tmp').textContent = w ? w.temperature_avg + '°C' : '—';
  byId('w-desc').textContent = w?.description || '—';
  byId('w-loc').textContent = w ? source : '—';
  byId('w-hum').textContent = w ? w.humidity_avg + '%' : '—';
  byId('w-wind').textContent = w ? w.wind_speed + ' km/h' : '—';
  byId('w-rain').textContent = w ? w.rainfall_mm + ' mm' : '—';
  byId('w-feel').textContent = w ? w.feels_like + '°C' : '—';
  byId('weather-source').textContent = w ? source : '—';
  byId('w-time').textContent = '';
  byId('sol-card').style.display = 'none';
  document.querySelector('.ml-dot').style.background = r ? '' : '#999';
  if (!r) {
    for (const id of ['pest-list','dis-list','r-badge','ml-time']) byId(id).textContent = label(state);
    byId('ml-version').textContent = 'Random Forest';
    byId('g-val').textContent = '—';
    byId('g-arc').setAttribute('stroke-dasharray', '0 390');
    return;
  }
  const {version, holdout, test_rows} = r.model;
  byId('ml-version').textContent = 'Random Forest · ' + version;
  byId('ml-time').textContent = label('metrics') + ' (n=' + test_rows + ') · ' +
    percent(holdout.pest.forest.accuracy) + ' / ' + percent(holdout.disease.forest.accuracy);
  renderPreds('pest-list', r.pests);
  renderPreds('dis-list', r.diseases);
  updateGauge(r.risk_index);
  renderSolutions(r.treatments);
}

let sampleAlerts = false;
let selectedFilter = 'all';
function renderAlerts() {
  const list = byId('al-list');
  list.textContent = 'SMS alerts disabled. No messages sent.';
  if (!sampleAlerts || !['all', 'info'].includes(selectedFilter)) return;
  const example = document.createElement('div');
  example.className = 'al-item info';
  example.textContent = '📱 Simulated SMS preview · Review the sample weather on your dashboard. No SMS sent.';
  list.appendChild(example);
}
function filterAl(button, type) {
  selectedFilter = type;
  document.querySelectorAll('.f-btn').forEach(b => b.classList.toggle('active', b === button));
  renderAlerts();
}

const initialAnalysis = api('auth/me').then(({farmer_id}) => {
  byId('fid-in').value = farmer_id;
  renderAlerts();
  return fetchFarmer();
}).catch(() => { analysis = {state:'unavailable'}; renderAnalysis(); });
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
function renderFarmerCard(f, id) {
  document.getElementById('empty-st').style.display = 'none';
  document.getElementById('farmer-section').classList.remove('hidden');
  document.getElementById('fp-nm').textContent = f.name;
  document.getElementById('fp-crop').textContent = '🌾 ' + f.crop;
  document.getElementById('fp-dist').textContent = '📍 ' + f.district + ', ' + f.state;
  document.getElementById('fp-area').textContent = '🌱 ' + f.land_area_acres + ' Acres';
  document.getElementById('fp-soil').textContent = '🪨 ' + f.soil_type;
  document.getElementById('fp-mob').textContent = '📞 +91 ' + f.mobile;
  document.getElementById('fp-stg').textContent = '🗓 ' + (f.crop_stage || '') + '·' + (f.season || '');
  document.getElementById('fp-id').textContent = 'ID: ' + id;
}

function renderPreds(id, candidates) {
  const list = byId(id);
  list.replaceChildren();
  for (const item of candidates) {
    const row = document.createElement('div');
    row.className = 'pred-row';
    row.innerHTML = '<div class="pred-top"><span class="pred-nm"></span><span class="pred-pct"></span></div><div class="bar-bg"><div class="bar"></div></div>';
    const score = item.probability;
    const pct = row.querySelector('.pred-pct');
    pct.textContent = percent(score);
    pct.style.color = score > .55 ? '#ef4444' : score > .30 ? '#f59e0b' : '#059669';
    row.querySelector('.pred-nm').textContent = item.name;
    const bar = row.querySelector('.bar');
    bar.classList.add(score > .55 ? 'bh' : score > .30 ? 'bm' : 'bl');
    bar.style.width = percent(score);
    list.appendChild(row);
  }
}

function updateGauge(index) {
  const arc = byId('g-arc'), value = byId('g-val'), badge = byId('r-badge');
  const circumference = 2 * Math.PI * 62;
  const [color, style] = index < 35 ? ['#059669','rl'] : index < 60 ? ['#f59e0b','rm']
    : index < 80 ? ['#ef4444','rh'] : ['#dc2626','rc'];
  arc.setAttribute('stroke-dasharray', (index / 100 * circumference) + ' ' + circumference);
  arc.setAttribute('stroke', color);
  value.style.color = color;
  value.textContent = index.toFixed(1);
  badge.className = 'r-badge ' + style;
  badge.textContent = label('index');
}

function renderSolutions(rows) {
  byId('sol-card').style.display = 'block';
  const grid = byId('sol-grid');
  grid.replaceChildren();
  if (!rows.length) grid.textContent = label('empty');
  rows.forEach((row, index) => {
    const card = document.createElement('div');
    card.className = 'sol-step';
    const fields = [
      ['sn', index + 1],
      ['org-badge', '🌿 ' + row.type + ' · ' + row.pest_or_disease],
      ['sol-title', row['treatment_name_' + lang] || row.treatment_name],
      ['sol-desc', row['instruction_' + lang] || row.application_timing],
      ['sol-dosage', '💊 ' + row.dosage_per_acre + ' · ⏱ ' + row.safety_days_before_harvest + ' ' + label('days')]
    ];
    for (const [className, text] of fields) {
      const field = document.createElement('div');
      field.className = className;
      field.textContent = text;
      card.appendChild(field);
    }
    grid.appendChild(card);
  });
}

// Class scores are fractions in the API. Scale the whole column, including its baseline.
function renderWhy(result) {
  const card = byId('why-card'), table = byId('why-table');
  table.replaceChildren();
  card.hidden = !result;
  if (!result) return;
  const tasks = ['risk', 'pest', 'disease'];
  const data = tasks.map(task => result.explanations?.[task]);
  const available = item => item?.status === 'available';
  const any = data.some(available);
  byId('why-title').textContent = label('why');
  byId('why-guide').textContent = any ? label('whyGuide') : label('whyMissing');
  byId('why-note').textContent = any ? label('whyNote') : '';
  if (!any) return;

  function cell(parent, tag, text, style = '') {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = style;
    if (tag === 'th') node.scope = parent.children.length ? 'col' : 'row';
    parent.appendChild(node);
  }
  function section(tag) {
    const node = document.createElement(tag);
    table.appendChild(node);
    return node;
  }
  const header = document.createElement('tr');
  cell(header, 'th', label('input'));
  tasks.forEach((task, i) => {
    const item = data[i];
    const title = item?.candidate ? label(task) + ' · ' + item.candidate : label(task);
    cell(header, 'th', available(item) ? title : title + ' · ' + label('whyMissing'));
  });
  section('thead').appendChild(header);
  const body = section('tbody');
  function row(parent, key, extract, signed = false) {
    const tr = document.createElement('tr');
    cell(tr, 'th', label(key));
    for (const item of data) {
      if (!available(item)) {
        cell(tr, 'td', '—');
        continue;
      }
      const fraction = item.unit === 'class_score_fraction';
      const value = extract(item) * (fraction ? 100 : 1);
      const magnitude = Math.abs(value).toFixed(2);
      const sign = signed && value !== 0 ? (value > 0 ? '+' : '−') : '';
      const shown = sign && magnitude === '0.00' ? '<0.01' : magnitude;
      cell(tr, 'td', sign + shown + (fraction && !signed ? '%' : ''),
        sign ? (value > 0 ? 'increase' : 'decrease') : '');
    }
    parent.appendChild(tr);
  }
  row(body, 'baseline', item => item.baseline);
  for (const feature of Object.keys(data.find(available).contributions)) {
    row(body, feature, item => item.contributions[feature], true);
  }
  row(section('tfoot'), 'final', item => item.output);
}
