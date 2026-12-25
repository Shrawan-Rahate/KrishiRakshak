const scanLabels = {
  en: ['Scan Crop', 'Tomato leaves only · JPEG or PNG · Up to 5 MiB', 'Scan', 'Scanning…', 'Choose a valid JPEG or PNG within the upload limits.', 'Image classifier unavailable.', 'Uncertain result.', 'Model scores', 'Ask a local plant health expert to confirm before acting. Healthy means no supported blight pattern was selected. Early Blight and Late Blight are candidate patterns.', 'Healthy', 'Early Blight', 'Late Blight'],
  hi: ['फसल स्कैन', 'केवल टमाटर की पत्तियाँ · JPEG या PNG · अधिकतम 5 MiB', 'स्कैन करें', 'स्कैन हो रहा है…', 'सीमा के भीतर वैध JPEG या PNG चुनें।', 'छवि मॉडल उपलब्ध नहीं है।', 'अनिश्चित परिणाम।', 'मॉडल स्कोर', 'कार्रवाई से पहले स्थानीय पौध विशेषज्ञ से पुष्टि करें। स्वस्थ का अर्थ है कि समर्थित झुलसा पैटर्न नहीं चुना गया। दोनों झुलसा परिणाम संभावित हैं।', 'स्वस्थ', 'अगेती झुलसा', 'पछेती झुलसा'],
  mr: ['पीक स्कॅन', 'फक्त टोमॅटोची पाने · JPEG किंवा PNG · कमाल 5 MiB', 'स्कॅन करा', 'स्कॅन सुरू आहे…', 'मर्यादेत वैध JPEG किंवा PNG निवडा.', 'प्रतिमा मॉडेल उपलब्ध नाही.', 'अनिश्चित निकाल.', 'मॉडेल गुण', 'कृतीपूर्वी स्थानिक वनस्पती तज्ज्ञांकडून खात्री करा. निरोगी म्हणजे समर्थित करपा नमुना निवडला गेला नाही. दोन्ही करपा निकाल संभाव्य आहेत.', 'निरोगी', 'लवकर येणारा करपा', 'उशिरा येणारा करपा']
};
const scanInfo = {
  en: ['The image best matches the Healthy class.', 'Early blight can show dark spots with concentric rings.', 'Late blight can show irregular, water-soaked patches.'],
  hi: ['छवि स्वस्थ वर्ग से सबसे अधिक मेल खाती है।', 'अगेती झुलसा में गोल छल्लों वाले गहरे धब्बे दिख सकते हैं।', 'पछेती झुलसा में अनियमित, पानी जैसे धब्बे दिख सकते हैं।'],
  mr: ['प्रतिमा निरोगी वर्गाशी सर्वाधिक जुळते.', 'लवकर येणाऱ्या करप्यात वलयांसारखे गडद ठिपके दिसू शकतात.', 'उशिरा येणाऱ्या करप्यात अनियमित, पाणचट डाग दिसू शकतात.']
};
const scanClasses = ['Healthy', 'Early Blight', 'Late Blight'];
let scanState = null;
let previewUrl = null;
let scanRequest = null;

function renderScan() {
  const t = scanLabels[lang];
  byId('scan-title').textContent = t[0];
  byId('scan-help').textContent = t[1];
  byId('scan-submit').textContent = t[2];
  let message = typeof scanState === 'number' ? t[scanState] : '';
  if (scanState?.scores) {
    const name = key => t[9 + scanClasses.indexOf(key)];
    const scores = Object.entries(scanState.scores).map(([k, v]) => name(k) + ' ' + (100*v).toFixed(1) + '%');
    message = (scanState.candidate ? name(scanState.candidate) : t[6]) +
      ' · ' + t[7] + ' · ' + scores.join(' · ') + '. ' +
      (scanState.candidate ? scanInfo[lang][scanClasses.indexOf(scanState.candidate)] + ' ' : '') + t[8];
  }
  byId('scan-result').textContent = message;
}

byId('scan-file').addEventListener('change', () => {
  scanRequest?.abort();
  scanRequest = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  const file = byId('scan-file').files[0];
  const valid = file && ['image/jpeg','image/png'].includes(file.type) && file.size <= 5*1024*1024;
  const preview = byId('scan-preview');
  preview.removeAttribute('src');
  preview.hidden = !valid;
  byId('scan-submit').disabled = !valid;
  if (valid) preview.src = previewUrl = URL.createObjectURL(file);
  scanState = file && !valid ? 4 : null;
  renderScan();
});

byId('scan-submit').addEventListener('click', async () => {
  const controller = new AbortController();
  scanRequest = controller;
  byId('scan-submit').disabled = true;
  scanState = 3;
  renderScan();
  try {
    const response = await fetch('/api/vision/scan', {
      method: 'POST', body: byId('scan-file').files[0], signal: controller.signal
    });
    if (response.status === 401) location.replace('login.html');
    const next = response.ok ? await response.json() : [413,422].includes(response.status) ? 4 : 5;
    if (scanRequest === controller) scanState = next;
  } catch {
    if (scanRequest === controller) scanState = 5;
  } finally {
    if (scanRequest === controller) {
      scanRequest = null;
      byId('scan-submit').disabled = false;
      renderScan();
    }
  }
});
renderScan();
