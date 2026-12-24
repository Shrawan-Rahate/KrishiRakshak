function toggleAuthMode(mode) {
  byId('login-form-area').classList.toggle('hidden', mode === 'reg');
  byId('reg-form-area').classList.toggle('hidden', mode !== 'reg');
}

async function requestCode(register) {
  const button = byId(register ? 'reg-btn' : 'send-btn');
  if (button.disabled) return;
  button.disabled = true;
  try {
    const phone = byId(register ? 'reg-phone' : 'phone-in').value;
    const body = register ? {phone, name: byId('reg-name').value.trim(),
      farmer_id: byId('reg-fid').value.trim().toUpperCase()} : {phone};
    const result = await api(register ? 'auth/register' : 'auth/send-otp', body);
    sessionStorage.setItem('challenge', JSON.stringify({phone, demo: result.delivery === 'simulated'}));
    location.assign('otp.html');
  } catch (error) {
    showToast(error.message, 'err');
    button.disabled = false;
  }
}
function sendOTP() { return requestCode(false); }
function registerFarmer() { return requestCode(true); }

api('health').then(({demo_mode}) => {
  if (demo_mode) {
    byId('phone-in').value = '0000000001';
    byId('phone-in').pattern = '00000[0-9]{5}';
    T.en['login.sub'] = 'Demo · Use sample numbers only. No SMS will be sent.';
    T.hi['login.sub'] = 'डेमो · केवल नमूना नंबर। SMS नहीं भेजा जाएगा।';
    T.mr['login.sub'] = 'डेमो · फक्त नमुना क्रमांक. SMS पाठवला जाणार नाही.';
    applyLang();
    document.querySelector('#login-form-area a').parentElement.hidden = true;
  }
  byId('send-btn').disabled = false;
}).catch(() => showToast('Local API unavailable', 'err'));
