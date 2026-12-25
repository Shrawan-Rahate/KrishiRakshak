const challenge = JSON.parse(sessionStorage.getItem('challenge') || 'null');
let timerInterval;
if (!challenge) {
  location.replace('login.html');
} else {
  if (challenge.demo) {
    T.en['otp.sent'] = 'Demo · No SMS sent. Sample code ';
    T.hi['otp.sent'] = 'डेमो · SMS नहीं भेजा गया। नमूना कोड ';
    T.mr['otp.sent'] = 'डेमो · SMS पाठवलेला नाही. नमुना कोड ';
    applyLang();
  }
  byId('otp-ph-show').textContent = challenge.demo
    ? challenge.phone.slice(-6) : '+91 ••••••' + challenge.phone.slice(-4);
  setupOTPBoxes();
  startTimer();
}

async function resendOTP() {
  const button = document.querySelector('.resend-btn');
  button.disabled = true;
  try {
    const result = await api('auth/send-otp', {phone: challenge.phone});
    clearOTPBoxes();
    startTimer();
    showToast(result.delivery === 'simulated' ? 'Simulated only · No SMS sent' : 'SMS accepted by provider');
  } catch (error) {
    showToast(error.message, 'err');
  } finally {
    button.disabled = false;
  }
}

async function verifyOTP() {
  const button = byId('verify-btn');
  if (button.disabled) return;
  const otp = [...document.querySelectorAll('.otp-b')].map(box => box.value).join('');
  if (!/^[0-9]{6}$/.test(otp)) return showToast('Enter all six digits', 'warn');
  button.disabled = true;
  try {
    await api('auth/verify-otp', {phone: challenge.phone, otp});
    sessionStorage.removeItem('challenge');
    location.replace('dashboard.html');
  } catch (error) {
    clearOTPBoxes();
    showToast(error.message, 'err');
    button.disabled = false;
  }
}
function setupOTPBoxes() {
  const boxes = document.querySelectorAll('.otp-b');
  boxes.forEach((box, i) => {
    box.addEventListener('input', e => {
      if (e.target.value.length === 1 && i < boxes.length - 1) boxes[i + 1].focus();
    });
    box.addEventListener('keydown', e => {
      if (e.key === 'Backspace' && !e.target.value && i > 0) boxes[i - 1].focus();
      if (e.key === 'Enter') verifyOTP();
    });
    // Handle paste
    box.addEventListener('paste', e => {
      const data = e.clipboardData.getData('text').trim();
      if (data.length === 6 && /^\d+$/.test(data)) {
        e.preventDefault();
        data.split('').forEach((digit, idx) => {
          if (boxes[idx]) boxes[idx].value = digit;
        });
        verifyOTP();
      }
    });
  });
  boxes[0].focus();
}

function clearOTPBoxes() {
  document.querySelectorAll('.otp-b').forEach(b => b.value = '');
}

function startTimer() {
  let left = 30;
  const row = document.getElementById('timer-row'), val = document.getElementById('t-val'), rr = document.getElementById('resend-row');
  row.classList.remove('hidden'); rr.classList.add('hidden');
  clearInterval(timerInterval);
  timerInterval = setInterval(() => {
    left--; val.textContent = left + 's';
    if (left <= 0) {
      clearInterval(timerInterval);
      row.classList.add('hidden'); rr.classList.remove('hidden');
    }
  }, 1000);
}
