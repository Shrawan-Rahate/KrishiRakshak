// Same-origin only. Session tokens stay in an HttpOnly cookie.
const byId = id => document.getElementById(id);
async function api(path, body) {
  const response = await fetch('/api/' + path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
  });
  if (response.status === 401) location.replace('login.html');
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.detail || 'Request failed'), {status: response.status});
  return data;
}

function showToast(message, type = 'ok', duration = 3800) {
  const toast = document.createElement('div');
  toast.className = 'toast ' + type;
  toast.textContent = ({ok: '✅', err: '❌', warn: '⚠️', info: 'ℹ️'}[type] || '') + ' ' + message;
  byId('toast-c').appendChild(toast);
  setTimeout(() => toast.remove(), duration);
}

// Clear credentials left behind by the previous version.
for (const key of ['kr_token', 'kr_phone', 'kr_farmer_id', 'kr_otp_phone']) {
  localStorage.removeItem(key);
}
