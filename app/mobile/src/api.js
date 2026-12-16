import { DEFAULT_API } from './config';

let BASE = DEFAULT_API;
export const getBase = () => BASE;
export const setBase = (u) => { BASE = String(u).trim().replace(/\/+$/, ''); };
export const wsUrl = () => BASE.replace(/^http/, 'ws') + '/ws/occupancy';

function detail(d) {
  if (!d) return null;
  if (typeof d.detail === 'string') return d.detail;
  if (Array.isArray(d.detail)) return d.detail.map((x) => x.msg).join('; ');
  return null;
}

async function req(method, path, body, timeoutMs = 8000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(BASE + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    });
    const text = await r.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) { /* not json */ }
    if (!r.ok) {
      const e = new Error(detail(data) || `Server error (${r.status})`);
      e.status = r.status;
      throw e;
    }
    return data;
  } catch (e) {
    if (e.status) throw e;
    if (e.name === 'AbortError') throw new Error(`Server did not answer (${BASE})`);
    throw new Error(`Cannot reach the server at ${BASE}`);
  } finally {
    clearTimeout(timer);
  }
}

export const health = () => req('GET', '/health', null, 4000);
export const listZones = ({ lat, lon } = {}) =>
  req('GET', lat != null ? `/zones?lat=${lat}&lon=${lon}` : '/zones');
export const zoneHistory = (id, limit = 48) => req('GET', `/zones/${id}/occupancy?limit=${limit}`);

export const createBooking = (b) => req('POST', '/bookings', b);
export const getBooking = (id) => req('GET', `/bookings/${id}`);
export const payOrder = (id) => req('POST', `/bookings/${id}/pay`);
export const confirmMock = (id) => req('POST', `/bookings/${id}/confirm`);
export const cancelBooking = (id) => req('POST', `/bookings/${id}/cancel`);
export const checkIn = (id) => req('POST', `/bookings/${id}/check-in`);
export const checkOut = (id) => req('POST', `/bookings/${id}/check-out`);

export const createToken = (t) => req('POST', '/arrival-tokens', t);
export const getToken = (code) => req('GET', `/arrival-tokens/${code}`);
export const useToken = (code) => req('POST', `/arrival-tokens/${code}/use`);
