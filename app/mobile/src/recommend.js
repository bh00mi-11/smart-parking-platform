// Arrival probability + recommendation.
// STAND-IN until Member 2's forecasting API exists: it uses the current occupancy range
// (80% interval -> normal approximation) and adds the same drift as vision/src/fusion.py
// (3 slots^2 per minute) over the data age and the travel time. Swap getArrivalProbability()
// for the forecast endpoint when it is ready; the screens do not change.
// Parameters mirror forecasting/config.py (FALLBACK_URBAN_SPEED_KMH, BACKUP_PROBABILITY_THRESHOLD)
export const SPEED_KMH = 30;
export const BACKUP_THRESHOLD = 0.7;
const DRIFT = 3;
const Z80 = 1.2816;

function phi(x) { // standard normal CDF (Abramowitz-Stegun)
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp((-x * x) / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x > 0 ? 1 - p : p;
}

export const travelMinutes = (z) => (z.distance_km == null ? 0 : Math.round((z.distance_km / SPEED_KMH) * 60));

export function arrivalProbability(z, etaMin) {
  const u = z.latest;
  if (!u) return null;
  const mean = (u.free_low + u.free_high) / 2;
  const sig0 = (u.free_high - u.free_low) / (2 * Z80);
  const ageRaw = Math.max(0, (Date.now() - Date.parse(u.timestamp)) / 60000);
  const age = Math.min(60, ageRaw);
  const sigma = Math.sqrt(Math.max(0.25, sig0 * sig0 + DRIFT * (age + etaMin)));
  const p = 1 - phi((0.5 - mean) / sigma);
  const w = Math.exp(-ageRaw / 120); // old data fades to "don't know" (50%)
  return Math.min(0.99, Math.max(0.01, w * p + (1 - w) * 0.5));
}

export const enrich = (z) => {
  const eta = travelMinutes(z);
  return { ...z, eta, p: arrivalProbability(z, eta) };
};

const KEYS = {
  closest: (z) => z.distance_km ?? 1e9,
  cheapest: (z) => z.price_per_hour,
  available: (z) => -z.p,
};

export function recommend(zones, pref = 'available') {
  const items = zones.map(enrich).filter((z) => z.p != null);
  if (!items.length) return { primary: null, backup: null, items: [] };
  const ok = items.filter((z) => z.p >= BACKUP_THRESHOLD);
  const pool = ok.length ? ok : [...items].sort((a, b) => b.p - a.p).slice(0, 1);
  const primary = [...pool].sort((a, b) => KEYS[pref](a) - KEYS[pref](b))[0];
  return { primary, backup: backupFor(items, primary), items, backupTriggered: primary.p < BACKUP_THRESHOLD };
}

// Backup = the most likely-to-have-space zone other than `primary` (prefer another facility).
export function backupFor(items, primary) {
  const others = items.filter((z) => z.zone_id !== primary.zone_id);
  const other = others.filter((z) => z.facility_id !== primary.facility_id);
  const pool = other.length ? other : others;
  return [...pool].sort((a, b) => b.p - a.p || (a.distance_km ?? 0) - (b.distance_km ?? 0))[0] ?? null;
}

export function sortZones(zones, pref) {
  const items = zones.map(enrich);
  return items.sort((a, b) => (a.p == null) - (b.p == null) || KEYS[pref](a) - KEYS[pref](b));
}
