export const COLORS = {
  bg: '#0B132B', card: '#1C2541', teal: '#5BC0BE', text: '#FFFFFF', sub: '#C5D0E6',
  green: '#2E9E5B', amber: '#E0A526', red: '#D64545', grey: '#5C6B8A',
};

export const rangeText = (u) =>
  !u ? '?' : u.free_low === u.free_high ? `${u.free_low}` : `${u.free_low}-${u.free_high}`;

export function colorFor(z) {
  const u = z.latest;
  if (!u) return COLORS.grey;
  const ratio = (u.free_low + u.free_high) / 2 / z.capacity;
  return ratio > 0.25 ? COLORS.green : ratio > 0.08 ? COLORS.amber : COLORS.red;
}

export const ageMin = (u) => (u ? Math.max(0, (Date.now() - Date.parse(u.timestamp)) / 60000) : null);
export const isStale = (u) => !u || ageMin(u) > 30;

export function fmtAgo(u) {
  const m = ageMin(u);
  if (m == null) return 'no data yet';
  if (m < 1) return 'just now';
  if (m < 60) return `${Math.round(m)} min ago`;
  if (m < 1440) return `${Math.round(m / 60)} h ago`;
  return `${Math.round(m / 1440)} d ago`;
}

export const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
export const money = (n) => `Rs ${Number(n).toFixed(0)}`;
export const pct = (x) => (x == null ? '-' : `${Math.round(x * 100)}%`);
export const clock = (iso) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
