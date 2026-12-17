import { createToken } from './api';

// Open zones: create an Arrival Token and show it (shared by Zone and Recommend screens).
export async function startToken(app, nav, z) {
  const t = await createToken({ zone_id: z.zone_id, user_id: app.userId, eta_min: z.eta ?? 10 });
  app.setActive({ type: 'token', id: t.code, zoneId: z.zone_id });
  app.addTrip({ type: 'token', id: t.code, zoneId: z.zone_id });
  nav.push({ name: 'token', code: t.code, zoneId: z.zone_id });
}
