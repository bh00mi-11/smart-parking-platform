import { useCallback, useEffect, useState } from 'react';
import { listZones, wsUrl } from './api';
import { DEMO_ORIGIN } from './config';

export function useNow(ms = 1000) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), ms); return () => clearInterval(t); }, [ms]);
  return now;
}

// Zones from the backend + live WebSocket updates. `coords` = real GPS or null.
export function useZones(coords, apiKey) {
  const [zones, setZones] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [demo, setDemo] = useState(false);
  const [live, setLive] = useState(false);
  const [origin, setOrigin] = useState(DEMO_ORIGIN);

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    setError(null);
    try {
      let o = coords || DEMO_ORIGIN;
      let z = await listZones(o);
      let isDemo = !coords;
      if (coords && z.length && z[0].distance_km > 100) { // demo data is around Pune
        o = DEMO_ORIGIN; z = await listZones(o); isDemo = true;
      }
      setZones(z); setOrigin(o); setDemo(isDemo);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [coords, apiKey]);

  useEffect(() => { load(); }, [load]);
  useEffect(() => { const t = setInterval(() => load(true), 60000); return () => clearInterval(t); }, [load]);

  useEffect(() => {
    let closed = false; let ws; let timer;
    const connect = () => {
      try { ws = new WebSocket(wsUrl()); } catch (_) { return; }
      ws.onopen = () => setLive(true);
      ws.onmessage = (m) => {
        try {
          const u = JSON.parse(m.data);
          setZones((zs) => zs.map((z) => (z.zone_id === u.zone_id ? { ...z, latest: u } : z)));
        } catch (_) { /* ignore */ }
      };
      ws.onerror = () => {};
      ws.onclose = () => { setLive(false); if (!closed) timer = setTimeout(connect, 3000); };
    };
    connect();
    return () => { closed = true; clearTimeout(timer); if (ws) ws.close(); };
  }, [apiKey]);

  return { zones, loading, error, demo, live, origin, reload: load };
}
