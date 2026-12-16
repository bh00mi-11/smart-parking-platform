import React, { useEffect, useState } from 'react';
import { ScrollView, View, Text } from 'react-native';
import { Badge, Banner, Btn, Card, Header, Row } from '../ui';
import { COLORS as C, colorFor, fmtAgo, isStale, money, pct, rangeText } from '../utils';
import { backupFor, enrich } from '../recommend';
import { createToken, zoneHistory } from '../api';

function History({ zone }) {
  const [rows, setRows] = useState(null);
  useEffect(() => { zoneHistory(zone.zone_id, 48).then(setRows).catch(() => setRows([])); }, [zone.zone_id]);
  if (!rows || !rows.length) return null;
  return (
    <Card>
      <Text style={{ color: C.text, fontWeight: '700', marginBottom: 8 }}>Recent free spaces (midpoint)</Text>
      <View style={{ flexDirection: 'row', alignItems: 'flex-end', height: 60, gap: 2 }}>
        {rows.map((r, i) => {
          const mid = (r.free_low + r.free_high) / 2;
          return <View key={i} style={{ flex: 1, height: Math.max(2, (mid / zone.capacity) * 60), backgroundColor: C.teal, opacity: 0.8 }} />;
        })}
      </View>
    </Card>
  );
}

export default function ZoneScreen({ app, nav, zoneId }) {
  const raw = app.data.zones.find((z) => z.zone_id === zoneId);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  if (!raw) return <View><Header title="Zone" onBack={nav.pop} /><Text style={{ color: C.sub, padding: 16 }}>Zone not found.</Text></View>;

  const z = enrich(raw);
  const u = z.latest;
  const backup = backupFor(app.data.zones.map(enrich).filter((x) => x.p != null), z);
  const managed = z.zone_type === 'managed';

  const getToken = async () => {
    setBusy(true); setErr(null);
    try {
      const t = await createToken({ zone_id: z.zone_id, user_id: app.userId, eta_min: z.eta });
      app.setActive({ type: 'token', id: t.code, zoneId: z.zone_id });
      nav.push({ name: 'token', code: t.code, zoneId: z.zone_id });
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };

  return (
    <ScrollView style={{ flex: 1 }} contentContainerStyle={{ padding: 12, paddingBottom: 40 }}>
      <Header title={z.facility_name} onBack={nav.pop} />
      <Card>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <Text style={{ color: C.sub }}>{z.zone_id}</Text>
          <Badge text={managed ? 'Managed: guaranteed booking' : 'Open: no marked slots'} color={managed ? C.teal : C.grey} />
        </View>
        <Text style={{ color: colorFor(z), fontSize: 40, fontWeight: 'bold', marginTop: 10 }}>
          {u ? `${rangeText(u)} free` : 'No data yet'}
        </Text>
        <Text style={{ color: C.sub }}>of {z.capacity} spaces · {money(z.price_per_hour)}/hour</Text>
        {u ? (
          <View style={{ marginTop: 12 }}>
            <Text style={{ color: C.sub, fontSize: 12 }}>Confidence {pct(u.confidence)} (drops as data gets stale)</Text>
            <View style={{ height: 8, backgroundColor: C.bg, borderRadius: 4, marginTop: 4 }}>
              <View style={{ width: `${Math.round(u.confidence * 100)}%`, height: 8, borderRadius: 4, backgroundColor: C.teal }} />
            </View>
            <Row k="Source" v={u.source} />
            <Row k="Last updated" v={`${fmtAgo(u)}${isStale(u) ? ' (stale)' : ''}`} />
          </View>
        ) : null}
      </Card>

      <Card>
        <Text style={{ color: C.text, fontWeight: '700', marginBottom: 4 }}>Arrival forecast</Text>
        <Row k="Distance" v={z.distance_km != null ? `${z.distance_km} km (~${z.eta} min)` : '-'} />
        <Row k="Chance of a free space on arrival" v={pct(z.p)} />
        {backup ? (
          <Btn kind="ghost" title={`Backup: ${backup.facility_name} (${pct(backup.p)})`}
            onPress={() => nav.replace({ name: 'zone', zoneId: backup.zone_id })} />
        ) : null}
      </Card>

      <History zone={z} />

      {err ? <Banner text={err} /> : null}
      {managed ? (
        <Btn title="Reserve (guaranteed slot)" onPress={() => nav.push({ name: 'booking', zoneId: z.zone_id })} />
      ) : (
        <>
          <Btn title="Get Arrival Token" loading={busy} onPress={getToken} />
          <Text style={{ color: C.sub, fontSize: 12, marginTop: 8, textAlign: 'center' }}>
            Open zones have no marked slots: the token is NOT a guaranteed spot.
          </Text>
        </>
      )}
    </ScrollView>
  );
}
