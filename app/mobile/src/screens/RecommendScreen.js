import React, { useMemo, useState } from 'react';
import { ScrollView, View, Text } from 'react-native';
import { Badge, Banner, Btn, Card, Chip, Header, Loading, Row } from '../ui';
import { COLORS as C, colorFor, fmtAgo, money, pct, rangeText } from '../utils';
import { recommend } from '../recommend';
import { startToken } from '../flows';

const PREFS = [['available', 'Most available'], ['closest', 'Closest'], ['cheapest', 'Cheapest']];

export default function RecommendScreen({ app, nav }) {
  const [pref, setPref] = useState('available');
  const [busy, setBusy] = useState(null);
  const [err, setErr] = useState(null);
  const { zones, loading } = app.data;
  const rec = useMemo(() => recommend(zones, pref), [zones, pref]);

  const go = async (z) => {
    setErr(null);
    if (z.zone_type === 'managed') { nav.push({ name: 'booking', zoneId: z.zone_id }); return; }
    setBusy(z.zone_id);
    try { await startToken(app, nav, z); } catch (e) { setErr(e.message); } finally { setBusy(null); }
  };

  const Pick = ({ title, z, main }) => (
    <Card style={main ? { borderWidth: 1, borderColor: C.teal } : null}>
      <Text style={{ color: main ? C.teal : C.sub, fontWeight: '700' }}>{title}</Text>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginTop: 6 }}>
        <Text style={{ color: C.text, fontSize: 17, fontWeight: 'bold', flex: 1 }}>{z.facility_name}</Text>
        <Badge text={`${rangeText(z.latest)} free`} color={colorFor(z)} />
      </View>
      <Text style={{ color: C.sub, fontSize: 12, marginBottom: 6 }}>{z.zone_id} · {z.zone_type}</Text>
      <Row k="Chance of space when you arrive" v={pct(z.p)} />
      <Row k="Distance" v={z.distance_km != null ? `${z.distance_km} km (~${z.eta} min)` : '-'} />
      <Row k="Price" v={`${money(z.price_per_hour)}/hour`} />
      <Row k="Confidence" v={`${pct(z.latest.confidence)} · ${fmtAgo(z.latest)}`} />
      <Btn kind={main ? 'primary' : 'ghost'} loading={busy === z.zone_id}
        title={z.zone_type === 'managed' ? 'Reserve (guaranteed slot)' : 'Get Arrival Token'} onPress={() => go(z)} />
    </Card>
  );

  return (
    <ScrollView contentContainerStyle={{ padding: 12, paddingBottom: 40 }}>
      <Header title="Find me parking" onBack={nav.pop} />
      <Text style={{ color: C.sub, marginBottom: 10 }}>
        We rank parking by the chance that a space is still free when you arrive, not just by the free count today.
      </Text>
      <View style={{ flexDirection: 'row', marginBottom: 10 }}>
        {PREFS.map(([k, l]) => <Chip key={k} label={l} on={pref === k} onPress={() => setPref(k)} />)}
      </View>
      {err ? <Banner text={err} /> : null}
      {rec.primary && rec.backupTriggered ? (
        <Banner kind="warn" text={`Chance of space at ${rec.primary.facility_name} is only ${pct(rec.primary.p)} (below 70%). The backup below is a safer choice.`} />
      ) : null}
      {loading && !zones.length ? <Loading text="Checking parking..." /> : null}
      {rec.primary ? <Pick title="Best choice" z={rec.primary} main /> : (
        !loading ? <Banner kind="warn" text="No zone has data yet. Start the simulator or check the server." /> : null)}
      {rec.backup ? <Pick title="Backup if it fills up" z={rec.backup} /> : null}
      <Text style={{ color: C.grey, fontSize: 11, marginTop: 8 }}>
        Chance is estimated from the occupancy range, its age and your travel time. It becomes a forecast once the forecasting service is connected.
      </Text>
    </ScrollView>
  );
}
