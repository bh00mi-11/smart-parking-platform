import React, { useEffect, useState } from 'react';
import { ScrollView, View, Text } from 'react-native';
import QRCode from '../QR';
import { Banner, Btn, Card, Header, Loading } from '../ui';
import { COLORS as C, mmss } from '../utils';
import { useNow } from '../hooks';
import { getToken, useToken } from '../api';

export default function TokenScreen({ app, nav, code, zoneId }) {
  const [t, setT] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const now = useNow(1000);

  const sync = (v) => {
    setT(v);
    if (v.state === 'ACTIVE') app.setActive({ type: 'token', id: v.code, zoneId: v.zone_id });
    else app.setActive(null);
  };
  useEffect(() => { getToken(code).then(sync).catch((e) => setErr(e.message)); }, [code]);

  if (!t) return <View><Header title="Arrival Token" onBack={nav.pop} />{err ? <Banner text={err} /> : <Loading />}</View>;

  const left = Math.max(0, Math.round((Date.parse(t.expires) - now) / 1000));
  const live = t.state === 'ACTIVE' && left > 0;
  const arrived = async () => {
    setBusy(true); setErr(null);
    try { await useToken(code); sync(await getToken(code)); } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };

  return (
    <ScrollView contentContainerStyle={{ padding: 12 }}>
      <Header title="Arrival Token" onBack={nav.pop} />
      <Card style={{ alignItems: 'center' }}>
        <Text style={{ color: C.sub }}>Show this code on arrival</Text>
        <Text style={{ color: C.teal, fontSize: 40, fontWeight: 'bold', letterSpacing: 3, marginVertical: 10 }}>{t.code}</Text>
        <View style={{ backgroundColor: '#fff', padding: 12, borderRadius: 10 }}><QRCode value={`ARRIVE:${t.code}`} size={150} /></View>
        <Text style={{ color: live ? C.amber : C.grey, fontWeight: '700', marginTop: 12 }}>
          {t.state === 'USED' ? 'Token used' : live ? `Valid for ${mmss(left)}` : 'Token expired'}
        </Text>
      </Card>
      <Banner kind="warn" text="This is NOT a guaranteed spot. Open zones have no marked slots; the token tells the operator you are coming." />
      {err ? <Banner text={err} /> : null}
      {live ? <Btn title="I have arrived" loading={busy} onPress={arrived} /> : <Btn title="Back to parking list" onPress={nav.reset} />}
    </ScrollView>
  );
}
