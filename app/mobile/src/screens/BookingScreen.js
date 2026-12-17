import React, { useEffect, useRef, useState } from 'react';
import { ScrollView, View, Text } from 'react-native';
import QRCode from '../QR';
import { Badge, Banner, Btn, Card, Chip, Header, Loading, Row } from '../ui';
import { COLORS as C, clock, mmss, money } from '../utils';
import { travelMinutes } from '../recommend';
import { useNow } from '../hooks';
import * as api from '../api';

const DURATIONS = [30, 60, 120, 180];
const ETAS = [0, 10, 20, 30];
const LIVE = ['HELD', 'CONFIRMED', 'CHECKED_IN'];
const STATE_INFO = {
  EXPIRED: 'The 10-minute hold ran out. Please reserve again.',
  CANCELLED: 'This booking was cancelled.',
  COMPLETED: 'Parking completed. Thank you!',
  REFUND_DUE: 'Your hold expired and the slot was taken: the payment will be refunded.',
};

export default function BookingScreen({ app, nav, zoneId, bookingId }) {
  const zone = app.data.zones.find((z) => z.zone_id === zoneId);
  const [b, setB] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [dur, setDur] = useState(60);
  const [eta, setEta] = useState(10);
  const expiry = useRef(null);
  const now = useNow(1000);

  const apply = (v) => {
    setB(v);
    expiry.current = v.hold_seconds_left != null ? Date.now() + v.hold_seconds_left * 1000 : null;
    if (LIVE.includes(v.state)) app.setActive({ type: 'booking', id: v.id, zoneId: v.zone_id });
    else app.setActive(null);
  };

  useEffect(() => {
    if (bookingId) api.getBooking(bookingId).then(apply).catch((e) => setErr(e.message));
  }, [bookingId]);

  const secs = expiry.current ? Math.max(0, Math.round((expiry.current - now) / 1000)) : null;
  useEffect(() => {
    if (b && b.state === 'HELD' && secs === 0) api.getBooking(b.id).then(apply).catch(() => {});
  }, [secs]);

  const run = async (fn) => {
    setBusy(true); setErr(null);
    try { await fn(); } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  const refresh = async (id) => apply(await api.getBooking(id));

  const reserve = () => run(async () => {
    const v = await api.createBooking({ zone_id: zoneId, user_id: app.userId, duration_min: dur, eta_min: eta });
    apply(v);
    app.addTrip({ type: 'booking', id: v.id, zoneId });
  });
  const pay = () => run(async () => {
    const o = await api.payOrder(b.id);
    if (o.mode === 'mock') { await api.confirmMock(b.id); await refresh(b.id); return; }
    setErr(`Razorpay test order ${o.order_id} created. The Razorpay checkout screen is added in the payments step.`);
  });

  if (bookingId && !b && !err) return <View><Header title="Booking" onBack={nav.pop} /><Loading /></View>;

  // Step 1: choose time, then reserve (creates the 10-minute hold)
  if (!b) {
    const price = zone ? (zone.price_per_hour * dur) / 60 : 0;
    return (
      <ScrollView contentContainerStyle={{ padding: 12 }}>
        <Header title="Reserve a slot" onBack={nav.pop} />
        <Card>
          <Text style={{ color: C.text, fontWeight: '700', fontSize: 16 }}>{zone ? zone.facility_name : zoneId}</Text>
          <Text style={{ color: C.sub, marginTop: 10 }}>How long will you park?</Text>
          <View style={{ flexDirection: 'row', marginTop: 8 }}>
            {DURATIONS.map((d) => <Chip key={d} label={d >= 60 ? `${d / 60} h` : `${d} min`} on={dur === d} onPress={() => setDur(d)} />)}
          </View>
          <Text style={{ color: C.sub, marginTop: 14 }}>Arriving in (min){zone ? ` · about ${travelMinutes(zone)} min away` : ''}</Text>
          <View style={{ flexDirection: 'row', marginTop: 8 }}>
            {ETAS.map((e) => <Chip key={e} label={`${e}`} on={eta === e} onPress={() => setEta(e)} />)}
          </View>
          <Row k="Price" v={money(price)} />
        </Card>
        {err ? <Banner text={err} /> : null}
        <Btn title="Reserve and hold for 10 min" loading={busy} onPress={reserve} />
        <Text style={{ color: C.sub, fontSize: 12, textAlign: 'center', marginTop: 8 }}>
          The slot is held while you pay. If you do not pay within 10 minutes it is released.
        </Text>
      </ScrollView>
    );
  }

  // Step 2: hold -> pay -> QR receipt -> check-in / check-out
  return (
    <ScrollView contentContainerStyle={{ padding: 12, paddingBottom: 40 }}>
      <Header title="Your booking" onBack={nav.pop} right={<Badge text={b.state.replace('_', ' ')} color={LIVE.includes(b.state) ? C.teal : C.grey} />} />
      <Card>
        <Row k="Zone" v={`${zone ? zone.facility_name : b.zone_id}`} />
        <Row k="Booking id" v={b.id} />
        <Row k="Time" v={`${clock(b.start)} - ${clock(b.end)}`} />
        <Row k="Amount" v={money(b.amount)} />
        {b.payment_id ? <Row k="Payment" v={b.payment_id} /> : null}
      </Card>

      {b.state === 'HELD' ? (
        <Card>
          <Text style={{ color: C.amber, fontWeight: '700', fontSize: 16 }}>Slot held for {mmss(secs ?? 0)}</Text>
          <Text style={{ color: C.sub, marginTop: 4 }}>Pay before the timer ends to confirm your slot.</Text>
        </Card>
      ) : null}

      {b.qr_payload ? (
        <Card style={{ alignItems: 'center' }}>
          <Text style={{ color: C.text, fontWeight: '700', marginBottom: 10 }}>QR receipt</Text>
          <View style={{ backgroundColor: '#fff', padding: 12, borderRadius: 10 }}>
            <QRCode value={b.qr_payload} size={170} />
          </View>
          <Text style={{ color: C.sub, marginTop: 8 }}>{b.qr_payload}</Text>
        </Card>
      ) : null}

      {STATE_INFO[b.state] ? <Banner kind={b.state === 'COMPLETED' ? 'info' : 'warn'} text={STATE_INFO[b.state]} /> : null}
      {err ? <Banner text={err} /> : null}

      {b.state === 'HELD' ? <Btn title={`Pay ${money(b.amount)}`} loading={busy} onPress={pay} /> : null}
      {b.state === 'CONFIRMED' ? <Btn title="I have arrived: check in" loading={busy}
        onPress={() => run(async () => { await api.checkIn(b.id); await refresh(b.id); })} /> : null}
      {b.state === 'CHECKED_IN' ? <Btn title="Leaving: check out" loading={busy}
        onPress={() => run(async () => { await api.checkOut(b.id); await refresh(b.id); })} /> : null}
      {(b.state === 'HELD' || b.state === 'CONFIRMED') ? <Btn kind="ghost" title="Cancel booking" disabled={busy}
        onPress={() => run(async () => { await api.cancelBooking(b.id); await refresh(b.id); })} /> : null}
      {!LIVE.includes(b.state) ? <Btn title="Back to parking list" onPress={nav.reset} /> : null}
    </ScrollView>
  );
}
