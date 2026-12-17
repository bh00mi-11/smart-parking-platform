import React, { useEffect, useState } from 'react';
import { ScrollView, View, Text } from 'react-native';
import { Badge, Card, Header } from '../ui';
import { COLORS as C } from '../utils';
import { getBooking, getToken } from '../api';

const LIVE = ['HELD', 'CONFIRMED', 'CHECKED_IN', 'ACTIVE'];

export default function TripsScreen({ app, nav }) {
  const [states, setStates] = useState({});
  useEffect(() => {
    app.trips.forEach((t) => {
      (t.type === 'booking' ? getBooking(t.id) : getToken(t.id))
        .then((v) => setStates((s) => ({ ...s, [t.id]: v.state })))
        .catch(() => {});
    });
  }, []);

  const open = (t) => nav.push(t.type === 'booking'
    ? { name: 'booking', zoneId: t.zoneId, bookingId: t.id }
    : { name: 'token', code: t.id, zoneId: t.zoneId });

  return (
    <ScrollView contentContainerStyle={{ padding: 12 }}>
      <Header title="My trips" onBack={nav.pop} />
      {!app.trips.length ? (
        <Text style={{ color: C.sub, textAlign: 'center', marginTop: 30 }}>
          No trips yet. Reserve a slot or get an Arrival Token and it will appear here.
        </Text>
      ) : app.trips.map((t) => {
        const z = app.data.zones.find((x) => x.zone_id === t.zoneId);
        const st = states[t.id];
        return (
          <Card key={t.id} onPress={() => open(t)}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <View style={{ flex: 1 }}>
                <Text style={{ color: C.text, fontWeight: '700' }}>{z ? z.facility_name : t.zoneId}</Text>
                <Text style={{ color: C.sub, fontSize: 12, marginTop: 3 }}>
                  {t.type === 'booking' ? 'Guaranteed booking' : 'Arrival Token'} · {t.id}
                </Text>
              </View>
              <Badge text={st ? st.replace('_', ' ') : '...'} color={st && LIVE.includes(st) ? C.teal : C.grey} />
            </View>
          </Card>
        );
      })}
    </ScrollView>
  );
}
