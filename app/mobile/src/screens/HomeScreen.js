import React, { useMemo, useState } from 'react';
import { View, Text, TextInput, FlatList, RefreshControl, Pressable, StyleSheet } from 'react-native';
import ParkMap from '../ParkMap';
import { Badge, Banner, Btn, Card, Chip, Loading } from '../ui';
import { COLORS as C, colorFor, fmtAgo, isStale, money, pct, rangeText } from '../utils';
import { recommend, sortZones } from '../recommend';

const PREFS = [['available', 'Most available'], ['closest', 'Closest'], ['cheapest', 'Cheapest']];

function ZoneCard({ z, onPress }) {
  return (
    <Card onPress={onPress}>
      <View style={{ flexDirection: 'row', alignItems: 'center' }}>
        <View style={{ flex: 1 }}>
          <Text style={s.name}>{z.facility_name}</Text>
          <Text style={s.meta}>
            {z.zone_id} · {z.zone_type} · {money(z.price_per_hour)}/h
            {z.distance_km != null ? ` · ${z.distance_km} km (~${z.eta} min)` : ''}
          </Text>
          <Text style={s.meta}>
            {z.latest ? `confidence ${pct(z.latest.confidence)} · ${z.latest.source} · ${fmtAgo(z.latest)}` : 'no camera/sensor data yet'}
            {isStale(z.latest) && z.latest ? ' · STALE' : ''}
          </Text>
          {z.p != null ? <Text style={[s.meta, { color: C.teal }]}>Chance of space on arrival: {pct(z.p)}</Text> : null}
        </View>
        <Badge text={z.latest ? `${rangeText(z.latest)} free` : 'no data'} color={colorFor(z)} />
      </View>
    </Card>
  );
}

export default function HomeScreen({ app, nav }) {
  const { zones, loading, error, demo, live, origin, reload } = app.data;
  const [q, setQ] = useState('');
  const [pref, setPref] = useState('available');

  const shown = useMemo(() => zones.filter((z) =>
    `${z.facility_name} ${z.zone_id}`.toLowerCase().includes(q.trim().toLowerCase())), [zones, q]);
  const rec = useMemo(() => recommend(shown, pref), [shown, pref]);
  const list = useMemo(() => sortZones(shown, pref), [shown, pref]);
  const open = (z) => nav.push({ name: 'zone', zoneId: z.zone_id });

  const header = rec.primary ? (
    <Card style={{ borderWidth: 1, borderColor: C.teal }}>
      <Text style={{ color: C.teal, fontWeight: '700' }}>Recommended for you</Text>
      <Pressable onPress={() => open(rec.primary)}>
        <Text style={s.name}>{rec.primary.facility_name} ({rec.primary.zone_id})</Text>
        <Text style={s.meta}>
          {pct(rec.primary.p)} chance of space on arrival · ~{rec.primary.eta} min away · {money(rec.primary.price_per_hour)}/h
        </Text>
      </Pressable>
      {rec.backupTriggered ? (
        <Text style={{ color: C.amber, fontSize: 12, marginTop: 6 }}>Chance is below 70%: consider the backup.</Text>
      ) : null}
      {rec.backup ? (
        <Pressable onPress={() => open(rec.backup)} style={{ marginTop: 8 }}>
          <Text style={s.meta}>Backup: {rec.backup.facility_name} ({rec.backup.zone_id}) · {pct(rec.backup.p)}</Text>
        </Pressable>
      ) : null}
    </Card>
  ) : null;

  return (
    <View style={{ flex: 1 }}>
      <View style={s.top}>
        <View>
          <Text style={s.logo}>ParkSmart</Text>
          <Text style={{ color: C.sub, fontSize: 12 }}>Hi, {app.profile || 'guest'}</Text>
        </View>
        <Pressable onPress={app.openServer} hitSlop={10} style={{ alignItems: 'flex-end' }}>
          <Text style={{ color: live ? C.green : C.grey, fontWeight: '700' }}>{live ? 'LIVE' : 'OFFLINE'}</Text>
          <Text style={{ color: C.sub, fontSize: 12 }}>server settings</Text>
        </Pressable>
      </View>

      <View style={{ flexDirection: 'row', paddingHorizontal: 12, gap: 8 }}>
        <Btn title="Find me parking" onPress={() => nav.push({ name: 'recommend' })} style={{ flex: 1, marginTop: 0 }} />
        <Btn kind="ghost" title={`My trips${app.trips.length ? ` (${app.trips.length})` : ''}`}
          onPress={() => nav.push({ name: 'trips' })} style={{ flex: 1, marginTop: 0 }} />
      </View>

      {app.active ? (
        <Banner kind="info" text={`Active ${app.active.type === 'booking' ? 'booking' : 'Arrival Token'}: tap to open`}
          action="Open" onAction={() => nav.push(app.active.type === 'booking'
            ? { name: 'booking', zoneId: app.active.zoneId, bookingId: app.active.id }
            : { name: 'token', code: app.active.id, zoneId: app.active.zoneId })} />
      ) : null}
      {demo ? <Banner kind="warn" text={app.locStatus === 'denied'
        ? 'Location permission denied: showing distances from the Pune demo centre.'
        : 'Demo data is around Pune: distances are measured from the Pune centre.'} /> : null}
      {error ? <Banner text={error} action="Retry" onAction={() => reload()} /> : null}

      <TextInput value={q} onChangeText={setQ} placeholder="Search parking by name" placeholderTextColor={C.grey}
        style={s.search} />
      <View style={{ flexDirection: 'row', paddingHorizontal: 12, paddingBottom: 6 }}>
        {PREFS.map(([k, label]) => <Chip key={k} label={label} on={pref === k} onPress={() => setPref(k)} />)}
      </View>

      {zones.length ? (
        <View style={{ height: 190 }}>
          <ParkMap zones={shown} origin={origin} onSelect={open} />
        </View>
      ) : null}

      {loading && !zones.length ? <Loading text="Loading parking zones..." /> : (
        <FlatList
          data={list}
          keyExtractor={(z) => z.zone_id}
          ListHeaderComponent={header}
          contentContainerStyle={{ padding: 12 }}
          refreshControl={<RefreshControl refreshing={loading} onRefresh={() => reload()} tintColor={C.teal} />}
          ListEmptyComponent={!error ? <Text style={{ color: C.sub, textAlign: 'center', marginTop: 20 }}>
            No approved parking facilities match.</Text> : null}
          renderItem={({ item }) => <ZoneCard z={item} onPress={() => open(item)} />}
        />
      )}
    </View>
  );
}

const s = StyleSheet.create({
  top: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 16, paddingTop: 44, paddingBottom: 8 },
  logo: { color: C.teal, fontSize: 22, fontWeight: 'bold' },
  search: { backgroundColor: C.card, color: C.text, borderRadius: 12, padding: 11, marginHorizontal: 12, marginVertical: 8 },
  name: { color: C.text, fontSize: 16, fontWeight: 'bold', marginTop: 2 },
  meta: { color: C.sub, fontSize: 12, marginTop: 3 },
});
