import React, { useState } from 'react';
import { View, Text, StyleSheet, StatusBar, FlatList, Pressable } from 'react-native';
import { Map, Camera, Marker } from '@maplibre/maplibre-react-native';
import { ZONES } from './zones';

const STYLE = 'https://tiles.openfreemap.org/styles/liberty';

const rangeText = (z) =>
  z.free_low === z.free_high ? `${z.free_low}` : `${z.free_low}-${z.free_high}`;

const colorFor = (z) => {
  const ratio = (z.free_low + z.free_high) / 2 / z.capacity;
  return ratio > 0.25 ? '#2E9E5B' : ratio > 0.08 ? '#E0A526' : '#D64545';
};

export default function App() {
  const [selected, setSelected] = useState(ZONES[0]);

  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" />
      <Text style={styles.header}>ParkSmart</Text>

      <View style={styles.mapBox}>
        <Map style={styles.map} mapStyle={STYLE}>
          <Camera initialViewState={{ center: [77.321, 19.138], zoom: 13 }} />
          {ZONES.map((z) => (
            <Marker key={z.zone_id} id={z.zone_id} lngLat={z.lngLat}
              onPress={() => setSelected(z)}>
              <View style={[styles.pin, { backgroundColor: colorFor(z) }]}>
                <Text style={styles.pinText}>{rangeText(z)}</Text>
              </View>
            </Marker>
          ))}
        </Map>
      </View>

      <FlatList
        data={ZONES}
        keyExtractor={(z) => z.zone_id}
        contentContainerStyle={{ padding: 12 }}
        renderItem={({ item }) => (
          <Pressable onPress={() => setSelected(item)}
            style={[styles.card, selected.zone_id === item.zone_id && styles.cardOn]}>
            <View style={{ flex: 1 }}>
              <Text style={styles.name}>{item.name}</Text>
              <Text style={styles.meta}>
                {item.zone_type} · {item.source} · confidence {Math.round(item.confidence * 100)}%
              </Text>
            </View>
            <View style={[styles.badge, { backgroundColor: colorFor(item) }]}>
              <Text style={styles.badgeText}>{rangeText(item)} free</Text>
            </View>
          </Pressable>
        )}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0B132B' },
  header: { color: '#5BC0BE', fontSize: 20, fontWeight: 'bold', padding: 16, paddingTop: 44 },
  mapBox: { height: '48%' },
  map: { flex: 1 },
  pin: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 14, borderWidth: 2, borderColor: '#fff' },
  pinText: { color: '#fff', fontWeight: 'bold' },
  card: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#1C2541',
    borderRadius: 14, padding: 14, marginBottom: 10 },
  cardOn: { borderWidth: 2, borderColor: '#5BC0BE' },
  name: { color: '#fff', fontSize: 16, fontWeight: 'bold' },
  meta: { color: '#C5D0E6', fontSize: 12, marginTop: 4 },
  badge: { borderRadius: 10, paddingHorizontal: 10, paddingVertical: 6 },
  badgeText: { color: '#fff', fontWeight: 'bold' },
});