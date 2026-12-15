import React, { useState } from 'react';
import { View, Text, StyleSheet, StatusBar, FlatList, Pressable } from 'react-native';
import ParkMap from './ParkMap';
import { ZONES, rangeText, colorFor } from './zones';

export default function App() {
  const [selected, setSelected] = useState(ZONES[0]);

  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" />
      <Text style={styles.header}>ParkSmart</Text>

      <View style={styles.mapBox}>
        <ParkMap zones={ZONES} onSelect={setSelected} />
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
  card: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#1C2541',
    borderRadius: 14, padding: 14, marginBottom: 10 },
  cardOn: { borderWidth: 2, borderColor: '#5BC0BE' },
  name: { color: '#fff', fontSize: 16, fontWeight: 'bold' },
  meta: { color: '#C5D0E6', fontSize: 12, marginTop: 4 },
  badge: { borderRadius: 10, paddingHorizontal: 10, paddingVertical: 6 },
  badgeText: { color: '#fff', fontWeight: 'bold' },
});