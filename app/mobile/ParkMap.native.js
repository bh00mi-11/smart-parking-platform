import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { Map, Camera, Marker } from '@maplibre/maplibre-react-native';
import { rangeText, colorFor } from './zones';

const STYLE = 'https://tiles.openfreemap.org/styles/liberty';

export default function ParkMap({ zones, onSelect }) {
  return (
    <Map style={{ flex: 1 }} mapStyle={STYLE}>
      <Camera initialViewState={{ center: [77.321, 19.138], zoom: 13 }} />
      {zones.map((z) => (
        <Marker key={z.zone_id} id={z.zone_id} lngLat={z.lngLat} onPress={() => onSelect(z)}>
          <View style={[styles.pin, { backgroundColor: colorFor(z) }]}>
            <Text style={styles.pinText}>{rangeText(z)}</Text>
          </View>
        </Marker>
      ))}
    </Map>
  );
}

const styles = StyleSheet.create({
  pin: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 14, borderWidth: 2, borderColor: '#fff' },
  pinText: { color: '#fff', fontWeight: 'bold' },
});