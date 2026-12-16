import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { Map, Camera, Marker } from '@maplibre/maplibre-react-native';
import { colorFor, rangeText } from './utils';

const STYLE = 'https://tiles.openfreemap.org/styles/liberty';

export default function ParkMap({ zones, origin, onSelect }) {
  return (
    <Map style={{ flex: 1 }} mapStyle={STYLE} key={`${origin.lat},${origin.lon}`}>
      <Camera initialViewState={{ center: [origin.lon, origin.lat], zoom: 11.5 }} />
      <Marker id="me" lngLat={[origin.lon, origin.lat]}><View style={s.me} /></Marker>
      {zones.map((z) => (
        <Marker key={z.zone_id} id={z.zone_id} lngLat={[z.lon, z.lat]} onPress={() => onSelect(z)}>
          <View style={[s.pin, { backgroundColor: colorFor(z) }]}><Text style={s.pinText}>{rangeText(z.latest)}</Text></View>
        </Marker>
      ))}
    </Map>
  );
}

const s = StyleSheet.create({
  pin: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 14, borderWidth: 2, borderColor: '#fff' },
  pinText: { color: '#fff', fontWeight: 'bold' },
  me: { width: 16, height: 16, borderRadius: 8, backgroundColor: '#3B82F6', borderWidth: 3, borderColor: '#fff' },
});
