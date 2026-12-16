import React from 'react';
import { View, Text } from 'react-native';
import { colorFor, rangeText } from './utils';

// Browser preview only: OpenStreetMap + a marker legend. The real MapLibre map runs on Android.
export default function ParkMap({ zones, origin, onSelect }) {
  const lons = zones.map((z) => z.lon).concat(origin.lon);
  const lats = zones.map((z) => z.lat).concat(origin.lat);
  const pad = 0.02;
  const bbox = [Math.min(...lons) - pad, Math.min(...lats) - pad, Math.max(...lons) + pad, Math.max(...lats) + pad].join(',');
  return (
    <View style={{ flex: 1 }}>
      <iframe title="map" style={{ border: 0, width: '100%', height: '100%' }}
        src={`https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${origin.lat},${origin.lon}`} />
      <View style={{ position: 'absolute', left: 6, top: 6, flexDirection: 'row', flexWrap: 'wrap', maxWidth: '70%' }}>
        {zones.map((z) => (
          <Text key={z.zone_id} onPress={() => onSelect(z)}
            style={{ backgroundColor: colorFor(z), color: '#fff', fontWeight: '700', fontSize: 11, padding: 4, margin: 2, borderRadius: 8, cursor: 'pointer' }}>
            {z.zone_id.replace('ZONE-', '')}: {rangeText(z.latest)}
          </Text>
        ))}
      </View>
    </View>
  );
}
