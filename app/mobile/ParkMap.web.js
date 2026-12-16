import React from 'react';
import { View } from 'react-native';

export default function ParkMap() {
  return (
    <View style={{ flex: 1 }}>
      <iframe
        title="map"
        src="https://www.openstreetmap.org/export/embed.html?bbox=77.28,19.11,77.36,19.16&layer=mapnik"
        style={{ border: 0, width: '100%', height: '100%' }}
      />
    </View>
  );
}