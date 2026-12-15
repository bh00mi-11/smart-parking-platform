// Dummy data in the OccupancyUpdate shape from docs/api_contract.md
// (name and lngLat are app-only extras; replace with the real API later)
export const ZONES = [
  { facility_id: 'FAC-CENTRAL', zone_id: 'ZONE-LEVEL-1', name: 'Central Mall Parking',
    lngLat: [77.3210, 19.1383], zone_type: 'managed', capacity: 50,
    free_low: 12, free_high: 12, source: 'camera', confidence: 0.99, age_seconds: 4 },
  { facility_id: 'FAC-NORTH', zone_id: 'ZONE-OPEN-SURFACE', name: 'North Market Street',
    lngLat: [77.3290, 19.1450], zone_type: 'open', capacity: 80,
    free_low: 8, free_high: 18, source: 'manual', confidence: 0.54, age_seconds: 900 },
  { facility_id: 'FAC-STATION', zone_id: 'ZONE-A', name: 'Railway Station Lot',
    lngLat: [77.3120, 19.1290], zone_type: 'managed', capacity: 120,
    free_low: 3, free_high: 7, source: 'simulator', confidence: 0.82, age_seconds: 120 },
];
export const rangeText = (z) =>
  z.free_low === z.free_high ? `${z.free_low}` : `${z.free_low}-${z.free_high}`;

export const colorFor = (z) => {
  const ratio = (z.free_low + z.free_high) / 2 / z.capacity;
  return ratio > 0.25 ? '#2E9E5B' : ratio > 0.08 ? '#E0A526' : '#D64545';
};