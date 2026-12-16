import React, { useMemo } from 'react';
import { View } from 'react-native';
import qrcode from 'qrcode-generator';

// Pure-JS QR code drawn with Views (no native module, so no new APK build is needed).
export default function QR({ value, size = 170 }) {
  const rows = useMemo(() => {
    const q = qrcode(0, 'M');
    q.addData(String(value));
    q.make();
    const n = q.getModuleCount();
    const out = [];
    for (let r = 0; r < n; r++) {
      const runs = []; let c = 0;
      while (c < n) {
        if (!q.isDark(r, c)) { c++; continue; }
        let e = c; while (e < n && q.isDark(r, e)) e++;
        runs.push([c, e - c]); c = e;
      }
      out.push(runs);
    }
    return { n, out };
  }, [value]);
  const cell = size / rows.n;
  return (
    <View style={{ width: size, height: size, backgroundColor: '#fff' }}>
      {rows.out.map((runs, r) => (
        <View key={r} style={{ height: cell, width: size }}>
          {runs.map(([c, w]) => (
            <View key={c} style={{ position: 'absolute', left: c * cell, width: w * cell, height: cell, backgroundColor: '#000' }} />
          ))}
        </View>
      ))}
    </View>
  );
}
