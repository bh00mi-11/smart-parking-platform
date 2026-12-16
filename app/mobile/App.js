import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { BackHandler, View, StatusBar } from 'react-native';
import * as Location from 'expo-location';
import { setBase, getBase } from './src/api';
import { useZones } from './src/hooks';
import ServerModal from './src/ServerModal';
import { COLORS as C } from './src/utils';
import HomeScreen from './src/screens/HomeScreen';
import ZoneScreen from './src/screens/ZoneScreen';
import BookingScreen from './src/screens/BookingScreen';
import TokenScreen from './src/screens/TokenScreen';

const userId = 'app-' + Math.random().toString(36).slice(2, 10); // no login in the demo

export default function App() {
  const [stack, setStack] = useState([{ name: 'home' }]);
  const [apiKey, setApiKey] = useState(getBase());
  const [serverOpen, setServerOpen] = useState(false);
  const [coords, setCoords] = useState(null);
  const [locStatus, setLocStatus] = useState('asking');
  const [active, setActive] = useState(null);

  // Location permission request (falls back to the Pune demo centre when denied)
  useEffect(() => {
    (async () => {
      try {
        const { status } = await Location.requestForegroundPermissionsAsync();
        if (status !== 'granted') { setLocStatus('denied'); return; }
        const p = await Location.getCurrentPositionAsync({});
        setCoords({ lat: p.coords.latitude, lon: p.coords.longitude });
        setLocStatus('granted');
      } catch (_) { setLocStatus('denied'); }
    })();
  }, []);

  const data = useZones(coords, apiKey);

  const nav = useMemo(() => ({
    push: (s) => setStack((st) => [...st, s]),
    pop: () => setStack((st) => (st.length > 1 ? st.slice(0, -1) : st)),
    replace: (s) => setStack((st) => [...st.slice(0, -1), s]),
    reset: () => setStack([{ name: 'home' }]),
  }), []);

  useEffect(() => {
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      if (stack.length > 1) { nav.pop(); return true; }
      return false;
    });
    return () => sub.remove();
  }, [stack, nav]);

  const saveServer = useCallback((url, commit) => { setBase(url); if (commit) setApiKey(getBase()); }, []);
  const app = { data, userId, active, setActive, locStatus, openServer: () => setServerOpen(true) };

  const top = stack[stack.length - 1];
  const Screen = { home: HomeScreen, zone: ZoneScreen, booking: BookingScreen, token: TokenScreen }[top.name];

  return (
    <View style={{ flex: 1, backgroundColor: C.bg }}>
      <StatusBar barStyle="light-content" />
      <Screen key={stack.length + top.name} app={app} nav={nav} {...top} />
      <ServerModal visible={serverOpen} onClose={() => setServerOpen(false)} onSave={saveServer} />
    </View>
  );
}
