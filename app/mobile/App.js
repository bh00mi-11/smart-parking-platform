import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { BackHandler, View, StatusBar } from 'react-native';
import * as Location from 'expo-location';
import { setBase, getBase } from './src/api';
import { useZones } from './src/hooks';
import ServerModal from './src/ServerModal';
import { COLORS as C } from './src/utils';
import WelcomeScreen from './src/screens/WelcomeScreen';
import HomeScreen from './src/screens/HomeScreen';
import RecommendScreen from './src/screens/RecommendScreen';
import ZoneScreen from './src/screens/ZoneScreen';
import BookingScreen from './src/screens/BookingScreen';
import TokenScreen from './src/screens/TokenScreen';
import TripsScreen from './src/screens/TripsScreen';

const SCREENS = {
  welcome: WelcomeScreen, home: HomeScreen, recommend: RecommendScreen, zone: ZoneScreen,
  booking: BookingScreen, token: TokenScreen, trips: TripsScreen,
};
const slug = (s) => (s || 'guest').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'guest';
const RUN = Math.random().toString(36).slice(2, 8);

export default function App() {
  const [stack, setStack] = useState([{ name: 'welcome' }]);
  const [apiKey, setApiKey] = useState(getBase());
  const [serverOpen, setServerOpen] = useState(false);
  const [coords, setCoords] = useState(null);
  const [locStatus, setLocStatus] = useState('asking');
  const [active, setActive] = useState(null);
  const [profile, setProfile] = useState('');
  const [trips, setTrips] = useState([]);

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
  const addTrip = useCallback((t) => setTrips((ts) => (ts.some((x) => x.id === t.id) ? ts : [t, ...ts])), []);
  // The backend has no accounts in this version: the user id is just a label for bookings.
  const userId = useMemo(() => `${slug(profile)}-${RUN}`, [profile]);

  const app = {
    data, userId, profile, setProfile, trips, addTrip, active, setActive, locStatus,
    openServer: () => setServerOpen(true),
  };

  const top = stack[stack.length - 1];
  const Screen = SCREENS[top.name];

  return (
    <View style={{ flex: 1, backgroundColor: C.bg }}>
      <StatusBar barStyle="light-content" />
      <Screen key={stack.length + top.name} app={app} nav={nav} {...top} />
      <ServerModal visible={serverOpen} onClose={() => setServerOpen(false)} onSave={saveServer} />
    </View>
  );
}
