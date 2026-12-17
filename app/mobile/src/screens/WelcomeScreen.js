import React, { useState } from 'react';
import { View, Text, TextInput, ScrollView, Pressable } from 'react-native';
import { Btn } from '../ui';
import { COLORS as C } from '../utils';

const POINTS = [
  ['Live availability', 'See how many spaces are free, with a confidence level.'],
  ['Smart recommendation', 'We rank lots by the chance of space when you arrive, plus a backup.'],
  ['Two ways to park', 'Guaranteed booking for managed lots, Arrival Token for open zones.'],
];

// First page. The backend has no user accounts in this version, so this is a guest
// profile (name only), not a login. If the team adds auth later, only api.js changes.
export default function WelcomeScreen({ app, nav }) {
  const [name, setName] = useState('');
  const start = () => { app.setProfile(name.trim()); nav.reset(); };
  return (
    <ScrollView contentContainerStyle={{ padding: 20, paddingTop: 70 }}>
      <Text style={{ color: C.teal, fontSize: 36, fontWeight: 'bold' }}>ParkSmart</Text>
      <Text style={{ color: C.text, fontSize: 18, marginTop: 6 }}>Find, reserve and park without circling.</Text>
      <View style={{ marginTop: 26 }}>
        {POINTS.map(([t, d]) => (
          <View key={t} style={{ backgroundColor: C.card, borderRadius: 14, padding: 14, marginBottom: 10 }}>
            <Text style={{ color: C.text, fontWeight: '700' }}>{t}</Text>
            <Text style={{ color: C.sub, marginTop: 3, fontSize: 13 }}>{d}</Text>
          </View>
        ))}
      </View>
      <Text style={{ color: C.sub, marginTop: 14 }}>Your name (optional)</Text>
      <TextInput value={name} onChangeText={setName} placeholder="e.g. Vaishnavi" placeholderTextColor={C.grey}
        style={{ backgroundColor: C.card, color: C.text, borderRadius: 12, padding: 12, marginTop: 6 }} />
      <Btn title="Get started" onPress={start} />
      <Text style={{ color: C.grey, fontSize: 12, textAlign: 'center', marginTop: 14 }}>
        Demo mode: no account is needed.
      </Text>
      <Pressable onPress={app.openServer} style={{ marginTop: 16 }}>
        <Text style={{ color: C.teal, textAlign: 'center' }}>Server settings</Text>
      </Pressable>
    </ScrollView>
  );
}
