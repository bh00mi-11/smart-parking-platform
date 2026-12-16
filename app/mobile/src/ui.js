import React from 'react';
import { View, Text, Pressable, StyleSheet, ActivityIndicator } from 'react-native';
import { COLORS as C } from './utils';

export function Btn({ title, onPress, kind = 'primary', disabled, loading, style }) {
  const bg = kind === 'primary' ? C.teal : kind === 'danger' ? C.red : 'transparent';
  const fg = kind === 'primary' ? C.bg : C.text;
  return (
    <Pressable onPress={onPress} disabled={disabled || loading}
      style={[s.btn, { backgroundColor: bg, opacity: disabled ? 0.45 : 1 },
        kind === 'ghost' && { borderWidth: 1, borderColor: C.teal }, style]}>
      {loading ? <ActivityIndicator color={fg} /> : <Text style={[s.btnText, { color: fg }]}>{title}</Text>}
    </Pressable>
  );
}

export const Badge = ({ text, color = C.teal }) => (
  <View style={[s.badge, { backgroundColor: color }]}><Text style={s.badgeText}>{text}</Text></View>
);

export function Chip({ label, on, onPress }) {
  return (
    <Pressable onPress={onPress} style={[s.chip, on && { backgroundColor: C.teal, borderColor: C.teal }]}>
      <Text style={{ color: on ? C.bg : C.sub, fontWeight: '600', fontSize: 13 }}>{label}</Text>
    </Pressable>
  );
}

export function Banner({ text, kind = 'error', action, onAction }) {
  const bg = kind === 'error' ? '#5A1F26' : kind === 'warn' ? '#4D3B12' : '#12353A';
  return (
    <View style={[s.banner, { backgroundColor: bg }]}>
      <Text style={{ color: C.text, flex: 1, fontSize: 13 }}>{text}</Text>
      {action ? <Pressable onPress={onAction}><Text style={{ color: C.teal, fontWeight: '700' }}>{action}</Text></Pressable> : null}
    </View>
  );
}

export const Loading = ({ text }) => (
  <View style={{ padding: 24, alignItems: 'center' }}>
    <ActivityIndicator color={C.teal} size="large" />
    {text ? <Text style={{ color: C.sub, marginTop: 10 }}>{text}</Text> : null}
  </View>
);

export const Card = ({ children, style, onPress }) =>
  onPress ? <Pressable onPress={onPress} style={[s.card, style]}>{children}</Pressable>
    : <View style={[s.card, style]}>{children}</View>;

export const Row = ({ k, v }) => (
  <View style={{ flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 4 }}>
    <Text style={{ color: C.sub }}>{k}</Text><Text style={{ color: C.text, fontWeight: '600' }}>{v}</Text>
  </View>
);

export const Header = ({ title, onBack, right }) => (
  <View style={s.header}>
    {onBack ? <Pressable onPress={onBack} hitSlop={12}><Text style={s.back}>{'<'} Back</Text></Pressable> : null}
    <Text style={s.title} numberOfLines={1}>{title}</Text>
    <View style={{ minWidth: 40, alignItems: 'flex-end' }}>{right}</View>
  </View>
);

const s = StyleSheet.create({
  btn: { borderRadius: 12, paddingVertical: 14, paddingHorizontal: 18, alignItems: 'center', marginTop: 10 },
  btnText: { fontWeight: '700', fontSize: 16 },
  badge: { borderRadius: 10, paddingHorizontal: 10, paddingVertical: 5 },
  badgeText: { color: '#fff', fontWeight: '700', fontSize: 13 },
  chip: { borderRadius: 16, borderWidth: 1, borderColor: C.grey, paddingHorizontal: 12, paddingVertical: 6, marginRight: 8 },
  banner: { flexDirection: 'row', alignItems: 'center', borderRadius: 10, padding: 10, marginHorizontal: 12, marginTop: 8, gap: 10 },
  card: { backgroundColor: C.card, borderRadius: 14, padding: 14, marginBottom: 10 },
  header: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingHorizontal: 16, paddingTop: 44, paddingBottom: 10 },
  title: { flex: 1, color: C.teal, fontSize: 20, fontWeight: 'bold' },
  back: { color: C.sub, fontSize: 15 },
});
