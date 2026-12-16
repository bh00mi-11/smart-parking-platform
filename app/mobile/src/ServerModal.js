import React, { useState } from 'react';
import { Modal, View, Text, TextInput } from 'react-native';
import { Btn } from './ui';
import { COLORS as C } from './utils';
import { getBase, health } from './api';

export default function ServerModal({ visible, onClose, onSave }) {
  const [url, setUrl] = useState(getBase());
  const [msg, setMsg] = useState('');
  const test = async () => {
    setMsg('Testing...');
    const old = getBase();
    try { onSave(url, false); await health(); setMsg('Server reachable'); }
    catch (e) { setMsg(e.message); }
    finally { onSave(old, false); }
  };
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={{ flex: 1, backgroundColor: '#000A', justifyContent: 'center', padding: 20 }}>
        <View style={{ backgroundColor: C.card, borderRadius: 16, padding: 18 }}>
          <Text style={{ color: C.text, fontSize: 18, fontWeight: '700' }}>Backend server</Text>
          <Text style={{ color: C.sub, marginVertical: 8, fontSize: 13 }}>
            On a phone use your laptop's Wi-Fi IP, e.g. http://192.168.1.5:8000
          </Text>
          <TextInput value={url} onChangeText={setUrl} autoCapitalize="none" autoCorrect={false}
            style={{ backgroundColor: C.bg, color: C.text, borderRadius: 10, padding: 12 }} />
          {msg ? <Text style={{ color: C.sub, marginTop: 8 }}>{msg}</Text> : null}
          <Btn title="Test connection" kind="ghost" onPress={test} />
          <Btn title="Save" onPress={() => { onSave(url, true); onClose(); }} />
          <Btn title="Cancel" kind="ghost" onPress={onClose} />
        </View>
      </View>
    </Modal>
  );
}
