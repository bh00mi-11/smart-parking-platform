import React from 'react';
import {
  View,
  Text,
  StyleSheet,
  StatusBar,
} from 'react-native';

export default function App() {
  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" />

      <Text style={styles.logo}>PARKSMART</Text>

      <Text style={styles.title}>
        Smart Parking
      </Text>

      <Text style={styles.subtitle}>
        Find your parking spot with ease.
      </Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>
          Welcome to Smart Parking
        </Text>

        <Text style={styles.cardText}>
          Discover available parking spaces
          and make your journey easier.
        </Text>
      </View>

      <Text style={styles.footer}>
        Your parking journey starts here.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0B132B',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
  },

  logo: {
    color: '#5BC0BE',
    fontSize: 16,
    fontWeight: 'bold',
    letterSpacing: 3,
    marginBottom: 20,
  },

  title: {
    color: '#FFFFFF',
    fontSize: 32,
    fontWeight: 'bold',
    textAlign: 'center',
  },

  subtitle: {
    color: '#C5D0E6',
    fontSize: 16,
    textAlign: 'center',
    marginTop: 12,
    marginBottom: 32,
  },

  card: {
    backgroundColor: '#1C2541',
    padding: 24,
    borderRadius: 20,
    width: '100%',
    alignItems: 'center',
  },

  cardTitle: {
    color: '#FFFFFF',
    fontSize: 20,
    fontWeight: 'bold',
    textAlign: 'center',
  },

  cardText: {
    color: '#C5D0E6',
    fontSize: 15,
    textAlign: 'center',
    marginTop: 12,
    lineHeight: 24,
  },

  footer: {
    color: '#5BC0BE',
    fontSize: 14,
    marginTop: 32,
  },
});