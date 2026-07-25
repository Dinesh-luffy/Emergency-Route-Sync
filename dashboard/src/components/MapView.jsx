import React, { useState } from 'react';
import { MapContainer, TileLayer, Marker, Popup, Circle } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

const MAP_THEMES = {
  dark: {
    name: 'Dark Mode',
    url: 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
  },
  light: {
    name: 'Light Mode',
    url: 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
  },
  streets: {
    name: 'Detailed Streets',
    url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  },
  satellite: {
    name: 'Satellite',
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attribution: 'Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community'
  }
};

export default function MapView({ vehicles = [], signals = {} }) {
  const center = [17.40, 78.40];
  const [themeKey, setThemeKey] = useState('streets');

  const getMarkerClass = (state) => {
    const s = (state || '').toUpperCase();
    switch(s) {
      case 'CRASH': return 'vehicle-marker--crash';
      case 'SOS': return 'vehicle-marker--sos';
      case 'SPOOFING': return 'vehicle-marker--spoofing';
      case 'AMBULANCE': return 'vehicle-marker--ambulance';
      default: return 'vehicle-marker--normal';
    }
  };

  const createVehicleIcon = (vehicle) => {
    return L.divIcon({
      className: `vehicle-marker ${getMarkerClass(vehicle.state)}`,
      html: `<div style="font-size: 10px; font-family: var(--font-mono); font-weight: bold;">${vehicle.vehicle_id.split('-')[1] || vehicle.vehicle_id.substring(0,2)}</div>`,
      iconSize: [32, 32],
      iconAnchor: [16, 16],
      popupAnchor: [0, -16]
    });
  };

  const rsuIcon = L.divIcon({
    className: 'vehicle-marker vehicle-marker--rsu',
    html: '<div style="font-size: 10px; font-weight: bold; color: #a5b4fc;">RSU</div>',
    iconSize: [40, 40],
    iconAnchor: [20, 20]
  });

  return (
    <div className="map-container" style={{ position: 'relative', width: '100%', height: '100%' }}>
      <MapContainer center={center} zoom={15} style={{ height: '100%', width: '100%' }}>
        <TileLayer
          key={themeKey}
          url={MAP_THEMES[themeKey].url}
          attribution={MAP_THEMES[themeKey].attribution}
        />

        <Marker position={center} icon={rsuIcon}>
          <Popup>
            <div style={{ color: 'var(--text-primary)' }}>
              <strong>Roadside Unit (RSU-01)</strong><br/>
              Status: Operational<br/>
              Range: 1000m
            </div>
          </Popup>
        </Marker>
        <Circle center={center} radius={1000} pathOptions={{ color: 'rgba(99, 102, 241, 0.4)', fillColor: 'rgba(99, 102, 241, 0.05)', weight: 1.5 }} />

        {vehicles.map((v) => (
          <Marker 
            key={v.vehicle_id} 
            position={[v.lat, v.lon]} 
            icon={createVehicleIcon(v)}
          >
            <Popup>
              <div style={{ background: 'var(--bg-secondary)', color: 'var(--text-primary)', padding: '4px', borderRadius: '4px' }}>
                <strong>{v.vehicle_id}</strong><br/>
                State: {v.state}<br/>
                Speed: {v.speed?.toFixed(1) || v.speed_kmh?.toFixed(1)} km/h<br/>
                Trust: {v.trust_score?.toFixed(2) ?? 'N/A'}
              </div>
            </Popup>
          </Marker>
        ))}
      </MapContainer>
      
      <div className="map-overlay" style={{ top: '10px', right: '10px', display: 'flex', gap: '4px', background: 'rgba(17, 24, 39, 0.85)', padding: '4px', borderRadius: '6px', border: '1px solid rgba(255, 255, 255, 0.1)', backdropFilter: 'blur(8px)', zIndex: 1000 }}>
        {Object.entries(MAP_THEMES).map(([key, value]) => (
          <button
            key={key}
            onClick={() => setThemeKey(key)}
            style={{
              background: themeKey === key ? 'var(--accent-indigo)' : 'transparent',
              color: 'white',
              border: 'none',
              padding: '4px 8px',
              fontSize: '11px',
              fontWeight: '600',
              borderRadius: '4px',
              cursor: 'pointer',
              transition: 'all 0.2s'
            }}
          >
            {value.name}
          </button>
        ))}
      </div>
      
      {signals && Object.keys(signals).length > 0 && (
        <div className="map-overlay map-overlay--top-left" style={{ zIndex: 1000 }}>
          <div className="signal-indicator">
            {Object.entries(signals).map(([dir, state]) => (
              <div key={dir} className={`signal-light signal-light--${(state || '').toLowerCase()}`}>
                {dir.substring(0,1).toUpperCase()}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
