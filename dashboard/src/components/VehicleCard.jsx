import React from 'react';
import TrustMeter from './TrustMeter';

export default function VehicleCard({ vehicle }) {
  if (!vehicle) return null;

  const state = (vehicle.state || 'NORMAL').toLowerCase();
  const stateClass = `state--${state}`;
  const cardClass = `vehicle-card vehicle-card--${state}`;
  const speed = vehicle.speed_kmh ?? vehicle.speed ?? 0;
  const heading = vehicle.heading_deg ?? vehicle.heading ?? 0;

  const stateEmoji = {
    'normal': '🟢', 'crash': '💥', 'sos': '🆘',
    'spoofing': '🚫', 'ambulance': '🚑'
  };

  return (
    <div className={cardClass}>
      <div className="vehicle-card__header">
        <span className="vehicle-card__id">{stateEmoji[state] || '🚗'} {vehicle.vehicle_id}</span>
        <span className={`vehicle-card__state ${stateClass}`}>
          {state.toUpperCase()}
        </span>
      </div>
      <div className="vehicle-card__details">
        <div>Spd: <span className="vehicle-card__detail-value">{speed.toFixed(1)} km/h</span></div>
        <div>Hdg: <span className="vehicle-card__detail-value">{heading.toFixed(0)}°</span></div>
        <div>Lat: <span className="vehicle-card__detail-value">{(vehicle.lat ?? 0).toFixed(5)}</span></div>
        <div>Lon: <span className="vehicle-card__detail-value">{(vehicle.lon ?? 0).toFixed(5)}</span></div>
      </div>
      <div className="mt-sm">
        <TrustMeter score={vehicle.trust_score ?? 0.5} label="Trust" />
      </div>
    </div>
  );
}
