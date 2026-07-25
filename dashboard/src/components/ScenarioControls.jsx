import React, { useState } from 'react';

export default function ScenarioControls({ 
  onStart, onStop, onInjectCrash, onInjectSOS, onInjectSpoof, isConnected, isRunning, vehicles = [] 
}) {
  const [selectedVehicle, setSelectedVehicle] = useState('');

  const handleInject = (handler) => {
    if (handler) {
      handler(selectedVehicle || (vehicles[0] ? vehicles[0].vehicle_id : ''));
    }
  };

  return (
    <div className="controls-panel">
      <div className="controls-row">
        <button className="btn btn--start" onClick={onStart} disabled={!isConnected || isRunning}>
          ▶ Start
        </button>
        <button className="btn btn--stop" onClick={onStop} disabled={!isConnected || !isRunning}>
          ⏹ Stop
        </button>
      </div>
      
      <div style={{ marginTop: '8px' }}>
        <select 
          value={selectedVehicle} 
          onChange={(e) => setSelectedVehicle(e.target.value)}
          style={{ 
            width: '100%', padding: '6px', marginBottom: '8px', 
            background: 'var(--bg-glass)', color: 'var(--text-primary)',
            border: '1px solid var(--border-subtle)', borderRadius: '4px'
          }}
        >
          <option value="">-- Select Vehicle --</option>
          {vehicles.map(v => (
            <option key={v.vehicle_id} value={v.vehicle_id}>{v.vehicle_id}</option>
          ))}
        </select>
      </div>

      <div className="controls-row">
        <button className="btn btn--crash" onClick={() => handleInject(onInjectCrash)}>
          💥 Crash
        </button>
        <button className="btn btn--sos" onClick={() => handleInject(onInjectSOS)}>
          🆘 SOS
        </button>
        <button className="btn btn--spoof" onClick={() => handleInject(onInjectSpoof)}>
          🚫 Spoof
        </button>
      </div>
    </div>
  );
}
