import React from 'react';

export default function ArbitrationPanel({ decisions = [] }) {
  if (!decisions || decisions.length === 0) {
    return (
      <div className="empty-state" style={{ padding: '20px', textAlign: 'center', color: 'var(--text-muted)' }}>
        No arbitration decisions yet
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflowY: 'auto', padding: 'var(--space-sm)' }}>
      {decisions.map((dec, idx) => (
        <div key={idx} className="arbitration-entry">
          <div className="arbitration-entry__header">
            <span className={`arbitration-entry__tier tier--${dec.tier || 1}`}>
              Tier {dec.tier || 1}
            </span>
            <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
              {new Date(dec.timestamp || Date.now()).toLocaleTimeString()}
            </span>
          </div>
          <div className="arbitration-entry__vehicles">
            <div><strong>Granted:</strong> {dec.granted?.join(', ') || 'None'}</div>
            <div><strong>Delayed:</strong> {dec.delayed?.join(', ') || 'None'}</div>
          </div>
        </div>
      ))}
    </div>
  );
}
