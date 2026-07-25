import React from 'react';

export default function TrustMeter({ score = 1.0, label = 'Trust' }) {
  let color = 'var(--color-success)';
  if (score < 0.4) color = 'var(--color-danger)';
  else if (score < 0.7) color = 'var(--color-warning)';

  return (
    <div className="trust-meter">
      <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{label}</span>
      <div className="trust-meter__bar-container">
        <div 
          className="trust-meter__bar" 
          style={{ width: `${Math.max(0, Math.min(100, score * 100))}%`, background: color }}
        />
      </div>
      <span className="trust-meter__value" style={{ color }}>
        {score.toFixed(2)}
      </span>
    </div>
  );
}
