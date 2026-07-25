import React from 'react';

export default function SpoofAlert({ alerts = [] }) {
  if (!alerts || alerts.length === 0) return null;

  const latestAlert = alerts[alerts.length - 1];
  const alertClass = `spoof-alert spoof-alert--${latestAlert.type || 'spoof'}`;
  
  let icon = '⚠️';
  if (latestAlert.type === 'crash') icon = '💥';
  if (latestAlert.type === 'sos') icon = '🆘';
  if (latestAlert.type === 'spoof') icon = '🚫';

  return (
    <div className={alertClass}>
      <div className="spoof-alert__icon">{icon}</div>
      <div>
        <div className="spoof-alert__text">{latestAlert.title || 'Alert'}</div>
        <div className="spoof-alert__sub">{latestAlert.message || 'Anomaly detected'}</div>
      </div>
    </div>
  );
}
