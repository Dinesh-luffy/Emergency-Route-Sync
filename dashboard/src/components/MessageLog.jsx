import React, { useRef, useEffect } from 'react';

const icons = {
  crash: '💥',
  sos: '🆘',
  spoof: '🚫',
  ambulance: '🚑',
  arbitration: '⚖️',
  signal: '🚦',
  pki: '🔐',
  normal: '📡',
  success: '✅'
};

export default function MessageLog({ events = [] }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [events]);

  return (
    <div className="message-log" style={{ display: 'flex', flexDirection: 'column', height: '100%', overflowY: 'auto' }}>
      {events.map((evt, idx) => {
        const timeStr = new Date(evt.timestamp || Date.now()).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute:'2-digit', second:'2-digit' });
        const entryClass = `log-entry log-entry--${evt.type || 'normal'}`;
        const icon = icons[evt.type] || icons.normal;
        
        return (
          <div key={idx} className={entryClass}>
            <span className="log-entry__time">{timeStr}</span>
            <span className="log-entry__icon">{icon}</span>
            <span className="log-entry__text">{evt.message || evt.text}</span>
          </div>
        );
      })}
      <div ref={bottomRef} />
    </div>
  );
}
