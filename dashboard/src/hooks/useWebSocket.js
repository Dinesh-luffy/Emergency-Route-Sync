import { useState, useEffect, useCallback, useRef } from 'react';

const WS_URL = 'ws://localhost:8000/ws';
const RECONNECT_DELAY = 3000;
const MAX_EVENTS = 100;

export function useWebSocket() {
  const [isConnected, setIsConnected] = useState(false);
  const [events, setEvents] = useState([]);
  const [vehicles, setVehicles] = useState([]);
  const [signals, setSignals] = useState({});
  const [alerts, setAlerts] = useState([]);
  const [arbitrationDecisions, setArbitrationDecisions] = useState([]);
  const [corridors, setCorridors] = useState([]);
  const [simTime, setSimTime] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const [scenarioPhase, setScenarioPhase] = useState('idle');
  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const eventIdRef = useRef(0);

  const connect = useCallback(() => {
    try {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        setIsConnected(true);
        console.log('[WS] Connected to Emergency Route Sync backend');
      };

      ws.onclose = () => {
        setIsConnected(false);
        console.log('[WS] Disconnected. Reconnecting in', RECONNECT_DELAY, 'ms...');
        reconnectTimerRef.current = setTimeout(connect, RECONNECT_DELAY);
      };

      ws.onerror = (err) => {
        console.warn('[WS] Error:', err);
        ws.close();
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          handleEvent(data);
        } catch (e) {
          console.warn('[WS] Parse error:', e);
        }
      };
    } catch (e) {
      console.warn('[WS] Connection failed:', e);
      reconnectTimerRef.current = setTimeout(connect, RECONNECT_DELAY);
    }
  }, []);

  const handleEvent = useCallback((data) => {
    // Add unique ID and receive timestamp
    const enrichedEvent = {
      ...data,
      _id: `${Date.now()}-${++eventIdRef.current}`,
      _receivedAt: Date.now(),
    };

    // Update simulation time
    if (data.server_time !== undefined) {
      setSimTime(data.server_time);
    } else if (data.sim_time !== undefined) {
      setSimTime(data.sim_time);
    }

    const eventType = data.event_type;

    // Vehicle positions
    if (eventType === 'vehicle_positions' && data.vehicles) {
      setVehicles(data.vehicles);
    }

    // Signal updates
    if (eventType === 'signal_update' || eventType === 'signal_override' || eventType === 'signal_normal') {
      if (data.state) setSignals(data.state);
      if (data.direction) {
        setSignals(prev => {
          const next = { N: 'RED', S: 'RED', E: 'RED', W: 'RED' };
          next[data.direction] = 'GREEN';
          return next;
        });
      }
    }

    // Arbitration decisions (new backend events)
    if (eventType === 'arbitration_decision' || eventType === 'corridor_granted' || eventType === 'corridor_delayed') {
      setArbitrationDecisions(prev => [data, ...prev].slice(0, 20));

      // Also update corridors if corridor_granted
      if (eventType === 'corridor_granted' || eventType === 'corridor_delayed') {
        setCorridors(prev => {
          const updated = [...prev];
          if (eventType === 'corridor_granted' && data.granted) {
            // Add/update granted corridors
            data.granted.forEach(vehicleId => {
              const idx = updated.findIndex(c => c.vehicle_id === vehicleId);
              if (idx >= 0) {
                updated[idx] = { ...updated[idx], status: 'GRANTED', direction: data.primary_direction };
              } else {
                updated.push({ vehicle_id: vehicleId, status: 'GRANTED', direction: data.primary_direction });
              }
            });
          }
          if (data.delayed) {
            data.delayed.forEach(vehicleId => {
              const idx = updated.findIndex(c => c.vehicle_id === vehicleId);
              if (idx >= 0) {
                updated[idx] = { ...updated[idx], status: 'DELAYED' };
              } else {
                updated.push({ vehicle_id: vehicleId, status: 'DELAYED' });
              }
            });
          }
          return updated;
        });
      }
    }

    // Alerts (spoof, crash, sos detection events)
    if (['misbehavior_detected', 'spoof_detected', 'crash_detected', 'sos_detected',
         'ambulance_dispatch', 'pki_failed', 'request_created', 'arbitration_decision'].includes(eventType)) {
      const alert = {
        id: Date.now() + Math.random(),
        type: eventType,
        data: data,
        timestamp: data.server_time || Date.now(),
        severity: getSeverity(eventType),
      };
      setAlerts(prev => [alert, ...prev].slice(0, 10));

      // Auto-dismiss after 5 seconds
      setTimeout(() => {
        setAlerts(prev => prev.filter(a => a.id !== alert.id));
      }, 5000);
    }

    // Scenario lifecycle
    if (eventType === 'scenario_started') {
      setIsRunning(true);
      setScenarioPhase('running');
      setVehicles([]);
      setEvents([]);
      setAlerts([]);
      setArbitrationDecisions([]);
      setCorridors([]);
      setSimTime(0);
    } else if (eventType === 'scenario_stopped' || eventType === 'scenario_complete') {
      setIsRunning(false);
      setScenarioPhase('idle');
    } else if (eventType === 'phase_update') {
      setScenarioPhase(data.phase || 'unknown');
    }

    // Corridors update
    if (eventType === 'corridors_update' && data.corridors) {
      setCorridors(data.corridors);
    }

    // Log all events (keep last MAX_EVENTS)
    setEvents(prev => [enrichedEvent, ...prev].slice(0, MAX_EVENTS));
  }, []);

  const getSeverity = (eventType) => {
    const severityMap = {
      'misbehavior_detected': 'critical',
      'spoof_detected': 'critical',
      'crash_detected': 'critical',
      'sos_detected': 'high',
      'ambulance_dispatch': 'high',
      'pki_failed': 'warning',
      'request_created': 'info',
      'arbitration_decision': 'info',
      'corridor_granted': 'success',
      'corridor_delayed': 'warning',
    };
    return severityMap[eventType] || 'info';
  };

  const sendMessage = useCallback((msg) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg));
    }
  }, []);

  const injectCrash = useCallback((vehicleId = 'VEH-A') => {
    sendMessage({ type: 'inject_crash', vehicle_id: vehicleId });
  }, [sendMessage]);

  const injectSOS = useCallback((vehicleId = 'VEH-B') => {
    sendMessage({ type: 'inject_sos', vehicle_id: vehicleId });
  }, [sendMessage]);

  const injectSpoof = useCallback((vehicleId = 'VEH-C') => {
    sendMessage({ type: 'inject_spoof', vehicle_id: vehicleId });
  }, [sendMessage]);

  const startScenario = useCallback(() => {
    sendMessage({ type: 'start_scenario' });
  }, [sendMessage]);

  const stopScenario = useCallback(() => {
    sendMessage({ type: 'stop_scenario' });
  }, [sendMessage]);

  const resetScenario = useCallback(() => {
    sendMessage({ type: 'reset_scenario' });
  }, [sendMessage]);

  useEffect(() => {
    connect();
    return () => {
      if (wsRef.current) wsRef.current.close();
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
    };
  }, [connect]);

  return {
    isConnected,
    isRunning,
    scenarioPhase,
    events,
    vehicles,
    signals,
    alerts,
    arbitrationDecisions,
    corridors,
    simTime,
    injectCrash,
    injectSOS,
    injectSpoof,
    startScenario,
    stopScenario,
    resetScenario,
    sendMessage,
  };
}