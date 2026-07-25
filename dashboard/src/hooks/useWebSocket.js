import { useState, useEffect, useCallback, useRef } from 'react';

const WS_URL = 'ws://localhost:8000/ws';
const RECONNECT_DELAY = 3000;

export function useWebSocket() {
  const [isConnected, setIsConnected] = useState(false);
  const [events, setEvents] = useState([]);
  const [vehicles, setVehicles] = useState([]);
  const [signals, setSignals] = useState({});
  const [alerts, setAlerts] = useState([]);
  const [arbitrationDecisions, setArbitrationDecisions] = useState([]);
  const [simTime, setSimTime] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);

  const connect = useCallback(() => {
    try {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        setIsConnected(true);
        console.log('[WS] Connected to backend');
      };

      ws.onclose = () => {
        setIsConnected(false);
        console.log('[WS] Disconnected. Reconnecting...');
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
    const eventType = data.event_type;

    if (data.sim_time !== undefined) {
      setSimTime(data.sim_time);
    }

    // Update vehicle positions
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

    // Arbitration decisions
    if (eventType === 'arbitration_decision' || eventType === 'arbitration_summary') {
      setArbitrationDecisions(prev => [data, ...prev].slice(0, 20));
    }

    // Alerts (spoof, crash, sos detection events)
    if (['misbehavior_detected', 'spoof_triggered', 'crash_triggered', 'sos_triggered',
         'ambulance_entered', 'pki_failed'].includes(eventType)) {
      const alert = {
        id: Date.now() + Math.random(),
        type: eventType,
        data,
        timestamp: Date.now(),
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
      setVehicles([]); // Clear vehicles to reset UI before new positions arrive
      setEvents([]);
      setAlerts([]);
      setArbitrationDecisions([]);
      setSimTime(0);
    } else if (eventType === 'scenario_stopped' || eventType === 'scenario_complete') {
      setIsRunning(false);
    }

    // Log all events (keep last 100)
    setEvents(prev => [{
      ...data,
      _id: Date.now() + Math.random(),
      _receivedAt: Date.now(),
    }, ...prev].slice(0, 100));
  }, []);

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
    events,
    vehicles,
    signals,
    alerts,
    arbitrationDecisions,
    simTime,
    injectCrash,
    injectSOS,
    injectSpoof,
    startScenario,
    stopScenario,
    sendMessage,
  };
}
