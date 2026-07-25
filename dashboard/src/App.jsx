import { useState } from 'react'
import { useWebSocket } from './hooks/useWebSocket'
import MapView from './components/MapView'
import VehicleCard from './components/VehicleCard'
import MessageLog from './components/MessageLog'
import ArbitrationPanel from './components/ArbitrationPanel'
import SpoofAlert from './components/SpoofAlert'
import ScenarioControls from './components/ScenarioControls'
import './index.css'

function App() {
  const {
    isConnected,
    isRunning,
    events,
    vehicles,
    signals,
    alerts,
    arbitrationDecisions,
    injectCrash,
    injectSOS,
    injectSpoof,
    startScenario,
    stopScenario,
    simTime
  } = useWebSocket()

  const [activeTab, setActiveTab] = useState('vehicles')

  return (
    <div className="app-layout">
      {/* ─── Header ────────────────────────────────────────── */}
      <header className="app-header">
        <div className="app-header__title">
          <div className="app-header__logo">🚨</div>
          <span className="app-header__name">Emergency Route Sync</span>
          <span className="app-header__badge">InnoVent 2026</span>
        </div>
        <div className="app-header__status">
          <div className="status-indicator">
            <div className={`status-dot ${isConnected ? 'status-dot--running' : 'status-dot--offline'}`} />
            {isConnected ? 'Connected' : 'Disconnected'}
          </div>
          <div className="status-indicator mono">
            T = {typeof simTime === 'number' ? simTime.toFixed(1) : '0.0'}s
          </div>
          <div className="status-indicator">
            🚗 {vehicles.length} vehicles
          </div>
        </div>
      </header>

      {/* ─── Alerts Overlay ────────────────────────────────── */}
      <SpoofAlert alerts={alerts} />

      {/* ─── Main Content (Map) ────────────────────────────── */}
      <main className="main-content">
        <MapView vehicles={vehicles} signals={signals} />
      </main>

      {/* ─── Sidebar ───────────────────────────────────────── */}
      <aside className="sidebar">
        {/* Controls */}
        <ScenarioControls
          onStart={startScenario}
          onStop={stopScenario}
          onInjectCrash={injectCrash}
          onInjectSOS={injectSOS}
          onInjectSpoof={injectSpoof}
          isConnected={isConnected}
          isRunning={isRunning}
          vehicles={vehicles}
        />

        {/* Tabs */}
        <div className="sidebar-tabs">
          <button
            className={`sidebar-tab ${activeTab === 'vehicles' ? 'sidebar-tab--active' : ''}`}
            onClick={() => setActiveTab('vehicles')}
          >
            Vehicles
          </button>
          <button
            className={`sidebar-tab ${activeTab === 'events' ? 'sidebar-tab--active' : ''}`}
            onClick={() => setActiveTab('events')}
          >
            Events
          </button>
          <button
            className={`sidebar-tab ${activeTab === 'arbitration' ? 'sidebar-tab--active' : ''}`}
            onClick={() => setActiveTab('arbitration')}
          >
            Arbitration
          </button>
        </div>

        {/* Tab Content */}
        <div className="panel__body">
          {activeTab === 'vehicles' && (
            vehicles.length > 0 ? (
              vehicles.map(v => (
                <VehicleCard key={v.vehicle_id} vehicle={v} />
              ))
            ) : (
              <div className="empty-state">
                <div className="empty-state__icon">🚗</div>
                <div className="empty-state__text">No vehicles yet. Start the scenario!</div>
              </div>
            )
          )}

          {activeTab === 'events' && (
            <MessageLog events={events} />
          )}

          {activeTab === 'arbitration' && (
            <ArbitrationPanel decisions={arbitrationDecisions} />
          )}
        </div>
      </aside>
    </div>
  )
}

export default App
