import './App.css'
import { useVoxPath } from './hooks/useVoxPath'
import { MetricCard } from './components/MetricCard'
import { ProbabilityMeter } from './components/ProbabilityMeter'
import { WaveformVisualizer } from './components/WaveformVisualizer'

function App() {
  const { isReady, isRecording, isCalibrating, features, probability, rawData, start, stop, calibrate } = useVoxPath();

  return (
    <div className="container">
      <h1>VOXPATH <span className="subtitle">REACT CORE</span></h1>

      <div className="card">
        {!isReady ? (
          <p>Loading Wasm & Models...</p>
        ) : (
          <button onClick={isRecording ? stop : start} className={isRecording ? 'recording' : ''}>
            {isRecording ? 'Stop Microphone' : 'Start Microphone'}
          </button>
        )}
        {isReady && !isRecording && (
          <button onClick={calibrate} disabled={isCalibrating} style={{ marginLeft: '10px' }}>
            {isCalibrating ? 'Calibrating...' : 'Calibrate Silence'}
          </button>
        )}
      </div>

      <WaveformVisualizer data={rawData} />

      <div className="stats-grid">
        <MetricCard label="PITCH" value={features.f0.toFixed(1)} unit="Hz" />
        <MetricCard label="JITTER" value={features.jitter.toFixed(2)} />
        <MetricCard label="SHIMMER" value={features.shimmer.toFixed(2)} />
      </div>

      <ProbabilityMeter probability={probability} />

      <p className="footer">
        Powered by WebAssembly & ONNX Runtime
      </p>
    </div>
  )
}

export default App
