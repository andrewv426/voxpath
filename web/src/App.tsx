import './App.css'
import { useVoxPath } from './hooks/useVoxPath'
import { MetricCard } from './components/MetricCard'
import { ProbabilityMeter } from './components/ProbabilityMeter'
import { WaveformVisualizer } from './components/WaveformVisualizer'

// Matches VoiceAnalysisConfig::minVoicedSec and ExtractorConfig::windowSec (src/)
const MIN_VOICED_SEC = 1.0;
const WINDOW_SEC = 2.0;

function App() {
  const { isReady, isRecording, isCalibrating, features, probability, rawData, error, start, stop, calibrate } = useVoxPath();
  const v = features.valid;

  return (
    <div className="container">
      <h1>VOXPATH <span className="subtitle">REACT CORE</span></h1>

      <div className="card">
        {!isReady ? (
          <p>{error ?? 'Loading Wasm & Models...'}</p>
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
        {isReady && error && <p style={{ color: '#F44336' }}>{error}</p>}
      </div>

      <WaveformVisualizer data={rawData} />

      <div className="stats-grid">
        <MetricCard label="PITCH" value={features.f0 > 0 ? features.f0.toFixed(1) : '--'} unit="Hz" />
        <MetricCard label="JITTER (LOCAL)" value={v ? (features.jitter * 100).toFixed(2) : '--'} unit="%" />
        <MetricCard label="SHIMMER (LOCAL)" value={v ? (features.shimmer * 100).toFixed(2) : '--'} unit="%" />
        <MetricCard label="HNR" value={v ? features.hnr.toFixed(1) : '--'} unit="dB" />
      </div>

      {isRecording && (
        <p className="voicing">
          Voiced {features.voicedSec.toFixed(1)} s of the last {WINDOW_SEC.toFixed(0)} s
          {v ? ` (${features.numPeriods} glottal cycles)` : ` (need ${MIN_VOICED_SEC.toFixed(1)} s)`}
        </p>
      )}

      <ProbabilityMeter probability={isRecording ? probability : null} />

      <p className="footer">
        Powered by WebAssembly & ONNX Runtime
      </p>
    </div>
  )
}

export default App
