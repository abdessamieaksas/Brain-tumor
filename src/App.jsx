import { useEffect, useRef, useState } from 'react'

const API = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const MAX_BYTES = 4 * 1024 * 1024
const pretty = { glioma: 'Glioma', meningioma: 'Meningioma', notumor: 'No tumor', pituitary: 'Pituitary' }

export default function App() {
  const input = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [drag, setDrag] = useState(false)
  const [explain, setExplain] = useState(true)
  const [result, setResult] = useState(null)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!file) { setPreview(''); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function select(next) {
    setResult(null)
    setError('')
    if (!next) { setFile(null); return }
    if (!['image/jpeg', 'image/png'].includes(next.type)) { setFile(null); setError('Choose a JPG or PNG image.'); return }
    if (next.size > MAX_BYTES) { setFile(null); setError('Image must be smaller than 4 MB.'); return }
    setFile(next)
  }

  async function analyze() {
    if (!file || working) return
    setWorking(true); setError(''); setResult(null)
    const body = new FormData()
    body.append('file', file)
    try {
      const response = await fetch(`${API}/api/predict?explain=${explain}`, { method: 'POST', body })
      const data = await response.json()
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Server error (${response.status})`)
      setResult(data)
    } catch (err) {
      setError(err instanceof TypeError ? 'Cannot reach the Python API. Start the backend or check VITE_API_URL.' : err.message)
    } finally { setWorking(false) }
  }

  const sorted = result?.scores?.slice().sort((a, b) => b.score - a.score)

  return <div className="page">
    <header className="site-header"><span className="project-name">Brain MRI Classifier</span><span className="header-tag"><i /> Student project</span></header>
    <main>
      <section className="intro">
        <div className="intro-copy"><div className="eyebrow">MACHINE LEARNING DEMO <span>·</span> RESNET50</div>
          <h1>Explore a brain MRI<br/><em>with machine learning.</em></h1>
          <p>Upload an MRI image to see the model’s predicted class, class scores, and an optional attention map.</p>
        </div>
        <div className="intro-steps" aria-label="How it works"><div><span>01</span><strong>Upload an MRI</strong></div><div><span>02</span><strong>Run the model</strong></div><div><span>03</span><strong>Review the results</strong></div></div>
      </section>

      <section className="workspace" aria-label="MRI image analysis">
        <div className="panel upload-panel"><div className="panel-heading"><span className="step">01</span><div><h2>Your image</h2><p>Start with a JPG or PNG brain MRI</p></div></div>
          <input ref={input} type="file" accept="image/png,image/jpeg" hidden onChange={e => select(e.target.files?.[0])} />
          <div className={`dropzone ${drag ? 'dragging' : ''} ${preview ? 'has-image' : ''}`} role="button" tabIndex={0} aria-label="Choose an MRI image" onClick={() => input.current?.click()} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.current?.click() } }} onDragOver={e => {e.preventDefault();setDrag(true)}} onDragLeave={() => setDrag(false)} onDrop={e => {e.preventDefault();setDrag(false);select(e.dataTransfer.files[0])}}>
            {preview ? <img src={preview} alt="Selected MRI preview" /> : <div className="drop-empty"><span className="upload-icon">↑</span><strong>Drop your MRI image here</strong><span>or click to browse your files</span><span className="file-note">JPG, PNG · max 4 MB</span></div>}
          </div>
          {file && <div className="file-line"><span title={file.name}>{file.name}</span><button type="button" onClick={() => { select(null); input.current.value = '' }} aria-label="Remove image">×</button></div>}
          <label className="toggle"><input type="checkbox" checked={explain} onChange={e => setExplain(e.target.checked)}/><span className="toggle-track"/><span><b>Generate attention map</b><small>See what influenced the model</small></span></label>
          {error && <p role="alert" className="error">{error}</p>}
          <button type="button" className="analyze" disabled={!file || working} onClick={analyze}>{working ? 'Analyzing image…' : 'Analyze image'} <span aria-hidden="true">↗</span></button>
        </div>

        <div className="panel results-panel"><div className="panel-heading"><span className="step">02</span><div><h2>Model results</h2><p>Classification &amp; visual explanation</p></div></div>
          {!result ? <div className="result-empty" aria-live="polite"><span className="result-symbol" aria-hidden="true">◎</span><strong>{working ? 'Processing your image' : 'Ready when you are'}</strong><p>{working ? 'Running the model on your image…' : 'Upload an MRI and run the analysis to see the model output here.'}</p></div> : <div className="result-content">
            <div className="result-feature"><span className="result-label">PREDICTED DATASET CLASS</span><strong>{pretty[result.prediction] || result.prediction}</strong><span className="result-pct">{(sorted[0].score * 100).toFixed(1)}% <small>model score</small></span></div>
            <div className="score-header">CLASS SCORES <span>SOFTMAX OUTPUT</span></div>
            <div className="scores">{sorted.map(({ label, score }) => <div key={label} className="score-row"><div className="score-name"><span>{pretty[label] || label}</span><b>{(score * 100).toFixed(1)}%</b></div><div className="bar"><div style={{width: `${Math.max(0, Math.min(100, score * 100))}%`}}/></div></div>)}</div>
            {result.heatmap && <div className="heatmap"><div className="score-header">ATTENTION MAP <span>GRAD-CAM</span></div><img src={result.heatmap} alt="Grad-CAM overlay for the predicted class"/><p>Highlighted regions influenced the classification; this is not a tumor boundary.</p></div>}
          </div>}
        </div>
      </section>
      <section className="about" aria-label="About brain tumors and this app">
        <article className="about-card"><span className="about-label">THE BASICS</span><h2>What is a brain tumor?</h2><p>A brain tumor is a growth of abnormal cells in the brain. It can be noncancerous or cancerous. Depending on its size and location, it may affect how the brain works and cause symptoms such as headaches, seizures, or changes in vision or balance.</p><a href="https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq" target="_blank" rel="noreferrer">Read more from the National Cancer Institute <span aria-hidden="true">↗</span></a></article>
        <article className="about-card"><span className="about-label">ABOUT THIS PROJECT</span><h2>What does this app do?</h2><p>This student project uses a ResNet50 model to compare an uploaded MRI image with four dataset classes: glioma, meningioma, pituitary, and no tumor. It shows model scores and, optionally, an attention map of image regions that influenced the prediction.</p><p className="about-footnote">It is a learning demo, not a medical test or diagnosis.</p></article>
      </section>
      <aside className="notice"><span>ⓘ</span><p><strong>A school project for learning and demonstration.</strong> This model has not been validated for clinical use. Its class scores do not provide a diagnosis or calibrated medical certainty.</p></aside>
    </main><footer><span>Brain MRI Classifier</span><span>ResNet50 · PyTorch · React + FastAPI</span><span>Built for learning, not clinical decisions.</span></footer>
  </div>
}
