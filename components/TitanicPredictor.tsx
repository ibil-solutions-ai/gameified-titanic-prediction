'use client'

import { useRef, useState, useEffect, useCallback } from 'react'
import * as tf from '@tensorflow/tfjs'
import Chart from 'chart.js/auto'
import { BUILTIN } from '@/lib/dataset'

interface TrainingData {
  trainX: tf.Tensor2D
  trainY: tf.Tensor2D
  valX: tf.Tensor2D
  valY: tf.Tensor2D
  mins: number[]
  maxs: number[]
  total: number
  survived: number
  died: number
}

interface LogEntry { text: string; hi: boolean }

interface EvalMetrics {
  tp: number; tn: number; fp: number; fn: number
  precision: string; recall: string; f1: string; auc: string
}

interface PredResult { survived: boolean; score: number; confidence: number }

interface PredForm {
  pclass: string; sex: string; age: string
  sibsp: string; parch: string; fare: string; embarked: string
}

export default function TitanicPredictor() {
  // ── Refs (mutable, no re-render needed) ───────────────────────
  const modelRef = useRef<tf.Sequential | null>(null)
  const tDataRef = useRef<TrainingData | null>(null)
  const normsRef = useRef<{ mins: number[]; maxs: number[] } | null>(null)
  const stopFlagRef = useRef(false)
  const lossCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const accCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const lossChartRef = useRef<Chart | null>(null)
  const accChartRef = useRef<Chart | null>(null)
  const logBoxRef = useRef<HTMLDivElement | null>(null)

  // ── State ──────────────────────────────────────────────────────
  const [dataLoaded, setDataLoaded] = useState(false)
  const [dataStatusText, setDataStatusText] = useState('')
  const [isTraining, setIsTraining] = useState(false)
  const [modelReady, setModelReady] = useState(false)
  const [stats, setStats] = useState({ total: 0, survived: 0, died: 0 })
  const [progress, setProgress] = useState({
    epoch: 0, total: 0, pct: 0, eta: '—',
    trainLoss: '—', trainAcc: '—', valLoss: '—', valAcc: '—',
  })
  const [evalMetrics, setEvalMetrics] = useState<EvalMetrics | null>(null)
  const [predResult, setPredResult] = useState<PredResult | null>(null)
  const [predForm, setPredForm] = useState<PredForm>({
    pclass: '3', sex: '0', age: '25', sibsp: '0', parch: '0', fare: '15', embarked: '2',
  })
  const [epochs, setEpochs] = useState(100)
  const [batchSize, setBatchSize] = useState('32')
  const [lr, setLr] = useState('0.001')
  const [logs, setLogs] = useState<LogEntry[]>([
    { text: 'Ready. Load a dataset then click Start Training.', hi: false },
  ])

  // ── Logging ────────────────────────────────────────────────────
  const addLog = useCallback((msg: string) => {
    const t = new Date().toTimeString().slice(0, 8)
    const hi = msg.startsWith('✅') || msg.startsWith('▶') || msg.startsWith('🔮') || msg.startsWith('📊')
    setLogs(prev => [...prev, { text: `[${t}] ${msg}`, hi }])
  }, [])

  useEffect(() => {
    if (logBoxRef.current) logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight
  }, [logs])

  // ── Charts ─────────────────────────────────────────────────────
  const initCharts = useCallback(() => {
    if (!lossCanvasRef.current || !accCanvasRef.current) return
    lossChartRef.current?.destroy()
    accChartRef.current?.destroy()

    const baseOpts = {
      responsive: true,
      maintainAspectRatio: false,
      animation: false as const,
      plugins: { legend: { labels: { color: '#9fa8da', font: { size: 11 } } } },
      scales: {
        x: { grid: { color: '#2d3148' }, ticks: { color: '#9fa8da', font: { size: 10 }, maxTicksLimit: 10 } },
        y: { grid: { color: '#2d3148' }, ticks: { color: '#9fa8da', font: { size: 10 } } },
      },
    }

    lossChartRef.current = new Chart(lossCanvasRef.current, {
      type: 'line', options: baseOpts,
      data: { labels: [], datasets: [
        { label: 'Train Loss', data: [], borderColor: '#6c63ff', backgroundColor: 'rgba(108,99,255,.1)', borderWidth: 2, pointRadius: 0, fill: true },
        { label: 'Val Loss',   data: [], borderColor: '#ff6584', backgroundColor: 'rgba(255,101,132,.1)', borderWidth: 2, pointRadius: 0, fill: true, borderDash: [4, 2] },
      ]},
    })

    accChartRef.current = new Chart(accCanvasRef.current, {
      type: 'line', options: baseOpts,
      data: { labels: [], datasets: [
        { label: 'Train Acc', data: [], borderColor: '#6c63ff', backgroundColor: 'rgba(108,99,255,.1)', borderWidth: 2, pointRadius: 0, fill: true },
        { label: 'Val Acc',   data: [], borderColor: '#ff6584', backgroundColor: 'rgba(255,101,132,.1)', borderWidth: 2, pointRadius: 0, fill: true, borderDash: [4, 2] },
      ]},
    })
  }, [])

  useEffect(() => {
    initCharts()
    addLog('🚢 Titanic Predictor ready — TF.js loaded')
    addLog('Load a dataset (built-in or CSV) to begin.')
    return () => { lossChartRef.current?.destroy(); accChartRef.current?.destroy() }
  }, [initCharts, addLog])

  // ── Preprocessing ──────────────────────────────────────────────
  const preprocess = useCallback((raw: number[][]): TrainingData => {
    const X = raw.map(r => r.slice(0, 7))
    const Y = raw.map(r => r[7])
    const nf = 7
    const mins = new Array(nf).fill(Infinity)
    const maxs = new Array(nf).fill(-Infinity)
    X.forEach(f => f.forEach((v, i) => {
      if (v < mins[i]) mins[i] = v
      if (v > maxs[i]) maxs[i] = v
    }))
    const Xn = X.map(f => f.map((v, i) => maxs[i] === mins[i] ? 0 : (v - mins[i]) / (maxs[i] - mins[i])))
    const idx = [...Array(raw.length).keys()]
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[idx[i], idx[j]] = [idx[j], idx[i]]
    }
    const split = Math.floor(raw.length * 0.8)
    return {
      trainX: tf.tensor2d(idx.slice(0, split).map(i => Xn[i])),
      trainY: tf.tensor2d(idx.slice(0, split).map(i => [Y[i]])),
      valX:   tf.tensor2d(idx.slice(split).map(i => Xn[i])),
      valY:   tf.tensor2d(idx.slice(split).map(i => [Y[i]])),
      mins, maxs,
      total: raw.length,
      survived: Y.filter(v => v === 1).length,
      died: Y.filter(v => v === 0).length,
    }
  }, [])

  // ── Data Loading ───────────────────────────────────────────────
  const applyData = useCallback((data: TrainingData, statusMsg: string, logMsg: string) => {
    tDataRef.current = data
    normsRef.current = { mins: data.mins, maxs: data.maxs }
    setStats({ total: data.total, survived: data.survived, died: data.died })
    setDataLoaded(true)
    setDataStatusText(statusMsg)
    addLog(logMsg)
  }, [addLog])

  const loadBuiltin = useCallback(() => {
    const data = preprocess(BUILTIN)
    applyData(
      data,
      `${BUILTIN.length} passengers loaded (built-in demo)`,
      `✅ Built-in dataset: ${BUILTIN.length} passengers — train:${data.trainX.shape[0]} val:${data.valX.shape[0]}`,
    )
  }, [preprocess, applyData])

  const loadCSV = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = (ev) => {
      try {
        const lines = (ev.target?.result as string).split('\n')
        const hdr = lines[0].toLowerCase().split(',')
        const gi = (name: string) => hdr.findIndex(h => h.trim() === name)
        const col = {
          survived: gi('survived'), pclass: gi('pclass'), sex: gi('sex'), age: gi('age'),
          sibsp: gi('sibsp'), parch: gi('parch'), fare: gi('fare'), embarked: gi('embarked'),
        }
        if (col.pclass < 0 || col.sex < 0) {
          alert('Cannot find required columns. Ensure CSV has Titanic headers.')
          return
        }
        const emMap: Record<string, number> = { c: 0, q: 1, s: 2 }
        const rows: number[][] = []
        for (let i = 1; i < lines.length; i++) {
          const r = lines[i].split(',')
          if (r.length < 6) continue
          const surv = col.survived >= 0 ? parseInt(r[col.survived]) : -1
          if (isNaN(surv) || surv < 0) continue
          rows.push([
            parseInt(r[col.pclass]) || 3,
            r[col.sex]?.trim().toLowerCase() === 'female' ? 1 : 0,
            parseFloat(r[col.age]) || 28,
            parseInt(r[col.sibsp]) || 0,
            parseInt(r[col.parch]) || 0,
            parseFloat(r[col.fare]) || 14.45,
            emMap[r[col.embarked]?.trim().toLowerCase()] ?? 2,
            surv,
          ])
        }
        if (rows.length < 20) { alert(`Only ${rows.length} valid rows. Check CSV format.`); return }
        const data = preprocess(rows)
        applyData(data, `${rows.length} passengers from ${file.name}`, `✅ CSV loaded: ${rows.length} passengers from ${file.name}`)
      } catch (err) {
        alert('CSV parse error: ' + (err instanceof Error ? err.message : String(err)))
      }
    }
    reader.readAsText(file)
  }, [preprocess, applyData])

  // ── Model ──────────────────────────────────────────────────────
  const buildModel = useCallback((learningRate: number) => {
    modelRef.current?.dispose()
    const m = tf.sequential()
    m.add(tf.layers.dense({ inputShape: [7], units: 64, activation: 'relu' }))
    m.add(tf.layers.dropout({ rate: 0.3 }))
    m.add(tf.layers.dense({ units: 32, activation: 'relu' }))
    m.add(tf.layers.dropout({ rate: 0.2 }))
    m.add(tf.layers.dense({ units: 16, activation: 'relu' }))
    m.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }))
    m.compile({ optimizer: tf.train.adam(learningRate), loss: 'binaryCrossentropy', metrics: ['accuracy'] })
    modelRef.current = m
    return m
  }, [])

  // ── Evaluation ─────────────────────────────────────────────────
  const evaluate = useCallback(async () => {
    const model = modelRef.current
    const tData = tDataRef.current
    if (!model || !tData) return
    const pred = model.predict(tData.valX) as tf.Tensor
    const pv = await pred.data()
    const av = await tData.valY.data()
    pred.dispose()
    let TP = 0, TN = 0, FP = 0, FN = 0
    for (let i = 0; i < pv.length; i++) {
      const p = pv[i] >= 0.5 ? 1 : 0, a = av[i]
      if (p === 1 && a === 1) TP++
      else if (p === 0 && a === 0) TN++
      else if (p === 1 && a === 0) FP++
      else FN++
    }
    const prec = TP / (TP + FP) || 0
    const rec  = TP / (TP + FN) || 0
    const f1   = 2 * prec * rec / (prec + rec) || 0
    const pairs = [...pv].map((s, i) => ({ s, l: av[i] })).sort((a, b) => b.s - a.s)
    let auc = 0, tp2 = 0, fp2 = 0, ptp = 0, pfp = 0
    const tp_tot = pairs.filter(p => p.l === 1).length
    const fp_tot = pairs.filter(p => p.l === 0).length
    pairs.forEach(p => {
      if (p.l === 1) tp2++; else fp2++
      auc += (fp2 - pfp) * (tp2 + ptp) / 2
      ptp = tp2; pfp = fp2
    })
    auc = tp_tot > 0 && fp_tot > 0 ? auc / (tp_tot * fp_tot) : 0.5
    setEvalMetrics({
      tp: TP, tn: TN, fp: FP, fn: FN,
      precision: (prec * 100).toFixed(1) + '%',
      recall:    (rec  * 100).toFixed(1) + '%',
      f1:  f1.toFixed(3),
      auc: auc.toFixed(3),
    })
    addLog(`📊 Precision:${(prec*100).toFixed(1)}% Recall:${(rec*100).toFixed(1)}% F1:${f1.toFixed(3)} AUC:${auc.toFixed(3)}`)
    addLog(`   TP:${TP} TN:${TN} FP:${FP} FN:${FN}`)
  }, [addLog])

  // ── Training ───────────────────────────────────────────────────
  const startTraining = useCallback(async () => {
    const tData = tDataRef.current
    if (!tData) { alert('Load a dataset first!'); return }
    const totalEpochs = epochs
    const batch = parseInt(batchSize)
    const learningRate = parseFloat(lr)
    stopFlagRef.current = false
    setIsTraining(true)
    setModelReady(false)
    initCharts()
    const m = buildModel(learningRate)
    addLog(`▶ Training — epochs:${totalEpochs} batch:${batch} lr:${learningRate} params:${m.countParams().toLocaleString()}`)
    const t0 = Date.now()
    let lastT = t0
    await m.fit(tData.trainX, tData.trainY, {
      epochs: totalEpochs,
      batchSize: batch,
      validationData: [tData.valX, tData.valY],
      shuffle: true,
      callbacks: {
        onEpochEnd: async (ep, logs2) => {
          if (stopFlagRef.current) { m.stopTraining = true; return }
          const now = Date.now()
          const epT = now - lastT; lastT = now
          const rem = epT * (totalEpochs - ep - 1)
          const acc  = ((logs2?.acc  ?? logs2?.accuracy     ?? 0) as number)
          const vacc = ((logs2?.val_acc ?? logs2?.val_accuracy ?? 0) as number)
          setProgress({
            epoch: ep + 1, total: totalEpochs,
            pct: Math.round((ep + 1) / totalEpochs * 100),
            eta: rem > 500 ? `ETA: ${(rem / 1000).toFixed(1)}s` : 'Done',
            trainLoss: ((logs2?.loss as number) ?? 0).toFixed(4),
            trainAcc:  (acc  * 100).toFixed(1) + '%',
            valLoss:   ((logs2?.val_loss as number) ?? 0).toFixed(4),
            valAcc:    (vacc * 100).toFixed(1) + '%',
          })
          const lc = lossChartRef.current
          const ac = accChartRef.current
          if (lc && ac) {
            lc.data.labels!.push(ep + 1)
            lc.data.datasets[0].data.push(logs2?.loss as number)
            lc.data.datasets[1].data.push(logs2?.val_loss as number)
            lc.update()
            ac.data.labels!.push(ep + 1)
            ac.data.datasets[0].data.push(acc)
            ac.data.datasets[1].data.push(vacc)
            ac.update()
          }
          if ((ep + 1) % 10 === 0) {
            addLog(`Epoch ${ep+1}/${totalEpochs} — loss:${((logs2?.loss as number)??0).toFixed(4)} acc:${(acc*100).toFixed(1)}% | val_loss:${((logs2?.val_loss as number)??0).toFixed(4)} val_acc:${(vacc*100).toFixed(1)}%`)
          }
          await tf.nextFrame()
        },
        onTrainEnd: async () => {
          const el = ((Date.now() - t0) / 1000).toFixed(1)
          addLog(`✅ Done in ${el}s`)
          setIsTraining(false)
          setModelReady(true)
          await evaluate()
        },
      },
    })
  }, [epochs, batchSize, lr, buildModel, initCharts, addLog, evaluate])

  const stopTraining = useCallback(() => {
    stopFlagRef.current = true
    addLog('⏹ Stopping…')
  }, [addLog])

  const resetAll = useCallback(() => {
    modelRef.current?.dispose(); modelRef.current = null
    stopFlagRef.current = false
    setIsTraining(false)
    setModelReady(false)
    setProgress({ epoch: 0, total: 0, pct: 0, eta: '—', trainLoss: '—', trainAcc: '—', valLoss: '—', valAcc: '—' })
    setEvalMetrics(null)
    setPredResult(null)
    initCharts()
    addLog('↺ Reset')
  }, [initCharts, addLog])

  // ── Prediction ─────────────────────────────────────────────────
  const runPredict = useCallback(async () => {
    const model = modelRef.current
    const norms = normsRef.current
    if (!model || !norms) { alert('Train the model first!'); return }
    const raw = [
      parseInt(predForm.pclass), parseInt(predForm.sex), parseFloat(predForm.age),
      parseInt(predForm.sibsp),  parseInt(predForm.parch), parseFloat(predForm.fare),
      parseInt(predForm.embarked),
    ]
    const normalized = raw.map((v, i) => {
      const r = norms.maxs[i] - norms.mins[i]
      return r === 0 ? 0 : (v - norms.mins[i]) / r
    })
    const inp = tf.tensor2d([normalized])
    const out = model.predict(inp) as tf.Tensor
    const score = (await out.data())[0]
    inp.dispose(); out.dispose()
    const survived = score >= 0.5
    const confidence = survived ? score : 1 - score
    setPredResult({ survived, score, confidence })
    const sexStr = parseInt(predForm.sex) === 1 ? 'Female' : 'Male'
    const embarkedStr = ['Cherbourg', 'Queenstown', 'Southampton'][parseInt(predForm.embarked)]
    addLog(`🔮 ${sexStr}, Age ${predForm.age}, Class ${predForm.pclass}, £${predForm.fare}, ${embarkedStr} → ${survived ? 'Survived' : 'Died'} (${(score * 100).toFixed(1)}%)`)
  }, [predForm, addLog])

  const applyPreset = useCallback((type: string) => {
    const presets: Record<string, PredForm> = {
      rose:    { pclass: '1', sex: '1', age: '17', sibsp: '1', parch: '1', fare: '503.5', embarked: '0' },
      jack:    { pclass: '3', sex: '0', age: '20', sibsp: '0', parch: '0', fare: '5',     embarked: '2' },
      wealthy: { pclass: '1', sex: '0', age: '55', sibsp: '1', parch: '0', fare: '100',   embarked: '0' },
      crew:    { pclass: '2', sex: '0', age: '35', sibsp: '0', parch: '0', fare: '13',    embarked: '2' },
    }
    if (presets[type]) setPredForm(presets[type])
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    const file = e.dataTransfer.files[0]
    if (file) loadCSV({ target: { files: [file] } } as unknown as React.ChangeEvent<HTMLInputElement>)
  }, [loadCSV])

  // ── JSX ────────────────────────────────────────────────────────
  return (
    <>
      <div className="header">
        <div>
          <h1>⚓ Titanic Survival Predictor</h1>
          <div className="sub">Binary Classification · TensorFlow.js · Real-time Training</div>
        </div>
        <span className="badge">TF.js</span>
        <span className="badge">Browser ML</span>
      </div>

      <div className="container">

        {/* Stats */}
        <div className="stats-row">
          <div className="stat-card">
            <div className="lbl">Total Samples</div>
            <div className="val">{stats.total || '—'}</div>
            <div className="sub2">Passengers loaded</div>
          </div>
          <div className="stat-card">
            <div className="lbl">Survived</div>
            <div className="val" style={{ color: 'var(--green)' }}>{stats.survived || '—'}</div>
            <div className="sub2">{stats.total ? `${((stats.survived / stats.total) * 100).toFixed(1)}% survival rate` : '—'}</div>
          </div>
          <div className="stat-card">
            <div className="lbl">Did Not Survive</div>
            <div className="val" style={{ color: 'var(--accent2)' }}>{stats.died || '—'}</div>
            <div className="sub2">{stats.total ? `${((stats.died / stats.total) * 100).toFixed(1)}% mortality rate` : '—'}</div>
          </div>
          <div className="stat-card">
            <div className="lbl">Features</div>
            <div className="val">7</div>
            <div className="sub2">Pclass · Sex · Age · SibSp · Parch · Fare · Embarked</div>
          </div>
        </div>

        {/* Dataset + Architecture */}
        <div className="two-col">
          <div className="card">
            <div className="card-title"><div className="icon">📁</div>Dataset</div>
            <div
              className="drop-zone"
              onDragOver={e => e.preventDefault()}
              onDrop={handleDrop}
              onClick={() => document.getElementById('csvIn')?.click()}
            >
              <div style={{ fontSize: 32, marginBottom: 8 }}>📂</div>
              <div style={{ fontWeight: 600 }}>Drop Titanic CSV or click to upload</div>
              <div style={{ fontSize: 12, color: 'var(--text-dim)', marginTop: 4 }}>
                train.csv from Kaggle — must have: Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
              </div>
              <input type="file" id="csvIn" accept=".csv" style={{ display: 'none' }} onChange={loadCSV} />
            </div>
            <div style={{ textAlign: 'center', fontSize: 13, color: 'var(--text-dim)', margin: '8px 0' }}>— or —</div>
            <button className="btn btn-secondary" style={{ width: '100%' }} onClick={loadBuiltin}>
              🗃️ Use Built-in Demo Dataset (200 passengers)
            </button>
            {dataLoaded && (
              <div style={{ marginTop: 12, fontSize: 13, color: 'var(--text-dim)', textAlign: 'center' }}>
                ✅ {dataStatusText}
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-title"><div className="icon">🧠</div>Neural Network Architecture</div>
            <div className="arch-viz">
              <div className="arch-layer inp"><div className="ln">Input</div><div className="ls">7 features</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer hid"><div className="ln">Dense+ReLU</div><div className="ls">64 units</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer hid"><div className="ln">Dropout</div><div className="ls">0.3</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer hid"><div className="ln">Dense+ReLU</div><div className="ls">32 units</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer hid"><div className="ln">Dropout</div><div className="ls">0.2</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer hid"><div className="ln">Dense+ReLU</div><div className="ls">16 units</div></div>
              <div className="arch-arrow">→</div>
              <div className="arch-layer out"><div className="ln">Sigmoid</div><div className="ls">1 output</div></div>
            </div>
            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14, fontSize: 12, color: 'var(--text-dim)', lineHeight: 2 }}>
              <b>Loss:</b> Binary Crossentropy &nbsp;·&nbsp;
              <b>Optimizer:</b> Adam &nbsp;·&nbsp;
              <b>Metric:</b> Binary Accuracy &nbsp;·&nbsp;
              <b>Reg:</b> Dropout
            </div>
          </div>
        </div>

        {/* Training */}
        <div className="card" style={{ marginBottom: 24 }}>
          <div className="card-title">
            <div className="icon">⚡</div>Training
            <span className={`status-dot${isTraining ? ' on' : ''}`} />
          </div>
          <div className="params-grid">
            <div className="form-group">
              <label>Epochs</label>
              <input type="number" value={epochs} min={10} max={500} onChange={e => setEpochs(parseInt(e.target.value) || 100)} />
            </div>
            <div className="form-group">
              <label>Batch Size</label>
              <select value={batchSize} onChange={e => setBatchSize(e.target.value)}>
                <option value="16">16</option><option value="32">32</option><option value="64">64</option>
              </select>
            </div>
            <div className="form-group">
              <label>Learning Rate</label>
              <select value={lr} onChange={e => setLr(e.target.value)}>
                <option value="0.0001">0.0001</option><option value="0.001">0.001</option><option value="0.01">0.01</option>
              </select>
            </div>
          </div>
          <div className="controls">
            <button className="btn btn-primary" onClick={startTraining} disabled={!dataLoaded || isTraining}>▶ Start Training</button>
            <button className="btn btn-secondary" onClick={stopTraining} disabled={!isTraining}>⏹ Stop</button>
            <button className="btn btn-secondary" onClick={resetAll}>↺ Reset</button>
          </div>
          <div className="prog-txt">
            <span>{progress.epoch > 0 ? `Epoch ${progress.epoch} / ${progress.total}` : 'Epoch 0 / 0'}</span>
            <span>{progress.eta}</span>
          </div>
          <div className="prog-bar"><div className="prog-fill" style={{ width: `${progress.pct}%` }} /></div>
          <div className="metrics-row" style={{ marginTop: 16 }}>
            <div className="metric"><div className="ml">Train Loss</div><div className="mv" style={{ color: 'var(--accent)' }}>{progress.trainLoss}</div></div>
            <div className="metric"><div className="ml">Train Acc</div><div className="mv" style={{ color: 'var(--accent)' }}>{progress.trainAcc}</div></div>
            <div className="metric"><div className="ml">Val Loss</div><div className="mv" style={{ color: 'var(--accent2)' }}>{progress.valLoss}</div></div>
            <div className="metric"><div className="ml">Val Acc</div><div className="mv" style={{ color: 'var(--accent2)' }}>{progress.valAcc}</div></div>
          </div>
          <div className="charts-row">
            <div>
              <div className="sec-title">Loss over Epochs</div>
              <div className="chart-wrap"><canvas ref={lossCanvasRef} /></div>
            </div>
            <div>
              <div className="sec-title">Accuracy over Epochs</div>
              <div className="chart-wrap"><canvas ref={accCanvasRef} /></div>
            </div>
          </div>
        </div>

        {/* Predict + Evaluation */}
        <div className="two-col">

          <div className="card">
            <div className="card-title"><div className="icon">🔮</div>Predict Survival</div>
            <div className="pred-grid">
              <div className="form-group">
                <label>Passenger Class</label>
                <select value={predForm.pclass} onChange={e => setPredForm(p => ({ ...p, pclass: e.target.value }))}>
                  <option value="1">1st Class</option><option value="2">2nd Class</option><option value="3">3rd Class</option>
                </select>
              </div>
              <div className="form-group">
                <label>Sex</label>
                <select value={predForm.sex} onChange={e => setPredForm(p => ({ ...p, sex: e.target.value }))}>
                  <option value="0">Male</option><option value="1">Female</option>
                </select>
              </div>
              <div className="form-group">
                <label>Age</label>
                <input type="number" value={predForm.age} min={0} max={100} onChange={e => setPredForm(p => ({ ...p, age: e.target.value }))} />
              </div>
              <div className="form-group">
                <label>Siblings / Spouses</label>
                <input type="number" value={predForm.sibsp} min={0} max={8} onChange={e => setPredForm(p => ({ ...p, sibsp: e.target.value }))} />
              </div>
              <div className="form-group">
                <label>Parents / Children</label>
                <input type="number" value={predForm.parch} min={0} max={6} onChange={e => setPredForm(p => ({ ...p, parch: e.target.value }))} />
              </div>
              <div className="form-group">
                <label>Fare (£)</label>
                <input type="number" value={predForm.fare} min={0} max={600} onChange={e => setPredForm(p => ({ ...p, fare: e.target.value }))} />
              </div>
              <div className="form-group">
                <label>Embarked</label>
                <select value={predForm.embarked} onChange={e => setPredForm(p => ({ ...p, embarked: e.target.value }))}>
                  <option value="0">Cherbourg (C)</option><option value="1">Queenstown (Q)</option><option value="2">Southampton (S)</option>
                </select>
              </div>
              <div className="form-group" style={{ gridColumn: 'span 2' }}>
                <label>&nbsp;</label>
                <button className="btn btn-primary" style={{ width: '100%' }} onClick={runPredict} disabled={!modelReady}>
                  🔮 Predict
                </button>
              </div>
            </div>
            <div className="presets">
              <div className="sec-title" style={{ width: '100%', marginBottom: 4 }}>Quick Presets</div>
              <button className="btn btn-secondary btn-sm" onClick={() => applyPreset('rose')}>🌹 Rose (1st, F, 17)</button>
              <button className="btn btn-secondary btn-sm" onClick={() => applyPreset('jack')}>⚓ Jack (3rd, M, 20)</button>
              <button className="btn btn-secondary btn-sm" onClick={() => applyPreset('wealthy')}>💎 Wealthy (1st, M, 55)</button>
              <button className="btn btn-secondary btn-sm" onClick={() => applyPreset('crew')}>🚢 Crew-like (2nd, M, 35)</button>
            </div>
            {predResult ? (
              <div className={`result-box ${predResult.survived ? 'survived' : 'died'}`}>
                <div style={{ fontSize: 48 }}>{predResult.survived ? '🛟' : '⚓'}</div>
                <div style={{ fontSize: 28, fontWeight: 800, color: predResult.survived ? 'var(--green)' : 'var(--accent2)', margin: '8px 0' }}>
                  {predResult.survived ? 'SURVIVED' : 'DID NOT SURVIVE'}
                </div>
                <div style={{ fontSize: 13, color: 'var(--text-dim)' }}>Confidence: {(predResult.confidence * 100).toFixed(1)}%</div>
                <div className="conf-bar">
                  <div className="conf-fill" style={{ width: `${predResult.confidence * 100}%`, background: predResult.survived ? 'var(--green)' : 'var(--accent2)' }} />
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-dim)', marginTop: 8 }}>
                  Survival probability: {(predResult.score * 100).toFixed(1)}%
                </div>
              </div>
            ) : (
              <div className="result-box">
                <div style={{ color: 'var(--text-dim)', fontSize: 14 }}>Train the model first, then predict</div>
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-title"><div className="icon">📊</div>Model Evaluation</div>
            <div className="sec-title">Confusion Matrix (Validation Set)</div>
            <div style={{ fontSize: 11, color: 'var(--text-dim)', textAlign: 'center', marginBottom: 8 }}>Rows: Actual · Columns: Predicted</div>
            <div className="cm-grid">
              <div />
              <div style={{ fontSize: 11, color: 'var(--text-dim)', textAlign: 'center' }}>Pred: Died</div>
              <div style={{ fontSize: 11, color: 'var(--text-dim)', textAlign: 'center' }}>Pred: Survived</div>
              <div style={{ fontSize: 11, color: 'var(--text-dim)', writingMode: 'vertical-rl', transform: 'rotate(180deg)', textAlign: 'center' }}>Actual: Died</div>
              <div className="cm-cell tn"><div className="cl">True Negative</div><div className="cv" style={{ color: 'var(--green)' }}>{evalMetrics?.tn ?? '—'}</div></div>
              <div className="cm-cell fp"><div className="cl">False Positive</div><div className="cv" style={{ color: 'var(--accent2)' }}>{evalMetrics?.fp ?? '—'}</div></div>
              <div style={{ fontSize: 11, color: 'var(--text-dim)', writingMode: 'vertical-rl', transform: 'rotate(180deg)', textAlign: 'center' }}>Actual: Survived</div>
              <div className="cm-cell fn"><div className="cl">False Negative</div><div className="cv" style={{ color: 'var(--accent2)' }}>{evalMetrics?.fn ?? '—'}</div></div>
              <div className="cm-cell tp"><div className="cl">True Positive</div><div className="cv" style={{ color: 'var(--green)' }}>{evalMetrics?.tp ?? '—'}</div></div>
            </div>
            <div className="eval-metrics" style={{ marginBottom: 16 }}>
              <div className="metric"><div className="ml">Precision</div><div className="mv" style={{ fontSize: 18 }}>{evalMetrics?.precision ?? '—'}</div></div>
              <div className="metric"><div className="ml">Recall</div><div className="mv" style={{ fontSize: 18 }}>{evalMetrics?.recall ?? '—'}</div></div>
              <div className="metric"><div className="ml">F1 Score</div><div className="mv" style={{ fontSize: 18 }}>{evalMetrics?.f1 ?? '—'}</div></div>
              <div className="metric"><div className="ml">AUC (approx)</div><div className="mv" style={{ fontSize: 18 }}>{evalMetrics?.auc ?? '—'}</div></div>
            </div>
            <div className="sec-title">Training Log</div>
            <div className="log-box" ref={logBoxRef}>
              {logs.map((entry, i) => (
                <div key={i} className={`log-line${entry.hi ? ' hi' : ''}`}>{entry.text}</div>
              ))}
            </div>
          </div>

        </div>
      </div>
    </>
  )
}
