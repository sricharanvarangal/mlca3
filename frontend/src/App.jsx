import React, { useEffect, useState } from 'react';
import { Activity, Clock3, Compass, House, Menu, Package, Settings, Truck, UploadCloud } from 'lucide-react';
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

const API = import.meta.env.VITE_API_URL || `http://${window.location.hostname || 'localhost'}:8000`;
const defaults = {
  distance_km: 5.2,
  delivery_person_age: 29,
  delivery_person_rating: 4.6,
  weather_conditions: 'Cloudy',
  road_traffic_density: 'Jam',
  vehicle_condition: 1,
  type_of_order: 'Meal',
  type_of_vehicle: 'motorcycle',
  multiple_deliveries: 1,
  festival: 'No',
  city: 'Metropolitian',
  order_hour: 19,
  order_day: 5,
  is_weekend: 1,
};
const fields = [
  ['distance_km', 'Distance (km)', 'number', { min: 0.1, max: 50, step: '0.1' }],
  ['delivery_person_age', 'Courier age', 'number', { min: 18, max: 80, step: '1' }],
  ['delivery_person_rating', 'Courier rating', 'number', { min: 1, max: 5, step: '0.1' }],
  ['weather_conditions', 'Weather', 'select', ['Sunny', 'Cloudy', 'Stormy', 'Sandstorms', 'Fog', 'Windy']],
  ['road_traffic_density', 'Traffic', 'select', ['Low', 'Medium', 'High', 'Jam']],
  ['vehicle_condition', 'Vehicle condition', 'number', { min: 0, max: 5, step: '1' }],
  ['type_of_order', 'Order type', 'select', ['Meal', 'Snack', 'Drinks', 'Buffet']],
  ['type_of_vehicle', 'Vehicle', 'select', ['motorcycle', 'scooter', 'electric_scooter', 'bicycle']],
  ['multiple_deliveries', 'Concurrent deliveries', 'number', { min: 0, max: 10, step: '1' }],
  ['festival', 'Festival', 'select', ['No', 'Yes']],
  ['city', 'City category', 'select', ['Urban', 'Metropolitian', 'Semi-Urban']],
  ['order_hour', 'Order hour (0–23)', 'number', { min: 0, max: 23, step: '1' }],
  ['order_day', 'Weekday (Mon=0)', 'number', { min: 0, max: 6, step: '1' }],
  ['is_weekend', 'Weekend', 'select', ['0', '1']],
];

function parseInputs(raw) {
  try {
    return typeof raw === 'string' ? JSON.parse(raw) : raw || {};
  } catch {
    return {};
  }
}

function formatApiError(detail) {
  if (Array.isArray(detail)) {
    return detail.map((d) => `${d.loc?.slice(-1)[0] || 'field'}: ${d.msg}`).join('; ');
  }
  return detail || 'Prediction unavailable';
}

export default function App() {
  const [page, setPage] = useState('Overview');
  const [health, setHealth] = useState(null);
  const [summary, setSummary] = useState(null);
  const [form, setForm] = useState(defaults);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [analytics, setAnalytics] = useState(null);
  const [history, setHistory] = useState([]);
  const [model, setModel] = useState(null);

  useEffect(() => {
    fetch(API + '/api/health').then((r) => r.json()).then(setHealth).catch(() => setHealth({ status: 'offline' }));
    fetch(API + '/api/analytics/summary').then((r) => r.json()).then(setSummary).catch(() => {});
    fetch(API + '/api/analytics/distributions').then((r) => r.json()).then(setAnalytics).catch(() => {});
    fetch(API + '/api/model-info').then((r) => r.json()).then(setModel).catch(() => {});
    fetch(API + '/api/history').then((r) => r.json()).then((x) => setHistory(x.items || [])).catch(() => {});
  }, []);

  async function predict(e) {
    e.preventDefault();
    setBusy(true);
    setError('');
    setResult(null);
    try {
      const r = await fetch(API + '/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...form,
          distance_km: +form.distance_km,
          delivery_person_age: +form.delivery_person_age,
          delivery_person_rating: +form.delivery_person_rating,
          vehicle_condition: +form.vehicle_condition,
          multiple_deliveries: +form.multiple_deliveries,
          order_hour: +form.order_hour,
          order_day: +form.order_day,
          is_weekend: +form.is_weekend,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw Error(formatApiError(data.detail));
      setResult(data);
      fetch(API + '/api/history').then((x) => x.json()).then((x) => setHistory(x.items || [])).catch(() => {});
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const nav = [
    ['Overview', House],
    ['Predict delivery', Compass],
    ['Analytics', Activity],
    ['Model performance', Truck],
    ['History', Clock3],
    ['Settings', Settings],
  ];
  const lineData = analytics?.available ? Object.entries(analytics.delivery_time || {}).map(([time, count]) => ({ time, count })) : [];
  const latestItem = history[0];
  const latestInputs = latestItem ? parseInputs(latestItem.inputs) : null;
  const quickEstimate = result
    ? result.predicted_time_minutes.toFixed(1)
    : latestItem
      ? Number(latestItem.prediction).toFixed(1)
      : '—';
  const quickDistance = result ? form.distance_km : (latestInputs?.distance_km ?? form.distance_km);
  const quickTraffic = result ? form.road_traffic_density : (latestInputs?.road_traffic_density ?? form.road_traffic_density);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brandIcon"><Truck size={19} /></span>
          <span>courier<span className="brandDot">.</span></span>
        </div>
        <div className="workspace">
          <div className="avatar">FD</div>
          <div><b>Delivery Intelligence</b><small>Research workspace</small></div>
          <span className="chev">⌄</span>
        </div>
        <label className="navLabel">WORKSPACE</label>
        <nav>
          {nav.map(([name, Icon]) => (
            <button key={name} onClick={() => setPage(name)} className={page === name ? 'active' : ''}>
              <Icon size={17} />{name}
              {name === 'History' && history.length > 0 && <span className="count">{history.length}</span>}
            </button>
          ))}
        </nav>
        <div className="sideBottom">
          <button onClick={() => setPage('Settings')} className={page === 'Settings' ? 'active' : ''}>
            <Settings size={17} />Settings
          </button>
          <div className="profile">
            <div className="profilePic">JD</div>
            <div><b>Project workspace</b><small>Academic edition</small></div>
            <Menu size={17} />
          </div>
        </div>
      </aside>
      <main className="main">
        <header>
          <div className="breadcrumbs">Workspace <span>/</span> {page}</div>
          <div className="headerRight">
            <div className={'status ' + (health?.model_loaded ? 'green' : 'amber')}>
              <i />{health?.model_loaded ? 'Model online' : 'Model unavailable'}
            </div>
            <div className="date">{new Date().toLocaleDateString('en', { month: 'short', day: 'numeric', year: 'numeric' })}</div>
            <div className="userIcon">JD</div>
          </div>
        </header>
        <div className="content">
          <div className="heading">
            <div>
              <div className="eyebrow">FOOD DELIVERY OPERATIONS</div>
              <h1>{page === 'Overview' ? 'Delivery overview' : page}</h1>
              <p>{page === 'Overview' ? 'A clear view of delivery performance, estimates, and operational patterns.' : 'Explore historical delivery data and model-backed estimates.'}</p>
            </div>
            <button className="outline" onClick={() => setPage('Predict delivery')}><Compass size={16} /> New prediction</button>
          </div>

          {page === 'Overview' && (
            <>
              <div className="notice">
                <span className="noticeIcon"><Activity size={17} /></span>
                <div>
                  <b>{summary?.available ? 'Dataset connected' : 'Awaiting historical dataset'}</b>
                  <p>{summary?.available ? 'Analytics below are computed from the supplied dataset.' : 'Place the Zomato CSV in data/raw/, then run the preparation and training commands to activate analytics and predictions.'}</p>
                </div>
                <button onClick={() => setPage('Analytics')}>View details ↗</button>
              </div>
              <div className="stats">
                <Stat title="Historical deliveries" value={summary?.available ? summary.records.toLocaleString() : '—'} change={summary?.available ? 'Real dataset loaded' : 'Real dataset required'} icon={Package} />
                <Stat title="Average delivery" value={summary?.available ? `${summary.average_delivery_minutes.toFixed(1)} min` : '—'} change="Historical average" icon={Clock3} />
                <Stat title="Selected model" value={model?.model_name || '—'} change={health?.model_loaded ? 'Trained model' : 'Train on real data'} icon={Activity} />
                <Stat title="Model status" value={health?.model_loaded ? 'Ready' : 'Not trained'} change={health?.model_loaded ? 'Serving live estimates' : 'No placeholder predictions'} icon={Truck} />
              </div>
              <div className="gridMain">
                <section className="panel">
                  <div className="panelHead">
                    <div><h2>Delivery time distribution</h2><p>Historical delivery durations by recorded minutes</p></div>
                    <button className="period" onClick={() => setPage('Analytics')}>All records ↗</button>
                  </div>
                  {lineData.length ? (
                    <ResponsiveContainer width="100%" height={245}>
                      <AreaChart data={lineData}>
                        <defs>
                          <linearGradient id="fill" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#628e63" stopOpacity={0.2} />
                            <stop offset="100%" stopColor="#628e63" stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid vertical={false} stroke="#eceee8" />
                        <XAxis dataKey="time" tickLine={false} axisLine={false} />
                        <YAxis tickLine={false} axisLine={false} />
                        <Tooltip />
                        <Area type="monotone" dataKey="count" stroke="#628e63" fill="url(#fill)" strokeWidth={2} />
                      </AreaChart>
                    </ResponsiveContainer>
                  ) : (
                    <Empty title="No historical series yet" body="Distribution charts appear when the real dataset is available." />
                  )}
                </section>
                <section className="panel">
                  <div className="panelHead">
                    <div><h2>Quick prediction</h2><p>Estimate a delivery duration</p></div>
                    <Compass size={19} />
                  </div>
                  <div className="quick">
                    <div className="quickMetric">
                      <span>{result || latestItem ? 'Latest estimate' : 'Estimated delivery'}</span>
                      <b>{quickEstimate} <small>min</small></b>
                    </div>
                    <div className="miniFields">
                      <span>Distance <b>{quickDistance} km</b></span>
                      <span>Traffic <b>{quickTraffic}</b></span>
                    </div>
                    <button className="primary wide" onClick={() => setPage('Predict delivery')}>
                      Enter delivery details <span>→</span>
                    </button>
                    <p className="muted">
                      {health?.model_loaded
                        ? `Model ready (${model?.model_name || 'pipeline loaded'}).`
                        : 'Requires a model trained on the real dataset.'}
                    </p>
                  </div>
                </section>
              </div>
              <section className="panel tablePanel">
                <div className="panelHead">
                  <div><h2>Recent predictions</h2><p>Predictions recorded by this workspace</p></div>
                  <button className="textBtn" onClick={() => setPage('History')}>View history →</button>
                </div>
                <HistoryTable items={history.slice(0, 4)} />
              </section>
            </>
          )}

          {page === 'Predict delivery' && (
            <div className="panel formPanel">
              <div className="panelHead">
                <div><h2>Delivery characteristics</h2><p>Provide order and courier details available at prediction time.</p></div>
              </div>
              {!health?.model_loaded && (
                <div className="inlineWarning">The trained model is unavailable. Submit is disabled until a real dataset has been used to train it.</div>
              )}
              <form onSubmit={predict}>
                <div className="formGrid">
                  {fields.map(([key, label, type, meta]) => (
                    <label key={key}>
                      {label}
                      {type === 'select' ? (
                        <select value={form[key]} onChange={(e) => setForm({ ...form, [key]: e.target.value })}>
                          {meta.map((o) => <option key={o}>{o}</option>)}
                        </select>
                      ) : (
                        <input
                          required
                          type="number"
                          min={meta.min}
                          max={meta.max}
                          step={meta.step}
                          value={form[key]}
                          onChange={(e) => setForm({ ...form, [key]: e.target.value })}
                        />
                      )}
                    </label>
                  ))}
                </div>
                <div className="formActions">
                  <button type="button" className="outline" onClick={() => { setForm(defaults); setResult(null); setError(''); }}>Clear form</button>
                  <button className="primary" disabled={busy || !health?.model_loaded}>
                    {busy ? 'Estimating…' : 'Estimate delivery time →'}
                  </button>
                </div>
              </form>
              {error && <div className="errorBox">{error}</div>}
              {result && (
                <div className="result">
                  <span>HYBRID MODEL ESTIMATE</span>
                  <strong>{result.predicted_time_minutes.toFixed(1)} <small>minutes</small></strong>
                  <p>
                    Estimated using {result.model_name} baseline + urban speed calibration
                    {result.estimated_speed_kmh ? ` (Travel ${result.travel_minutes.toFixed(1)} min @ ${result.estimated_speed_kmh.toFixed(1)} km/h + Prep/dispatch ${result.prep_and_handover_minutes.toFixed(1)} min; raw Zomato CSV model: ${result.ml_baseline_minutes.toFixed(1)} min)` : ''}.
                    This is an estimate, not a guaranteed arrival time.
                  </p>
                  {result.warning && <div className="inlineWarning" style={{ marginTop: 10, marginBottom: 0 }}>{result.warning}</div>}
                </div>
              )}
            </div>
          )}

          {page === 'Analytics' && (
            <>
              <div className="notice">
                <span className="noticeIcon"><UploadCloud size={17} /></span>
                <div>
                  <b>{analytics?.available ? 'Historical data loaded' : 'Analytics require source data'}</b>
                  <p>{analytics?.available ? 'Charts below summarize the actual historical records.' : 'Download and place the real CSV under data/raw/ and prepare it to populate these charts.'}</p>
                </div>
              </div>
              <div className="gridMain">
                <Chart title="Deliveries by duration" data={lineData} x="time" y="count" />
                <Chart title="Average duration by traffic" data={analytics?.available ? Object.entries(analytics.traffic).map(([name, value]) => ({ name, value })) : []} x="name" y="value" />
              </div>
              <div className="gridMain">
                <Chart title="Average duration by weather" data={analytics?.available ? Object.entries(analytics.weather).map(([name, value]) => ({ name, value })) : []} x="name" y="value" />
                <Chart title="Average duration by vehicle" data={analytics?.available ? Object.entries(analytics.vehicle).map(([name, value]) => ({ name, value })) : []} x="name" y="value" />
              </div>
            </>
          )}

          {page === 'Model performance' && (
            <>
              <section className="panel tablePanel">
                <div className="panelHead">
                  <div><h2>Model comparison</h2><p>Metrics are generated by scripts/train.py on actual data only.</p></div>
                </div>
                {model?.test_metrics ? (
                  <div className="stats">
                    <Stat title="Selected model" value={model.model_name} />
                    <Stat title="MAE" value={model.test_metrics.mae.toFixed(3) + ' min'} />
                    <Stat title="RMSE" value={model.test_metrics.rmse.toFixed(3) + ' min'} />
                    <Stat title="R²" value={model.test_metrics.r2.toFixed(3)} />
                  </div>
                ) : (
                  <Empty title="No evaluation results" body="Train and evaluate models on the real CSV before results appear here." />
                )}
              </section>
              {model?.comparison?.length > 0 && (
                <section className="panel tablePanel">
                  <div className="panelHead">
                    <div><h2>All evaluated models</h2><p>3-fold training CV RMSE and held-out test metrics</p></div>
                  </div>
                  <div className="tableWrap">
                    <table>
                      <thead>
                        <tr><th>Model</th><th>CV RMSE</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>
                      </thead>
                      <tbody>
                        {model.comparison.map((row) => (
                          <tr key={row.model}>
                            <td><b>{row.model}</b></td>
                            <td>{Number(row.cv_rmse).toFixed(3)} min</td>
                            <td>{Number(row.mae).toFixed(3)} min</td>
                            <td>{Number(row.rmse).toFixed(3)} min</td>
                            <td>{Number(row.r2).toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}

          {page === 'History' && (
            <section className="panel tablePanel">
              <div className="panelHead">
                <div><h2>Prediction history</h2><p>Recent saved model predictions</p></div>
              </div>
              <HistoryTable items={history} />
            </section>
          )}

          {page === 'Settings' && (
            <section className="panel formPanel">
              <div className="panelHead">
                <div><h2>Workspace settings</h2><p>Connection details and current project status.</p></div>
              </div>
              <div className="settingsGrid">
                <div><span>Backend API</span><b>{API}</b></div>
                <div><span>API connection</span><b>{health?.status === 'ok' ? 'Connected' : 'Unavailable'}</b></div>
                <div><span>Selected model</span><b>{model?.model_name || 'No trained model'}</b></div>
                <div><span>Historical dataset</span><b>{summary?.available ? `${summary.records.toLocaleString()} records` : 'Unavailable'}</b></div>
              </div>
              <button className="outline" onClick={() => window.location.reload()}>Reconnect to backend</button>
            </section>
          )}

          <footer>Delivery Intelligence <span>•</span> Estimates are informational and are not guaranteed arrival times.</footer>
        </div>
      </main>
    </div>
  );
}

function Stat({ title, value, change, icon: Icon }) {
  return (
    <section className="stat">
      <div className="statTop"><span>{title}</span><span className="statIcon">{Icon && <Icon size={17} />}</span></div>
      <strong>{value}</strong>
      <small>{change || 'Computed from model results'}</small>
    </section>
  );
}

function Empty({ title, body }) {
  return (
    <div className="empty">
      <div className="emptyIcon"><Activity size={20} /></div>
      <b>{title}</b>
      <p>{body}</p>
    </div>
  );
}

function Chart({ title, data, x, y }) {
  return (
    <section className="panel">
      <div className="panelHead"><div><h2>{title}</h2><p>Computed from real historical records</p></div></div>
      {data?.length ? (
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={data}>
            <CartesianGrid vertical={false} stroke="#eceee8" />
            <XAxis dataKey={x} tickLine={false} axisLine={false} />
            <YAxis tickLine={false} axisLine={false} />
            <Tooltip />
            <Bar dataKey={y} fill="#628e63" radius={[5, 5, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      ) : (
        <Empty title="No data to chart" body="Add the source CSV to populate this visualization." />
      )}
    </section>
  );
}

function HistoryTable({ items }) {
  return items?.length ? (
    <div className="tableWrap">
      <table>
        <thead>
          <tr><th>Recorded</th><th>Delivery details</th><th>Estimated time</th></tr>
        </thead>
        <tbody>
          {items.map((x) => {
            const d = parseInputs(x.inputs);
            return (
              <tr key={x.id}>
                <td>{new Date(x.created_at).toLocaleString()}</td>
                <td>{d.distance_km || '—'} km · {d.road_traffic_density || '—'} traffic</td>
                <td><b>{Number(x.prediction).toFixed(1)} min</b></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  ) : (
    <Empty title="No predictions recorded" body="Once a trained model is available, predictions will appear here." />
  );
}

