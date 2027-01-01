import { motion } from 'framer-motion';

/* Animated grouped horizontal bars: [{label, values:{eng, trust}, highlight}] */
export function GroupedBars({ rows, series, max = 1 }) {
  if (!rows?.length) return null;
  return (
    <div className="chart-bars" role="img" aria-label="Bar chart">
      {rows.map((r, i) => (
        <div key={r.label} className={`chart-bars__row${r.highlight ? ' chart-bars__row--best' : ''}`}>
          <span className="chart-bars__label" title={r.label}>{r.label}</span>
          <div className="chart-bars__tracks">
            {series.map((s, j) => {
              const v = r.values[s.key];
              const pct = typeof v === 'number' ? Math.max(0, Math.min(100, (v / max) * 100)) : 0;
              return (
                <div key={s.key} className="chart-bars__track">
                  <motion.span
                    className={`chart-bars__fill chart-bars__fill--${s.tone}`}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${pct}%` }}
                    viewport={{ once: true, margin: '-30px' }}
                    transition={{ delay: 0.15 + i * 0.07 + j * 0.12, duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
                  />
                  <em>{typeof v === 'number' ? v.toFixed(2) : '—'}</em>
                </div>
              );
            })}
          </div>
        </div>
      ))}
      <div className="chart-legend">{series.map((s) => <span key={s.key}><i className={`chart-bars__fill--${s.tone}`} />{s.label}</span>)}</div>
    </div>
  );
}

/* Animated SVG line chart: series=[{label, tone, points:[{x,y}]}] */
export function LineChart({ series, height = 210, yLabel = '' }) {
  const all = series.flatMap((s) => s.points.map((p) => p.y)).filter((v) => typeof v === 'number');
  if (!all.length) return null;
  const minY = Math.min(0, ...all); const maxY = Math.max(...all) * 1.12 || 1;
  const maxX = Math.max(...series.flatMap((s) => s.points.map((p) => p.x)), 1);
  const W = 640; const H = height; const PX = 44; const PY = 16;
  const sx = (x) => PX + (x / maxX) * (W - PX - 14);
  const sy = (y) => H - PY - 18 - ((y - minY) / (maxY - minY || 1)) * (H - PY * 2 - 18);
  return (
    <div className="chart-line" role="img" aria-label="Line chart">
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="chart-line__svg">
        {[0.25, 0.5, 0.75, 1].map((f) => { const y = PY + f * (H - PY * 2 - 18); return <line key={f} x1={PX} x2={W - 14} y1={y} y2={y} className="chart-grid" />; })}
        <text x={6} y={16} className="chart-axis">{yLabel}</text>
        {series.map((s) => {
          const pts = s.points.filter((p) => typeof p.y === 'number');
          if (!pts.length) return null;
          const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
          return (
            <g key={s.label}>
              <motion.path d={d} fill="none" className={`chart-path chart-path--${s.tone}`} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true, margin: '-30px' }} transition={{ duration: 1.6, ease: 'easeInOut' }} />
              {pts.map((p, i) => <motion.circle key={i} cx={sx(p.x)} cy={sy(p.y)} r="3.2" className={`chart-dot chart-dot--${s.tone}`} initial={{ scale: 0, opacity: 0 }} whileInView={{ scale: 1, opacity: 1 }} viewport={{ once: true }} transition={{ delay: 0.5 + i * 0.08 }} />)}
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">{series.map((s) => <span key={s.label}><i className={`chart-dot--${s.tone}`} />{s.label}</span>)}</div>
    </div>
  );
}

/* Donut showing one proportion (0..1) with animated stroke */
export function Donut({ value, label, sub }) {
  const pct = typeof value === 'number' ? Math.max(0, Math.min(1, value)) : 0;
  const C = 2 * Math.PI * 42;
  return (
    <div className="donut" role="img" aria-label={`${label}: ${pct.toFixed(2)}`}>
      <svg viewBox="0 0 100 100" className="donut__svg">
        <circle cx="50" cy="50" r="42" className="donut__track" />
        <motion.circle cx="50" cy="50" r="42" className="donut__value" strokeDasharray={C} initial={{ strokeDashoffset: C }} whileInView={{ strokeDashoffset: C * (1 - pct) }} viewport={{ once: true }} transition={{ duration: 1.3, ease: [0.22, 1, 0.36, 1] }} />
      </svg>
      <div className="donut__center"><strong>{typeof value === 'number' ? value.toFixed(2) : '—'}</strong><span>{label}</span>{sub && <small>{sub}</small>}</div>
    </div>
  );
}

/* Tiny live sparkline for the playground reward trace */
export function Sparkline({ values }) {
  if (!values?.length) return <p className="placeholder">Reward trace appears after your first step.</p>;
  const W = 300; const H = 72;
  const min = Math.min(...values, 0); const max = Math.max(...values, 0.01);
  const pts = values.map((v, i) => `${(i / Math.max(1, values.length - 1)) * (W - 8) + 4},${H - 6 - ((v - min) / (max - min || 1)) * (H - 14)}`);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="sparkline" role="img" aria-label="Reward per step">
      <motion.polyline points={pts.join(' ')} fill="none" className="chart-path chart-path--signal" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.9, ease: 'easeOut' }} key={values.join(',')} />
      {values.map((v, i) => { const [x, y] = pts[i].split(','); return <circle key={i} cx={x} cy={y} r="2.6" className="chart-dot chart-dot--signal" />; })}
    </svg>
  );
}
