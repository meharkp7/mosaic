import { motion } from 'framer-motion';
import { MetricTile, cardVariants } from './MetricTile.jsx';
import { METRICS } from '../../lib/playground-helpers.js';

export function ObservationPanel({ observation, loading, onRefresh }) {
  return (
    <motion.section className="card observation-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
      <div className="card__head">
        <span className="card__icon">◉</span>
        <h2>Observation</h2>
        {observation && (
          <button className="link-btn" onClick={onRefresh} disabled={loading} type="button">
            Refresh
          </button>
        )}
      </div>
      {!observation ? (
        <p className="placeholder">Reset the environment to load state metrics.</p>
      ) : (
        <div className="observation-grid">
          {METRICS.map(({ key, label, barClass }) => (
            <MetricTile key={key} label={label} value={observation[key]} barClass={barClass} />
          ))}
          <div className="metric-tile metric-tile--plain">
            <div className="metric-tile__label">
              <strong>Step count</strong>
              <span>{observation.step_count}</span>
            </div>
          </div>
          <div className="metric-tile metric-tile--plain">
            <div className="metric-tile__label">
              <strong>Feed diversity</strong>
              <span>{observation.recent_diversity_score != null ? Number(observation.recent_diversity_score).toFixed(2) : '—'}</span>
            </div>
          </div>
        </div>
      )}
      {observation?.interest_distribution && (
        <div className="interest-block">
          <p className="interest-block__title">What this user actually cares about</p>
          {Object.entries(observation.interest_distribution).sort((a, b) => b[1] - a[1]).map(([topic, v]) => (
            <div key={topic} className="interest-row">
              <span>{topic}</span>
              <span className="interest-bar"><motion.span initial={{ width: 0 }} animate={{ width: `${Math.min(100, v * 100)}%` }} transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }} /></span>
              <strong>{Number(v).toFixed(2)}</strong>
            </div>
          ))}
        </div>
      )}
    </motion.section>
  );
}
