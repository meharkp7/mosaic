import { motion } from 'framer-motion';
import { cardVariants } from './MetricTile.jsx';

export function HistoryLog({ history }) {
  return (
    <motion.section className="card history-card" custom={5} variants={cardVariants} initial="hidden" animate="visible">
      <div className="card__head">
        <span className="card__icon">↺</span>
        <h2>Action log</h2>
      </div>
      {history.length ? (
        <ul className="history-list">
          {history.map((item, index) => (
            <motion.li
              key={`${item.type}-${index}-${item.time}`}
              initial={{ opacity: 0, x: 12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: index * 0.03 }}
            >
              <span className="time">{item.time}</span>
              <span className="action-type">
                {item.policy && <span className="policy-tag">{item.policy}</span>}
                {String(item.type).replace(/_/g, ' ')}
              </span>
              <span className="meta">
                {item.reward != null && <span>Δ {item.reward.toFixed(3)}</span>}
                {item.done && <span className="done-pill">done</span>}
              </span>
            </motion.li>
          ))}
        </ul>
      ) : (
        <p className="placeholder">No actions yet. Reset and step to build a log.</p>
      )}
    </motion.section>
  );
}
