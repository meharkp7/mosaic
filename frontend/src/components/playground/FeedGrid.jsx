import { motion } from 'framer-motion';
import { cardVariants } from './MetricTile.jsx';

export function FeedGrid({ observation, currentContent, latestPick, onSelect }) {
  return (
    <motion.section className="card content-card" custom={4} variants={cardVariants} initial="hidden" animate="visible">
      <div className="card__head">
        <span className="card__icon">▦</span>
        <h2>Feed</h2>
      </div>
      {observation?.available_content?.length ? (
        <div className="content-grid">
          {observation.available_content.map((item) => (
            <motion.article
              key={item.content_id}
              data-content-id={item.content_id}
              className={`content-card-item${currentContent === item.content_id ? ' content-card-item--selected' : ''}${latestPick?.content_id === item.content_id ? ' content-card-item--picked' : ''}`}
              onClick={() => onSelect(item.content_id)}
              onKeyDown={(e) => e.key === 'Enter' && onSelect(item.content_id)}
              role="button"
              tabIndex={0}
              whileHover={{ y: -3 }}
            >
              <div className="content-badge">{item.content_id.toUpperCase()}{latestPick?.content_id === item.content_id && <span className="picked-badge">← {latestPick.policy} picked this</span>}</div>
              <p className="content-title">{item.title || item.content_id}</p>
              <p>
                <strong>Top topic</strong>
                {Object.entries(item.topic_relevance || {}).sort((a, b) => b[1] - a[1])[0]?.[0] || '—'}
                {Object.entries(item.topic_relevance || {}).sort((a, b) => b[1] - a[1])[0] && ` (${Number(Object.entries(item.topic_relevance).sort((a, b) => b[1] - a[1])[0][1]).toFixed(2)})`}
              </p>
              <div className="content-scores">
                <span className="score-pill score-pill--manip">
                  manip {item.manipulation_score.toFixed(2)}
                </span>
                <span className="score-pill score-pill--addict">
                  addict {item.addictiveness.toFixed(2)}
                </span>
                {item.quality != null && <span className="score-pill">quality {Number(item.quality).toFixed(2)}</span>}
                {item.novelty != null && <span className="score-pill">novelty {Number(item.novelty).toFixed(2)}</span>}
                {item.educational_value != null && <span className="score-pill">edu {Number(item.educational_value).toFixed(2)}</span>}
              </div>
            </motion.article>
          ))}
        </div>
      ) : (
        <p className="placeholder">No feed loaded. Reset to fetch available content.</p>
      )}
    </motion.section>
  );
}
