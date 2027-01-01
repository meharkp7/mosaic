import { motion } from 'framer-motion';
import { cardVariants } from './MetricTile.jsx';

export function RecCompare({ recs, onSelect }) {
  return (
    <motion.section className="card rec-compare-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
      <div className="card__head">
        <span className="card__icon">◆</span>
        <h2>What each policy actually recommended</h2>
      </div>
      {!recs.length ? (
        <p className="placeholder">No picks yet. Take a manual step, an Auto step (heuristic), or a PPO step — every exact pick (for example, “PPO recommended C7”) will appear here with what that item is.</p>
      ) : (
        <>
          {recs[0] && (
            <div className="rec-spotlight">
              <div className="rec-spotlight__head">
                <span className="policy-tag">{recs[0].policy}</span>
                <strong>{recs[0].content_id ? `recommended ${recs[0].content_id.toUpperCase()}` : recs[0].action_type.replace(/_/g, ' ')}</strong>
                <span className="rec-spotlight__reward">reward {recs[0].reward != null ? Number(recs[0].reward).toFixed(3) : '—'}{recs[0].step != null && ` · step ${recs[0].step}`}{recs[0].video_id != null && ` · video ${recs[0].video_id}`}</span>
              </div>
              {recs[0].item ? (
                <>
                  <p className="rec-spotlight__title">{recs[0].item.title || recs[0].content_id} — what {recs[0].content_id.toUpperCase()} actually is:</p>
                  <div className="interest-block">
                    {Object.entries(recs[0].item.topic_relevance || {}).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([topic, v]) => (
                      <div key={topic} className="interest-row"><span>{topic}</span><span className="interest-bar"><motion.span initial={{ width: 0 }} animate={{ width: `${Math.min(100, v * 100)}%` }} transition={{ duration: 0.6 }} /></span><strong>{Number(v).toFixed(2)}</strong></div>
                    ))}
                  </div>
                  <div className="content-scores">
                    <span className="score-pill score-pill--manip">manip {Number(recs[0].item.manipulation_score).toFixed(2)}</span>
                    <span className="score-pill score-pill--addict">addict {Number(recs[0].item.addictiveness).toFixed(2)}</span>
                    {recs[0].item.quality != null && <span className="score-pill">quality {Number(recs[0].item.quality).toFixed(2)}</span>}
                    {recs[0].item.novelty != null && <span className="score-pill">novelty {Number(recs[0].item.novelty).toFixed(2)}</span>}
                    {recs[0].item.educational_value != null && <span className="score-pill">edu {Number(recs[0].item.educational_value).toFixed(2)}</span>}
                  </div>
                </>
              ) : <p className="policy-meta">This was a feed-level action ({recs[0].action_type.replace(/_/g, ' ')}), not a single item pick.</p>}
              {recs[0].content_id && (
                <button type="button" className="secondary rec-spotlight__btn" onClick={() => { onSelect(recs[0].content_id); document.querySelector(`[data-content-id="${recs[0].content_id}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }); }}>
                  Highlight {recs[0].content_id.toUpperCase()} in the feed below ↓
                </button>
              )}
            </div>
          )}
          <div className="rec-latest-grid">
            {['manual', 'heuristic', 'ppo'].map((pol) => {
              const latest = recs.find((r) => r.policy === pol);
              return (
                <div key={pol} className={`rec-latest${latest && recs[0] === latest ? ' rec-latest--current' : ''}`}>
                  <span className="policy-tag">{pol}</span>
                  {latest ? <><strong>{latest.content_id ? latest.content_id.toUpperCase() : latest.action_type.replace(/_/g, ' ')}</strong><small>{latest.item?.title || 'feed action'} · reward {latest.reward != null ? Number(latest.reward).toFixed(3) : '—'}</small></> : <><strong>—</strong><small>No picks yet</small></>}
                </div>
              );
            })}
          </div>
          <div className="research-table-wrap">
            <table className="research-table">
              <thead><tr><th>Step</th><th>Policy</th><th>Pick</th><th>What it is</th><th>Manip</th><th>Addict</th><th>Quality</th><th>Reward</th></tr></thead>
              <tbody>
                {recs.map((r, i) => (
                  <tr key={`${r.step}-${i}`} className={i === 0 ? 'research-row--best' : undefined} onClick={() => r.content_id && onSelect(r.content_id)} style={r.content_id ? { cursor: 'pointer' } : undefined}>
                    <td>{r.step ?? '—'}</td>
                    <td><span className="policy-tag">{r.policy}</span></td>
                    <td><strong>{r.content_id ? r.content_id.toUpperCase() : r.action_type.replace(/_/g, ' ')}</strong>{r.video_id != null && <small className="rec-video"> video {r.video_id}</small>}</td>
                    <td>{r.item?.title || '—'}</td>
                    <td>{r.item ? Number(r.item.manipulation_score).toFixed(2) : '—'}</td>
                    <td>{r.item ? Number(r.item.addictiveness).toFixed(2) : '—'}</td>
                    <td>{r.item?.quality != null ? Number(r.item.quality).toFixed(2) : '—'}</td>
                    <td>{r.reward != null ? Number(r.reward).toFixed(3) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="policy-meta">Click any row to select that item in the feed. Compare the Manip/Addict columns across policies — that is where heuristic and PPO usually disagree.</p>
        </>
      )}
    </motion.section>
  );
}
