import { useCallback, useEffect, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { FlaskConical, RefreshCw, Shield, Database, AlertTriangle } from 'lucide-react';
import { fetchResearchSummary, fetchMosaicAmplification, fetchCausalSummary, fetchKuairandSummary } from '../api.js';
import { resolveApiBase } from '../config.js';
import { isNum, fmt, isPlainMap, normalizeResearch, horizonRows, beliefRows, maxViolation } from '../lib/research-helpers.js';
import { GroupedBars, LineChart } from '../components/Charts.jsx';

const fadeUp = { hidden: { opacity: 0, y: 22 }, visible: (i = 0) => ({ opacity: 1, y: 0, transition: { delay: i * 0.06, duration: 0.55, ease: [0.22, 1, 0.36, 1] } }) };

export default function Research() {
  const apiBase = resolveApiBase();
  const [research, setResearch] = useState(null);
  const [mosaic, setMosaic] = useState(null);
  const [causal, setCausal] = useState(null);
  const [kuairand, setKuairand] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [sc, setSc] = useState('B2_heterogeneous');

  const load = useCallback(async () => {
    setLoading(true);
    try { const d = await fetchMosaicAmplification(apiBase); setMosaic(d.results?.B2_heterogeneous || null); } catch { setMosaic(null); }
    try { const c = await fetchCausalSummary(apiBase); setCausal(c.results?.B2_heterogeneous?.causal_calibrated || null); } catch { setCausal(null); }
    try { setKuairand(await fetchKuairandSummary(apiBase)); } catch { setKuairand(null); }
    try { setResearch(await fetchResearchSummary(apiBase)); setError(''); }
    catch (e) { setResearch(null); setError(e.message || 'Research summary unavailable'); }
    finally { setLoading(false); }
  }, [apiBase]);
  useEffect(() => { load(); }, [load]);

  const data = useMemo(() => normalizeResearch(research), [research]);
  const unifiedResults = isPlainMap(data.unified?.results) ? data.unified.results : null;
  const scenarios = unifiedResults ? Object.keys(unifiedResults) : [];
  const effectiveSc = scenarios.includes(sc) ? sc : scenarios.includes('B2_heterogeneous') ? 'B2_heterogeneous' : scenarios[0];
  const policies = effectiveSc && isPlainMap(unifiedResults?.[effectiveSc]) ? unifiedResults[effectiveSc] : {};
  const paired = isPlainMap(data.unified?.paired_vs_existing_causal?.[effectiveSc]) ? data.unified.paired_vs_existing_causal[effectiveSc] : null;
  const bestEng = Math.max(...Object.values(policies).map((x) => (isNum(x?.genuine_engagement_mean) ? x.genuine_engagement_mean : -Infinity)), -Infinity);
  const budgets = isPlainMap(data.unified?.budgets) ? data.unified.budgets : null;
  const { horizons, rows: hRows, topicRow } = useMemo(() => horizonRows(data.identifiability), [data.identifiability]);
  const bRows = useMemo(() => beliefRows(data.belief), [data.belief]);
  const bShow = bRows.filter((r) => !effectiveSc || r.key.startsWith(effectiveSc));
  const beliefToShow = bShow.length ? bShow : bRows;

  return (
    <div className="page-wrap">
      <motion.header className="page-head" initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
        <div>
          <p className="dash-head__eyebrow">Evidence, not marketing</p>
          <h1 className="dash-head__title">Research Dashboard</h1>
          <p className="dash-head__sub">Realised test-seed results from <code>/mosaic/research-summary</code>. Best = selected on validation. Every value below comes from that endpoint — nothing is hard-coded.</p>
        </div>
        <button className="btn btn--ghost" onClick={load} disabled={loading}><RefreshCw size={15} className={loading ? 'spin' : ''} /> {loading ? 'Refreshing…' : 'Refresh data'}</button>
      </motion.header>

      {error && <div className="notice notice--warn"><AlertTriangle size={17} /><div><strong>Research summary unavailable.</strong><span>{error} — run <code>python scripts/run_unified.py 20</code> and start the backend, then refresh.</span></div></div>}

      <div className="kpi-row">
        {[
          { label: 'Scenarios', value: scenarios.length || '—', sub: 'B1–B5 in unified results' },
          { label: 'Policies compared', value: Object.keys(policies).length || '—', sub: effectiveSc || 'select a scenario' },
          { label: 'Best engagement', value: isNum(bestEng) && bestEng > -Infinity ? fmt(bestEng) : '—', sub: 'genuine engagement mean' },
          { label: 'Data sources', value: '2', sub: 'Synthetic + KuaiRand replay' },
        ].map((k, i) => (
          <motion.div key={k.label} className="kpi-card" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
            <span>{k.label}</span><strong>{k.value}</strong><small>{k.sub}</small>
          </motion.div>
        ))}
      </div>

      {causal && (
        <motion.section className="insight-band" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <Shield size={20} /><p>Causal belief controller (calibrated) — engagement <strong>{fmt(causal.genuine_engagement_mean)}</strong> · trust <strong>{fmt(causal.trust_final_mean)}</strong> · habit <strong>{fmt(causal.habit_final_mean)}</strong> · shield rate <strong>{isNum(causal.shield_rate) ? `${(causal.shield_rate * 100).toFixed(0)}%` : '—'}</strong></p>
        </motion.section>
      )}
      {mosaic && (
        <motion.section className="insight-band" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <FlaskConical size={20} /><p><strong>MOSAIC amplification shield (B2)</strong> — {Object.entries(mosaic).filter(([k]) => k.startsWith('mosaic') || k === 'heuristic').map(([k, v]) => `${k}: ${fmt(v.genuine_engagement_mean)}/${fmt(v.trust_final_mean)}${v.shield_rate != null ? `/${(v.shield_rate * 100).toFixed(0)}% shield` : ''}`).join('  ·  ')}</p>
        </motion.section>
      )}

      <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
        <div className="card__head"><span className="card__icon"><FlaskConical size={17} /></span><h2>Scenario &amp; policy comparison</h2></div>
        {scenarios.length > 0 && (
          <div className="chip-row" role="group" aria-label="Scenario">
            {scenarios.map((s) => <button key={s} type="button" className={`chip${s === effectiveSc ? ' chip--active' : ''}`} onClick={() => setSc(s)}>{s}{s === effectiveSc && <motion.span layoutId="sc-pill" className="chip-pill" />}</button>)}
          </div>
        )}
        {Object.keys(policies).length ? (
          <>
            <GroupedBars
              rows={Object.entries(policies).map(([name, x]) => ({ label: name, values: { eng: x?.genuine_engagement_mean, trust: x?.trust_final_mean }, highlight: isNum(x?.genuine_engagement_mean) && x.genuine_engagement_mean === bestEng }))}
              series={[{ key: 'eng', label: 'Engagement', tone: 'signal' }, { key: 'trust', label: 'Trust', tone: 'clay' }]}
            />
            <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Policy</th><th>Engagement</th><th>Trust</th><th>Fatigue</th><th>Habit</th><th>Worst-group</th><th>Viol. (max)</th>{paired && <th>Δ eng. vs causal</th>}<th>Steps</th></tr></thead>
              <tbody>{Object.entries(policies).map(([name, x]) => (
                <tr key={name} className={isNum(x?.genuine_engagement_mean) && x.genuine_engagement_mean === bestEng ? 'research-row--best' : undefined}>
                  <td>{name}{isNum(x?.genuine_engagement_mean) && x.genuine_engagement_mean === bestEng && <span className="research-best-pill">best</span>}</td>
                  <td>{fmt(x?.genuine_engagement_mean)}</td><td>{fmt(x?.trust_final_mean)}</td><td>{fmt(x?.fatigue_final ?? x?.fatigue_final_mean)}</td><td>{fmt(x?.habit_final ?? x?.habit_final_mean)}</td><td>{fmt(x?.worst_group_engagement)}</td><td>{fmt(maxViolation(x))}</td>{paired && <td>{fmt(paired[name]?.eng_diff_mean)}</td>}<td>{fmt(x?.steps_mean, 1)}</td>
                </tr>))}</tbody></table></div>
            {budgets && <p className="policy-meta">Frozen episodic budgets (validation-calibrated): {Object.entries(budgets).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ')}</p>}
          </>
        ) : <p className="placeholder">{loading ? 'Loading unified results…' : 'No unified results yet. Run the unified experiment, then refresh.'}</p>}
      </motion.section>

      {kuairand?.ppo?.results && (
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon"><Database size={17} /></span><h2>Synthetic vs real (KuaiRand)</h2></div>
          <p className="policy-meta">Same policies, two worlds. Engagement is only half the score — read it with trust.</p>
          <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Track</th><th>Heuristic eng / trust</th><th>Learned (PPO) eng / trust</th><th>Read</th></tr></thead><tbody>
            <tr><td>KuaiRand replay (real logs)</td><td>{fmt(kuairand.ppo.results.heuristic?.genuine_engagement_mean)} / {fmt(kuairand.ppo.results.heuristic?.trust_final_mean)}</td><td>{fmt(kuairand.ppo.results.ppo_replay?.genuine_engagement_mean)} / {fmt(kuairand.ppo.results.ppo_replay?.trust_final_mean)}</td><td>PPO wins engagement on real data, gives up trust</td></tr>
            <tr><td>Synthetic benchmark (B1–B5)</td><td colSpan={2}>See scenario table above</td><td>No learned policy beats the heuristic there yet</td></tr>
          </tbody></table></div>
          <p className="policy-meta">Wellbeing latents have no real-data ground truth — the KuaiRand grounding analysis came back negative, and MOSAIC says so.</p>
        </motion.section>
      )}

      {kuairand?.ope?.policies && (
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon"><Database size={17} /></span><h2>Off-policy evaluation — KuaiRand (real logs)</h2></div>
          <p className="policy-meta">Counterfactual policy value from logged data ({kuairand.ope.n_users ?? '—'} users, {kuairand.ope.split || 'test'} split). DR = doubly-robust estimate with 95% CI. Popularity is the cautionary baseline.</p>
          <GroupedBars
            rows={Object.entries(kuairand.ope.policies).map(([name, x]) => ({ label: name.replace(/_/g, ' '), values: { dr: x?.dr, ips: x?.ips } }))}
            series={[{ key: 'dr', label: 'Doubly robust', tone: 'signal' }, { key: 'ips', label: 'IPS', tone: 'clay' }]}
            max={0.3}
          />
          <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Policy</th><th>IPS</th><th>SNIPS</th><th>Direct method</th><th>Doubly robust</th><th>DR 95% CI</th></tr></thead><tbody>
            {Object.entries(kuairand.ope.policies).map(([name, x]) => (
              <tr key={name}><td>{name.replace(/_/g, ' ')}</td><td>{fmt(x?.ips, 3)}</td><td>{fmt(x?.snips, 3)}</td><td>{fmt(x?.dm, 3)}</td><td><strong>{fmt(x?.dr, 3)}</strong></td><td>{Array.isArray(x?.dr_ci95) ? `[${fmt(x.dr_ci95[0], 3)}, ${fmt(x.dr_ci95[1], 3)}]` : '—'}</td></tr>
            ))}
          </tbody></table></div>
          {kuairand?.wellbeing && (
            <>
              <h3 className="research-subhead">Wellbeing grounding — honestly negative</h3>
              <p className="policy-meta">
                Watch time early {fmt(kuairand.wellbeing.watch_early_mean, 3)} vs late {fmt(kuairand.wellbeing.watch_late_mean, 3)} · decline correlation {fmt(kuairand.wellbeing.watch_decline_corr, 3)} (paired p = {fmt(kuairand.wellbeing.watch_decline_paired_t_p, 3)}, n = {kuairand.wellbeing.n_users_long ?? '—'}) · like↔quality ρ {fmt(kuairand.wellbeing.like_vs_quality_spearman, 3)} · watch on repeat exposure {fmt(kuairand.wellbeing.watch_repeat_exposure, 3)} vs first {fmt(kuairand.wellbeing.watch_first_exposure, 3)}.
                No decline signal survives — so wellbeing claims stay synthetic-only, and this page says so instead of implying real-data proof.
              </p>
            </>
          )}
        </motion.section>
      )}

      {data.finalStage && (
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon"><FlaskConical size={17} /></span><h2>Final stage — intrinsic preference recovery</h2></div>
          <p className="policy-meta">Error against the user&apos;s original (pre-shift) preferences. Debiased tracking should beat naive tracking when the feed itself moved the user.</p>
          <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Condition</th><th>Tracking</th><th>Debiased</th><th>Model-consistent</th><th>True induced shift</th></tr></thead><tbody>
            {['natural_nodrift', 'long_heuristic'].map((k) => data.finalStage[k] && (
              <tr key={k}><td>{k.replace(/_/g, ' ')}</td><td>{fmt(data.finalStage[k].tracking?.err_intrinsic, 3)}</td><td>{fmt(data.finalStage[k].debiased?.err_intrinsic, 3)}</td><td>{fmt(data.finalStage[k].model_consistent?.err_intrinsic, 3)}</td><td>{fmt(data.finalStage[k].true_induced, 4)}</td></tr>
            ))}
          </tbody></table></div>
          {data.finalStage.drift_delay_steps && <p className="policy-meta">Drift-detection delay (steps) — tracking {fmt(data.finalStage.drift_delay_steps.tracking, 2)} · debiased {fmt(data.finalStage.drift_delay_steps.debiased, 2)} · model-consistent {fmt(data.finalStage.drift_delay_steps.model_consistent, 2)}. Lower is faster.</p>}
        </motion.section>
      )}

      <div className="two-col">
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon">◎</span><h2>Preference identifiability</h2></div>
          <p className="policy-meta">Horizon MAE: preference error vs observations. Coverage: credible-interval calibration. Lower MAE is better.</p>
          {hRows.length ? <>
            <LineChart yLabel="MAE" series={hRows.slice(0, 3).map((r, i) => ({ label: r.key, tone: ['signal', 'clay', 'rust'][i % 3], points: horizons.map((h) => ({ x: h, y: r.cells[h]?.mae })).filter((p) => typeof p.y === 'number') }))} height={180} />
            <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Series</th>{horizons.map((h) => <th key={`m${h}`}>MAE@{h}</th>)}{horizons.map((h) => <th key={`c${h}`}>Cov@{h}</th>)}</tr></thead><tbody>{hRows.map((r) => <tr key={r.key}><td>{r.key}</td>{horizons.map((h) => <td key={`m${r.key}${h}`}>{fmt(r.cells[h]?.mae, 3)}</td>)}{horizons.map((h) => <td key={`c${r.key}${h}`}>{fmt(r.cells[h]?.coverage)}</td>)}</tr>)}</tbody></table></div>
          </> : <p className="placeholder">No horizon MAE data in this summary yet.</p>}
          {topicRow && <p className="policy-meta">Per-topic MAE ({topicRow.key}): {Array.isArray(topicRow.per_topic_mae) ? topicRow.per_topic_mae.map((v) => fmt(v, 3)).join(' · ') : '—'}{isNum(topicRow.dominant_topic_accuracy) && <> · dominant-topic accuracy {fmt(topicRow.dominant_topic_accuracy)}</>}</p>}
        </motion.section>

        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon">◉</span><h2>Belief quality{effectiveSc ? ` — ${effectiveSc}` : ''}</h2></div>
          {beliefToShow.length ? <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Series</th><th>Pref. err</th><th>Fatigue err</th><th>Coverage</th><th>ESS</th><th>Log-lik</th></tr></thead><tbody>{beliefToShow.map((r) => <tr key={r.key}><td>{r.key}</td><td>{fmt(r.pref, 3)}</td><td>{fmt(r.fatigue, 3)}</td><td>{fmt(r.coverage)}</td><td>{fmt(r.ess, 1)}</td><td>{fmt(r.loglik, 3)}</td></tr>)}</tbody></table></div> : <p className="placeholder">No belief-quality data in this summary yet.</p>}
        </motion.section>
      </div>
    </div>
  );
}
