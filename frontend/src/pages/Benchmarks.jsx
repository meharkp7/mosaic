import { useCallback, useEffect, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { BarChart3, RefreshCw, AlertTriangle, CheckCircle2, XCircle } from 'lucide-react';
import { fetchResearchSummary } from '../api.js';
import { resolveApiBase } from '../config.js';
import { isNum, fmt, isPlainMap, normalizeResearch, longCheckpoints } from '../lib/research-helpers.js';
import { GroupedBars, LineChart, Donut } from '../components/Charts.jsx';

const fadeUp = { hidden: { opacity: 0, y: 22 }, visible: (i = 0) => ({ opacity: 1, y: 0, transition: { delay: i * 0.06, duration: 0.55, ease: [0.22, 1, 0.36, 1] } }) };

export default function Benchmarks() {
  const apiBase = resolveApiBase();
  const [research, setResearch] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [sc, setSc] = useState('B2_heterogeneous');
  const [longKey, setLongKey] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    try { setResearch(await fetchResearchSummary(apiBase)); setError(''); }
    catch (e) { setResearch(null); setError(e.message || 'Unavailable'); }
    finally { setLoading(false); }
  }, [apiBase]);
  useEffect(() => { load(); }, [load]);

  const data = useMemo(() => normalizeResearch(research), [research]);
  const unifiedResults = isPlainMap(data.unified?.results) ? data.unified.results : null;
  const scenarios = unifiedResults ? Object.keys(unifiedResults) : [];
  const effectiveSc = scenarios.includes(sc) ? sc : scenarios.includes('B2_heterogeneous') ? 'B2_heterogeneous' : scenarios[0];
  const policyRows = Array.isArray(data.policyBenchmark?.rows) ? data.policyBenchmark.rows : [];
  const rowsForSc = effectiveSc ? policyRows.filter((r) => r?.scenario === effectiveSc) : policyRows;
  const heuristic = effectiveSc && isPlainMap(data.policyBenchmark?.heuristic) ? data.policyBenchmark.heuristic[effectiveSc] : null;
  const phase = data.phase10;
  const headline = Array.isArray(phase?.headline_table) ? phase.headline_table.filter((r) => !effectiveSc || r?.scenario === effectiveSc) : [];
  const longKeys = isPlainMap(data.longSessions) ? Object.keys(data.longSessions) : [];
  const effLong = longKeys.includes(longKey) ? longKey : longKeys[0];
  const longRows = effLong ? longCheckpoints(data.longSessions?.[effLong]) : [];
  const longFinal = longRows[longRows.length - 1];
  const causalFac = isPlainMap(data.causalIdentification?.factorial) ? data.causalIdentification.factorial : null;
  const causalP2 = isPlainMap(data.causalIdentification?.part2) ? data.causalIdentification.part2 : null;
  const bestRow = rowsForSc.reduce((b, r) => (isNum(r.best_eng) && (!b || r.best_eng > b.best_eng) ? r : b), null);

  return (
    <div className="page-wrap">
      <motion.header className="page-head" initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
        <div>
          <p className="dash-head__eyebrow">Frozen artefacts · 5 seeds</p>
          <h1 className="dash-head__title">Benchmarks &amp; Verdicts</h1>
          <p className="dash-head__sub">RL operating points, collapse rates and Phase-10 trade-off verdicts. Best = validation-selected checkpoint; final = last checkpoint, always reported.</p>
        </div>
        <button className="btn btn--ghost" onClick={load} disabled={loading}><RefreshCw size={15} className={loading ? 'spin' : ''} /> {loading ? 'Refreshing…' : 'Refresh'}</button>
      </motion.header>

      {error && <div className="notice notice--warn"><AlertTriangle size={17} /><div><strong>Benchmark data unavailable.</strong><span>{error} — run <code>python scripts/run_unified.py 20</code>, then refresh.</span></div></div>}

      <div className="kpi-row">
        {[
          { label: 'Configurations', value: rowsForSc.length || '—', sub: effectiveSc || 'all scenarios' },
          { label: 'Best engagement', value: bestRow ? fmt(bestRow.best_eng) : '—', sub: bestRow ? bestRow.config : '—' },
          { label: 'Best trust', value: bestRow ? fmt(bestRow.trust) : '—', sub: 'at best-engagement checkpoint' },
          { label: 'Collapse rate', value: bestRow ? fmt(bestRow.collapse_rate) : '—', sub: 'final checkpoint' },
        ].map((k, i) => <motion.div key={k.label} className="kpi-card" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}><span>{k.label}</span><strong>{k.value}</strong><small>{k.sub}</small></motion.div>)}
      </div>

      {scenarios.length > 0 && <div className="chip-row">{scenarios.map((s) => <button key={s} type="button" className={`chip${s === effectiveSc ? ' chip--active' : ''}`} onClick={() => setSc(s)}>{s}{s === effectiveSc && <motion.span layoutId="bench-pill" className="chip-pill" />}</button>)}</div>}

      <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
        <div className="card__head"><span className="card__icon"><BarChart3 size={17} /></span><h2>RL policy operating points — {effectiveSc || '…'}</h2></div>
        {rowsForSc.length > 0 && (
          <div className="chart-split">
            <GroupedBars
              rows={rowsForSc.map((r) => ({ label: r.config, values: { eng: r.best_eng, trust: r.trust }, highlight: bestRow && r.config === bestRow.config }))}
              series={[{ key: 'eng', label: 'Best engagement', tone: 'signal' }, { key: 'trust', label: 'Trust', tone: 'clay' }]}
            />
            <div className="donut-stack">
              <Donut value={bestRow?.best_eng} label="Best engagement" sub={bestRow?.config} />
              <Donut value={bestRow?.collapse_rate} label="Collapse rate" sub="final checkpoint" />
            </div>
          </div>
        )}
        {rowsForSc.length ? (
          <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Configuration</th><th>Best eng</th><th>Final eng</th><th>Trust</th><th>Collapse</th><th>Engagement bar</th></tr></thead><tbody>
            {rowsForSc.map((r) => (
              <tr key={`${r.scenario}-${r.config}`} className={bestRow && r.config === bestRow.config ? 'research-row--best' : undefined}>
                <td>{r.config}{bestRow && r.config === bestRow.config && <span className="research-best-pill">best</span>}</td>
                <td>{fmt(r.best_eng)} ± {fmt(r.best_eng_std)}</td><td>{r.final_eng == null ? '—' : fmt(r.final_eng)}</td><td>{fmt(r.trust)}</td><td>{fmt(r.collapse_rate)}</td>
                <td><span className="mini-bar"><motion.span initial={{ width: 0 }} whileInView={{ width: `${Math.max(0, Math.min(100, (r.best_eng || 0) * 100))}%` }} viewport={{ once: true }} transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }} /></span></td>
              </tr>))}
            {heuristic && <tr><td>Heuristic (privileged comparator)</td><td>{fmt(heuristic.eng)}</td><td>—</td><td>{fmt(heuristic.trust)}</td><td>—</td><td><span className="mini-bar"><span style={{ width: `${Math.max(0, Math.min(100, (heuristic.eng || 0) * 100))}%` }} /></span></td></tr>}
          </tbody></table></div>
        ) : <p className="placeholder">{loading ? 'Loading operating points…' : `No RL operating-point data for ${effectiveSc ?? 'this scenario'} yet.`}</p>}
      </motion.section>

      <div className="two-col">
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon">⬡</span><h2>Phase-10 trade-off verdict</h2></div>
          {phase ? <>
            <div className="verdict-row">
              {['T1_frontier', 'T2_association', 'T3_heterogeneity', 'T4_shift'].map((k) => {
                const v = phase[k]; if (!isPlainMap(v) || typeof v.pass !== 'boolean') return null;
                return <span key={k} className={`verdict-chip${v.pass ? ' verdict-chip--pass' : ' verdict-chip--fail'}`}>{v.pass ? <CheckCircle2 size={13} /> : <XCircle size={13} />}{k} {v.pass ? 'pass' : 'check'}</span>;
              })}
              {isPlainMap(phase.collapse_rate_final_by_mode) && Object.entries(phase.collapse_rate_final_by_mode).map(([m, r]) => <span key={m} className="verdict-chip">collapse {m} {fmt(r)}</span>)}
            </div>
            {headline.length ? <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Policy</th><th>Eng</th><th>Trust</th><th>Viol.</th><th>Worst</th></tr></thead><tbody>{headline.slice(0, 8).map((r) => <tr key={`${r.scenario}-${r.policy}`}><td>{r.policy ?? '—'}</td><td>{fmt(r.eng)}</td><td>{fmt(r.trust)}</td><td>{fmt(r.viol)}</td><td>{fmt(r.worst)}</td></tr>)}</tbody></table></div> : <p className="policy-meta">No headline rows for {effectiveSc}.</p>}
          </> : <p className="placeholder">No Phase-10 data in this summary yet.</p>}
        </motion.section>

        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon">⬢</span><h2>Causal identification</h2></div>
          {causalFac || causalP2 ? <>
            {causalFac && <p className="policy-meta">Matched induced shift — no drift {fmt(causalFac['nodrift|induced_shift_matched'], 3)} · drift {fmt(causalFac['drift|induced_shift_matched'], 3)} · drift under pause {fmt(causalFac.drift_shift_pause_matched, 3)}</p>}
            {causalP2 && <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Condition</th><th>Err vs intrinsic</th><th>Err vs current</th><th>Eng</th></tr></thead><tbody>{Object.entries(causalP2).slice(0, 8).map(([n, x]) => <tr key={n}><td>{n}</td><td>{fmt(x?.err_vs_intrinsic_pref0, 3)}</td><td>{fmt(x?.err_vs_current_pref, 3)}</td><td>{fmt(x?.engagement)}</td></tr>)}</tbody></table></div>}
          </> : <p className="placeholder">No causal-identification data in this summary yet.</p>}
        </motion.section>
      </div>

      <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
        <div className="card__head"><span className="card__icon">↗</span><h2>Long sessions — induced shift &amp; intrinsic recovery</h2></div>
        <p className="policy-meta">Induced shift: how far true preferences moved. Intrinsic-recovery error: remaining error vs original preferences — lower means the tracker recovered the person, not the habit the feed created.</p>
        {longKeys.length > 0 && <div className="chip-row">{longKeys.map((k) => <button key={k} type="button" className={`chip${k === effLong ? ' chip--active' : ''}`} onClick={() => setLongKey(k)}>{k}</button>)}</div>}
        {longRows.length ? <>
          <LineChart
            yLabel="error / shift"
            series={[
              { label: 'Induced shift (true)', tone: 'signal', points: longRows.map((r) => ({ x: Number(r.step), y: r.induced_true })) },
              { label: 'Intrinsic err — tracking', tone: 'clay', points: longRows.map((r) => ({ x: Number(r.step), y: r.err_intrinsic_tracking })) },
              { label: 'Intrinsic err — debiased', tone: 'rust', points: longRows.map((r) => ({ x: Number(r.step), y: r.err_intrinsic_debiased })) },
            ]}
          />
          <div className="research-table-wrap"><table className="research-table"><thead><tr><th>Checkpoint</th><th>Induced shift</th><th>Intrinsic err — tracking</th><th>Intrinsic err — debiased</th><th>Current-pref err</th><th>Fatigue</th><th>Trust</th></tr></thead><tbody>{longRows.map((r) => <tr key={r.step}><td>{r.step}</td><td>{fmt(r.induced_true, 3)}</td><td>{fmt(r.err_intrinsic_tracking, 3)}</td><td>{fmt(r.err_intrinsic_debiased, 3)}</td><td>{fmt(r.err_current_tracking, 3)}</td><td>{fmt(r.fatigue)}</td><td>{fmt(r.trust)}</td></tr>)}</tbody></table></div>
          {longFinal && <p className="policy-meta">At step {longFinal.step}: induced shift {fmt(longFinal.induced_true, 3)} · intrinsic error (tracking) {fmt(longFinal.err_intrinsic_tracking, 3)} · intrinsic error (debiased) {fmt(longFinal.err_intrinsic_debiased, 3)}</p>}
        </> : <p className="placeholder">No long-session data in this summary yet.</p>}
      </motion.section>
    </div>
  );
}
