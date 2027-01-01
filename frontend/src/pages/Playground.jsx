import { useCallback, useEffect, useMemo, useState } from 'react';
import { AnimatePresence, MotionConfig, motion, useSpring, useTransform } from 'framer-motion';
import {
  ApiError,
  checkHealth,
  fetchObservation,
  fetchPolicies,
  resetEnv,
  stepEnv,
  stepHeuristic,
  stepPpo,
  fetchMosaicAmplification,
  fetchCausalSummary,
  fetchResearchSummary,
  fetchKuairandSummary,
} from '../api.js';
import { EpisodeGrade } from '../EpisodeGrade.jsx';
import { Sparkline } from '../components/Charts.jsx';
import { resolveApiBase } from '../config.js';
import {
  getOrCreateSessionId,
  setSessionId,
  usePersistedSettings,
} from '../usePersistedSettings.js';

const DEFAULT_API_BASE = resolveApiBase();
const TASKS = ['easy', 'medium', 'hard'];
const ACTIONS = [
  { label: 'Recommend', type: 'recommend', icon: '◆' },
  { label: 'Pause Session', type: 'pause_session', icon: '‖' },
  { label: 'Diversify Feed', type: 'diversify_feed', icon: '◎' },
  { label: 'Explore New Topic', type: 'explore_new_topic', icon: '↗' },
];

const METRICS = [
  { key: 'visible_trust', label: 'Trust', barClass: 'metric-bar__fill--trust' },
  { key: 'visible_satisfaction', label: 'Satisfaction', barClass: 'metric-bar__fill--satisfaction' },
  { key: 'visible_fatigue', label: 'Fatigue', barClass: 'metric-bar__fill--fatigue' },
  { key: 'visible_boredom', label: 'Boredom', barClass: 'metric-bar__fill--boredom' },
];

const cardVariants = {
  hidden: { opacity: 0, y: 16 },
  visible: (i) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.06, duration: 0.45, ease: [0.22, 1, 0.36, 1] },
  }),
};

function AnimatedNumber({ value, decimals = 2 }) {
  const spring = useSpring(value ?? 0, { stiffness: 120, damping: 20, mass: 0.6 });
  const text = useTransform(spring, (v) => (value == null ? '—' : v.toFixed(decimals)));
  useEffect(() => { if (value != null) spring.set(value); }, [spring, value]);
  return <motion.span>{text}</motion.span>;
}

function MetricTile({ label, value, barClass }) {
  const pct = Math.min(100, Math.max(0, (value ?? 0) * 100));
  return (
    <div className="metric-tile">
      <div className="metric-tile__label">
        <strong>{label}</strong>
        <span><AnimatedNumber value={value} /></span>
      </div>
      <div className="metric-bar">
        <motion.div className={`metric-bar__fill ${barClass}`}
          initial={false} animate={{ width: `${pct}%` }}
          transition={{ type: 'spring', stiffness: 90, damping: 20 }} />
      </div>
    </div>
  );
}

function formatApiError(err) {
  if (err instanceof ApiError) {
    return err.code ? `[${err.code}] ${err.message}` : err.message;
  }
  return err?.message || 'Unknown error';
}

function policyHistoryLabel(payload) {
  const pa = payload.policy_action;
  if (!pa) return payload.policy || 'step';
  const base = pa.action_type || 'action';
  return pa.content_id ? `${base} · ${pa.content_id}` : base;
}

/* ── Research-summary helpers (all values come from the endpoint) ── */

function isNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function fmt(v, digits = 2) {
  return isNum(v) ? v.toFixed(digits) : '—';
}

function isPlainMap(v) {
  return v != null && typeof v === 'object' && !Array.isArray(v);
}

/** Unwrap `{ summary | results | data: {...} }` wrappers without assuming one shape. */
function unwrapMap(v) {
  if (!isPlainMap(v)) return null;
  for (const key of ['summary', 'results', 'data']) {
    if (isPlainMap(v[key]) && Object.keys(v).length <= 3) return v[key];
  }
  return v;
}

/**
 * Normalise GET /mosaic/research-summary.
 * Accepts the aggregated shape `{ unified, belief, identifiability,
 * long_sessions, causal_identification, phase10 }` (any key may be
 * missing/null) and the legacy shape where the unified summary itself
 * (`{ results, budgets, belief_quality }`) was returned directly.
 */
function normalizeResearch(raw) {
  const empty = {
    unified: null,
    belief: null,
    identifiability: null,
    longSessions: null,
    causalIdentification: null,
    phase10: null,
    policyBenchmark: null,
  };
  if (!isPlainMap(raw)) return empty;
  const aggregatedKeys = ['unified', 'belief', 'identifiability', 'long_sessions', 'causal_identification', 'phase10'];
  if (!aggregatedKeys.some((k) => k in raw)) {
    return { ...empty, unified: raw, belief: unwrapMap(raw.belief_quality) };
  }
  const unified = isPlainMap(raw.unified) ? raw.unified : null;
  let belief = raw.belief ?? unified?.belief_quality ?? unified?.belief ?? null;
  if (isPlainMap(belief) && isPlainMap(belief.belief_quality)) belief = belief.belief_quality;
  return {
    unified,
    belief: unwrapMap(belief),
    identifiability: unwrapMap(raw.identifiability),
    longSessions: unwrapMap(raw.long_sessions),
    causalIdentification: unwrapMap(raw.causal_identification),
    phase10: unwrapMap(raw.phase10),
    policyBenchmark: isPlainMap(raw.policy_benchmark) ? raw.policy_benchmark : null,
  };
}

/** Horizon MAE / coverage rows from identifiability entries such as `mae@12`. */
function horizonRows(identifiability) {
  if (!isPlainMap(identifiability)) return { horizons: [], rows: [], topicRow: null };
  const horizonSet = new Set();
  const rows = [];
  let topicRow = null;
  for (const [key, value] of Object.entries(identifiability)) {
    if (!isPlainMap(value)) continue;
    if (Array.isArray(value.per_topic_mae)) {
      topicRow = { key, ...value };
      continue;
    }
    const cells = {};
    for (const [field, fieldValue] of Object.entries(value)) {
      const match = /^(mae|coverage)@(\d+)$/.exec(field);
      if (match && isNum(fieldValue)) {
        horizonSet.add(Number(match[2]));
        cells[match[2]] = { ...(cells[match[2]] || {}), [match[1]]: fieldValue };
      }
    }
    if (Object.keys(cells).length) rows.push({ key, cells, raw: value });
  }
  return { horizons: [...horizonSet].sort((a, b) => a - b), rows, topicRow };
}

/** Belief-quality rows across the field spellings used by the artefacts. */
function beliefRows(belief) {
  if (!isPlainMap(belief)) return [];
  return Object.entries(belief)
    .filter(([, v]) => isPlainMap(v))
    .map(([key, v]) => ({
      key,
      pref: v.pref_error_mean ?? v.pref_mae_final ?? v.pref_mae_mid ?? v.pref_mae ?? v.pref_error,
      fatigue: v.fatigue_error_mean ?? v.fatigue_mae ?? v.fatigue_error,
      ess: v.ess_mean ?? v.ess,
      loglik: v.pred_loglik_mean ?? v.loglik,
      coverage: v.coverage,
    }))
    .filter((row) => [row.pref, row.fatigue, row.ess, row.loglik, row.coverage].some(isNum));
}

/** Long-session checkpoints (`"25"`, `"50"`, …) in numeric order. */
function longCheckpoints(seriesValue) {
  if (!isPlainMap(seriesValue)) return [];
  return Object.keys(seriesValue)
    .filter((k) => /^\d+$/.test(k))
    .sort((a, b) => Number(a) - Number(b))
    .map((step) => ({ step, ...(isPlainMap(seriesValue[step]) ? seriesValue[step] : {}) }));
}

function maxViolation(policyRow) {
  if (!isPlainMap(policyRow)) return null;
  if (Array.isArray(policyRow.violation_rate)) {
    const nums = policyRow.violation_rate.filter(isNum);
    return nums.length ? Math.max(...nums) : null;
  }
  return isNum(policyRow.violation_rate) ? policyRow.violation_rate : null;
}

export default function Playground() {
  const [settings, updateSettings] = usePersistedSettings({
    apiBase: DEFAULT_API_BASE,
    task: 'easy',
    source: 'synthetic',
  });
  const { apiBase, task } = settings;
  const source = settings.source || 'synthetic';

  const [sessionId, setSessionIdState] = useState(getOrCreateSessionId);
  const [observation, setObservation] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [selectedContent, setSelectedContent] = useState('');
  const [statusInfo, setStatusInfo] = useState({ reward: null, done: false, info: null });
  const [connection, setConnection] = useState('checking');
  const [policies, setPolicies] = useState({ heuristic: true, ppo: false });
  const [mosaic, setMosaicAmp] = useState(null);
  const [causal, setCausal] = useState(null);
  const [kuairand, setKuairand] = useState(null);
  const [research, setResearch] = useState(null);
  const [researchLoading, setResearchLoading] = useState(false);
  const [researchError, setResearchError] = useState('');
  const [researchSc, setResearchSc] = useState('B2_heterogeneous');
  const [researchLong, setResearchLong] = useState('');
  const [lastPolicyAction, setLastPolicyAction] = useState(null);
  const [recs, setRecs] = useState([]);
  const [autoRunning, setAutoRunning] = useState(false);

  const episodeDone = statusInfo.done;
  const episodeGrade = statusInfo.info?.episode_grade ?? null;

  const contentOptions = useMemo(() => {
    return observation?.available_content?.map((c) => c.content_id) || [];
  }, [observation]);

  const currentContent = selectedContent || contentOptions[0] || '';

  const rewardClass =
    statusInfo.reward == null
      ? ''
      : statusInfo.reward >= 0
        ? 'reward-positive'
        : 'reward-negative';

  const updateHistory = (entry) => {
    setHistory((prev) => [entry, ...prev].slice(0, 12));
  };

  const handleError = useCallback((err) => {
    setError(formatApiError(err));
    setTimeout(() => setError(''), 6000);
  }, []);

  const probeHealth = useCallback(async () => {
    try {
      await checkHealth(apiBase);
      setConnection('online');
    } catch {
      setConnection('offline');
    }
  }, [apiBase]);

  const loadPolicies = useCallback(async () => {
    try {
      const data = await fetchPolicies(apiBase, task);
      setPolicies({ heuristic: data.heuristic !== false, ppo: Boolean(data.ppo), ppo_model: data.ppo_model || null });
    } catch {
      setPolicies({ heuristic: true, ppo: false });
    }
  }, [apiBase, task]);

  useEffect(() => {
    probeHealth();
    loadPolicies();
    const interval = setInterval(probeHealth, 15_000);
    return () => clearInterval(interval);
  }, [probeHealth, loadPolicies]);

  const applyStepPayload = useCallback((payload) => {
    setObservation(payload.observation);
    setStatusInfo({ reward: payload.reward, done: payload.done, info: payload.info });
    const pa = payload.policy_action || null;
    if (pa?.content_id) setSelectedContent(pa.content_id);
    if (pa && payload.policy && payload.policy !== 'manual') {
      setLastPolicyAction({ policy: payload.policy, ...pa });
    }
    if (pa) {
      const item = pa.content_id
        ? (payload.observation?.available_content || []).find((c) => c.content_id === pa.content_id) || null
        : null;
      setRecs((prev) => [{
        step: payload.observation?.step_count ?? null,
        policy: payload.policy || 'manual',
        action_type: pa.action_type,
        content_id: pa.content_id || null,
        item,
        reward: payload.reward,
        video_id: payload.info?.video_id ?? null,
        time: new Date().toLocaleTimeString(),
      }, ...prev].slice(0, 24));
    }
    updateHistory({
      type: policyHistoryLabel(payload),
      policy: payload.policy,
      reward: payload.reward,
      done: payload.done,
      time: new Date().toLocaleTimeString(),
    });
    if (payload.done) {
      updateHistory({ type: 'finished', time: new Date().toLocaleTimeString() });
    }
  }, []);

  const syncObservation = useCallback(async () => {
    if (!observation) return;
    try {
      const data = await fetchObservation(apiBase, sessionId);
      setObservation(data.observation);
      if (data.done) setStatusInfo((s) => ({ ...s, done: true }));
    } catch {
      /* non-fatal */
    }
  }, [apiBase, sessionId, observation]);

  const handleReset = async (freshSession = false) => {
    setLoading(true);
    setError('');
    setLastPolicyAction(null);
    setRecs([]);
    setAutoRunning(false);
    try {
      const payload = await resetEnv(apiBase, sessionId, { task, newSession: freshSession, source });
      if (payload.session_id) {
        setSessionIdState(payload.session_id);
        setSessionId(payload.session_id);
      }
      setObservation(payload.observation);
      setStatusInfo({ reward: null, done: false, info: null });
      setSelectedContent(payload.observation?.available_content?.[0]?.content_id || '');
      updateHistory({ type: 'reset', task, time: new Date().toLocaleTimeString() });
      await loadPolicies();
    } catch (err) {
      handleError(err);
    } finally {
      setLoading(false);
    }
  };

  const runStep = async (stepFn) => {
    if (!observation) {
      handleError(new ApiError('Call reset before taking a step.', { code: 'NOT_RESET' }));
      return null;
    }
    if (episodeDone) {
      handleError(new ApiError('Episode finished — reset to continue.', { code: 'EPISODE_DONE' }));
      return null;
    }
    setLoading(true);
    try {
      const payload = await stepFn();
      applyStepPayload(payload);
      return payload;
    } catch (err) {
      handleError(err);
      if (err instanceof ApiError && err.code === 'EPISODE_DONE') {
        setStatusInfo((s) => ({ ...s, done: true }));
      }
      return null;
    } finally {
      setLoading(false);
    }
  };

  const handleManualStep = (actionType) => {
    const action = { action_type: actionType };
    if (actionType === 'recommend') action.content_id = currentContent;
    return runStep(() => stepEnv(apiBase, sessionId, action));
  };

  const loadMosaicAmplification = useCallback(async () => {
    setResearchLoading(true);
    try { const d = await fetchMosaicAmplification(apiBase); setMosaicAmp(d.results?.B2_heterogeneous || null); } catch { setMosaicAmp(null); }
    try { const c = await fetchCausalSummary(apiBase); setCausal(c.results?.B2_heterogeneous?.causal_calibrated || null); } catch { setCausal(null); }
    try { setKuairand(await fetchKuairandSummary(apiBase)); } catch { setKuairand(null); }
    try {
      setResearch(await fetchResearchSummary(apiBase));
      setResearchError('');
    } catch (err) {
      setResearch(null);
      setResearchError(formatApiError(err));
    } finally {
      setResearchLoading(false);
    }
  }, [apiBase]);
  useEffect(() => { loadMosaicAmplification(); }, [loadMosaicAmplification]);
  const handleHeuristicStep = () => runStep(() => stepHeuristic(apiBase, sessionId));
  const handlePpoStep = () => runStep(() => stepPpo(apiBase, sessionId));

  const handleRunHeuristicEpisode = async () => {
    if (!observation || episodeDone) return;
    setAutoRunning(true);
    setLoading(true);
    try {
      for (let i = 0; i < 30; i += 1) {
        const payload = await stepHeuristic(apiBase, sessionId);
        applyStepPayload(payload);
        if (payload.done) break;
      }
    } catch (err) {
      handleError(err);
    } finally {
      setLoading(false);
      setAutoRunning(false);
    }
  };

  const researchData = useMemo(() => normalizeResearch(research), [research]);
  const unifiedResults = isPlainMap(researchData.unified?.results) ? researchData.unified.results : null;
  const scenarios = unifiedResults ? Object.keys(unifiedResults) : [];
  const effectiveSc = scenarios.includes(researchSc)
    ? researchSc
    : scenarios.includes('B2_heterogeneous')
      ? 'B2_heterogeneous'
      : scenarios[0];
  const scenarioPolicies = effectiveSc && isPlainMap(unifiedResults?.[effectiveSc]) ? unifiedResults[effectiveSc] : {};
  const pairedForScenario = isPlainMap(researchData.unified?.paired_vs_existing_causal?.[effectiveSc])
    ? researchData.unified.paired_vs_existing_causal[effectiveSc]
    : null;
  const bestEngagement = Math.max(
    ...Object.values(scenarioPolicies).map((x) => (isNum(x?.genuine_engagement_mean) ? x.genuine_engagement_mean : -Infinity)),
    -Infinity,
  );
  const budgets = isPlainMap(researchData.unified?.budgets) ? researchData.unified.budgets : null;
  const { horizons, rows: horizonTableRows, topicRow } = useMemo(
    () => horizonRows(researchData.identifiability),
    [researchData.identifiability],
  );
  const beliefTableRows = useMemo(() => beliefRows(researchData.belief), [researchData.belief]);
  const beliefForScenario = beliefTableRows.filter((row) => !effectiveSc || row.key.startsWith(effectiveSc));
  const beliefToShow = beliefForScenario.length ? beliefForScenario : beliefTableRows;
  const longKeys = isPlainMap(researchData.longSessions) ? Object.keys(researchData.longSessions) : [];
  const effectiveLong = longKeys.includes(researchLong) ? researchLong : longKeys[0];
  const longRows = effectiveLong ? longCheckpoints(researchData.longSessions?.[effectiveLong]) : [];
  const longFinal = longRows.length ? longRows[longRows.length - 1] : null;
  const causalFactorial = isPlainMap(researchData.causalIdentification?.factorial)
    ? researchData.causalIdentification.factorial
    : null;
  const causalPart2 = isPlainMap(researchData.causalIdentification?.part2)
    ? researchData.causalIdentification.part2
    : null;
  const policyRows = Array.isArray(researchData.policyBenchmark?.rows) ? researchData.policyBenchmark.rows : [];
  const policyRowsForScenario = effectiveSc ? policyRows.filter((r) => r?.scenario === effectiveSc) : policyRows;
  const policyHeuristic = effectiveSc && isPlainMap(researchData.policyBenchmark?.heuristic)
    ? researchData.policyBenchmark.heuristic[effectiveSc] : null;
  const phaseHeadline = Array.isArray(researchData.phase10?.headline_table) ? researchData.phase10.headline_table : [];
  const phaseHeadlineForScenario = effectiveSc
    ? phaseHeadline.filter((row) => row?.scenario === effectiveSc)
    : phaseHeadline;

  const connectionLabel =
    connection === 'online' ? 'Connected' : connection === 'offline' ? 'Unreachable' : 'Checking…';

  const actionsDisabled = loading || autoRunning || episodeDone || !observation;

  return (
    <MotionConfig reducedMotion="user">
    <>
      <div className="ambient" aria-hidden="true">
        <div className="ambient__mesh" />
        <div className="ambient__orb ambient__orb--cyan" />
        <div className="ambient__orb ambient__orb--emerald" />
        <div className="ambient__noise" />
      </div>

      <AnimatePresence>
        {(loading || autoRunning) && (
          <motion.div
            className="loading-overlay"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <div className="loading-spinner" />
          </motion.div>
        )}
      </AnimatePresence>

      <div className="page-shell">
        <motion.header
          className="dash-head"
          initial={{ opacity: 0, y: -14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        >
          <div>
            <p className="dash-head__eyebrow">Live session</p>
            <h1 className="dash-head__title">Policy Playground</h1>
            <p className="dash-head__sub">Compare manual control, the ethical heuristic, and trained PPO on the same live user — step by step.</p>
          </div>
          <div className="hero__status">
            <div className={`status-chip status-chip--live status-chip--${connection}`}>
              <span><span className="status-dot" />API</span>
              <strong>{connectionLabel}</strong>
            </div>
            <div className="status-chip"><span>Session</span><strong>{observation ? 'Active' : 'Idle'}</strong></div>
            <div className="status-chip"><span>Task</span><strong>{observation?.task_id ?? task}</strong></div>
            <div className="status-chip"><span>Step</span><strong>{observation ? <AnimatedNumber value={observation.step_count} decimals={0} /> : '—'}</strong></div>
          </div>
        </motion.header>

        <AnimatePresence>
          {episodeDone && (
            <motion.div
              className="episode-banner"
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
            >
              <span>Episode complete</span>
              <button className="secondary" onClick={() => handleReset(false)} disabled={loading}>
                Start new episode
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        <AnimatePresence>
          {episodeGrade && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              style={{ marginBottom: 22 }}
            >
              <EpisodeGrade grade={episodeGrade} />
            </motion.div>
          )}
        </AnimatePresence>

        <main className="layout-grid">
          <motion.section className="card config-card" custom={0} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head">
              <span className="card__icon">⚙</span>
              <h2>Connection</h2>
            </div>
            <label>
              Backend URL
              <input
                value={apiBase}
                onChange={(e) => updateSettings({ apiBase: e.target.value })}
                onBlur={() => {
                  probeHealth();
                  loadPolicies();
                }}
                placeholder={DEFAULT_API_BASE || 'https://your-space.hf.space'}
              />
            </label>
            <label>
              Task difficulty
              <select value={task} onChange={(e) => updateSettings({ task: e.target.value })}>
                {TASKS.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Data source
              <select value={source} onChange={(e) => updateSettings({ source: e.target.value })}>
                <option value="synthetic">Synthetic simulator</option>
                <option value="kuairand">KuaiRand replay (real logs)</option>
              </select>
            </label>
            <div className="button-row">
              <button className="primary" onClick={() => handleReset(false)} disabled={loading || autoRunning}>
                Reset environment
              </button>
              <button className="secondary" onClick={() => handleReset(true)} disabled={loading || autoRunning}>
                New session
              </button>
              <button
                className="secondary"
                type="button"
                onClick={() => updateSettings({ apiBase: resolveApiBase() })}
                title="Point API at this host (HF Space or local)"
              >
                Use this host
              </button>
            </div>
            <p className="session-hint">Session {sessionId.slice(0, 8)}…</p>
            <AnimatePresence>
              {error && (
                <motion.p className="alert" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  {error}
                </motion.p>
              )}
            </AnimatePresence>
          </motion.section>

          <motion.section className="card policy-card" custom={1} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head">
              <span className="card__icon">⚡</span>
              <h2>Policy comparison</h2>
            </div>
            <p className="policy-desc">
              Run automated policies on the <em>same</em> session as manual steps. Compare outcomes in the action log and episode grade.
            </p>
            <div className="policy-columns">
              <div className="policy-block">
                <h3>Heuristic</h3>
                <p className="policy-meta">Ethical rules · shared heuristic policy</p>
                <div className="button-row">
                  <button className="primary" onClick={handleHeuristicStep} disabled={actionsDisabled}>
                    Auto step
                  </button>
                  <button className="secondary" onClick={handleRunHeuristicEpisode} disabled={actionsDisabled}>
                    Run episode
                  </button>
                </div>
              </div>
              <div className="policy-block">
                <h3>PPO</h3>
                <p className="policy-meta">
                  {policies.ppo ? `Checkpoint available${policies.ppo_model ? ` (${policies.ppo_model})` : ''}` : 'No checkpoint — run scripts/run_kuairand_ppo.py'}
                </p>
                <div className="button-row">
                  <button className="secondary" onClick={handlePpoStep} disabled={actionsDisabled || !policies.ppo}>
                    PPO step
                  </button>
                </div>
              </div>
            </div>
            {causal && (
              <p className="policy-meta">Causal belief controller (calibrated): eng {causal.genuine_engagement_mean.toFixed(2)} · trust {causal.trust_final_mean.toFixed(2)} · habit {causal.habit_final_mean.toFixed(2)} · shield {(causal.shield_rate * 100).toFixed(0)}%</p>
            )}
            {mosaic && (
              <div className="policy-block">
                <h3>MOSAIC (amplification shield)</h3>
                <p className="policy-meta">Actual results · B2 · engagement / trust / shield rate</p>
                <p className="policy-meta">
                  {Object.entries(mosaic).filter(([k]) => k.startsWith('mosaic') || k === 'heuristic').map(([k, v]) =>
                    `${k}: ${v.genuine_engagement_mean.toFixed(2)}/${v.trust_final_mean.toFixed(2)}${v.shield_rate != null ? `/${(v.shield_rate * 100).toFixed(0)}%` : ''}`).join(' · ')}
                </p>
              </div>
            )}
            {lastPolicyAction && (
              <p className="last-policy">
                Last auto: <strong>{lastPolicyAction.policy}</strong> → {lastPolicyAction.action_type}
                {lastPolicyAction.content_id && ` · ${lastPolicyAction.content_id}`}
                {lastPolicyAction.reasoning && (
                  <span className="policy-reason"> ({lastPolicyAction.reasoning})</span>
                )}
              </p>
            )}
          </motion.section>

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
                      <button type="button" className="secondary rec-spotlight__btn" onClick={() => { setSelectedContent(recs[0].content_id); document.querySelector(`[data-content-id="${recs[0].content_id}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }); }}>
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
                        <tr key={`${r.step}-${i}`} className={i === 0 ? 'research-row--best' : undefined} onClick={() => r.content_id && setSelectedContent(r.content_id)} style={r.content_id ? { cursor: 'pointer' } : undefined}>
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

          <motion.section className="card observation-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head">
              <span className="card__icon">◉</span>
              <h2>Observation</h2>
              {observation && (
                <button className="link-btn" onClick={syncObservation} disabled={loading} type="button">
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

          <motion.section className="card action-card" custom={3} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head">
              <span className="card__icon">▶</span>
              <h2>Manual actions</h2>
            </div>
            <label>
              Content to recommend
              <select
                value={currentContent}
                onChange={(e) => setSelectedContent(e.target.value)}
                disabled={!contentOptions.length || actionsDisabled}
              >
                {contentOptions.map((contentId) => (
                  <option key={contentId} value={contentId}>
                    {contentId}
                  </option>
                ))}
              </select>
            </label>
            <div className="button-grid">
              {ACTIONS.map((item) => (
                <button
                  key={item.type}
                  onClick={() => handleManualStep(item.type)}
                  disabled={actionsDisabled}
                  className={item.type === 'recommend' ? 'primary' : 'secondary'}
                >
                  {item.icon} {item.label}
                </button>
              ))}
            </div>
            <div className="status-panel">
              <p>
                <strong>Reward</strong>
                <motion.span key={`${statusInfo.reward}-${observation?.step_count}`}
                  className={`value ${rewardClass}`}
                  initial={{ scale: 1.3, opacity: 0.4 }} animate={{ scale: 1, opacity: 1 }}
                  transition={{ type: 'spring', stiffness: 260, damping: 16 }}>
                  {statusInfo.reward != null ? statusInfo.reward.toFixed(4) : '—'}
                </motion.span>
              </p>
              <p>
                <strong>Done</strong>
                <span className="value">{String(statusInfo.done)}</span>
              </p>
              <div className="spark-block">
                <span className="spark-block__label">Reward per step (this episode)</span>
                <Sparkline values={[...history].reverse().map((h) => h.reward).filter((v) => v != null)} />
              </div>
            </div>
          </motion.section>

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
                    className={`content-card-item${currentContent === item.content_id ? ' content-card-item--selected' : ''}${recs[0]?.content_id === item.content_id ? ' content-card-item--picked' : ''}`}
                    onClick={() => setSelectedContent(item.content_id)}
                    onKeyDown={(e) => e.key === 'Enter' && setSelectedContent(item.content_id)}
                    role="button"
                    tabIndex={0}
                    whileHover={{ y: -3 }}
                  >
                    <div className="content-badge">{item.content_id.toUpperCase()}{recs[0]?.content_id === item.content_id && <span className="picked-badge">← {recs[0].policy} picked this</span>}</div>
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
        </main>
      </div>
    </>
    </MotionConfig>
  );
}

