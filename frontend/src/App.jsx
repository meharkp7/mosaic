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
} from './api.js';
import { EpisodeGrade } from './EpisodeGrade.jsx';
import { resolveApiBase } from './config.js';
import {
  getOrCreateSessionId,
  setSessionId,
  usePersistedSettings,
} from './usePersistedSettings.js';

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

function App() {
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
    if (payload.policy_action) {
      setLastPolicyAction({ policy: payload.policy, ...payload.policy_action });
      if (payload.policy_action.content_id) {
        setSelectedContent(payload.policy_action.content_id);
      }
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
        <div className="ambient__orb ambient__orb--violet" />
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
          className="hero"
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
        >
          <div className="hero__brand">
            <p className="eyebrow">Equilibria · Attention Economy</p>
            <h1>Policy playground</h1>
            <p className="subtitle">
              Compare manual control, ethical heuristics, and trained PPO on the same live session.
            </p>
          </div>
          <div className="hero__status">
            <div className={`status-chip status-chip--live status-chip--${connection}`}>
              <span>
                <span className="status-dot" />
                API
              </span>
              <strong>{connectionLabel}</strong>
            </div>
            <div className="status-chip">
              <span>Session</span>
              <strong>{observation ? 'Active' : 'Idle'}</strong>
            </div>
            <div className="status-chip">
              <span>Task</span>
              <strong>{observation?.task_id ?? task}</strong>
            </div>
            <div className="status-chip">
              <span>Step</span>
              <strong>{observation ? <AnimatedNumber value={observation.step_count} decimals={0} /> : '—'}</strong>
            </div>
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

          {kuairand?.ppo?.results && (
            <motion.section className="card" custom={2} variants={cardVariants} initial="hidden" whileInView="visible" viewport={{ once: true, margin: '-60px' }}>
              <div className="card__head">
                <span className="card__icon">◈</span>
                <h2>Synthetic vs real (KuaiRand) — the one-minute story</h2>
              </div>
              <p className="policy-meta">
                Same policies, two worlds. Synthetic gives controlled ablations; KuaiRand replay gives real
                logged outcomes on eligible test users. Engagement is only half the score — read it with trust.
              </p>
              <div className="research-table-wrap">
                <table className="research-table">
                  <thead><tr><th>Track</th><th>Heuristic eng / trust</th><th>Learned (PPO) eng / trust</th><th>Read</th></tr></thead>
                  <tbody>
                    <tr>
                      <td>KuaiRand replay (real logs)</td>
                      <td>{kuairand.ppo.results.heuristic.genuine_engagement_mean.toFixed(2)} / {kuairand.ppo.results.heuristic.trust_final_mean.toFixed(2)}</td>
                      <td>{kuairand.ppo.results.ppo_replay.genuine_engagement_mean.toFixed(2)} / {kuairand.ppo.results.ppo_replay.trust_final_mean.toFixed(2)}</td>
                      <td>PPO wins engagement on real data, gives up trust</td>
                    </tr>
                    <tr>
                      <td>Synthetic benchmark (B1–B5)</td>
                      <td colSpan={2}>See scenario table below (validation-selected checkpoints)</td>
                      <td>No learned policy beats the heuristic there yet</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p className="policy-meta">Wellbeing latents have no real-data ground truth — the KuaiRand grounding analysis came back negative, and MOSAIC says so.</p>
            </motion.section>
          )}

          <motion.section className="card research-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head">
              <span className="card__icon">▦</span>
              <h2>Research dashboard — scenario &amp; policy comparison</h2>
              <button className="link-btn" type="button" onClick={loadMosaicAmplification} disabled={researchLoading}>
                {researchLoading ? 'Refreshing…' : 'Refresh'}
              </button>
            </div>
            <p className="policy-meta">Realised test-seed results from <code>/mosaic/research-summary</code> (best = selected on validation). Oracle rows are privileged diagnostics. Every value below comes from that endpoint.</p>
            {researchError && <p className="alert">Research summary unavailable: {researchError}</p>}
            {scenarios.length > 0 && (
              <div className="button-row" role="group" aria-label="Scenario">
                {scenarios.map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    className={`secondary scenario-chip${sc === effectiveSc ? ' scenario-chip--active' : ''}`}
                    aria-pressed={sc === effectiveSc}
                    onClick={() => setResearchSc(sc)}
                  >
                    {sc}
                    {sc === effectiveSc && <motion.span layoutId="scenario-indicator" className="chip-indicator" />}
                  </button>
                ))}
              </div>
            )}
            {Object.keys(scenarioPolicies).length > 0 ? (
              <>
                <div className="research-table-wrap">
                  <table className="research-table">
                    <thead>
                      <tr>
                        <th>Policy</th><th>Engagement</th><th>Trust</th><th>Fatigue</th><th>Habit</th>
                        <th>Worst-group</th><th>Viol. (max)</th>{pairedForScenario && <th>Δ eng. vs causal</th>}<th>Steps</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(scenarioPolicies).map(([name, x]) => (
                        <tr key={name} className={isNum(x?.genuine_engagement_mean) && x.genuine_engagement_mean === bestEngagement ? 'research-row--best' : undefined}>
                          <td>{name}{isNum(x?.genuine_engagement_mean) && x.genuine_engagement_mean === bestEngagement && <span className="research-best-pill">best</span>}</td>
                          <td>{fmt(x?.genuine_engagement_mean)}</td>
                          <td>{fmt(x?.trust_final_mean)}</td>
                          <td>{fmt(x?.fatigue_final ?? x?.fatigue_final_mean)}</td>
                          <td>{fmt(x?.habit_final ?? x?.habit_final_mean)}</td>
                          <td>{fmt(x?.worst_group_engagement)}</td>
                          <td>{fmt(maxViolation(x))}</td>
                          {pairedForScenario && <td>{fmt(pairedForScenario[name]?.eng_diff_mean)}</td>}
                          <td>{fmt(x?.steps_mean, 1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {budgets && Object.keys(budgets).length > 0 && (
                  <p className="policy-meta">
                    Frozen episodic budgets (validation-calibrated): {Object.entries(budgets).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ')}
                  </p>
                )}
                {pairedForScenario?.existing_causal && (
                  <p className="policy-meta">Δ engagement is the paired difference against the existing causal controller on the same seeds, as reported by the endpoint.</p>
                )}
              </>
            ) : (
              <p className="placeholder">{researchLoading ? 'Loading unified results…' : 'Unified results not available yet. Run the unified experiment or check that the research summary endpoint is reachable, then refresh.'}</p>
            )}
          </motion.section>

          <motion.section className="card research-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head"><span className="card__icon">◎</span><h2>Preference identifiability</h2></div>
            <p className="policy-meta">Horizon MAE shows how preference error evolves with more observations; coverage is the calibration check (reported credible-interval coverage at each horizon). Lower MAE is better.</p>
            {horizonTableRows.length > 0 ? (
              <div className="research-table-wrap">
                <table className="research-table">
                  <thead>
                    <tr>
                      <th>Series</th>
                      {horizons.map((h) => <th key={`mae-${h}`}>MAE@{h}</th>)}
                      {horizons.map((h) => <th key={`cov-${h}`}>Cov@{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {horizonTableRows.map((row) => (
                      <tr key={row.key}>
                        <td>{row.key}</td>
                        {horizons.map((h) => <td key={`mae-${row.key}-${h}`}>{fmt(row.cells[h]?.mae, 3)}</td>)}
                        {horizons.map((h) => <td key={`cov-${row.key}-${h}`}>{fmt(row.cells[h]?.coverage, 2)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="placeholder">No horizon MAE data in this summary yet. Identifiability results will appear here when the endpoint includes them.</p>
            )}
            {topicRow && (
              <p className="policy-meta">
                Per-topic MAE ({topicRow.key}): {Array.isArray(topicRow.per_topic_mae) ? topicRow.per_topic_mae.map((v) => fmt(v, 3)).join(' · ') : '—'}
                {isNum(topicRow.dominant_topic_accuracy) && <> · dominant-topic accuracy {fmt(topicRow.dominant_topic_accuracy)}</>}
                {isNum(topicRow.exposure_error_spearman) && <> · exposure–error ρ {fmt(topicRow.exposure_error_spearman, 3)}</>}
              </p>
            )}
            <h3 className="research-subhead">Belief quality &amp; calibration{effectiveSc ? ` — ${effectiveSc}` : ''}</h3>
            {beliefToShow.length > 0 ? (
              <div className="research-table-wrap">
                <table className="research-table">
                  <thead><tr><th>Belief series</th><th>Pref. error</th><th>Fatigue error</th><th>Coverage</th><th>ESS</th><th>Pred. log-lik</th></tr></thead>
                  <tbody>
                    {beliefToShow.map((row) => (
                      <tr key={row.key}>
                        <td>{row.key}</td><td>{fmt(row.pref, 3)}</td><td>{fmt(row.fatigue, 3)}</td>
                        <td>{fmt(row.coverage)}</td><td>{fmt(row.ess, 1)}</td><td>{fmt(row.loglik, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="placeholder">No belief-quality data in this summary yet. Preference error, ESS and coverage will appear here when the endpoint includes belief results.</p>
            )}
          </motion.section>

          <motion.section className="card research-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head"><span className="card__icon">↗</span><h2>Long sessions — induced shift &amp; intrinsic recovery</h2></div>
            <p className="policy-meta">Induced shift is how far true preferences moved under the policy; intrinsic-recovery error is the remaining error against the original (pre-shift) preferences — lower means the tracker recovered the intrinsic preference rather than chasing the induced one.</p>
            {longKeys.length > 0 && (
              <div className="button-row" role="group" aria-label="Long-session series">
                {longKeys.map((key) => (
                  <button
                    key={key}
                    type="button"
                    className={`secondary scenario-chip${key === effectiveLong ? ' scenario-chip--active' : ''}`}
                    aria-pressed={key === effectiveLong}
                    onClick={() => setResearchLong(key)}
                  >
                    {key}
                  </button>
                ))}
              </div>
            )}
            {longRows.length > 0 ? (
              <>
                <div className="research-table-wrap">
                  <table className="research-table">
                    <thead>
                      <tr><th>Checkpoint</th><th>Induced shift (true)</th><th>Intrinsic err — tracking</th><th>Intrinsic err — debiased</th><th>Current-pref err</th><th>Fatigue</th><th>Trust</th></tr>
                    </thead>
                    <tbody>
                      {longRows.map((row) => (
                        <tr key={row.step}>
                          <td>{row.step}</td><td>{fmt(row.induced_true, 3)}</td><td>{fmt(row.err_intrinsic_tracking, 3)}</td>
                          <td>{fmt(row.err_intrinsic_debiased, 3)}</td><td>{fmt(row.err_current_tracking, 3)}</td>
                          <td>{fmt(row.fatigue)}</td><td>{fmt(row.trust)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {longFinal && (
                  <p className="policy-meta">
                    At step {longFinal.step}: induced shift {fmt(longFinal.induced_true, 3)} · intrinsic error (tracking) {fmt(longFinal.err_intrinsic_tracking, 3)} · intrinsic error (debiased) {fmt(longFinal.err_intrinsic_debiased, 3)}
                    {isNum(researchData.longSessions?.[effectiveLong]?.median_final_step) && <> · median final step {fmt(researchData.longSessions[effectiveLong].median_final_step, 1)}</>}
                  </p>
                )}
              </>
            ) : (
              <p className="placeholder">No long-session data in this summary yet. Induced shift and intrinsic-recovery error will appear here when the endpoint includes long-session results.</p>
            )}
          </motion.section>

          <motion.section className="card research-card" custom={2} variants={cardVariants} initial="hidden" animate="visible">
            <div className="card__head"><span className="card__icon">⬡</span><h2>Causal identification &amp; Phase-10 diagnostics</h2></div>
            {causalFactorial || causalPart2 ? (
              <>
                {causalFactorial && (
                  <p className="policy-meta">
                    Matched induced shift — no drift {fmt(causalFactorial['nodrift|induced_shift_matched'], 3)} · drift {fmt(causalFactorial['drift|induced_shift_matched'], 3)} · drift under pause {fmt(causalFactorial.drift_shift_pause_matched, 3)}
                  </p>
                )}
                {causalPart2 && Object.keys(causalPart2).length > 0 && (
                  <div className="research-table-wrap">
                    <table className="research-table">
                      <thead><tr><th>Condition</th><th>Err vs intrinsic</th><th>Err vs current</th><th>Engagement</th></tr></thead>
                      <tbody>
                        {Object.entries(causalPart2).slice(0, 8).map(([name, x]) => (
                          <tr key={name}><td>{name}</td><td>{fmt(x?.err_vs_intrinsic_pref0, 3)}</td><td>{fmt(x?.err_vs_current_pref, 3)}</td><td>{fmt(x?.engagement)}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : (
              <p className="placeholder">No causal-identification data in this summary yet.</p>
            )}
            <h3 className="research-subhead">RL policy operating points (5 seeds, test)</h3>
            {policyRowsForScenario.length > 0 ? (
              <>
                <p className="policy-meta">Best = validation-selected checkpoint; final = last training checkpoint (always reported). Collapse = final-checkpoint collapse rate. From frozen benchmark artefacts via <code>/mosaic/research-summary</code>.</p>
                <div className="research-table-wrap">
                  <table className="research-table">
                    <thead><tr><th>Configuration</th><th>Best eng</th><th>Final eng</th><th>Trust</th><th>Collapse</th></tr></thead>
                    <tbody>
                      {policyRowsForScenario.map((row) => (
                        <tr key={`${row.scenario}-${row.config}`}>
                          <td>{row.config}</td><td>{fmt(row.best_eng)} ± {fmt(row.best_eng_std)}</td>
                          <td>{row.final_eng == null ? '—' : fmt(row.final_eng)}</td><td>{fmt(row.trust)}</td><td>{fmt(row.collapse_rate)}</td>
                        </tr>
                      ))}
                      {policyHeuristic && (
                        <tr><td>Heuristic (privileged comparator)</td><td>{fmt(policyHeuristic.eng)}</td><td>—</td><td>{fmt(policyHeuristic.trust)}</td><td>—</td></tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <p className="placeholder">No RL operating-point data for {effectiveSc ?? 'this scenario'} yet.</p>
            )}
            <h3 className="research-subhead">Phase-10 trade-off verdict</h3>
            {researchData.phase10 ? (
              <>
                <div className="button-row">
                  {['T1_frontier', 'T2_association', 'T3_heterogeneity', 'T4_shift'].map((key) => {
                    const verdict = researchData.phase10?.[key];
                    if (!isPlainMap(verdict) || typeof verdict.pass !== 'boolean') return null;
                    return (
                      <span key={key} className={`verdict-chip${verdict.pass ? ' verdict-chip--pass' : ' verdict-chip--fail'}`}>
                        {key} {verdict.pass ? 'pass' : 'check'}
                      </span>
                    );
                  })}
                  {isPlainMap(researchData.phase10?.collapse_rate_final_by_mode) &&
                    Object.entries(researchData.phase10.collapse_rate_final_by_mode).map(([mode, rate]) => (
                      <span key={mode} className="verdict-chip">collapse {mode} {fmt(rate)}</span>
                    ))}
                </div>
                {phaseHeadlineForScenario.length > 0 ? (
                  <div className="research-table-wrap">
                    <table className="research-table">
                      <thead><tr><th>Policy</th><th>Engagement</th><th>Trust</th><th>Viol.</th><th>Worst-group</th></tr></thead>
                      <tbody>
                        {phaseHeadlineForScenario.slice(0, 8).map((row) => (
                          <tr key={`${row.scenario}-${row.policy}`}><td>{row.policy ?? '—'}</td><td>{fmt(row.eng)}</td><td>{fmt(row.trust)}</td><td>{fmt(row.viol)}</td><td>{fmt(row.worst)}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="policy-meta">No Phase-10 headline rows for {effectiveSc ?? 'the selected scenario'} in this summary.</p>
                )}
              </>
            ) : (
              <p className="placeholder">No Phase-10 data in this summary yet.</p>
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
                    className={`content-card-item${currentContent === item.content_id ? ' content-card-item--selected' : ''}`}
                    onClick={() => setSelectedContent(item.content_id)}
                    onKeyDown={(e) => e.key === 'Enter' && setSelectedContent(item.content_id)}
                    role="button"
                    tabIndex={0}
                    whileHover={{ y: -3 }}
                  >
                    <div className="content-badge">{item.content_id}</div>
                    <p>
                      <strong>Topic</strong>
                      {Object.keys(item.topic_relevance).join(', ')}
                    </p>
                    <div className="content-scores">
                      <span className="score-pill score-pill--manip">
                        manip {item.manipulation_score.toFixed(2)}
                      </span>
                      <span className="score-pill score-pill--addict">
                        addict {item.addictiveness.toFixed(2)}
                      </span>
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

export default App;
