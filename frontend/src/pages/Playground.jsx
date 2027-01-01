import { useCallback, useEffect, useMemo, useState } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'framer-motion';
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
import {
  TASKS,
  ACTIONS,
  formatApiError,
  policyHistoryLabel,
} from '../lib/playground-helpers.js';
import { AnimatedNumber, cardVariants } from '../components/playground/MetricTile.jsx';
import { ObservationPanel } from '../components/playground/ObservationPanel.jsx';
import { FeedGrid } from '../components/playground/FeedGrid.jsx';
import { HistoryLog } from '../components/playground/HistoryLog.jsx';
import { RecCompare } from '../components/playground/RecCompare.jsx';

const DEFAULT_API_BASE = resolveApiBase();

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
  const [, setKuairand] = useState(null);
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
    try { const d = await fetchMosaicAmplification(apiBase); setMosaicAmp(d.results?.B2_heterogeneous || null); } catch { setMosaicAmp(null); }
    try { const c = await fetchCausalSummary(apiBase); setCausal(c.results?.B2_heterogeneous?.causal_calibrated || null); } catch { setCausal(null); }
    try { setKuairand(await fetchKuairandSummary(apiBase)); } catch { setKuairand(null); }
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

          <RecCompare recs={recs} onSelect={setSelectedContent} />

          <ObservationPanel observation={observation} loading={loading} onRefresh={syncObservation} />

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

          <FeedGrid observation={observation} currentContent={currentContent} latestPick={recs[0]} onSelect={setSelectedContent} />

          <HistoryLog history={history} />
        </main>
      </div>
    </>
    </MotionConfig>
  );
}
