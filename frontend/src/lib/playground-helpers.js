import { ApiError } from '../api.js';

export const TASKS = ['easy', 'medium', 'hard'];

export const ACTIONS = [
  { label: 'Recommend', type: 'recommend', icon: '◆' },
  { label: 'Pause Session', type: 'pause_session', icon: '‖' },
  { label: 'Diversify Feed', type: 'diversify_feed', icon: '◎' },
  { label: 'Explore New Topic', type: 'explore_new_topic', icon: '↗' },
];

export const METRICS = [
  { key: 'visible_trust', label: 'Trust', barClass: 'metric-bar__fill--trust' },
  { key: 'visible_satisfaction', label: 'Satisfaction', barClass: 'metric-bar__fill--satisfaction' },
  { key: 'visible_fatigue', label: 'Fatigue', barClass: 'metric-bar__fill--fatigue' },
  { key: 'visible_boredom', label: 'Boredom', barClass: 'metric-bar__fill--boredom' },
];

export function formatApiError(err) {
  if (err instanceof ApiError) {
    return err.code ? `[${err.code}] ${err.message}` : err.message;
  }
  return err?.message || 'Unknown error';
}

export function policyHistoryLabel(payload) {
  const pa = payload.policy_action;
  if (!pa) return payload.policy || 'step';
  const base = pa.action_type || 'action';
  return pa.content_id ? `${base} · ${pa.content_id}` : base;
}
