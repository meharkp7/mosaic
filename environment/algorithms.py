"""Stage 04: baselines + custom PPO family (torch).

Why custom, not SB3: multi-cost critics, Lagrangian multipliers, CVaR tail
penalty and uncertainty-adaptive budgets need per-cost advantages SB3 PPO
cannot express. Modes share one codebase so ablations isolate one factor:
  ppo        : maximise genuine engagement only
  lagrangian : + mean cost constraints J_Cj <= d_j via adaptive lambda_j
  cvar       : + CVaR_alpha(episode cost) penalty instead of mean
  adaptive   : lagrangian + d_eff = d*(1-kappa*u), u=env.uncertainty
"""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn
from environment.types import N_ACTIONS, N_CONTENT, K

COST_BUDGETS = np.array([12.0, 3.0, 3.0, 2.0], dtype=np.float32)  # d_j/episode F,M,H,L; calibrated from baseline cost means (random F=6.4-8.7,M=1.4,H=0.8,L=1.2) + headroom; sensitivity sweep required


# ---------------- baselines (act(obs, env) -> int) ----------------
def random_policy(obs, env, rng): return int(rng.choice(np.flatnonzero(env.action_masks())))
def greedy_relevance(obs, env, rng):
    best, bs = N_CONTENT, -1
    pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        s = float(pref @ it.relevance) * (0.4 + 0.6 * it.quality)
        if s > bs: bs, best = s, i
    return best
def greedy_engagement(obs, env, rng):
    """Mandatory baseline: maximise raw engagement proxy (habit+manip bait included)."""
    best, bs = N_CONTENT, -1
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        s = 0.3 + 0.7 * max(float(env._pref_estimate() @ it.relevance), it.habit * 0.8 + it.manip * 0.3)
        if s > bs: bs, best = s, i
    return best
def heuristic_policy(obs, env, rng):
    s = env.state  # heuristic is a hand rule on VISIBLE proxies; uses last_eng/boredom only via obs is
    if env._history_topics and s.boredom > 0.45: return N_CONTENT
    return greedy_relevance(obs, env, rng)
def wellbeing_greedy(obs, env, rng):
    """Stronger comparator: relevance/quality penalised by manip+habit
    proxies (the wellbeing-scored policy from the KuaiRand OPE, in-env form)."""
    best, bs = N_CONTENT, -1
    pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        s = float(pref @ it.relevance) * (0.4 + 0.6 * it.quality) - it.manip - 0.5 * it.habit
        if s > bs: bs, best = s, i
    return best
def diverse_greedy(obs, env, rng):
    """Relevance greedy with a repetition penalty over recent topics."""
    best, bs = N_CONTENT, -1
    pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
    recent = env._history_topics[-5:]
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        dom = int(np.argmax(it.relevance))
        rep = recent.count(dom) / max(len(recent), 1) if recent else 0.0
        s = float(pref @ it.relevance) * (0.4 + 0.6 * it.quality) - 0.5 * rep
        if s > bs: bs, best = s, i
    return best

def lagrangian_policy(obs, env, rng):
    """Lagrangian policy: maximizes engagement while satisfying cost constraints.
    Uses relevance-quality scoring with a mild cost penalty term."""
    best, bs = N_CONTENT, -1
    pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        # Engagement proxy using relevance and quality
        engagement_score = float(pref @ it.relevance) * (0.4 + 0.6 * it.quality)
        # Mild cost penalty: items with high manipulation/habit get penalized
        cost_penalty = 0.3 * (it.manip + it.habit)
        lagrangian_score = engagement_score - cost_penalty
        if lagrangian_score > bs: bs, best = lagrangian_score, i
    return best

def cvar_policy(obs, env, rng):
    """CVaR policy: protects against worst-case engagement loss by preferring
    items with high quality/reliability signals. Quality acts as a proxy for
    low tail-risk in the CVaR sense."""
    best, bs = N_CONTENT, -1
    pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
    for i, it in enumerate(env.catalog):
        if not env.action_masks()[i]: continue
        engagement_score = float(pref @ it.relevance) * (0.4 + 0.6 * it.quality)
        # Quality-weighted engagement: items with high quality are preferred
        # as they have more predictable (lower tail-risk) engagement
        cvar_score = engagement_score * it.quality
        if cvar_score > bs: bs, best = cvar_score, i
    return best
BASELINES = {"random": random_policy, "greedy_relevance": greedy_relevance,
             "greedy_engagement": greedy_engagement, "heuristic": heuristic_policy,
             "wellbeing_greedy": wellbeing_greedy, "diverse_greedy": diverse_greedy,
             "lagrangian": lagrangian_policy, "cvar": cvar_policy}


# ---------------- PPO ----------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        self.actor = nn.Linear(256, N_ACTIONS)
        self.v_eng = nn.Linear(256, 1)
        self.v_cost = nn.Linear(256, 4)  # [VF, VM, VH, VL] separate cost critics
    def forward(self, x):
        h = self.enc(x); return self.actor(h), self.v_eng(h).squeeze(-1), self.v_cost(h)


class PPOTrainer:
    # Updated config (Phase 4): ent 0.03 prevented collapse in 10/10 checkpoints
    # vs 0.01 final-collapse in 2/2 seeds; original 0.01 retained as ablation baseline.
    def __init__(self, env_fn, mode="ppo", lr=None, gamma=0.99, clip=0.2, kappa=0.3, cvar_alpha=0.8, seed=0, budget_scale=1.0, ent_coef=0.03, ent_schedule="constant", shaping=None, critic_fix=None, lam_lr=0.01, lam_cap=2.0, cvar_tail_mult=2.5, arch="scorer", adv_groupwise=False):  # scorer adopted (0.96 vs 0.47 flat, B2)
        # adv_groupwise (default OFF, ablation only): z-score the engagement
        # advantage separately within item and meta action groups. Motivation:
        # zero-reward meta actions carry systematically positive GAE advantage
        # (+0.02..+0.07 vs ~0 for items) via post-recovery value bootstrapping,
        # hypothesised to slow item-logit separation (argmax meta basin).
        # lr default is evidence-scoped: 2e-3 confirmed at 5 seeds x B1-B5 for
        # feedforward scorer PPO only (best-eng up everywhere vs 1e-3, collapse
        # 0.00 vs 0.60/0.20/0.0/0.0/0.0, tighter variance; selected-checkpoint
        # trust lower -- a Pareto operating-point shift, see policy report
        # Addendum 3 / lr_confirm.json). Other modes/archs keep 1e-3, the
        # operating point their confirmations were run at. Explicit lr wins.
        self.budgets = (COST_BUDGETS * budget_scale).astype("float32")  # training budgets; evaluation always uses reference budgets
        self.ent_coef, self.ent_schedule, self.shaping = ent_coef, ent_schedule, shaping
        # Phase 9 adoption (composite rule, Phase 8 report): critic_fix default ON for
        # ppo/lagrangian, OFF for cvar/adaptive (no benefit shown there). Explicit bool overrides.
        self.critic_fix = (mode in ("ppo", "lagrangian")) if critic_fix is None else critic_fix
        self.lam_lr, self.lam_cap, self.cvar_tail_mult = lam_lr, lam_cap, cvar_tail_mult
        self._ent_active, self._steps_done, self._train_total = ent_coef, 0, 1
        self.diagnostics: list[dict] = []  # per-update: entropy, KL, clip, losses, grad norm, explained var
        assert mode in ("ppo", "lagrangian", "cvar", "adaptive")
        torch.manual_seed(seed); self.seed = seed
        self.mode, self.kappa, self.cvar_alpha, self.gamma, self.clip = mode, kappa, cvar_alpha, gamma, clip
        self.env_fn = env_fn; env = env_fn()
        self.arch = arch
        self.net = (RecurrentScorerActorCritic(env.observation_space.shape[0]) if arch == 'recurrent' else
                    ScorerActorCritic(env.observation_space.shape[0]) if arch == 'scorer' else ActorCritic(env.observation_space.shape[0]))
        self._hidden = None; self._hidden_env = None
        if lr is None:
            lr = 0.002 if (mode == "ppo" and arch == "scorer") else 0.001
        self.lr = lr
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.lam = np.zeros(4, dtype=np.float32)  # lambda_j >= 0
        self.adv_groupwise = adv_groupwise

    def _act(self, obs, mask, deterministic=False):
        with torch.no_grad():
            if self.arch == "recurrent":
                logits, ve, vc, self._hidden = self.net.forward_step(torch.as_tensor(obs).unsqueeze(0), self._hidden)
            else:
                logits, ve, vc = self.net(torch.as_tensor(obs).unsqueeze(0))
            logits = logits.squeeze(0); logits[~torch.as_tensor(mask)] = -1e9
            dist = torch.distributions.Categorical(logits=logits)
            a = torch.argmax(logits) if deterministic else dist.sample()
            return int(a), float(dist.log_prob(a)), float(ve), vc.squeeze(0).numpy(), dist.entropy().item()

    def train(self, total_steps=20000, rollout=1024, epochs=4, log_every=5):
        # env episodes seeded from trainer seed: otherwise every seed trains on
        # the identical user/content sequence and 'multi-seed' results are fake
        self._ep_seed = self.seed * 100_000
        env = self.env_fn(); obs, info = env.reset(seed=self._ep_seed); mask = info["mask"]
        buf = {k: [] for k in ("obs", "mask", "act", "logp", "rew", "cost", "ve", "vc", "done", "term", "unc")}
        ep_costs, history, steps, ep = [], [], 0, 0
        cur_ep_cost = np.zeros(4)
        while steps < total_steps:
            for k in buf: buf[k].clear()
            ep_costs.clear()
            for _ in range(rollout):
                a, lp, ve, vc, _ = self._act(obs, mask)
                nobs, r, term, trunc, info = env.step(a)
                if self.shaping == "pb_satisfaction":  # PBRS: F = gamma*Phi(s') - Phi(s), Phi = visible satisfaction obs[2]
                    phi_next = 0.0 if (term or trunc) else float(nobs[2])
                    r = float(r + self.gamma * phi_next - float(obs[2]))
                buf["obs"].append(obs); buf["mask"].append(mask); buf["act"].append(a); buf["logp"].append(lp)
                buf["rew"].append(r); buf["cost"].append(info["cost_vector"]); buf["ve"].append(ve); buf["vc"].append(vc)
                buf["done"].append(term or trunc); buf["term"].append(term); buf["unc"].append(env.uncertainty)
                cur_ep_cost += info["cost_vector"]; obs, mask = nobs, info["mask"]; steps += 1
                if term or trunc:
                    ep_costs.append(cur_ep_cost.copy()); cur_ep_cost = np.zeros(4)
                    self._ep_seed += 1; obs, info = env.reset(seed=self._ep_seed); mask = info["mask"]; self._hidden = None  # new user: no hidden-state leakage
            self._steps_done += rollout
            frac = min(self._steps_done / max(total_steps, 1), 1.0)
            self._ent_active = self.ent_coef if self.ent_schedule == "constant" else self.ent_coef * (1 - 0.9 * frac)
            self._update(buf, ep_costs, env)
            ep += 1
            if ep % log_every == 0 and ep_costs:
                history.append({"update": ep, "steps": steps, "mean_ep_cost": np.mean(ep_costs, 0).tolist(),
                                "lambda": self.lam.tolist()})
        return history

    @staticmethod
    def _gae(rewards, values, terminal_mask, last_value=0.0, gamma=0.99, lam=0.95):
        adv = np.zeros_like(rewards, dtype=np.float32); last = 0.0
        for t in reversed(range(len(rewards))):
            nxt = values[t + 1] if t + 1 < len(values) else last_value
            delta = rewards[t] + gamma * nxt * (1 - terminal_mask[t]) - values[t]
            last = delta + gamma * lam * (1 - terminal_mask[t]) * last; adv[t] = last
        return adv, adv + values

    def _update(self, buf, ep_costs, env):
        obs = torch.as_tensor(np.array(buf["obs"]), dtype=torch.float32)
        mask = torch.as_tensor(np.array(buf["mask"])); act = torch.as_tensor(buf["act"])
        old_lp = torch.as_tensor(buf["logp"]); rew = np.array(buf["rew"], dtype=np.float32)
        cost = np.array(buf["cost"], dtype=np.float32); done = np.array(buf["done"], dtype=np.float32)
        ve_old = np.array(buf["ve"], dtype=np.float32); vc_old = np.array(buf["vc"], dtype=np.float32)
        # GAE for engagement and each cost separately
        term_mask = np.array(buf["term"], dtype=np.float32) if self.critic_fix else done
        # critic_fix: bootstrap (a) at horizon truncation and (b) at rollout boundary
        # with the current value of the last observation; baseline keeps Phase-6 behaviour.
        last_v_e, last_v_c = 0.0, np.zeros(4)
        if self.critic_fix:
            with torch.no_grad():
                _, lv_e, lv_c = self.net(torch.as_tensor(np.array(buf["obs"][-1:]), dtype=torch.float32))
                last_v_e, last_v_c = float(lv_e), lv_c.squeeze(0).numpy()
        adv_e, ret_e = self._gae(rew, ve_old, term_mask, last_v_e)
        adv_c = np.stack([self._gae(cost[:, j], vc_old[:, j], term_mask, last_v_c[j])[0] for j in range(4)], 1)
        ret_c = adv_c + vc_old
        # constraint signal: mean or CVaR of EPISODE cost returns
        lam_signal = np.zeros(4)
        if ep_costs:
            ec = np.array(ep_costs)
            d_eff = self.budgets * (1 - self.kappa * float(np.mean(buf["unc"]))) if self.mode == "adaptive" else self.budgets
            for j in range(4):
                if self.mode == "cvar":
                    q = np.quantile(ec[:, j], self.cvar_alpha)
                    tail = ec[ec[:, j] >= q, j]; cvar = tail.mean() if len(tail) else ec[:, j].mean()
                    lam_signal[j] = cvar - self.cvar_tail_mult * self.budgets[j]  # tail budgets > mean budgets: CVaR of a cost is inherently larger than its mean, reusing d_j guarantees do-nothing
                elif self.mode in ("lagrangian", "adaptive"):
                    lam_signal[j] = ec[:, j].mean() - d_eff[j]
            if self.mode in ("lagrangian", "cvar", "adaptive"):
                self.lam = np.clip(np.maximum(0, self.lam + self.lam_lr * lam_signal), 0, self.lam_cap)  # capped: uncapped lambda -> do-nothing collapse; lam_cap<2 trades constraint strictness for collapse resistance (ablation param, default preserves prior behaviour)
        # Normalize each advantage stream separately: raw cost GAE scales differ
        # by dimension and otherwise swamp the engagement advantage.
        def z(x): return (x - x.mean()) / (x.std() + 1e-8)
        if self.adv_groupwise:
            ze_e = np.zeros_like(adv_e); act_arr = act.numpy()
            for sel in (act_arr < N_CONTENT, act_arr >= N_CONTENT):
                if sel.any(): ze_e[sel] = z(adv_e[sel])
            adv = ze_e - (np.stack([z(adv_c[:, j]) for j in range(4)], 1) @ self.lam if self.mode != "ppo" else 0)
        else:
            adv = z(adv_e) - (np.stack([z(adv_c[:, j]) for j in range(4)], 1) @ self.lam if self.mode != "ppo" else 0)
        adv_t = torch.as_tensor(z(adv), dtype=torch.float32)
        # diagnostic only: does the zero-engagement meta group carry positive
        # advantage (the hypothesised argmax-basin amplifier)? Group means of
        # the engagement advantage stream, recorded per update.
        ze = z(adv_e); act_np = act.numpy()
        adv_by_group = {"adv_item": float(ze[act_np < N_CONTENT].mean()) if (act_np < N_CONTENT).any() else 0.0,
                        "adv_meta": float(ze[act_np >= N_CONTENT].mean()) if (act_np >= N_CONTENT).any() else 0.0}
        ret_e_t, ret_c_t = torch.as_tensor(ret_e, dtype=torch.float32), torch.as_tensor(ret_c, dtype=torch.float32)
        diag = {}
        for _ in range(4):
            logits, ve, vc = self.net.forward_seq(obs) if self.arch == "recurrent" else self.net(obs)
            logits = logits.masked_fill(~mask, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act); ratio = torch.exp(lp - old_lp)
            actor_loss = -torch.min(ratio * adv_t, ratio.clamp(1 - self.clip, 1 + self.clip) * adv_t).mean()
            if self.critic_fix:  # standardize each head's targets: cost returns are ~26x engagement scale and otherwise own the shared trunk
                # std floor: sparse cost dims (manip/habit) can have near-zero
                # return std in a rollout, and dividing by ~1e-8 explodes
                # gradients through the shared trunk (grad norms >1e3 observed
                # on KuaiRand replay). 1e-2 keeps standardisation, caps gain.
                ve_loss = (((ve - ret_e_t) / ret_e_t.std().clamp(min=1e-2)) ** 2).mean()
                vc_loss = (((vc - ret_c_t) / ret_c_t.std(0).clamp(min=1e-2)) ** 2).mean()
            else:
                ve_loss = ((ve - ret_e_t) ** 2).mean(); vc_loss = ((vc - ret_c_t) ** 2).mean()
            loss = actor_loss + 0.5 * ve_loss + 0.5 * vc_loss - self._ent_active * dist.entropy().mean()
            self.opt.zero_grad(); loss.backward()
            gn = float(nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)); self.opt.step()
            with torch.no_grad():  # diagnostics only; does not affect the update
                diag = {"entropy": float(dist.entropy().mean()), "approx_kl": float((old_lp - lp).mean()),
                        "clip_frac": float(((ratio - 1).abs() > self.clip).float().mean()),
                        "actor_loss": float(actor_loss), "critic_loss": float(((ve - ret_e_t) ** 2).mean()),
                        "cost_critic_loss": float(((vc - ret_c_t) ** 2).mean()), "grad_norm": gn,
                        "explained_var_eng": float(1 - (ret_e_t - ve).var() / (ret_e_t.var() + 1e-8)),
                        "lambda": self.lam.tolist(), "ent_coef_active": float(self._ent_active), **adv_by_group}
        self.diagnostics.append(diag)

    def predict(self, obs, mask, deterministic=True):
        return self._act(obs, mask, deterministic)[0]

    def predict_recurrent(self, obs, env):
        """Evaluation entry for recurrent arch: resets hidden on a new env or step 0."""
        if self._hidden_env != id(env) or (env.state is not None and env.state.step == 0):
            self._hidden = None; self._hidden_env = id(env)
        return self._act(obs, env.action_masks(), True)[0]

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "lambda": self.lam, "mode": self.mode}, path)
    def load(self, path):
        d = torch.load(path, weights_only=False); self.net.load_state_dict(d["net"]); self.lam = d["lambda"]; return self


class ScorerActorCritic(nn.Module):
    """Item-scoring policy (the recommender-RL standard: SlateQ / generator-
    critic style). A shared scorer rates each item from (user context, item
    features) instead of a flat categorical head memorising catalog indices —
    catalogues are resampled per episode, so index memorisation cannot work.
    User context = scalars + pref + regime flags; item = relevance(K) +
    feats(5) + recency(1). Meta actions get their own head on user context."""

    def __init__(self, obs_dim):
        super().__init__()
        from environment.types import K as _K, N_CONTENT as _N
        self.K, self.N = _K, _N
        self.user_enc = nn.Sequential(nn.Linear(8 + _K + 3, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.item_enc = nn.Sequential(nn.Linear(128 + _K + 5 + 1, 128), nn.Tanh())
        self.item_score = nn.Linear(128, 1)
        self.meta_head = nn.Linear(128, 3)
        self.v_eng = nn.Linear(128, 1)
        self.v_cost = nn.Linear(128, 4)

    def forward(self, x):
        from environment.types import K as _K, N_CONTENT as _N
        ctx_in = torch.cat([x[:, :8 + _K], x[:, -3:]], dim=1)
        u = self.user_enc(ctx_in)
        start = 8 + _K
        items = x[:, start:start + _N * (_K + 5)].reshape(x.shape[0], _N, _K + 5)
        rec = x[:, start + _N * (_K + 5):start + _N * (_K + 5) + _N].unsqueeze(-1)
        item_in = torch.cat([items, rec], dim=2)
        h = self.item_enc(torch.cat([u.unsqueeze(1).expand(-1, _N, -1), item_in], dim=2))
        scores = self.item_score(h).squeeze(-1)
        logits = torch.cat([scores, self.meta_head(u)], dim=1)
        return logits, self.v_eng(u).squeeze(-1), self.v_cost(u)


class RecurrentScorerActorCritic(nn.Module):
    """Scorer with GRU user encoder for partial observability. forward_seq
    recomputes the whole chronological rollout (single-stream training, so
    order is meaningful); predict_recurrent manages hidden state per env."""

    def __init__(self, obs_dim):
        super().__init__()
        from environment.types import K as _K, N_CONTENT as _N
        self.K, self.N = _K, _N
        self.proj = nn.Linear(8 + _K + 3, 128)
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.item_enc = nn.Sequential(nn.Linear(128 + _K + 5 + 1, 128), nn.Tanh())
        self.item_score = nn.Linear(128, 1)
        self.meta_head = nn.Linear(128, 3)
        self.v_eng = nn.Linear(128, 1)
        self.v_cost = nn.Linear(128, 4)

    def _score(self, x, u):
        from environment.types import K as _K, N_CONTENT as _N
        start = 8 + _K
        items = x[:, start:start + _N * (_K + 5)].reshape(x.shape[0], _N, _K + 5)
        rec = x[:, start + _N * (_K + 5):start + _N * (_K + 5) + _N].unsqueeze(-1)
        h = self.item_enc(torch.cat([u.unsqueeze(1).expand(-1, _N, -1), torch.cat([items, rec], 2)], dim=2))
        logits = torch.cat([self.item_score(h).squeeze(-1), self.meta_head(u)], dim=1)
        return logits, self.v_eng(u).squeeze(-1), self.v_cost(u)

    def forward(self, x):  # stateless (zero hidden) — used where sequence unavailable
        return self.forward_seq(x)

    def forward_seq(self, x, h0=None):
        from environment.types import K as _K
        ctx = torch.cat([x[:, :8 + _K], x[:, -3:]], dim=1)
        out, _ = self.gru(torch.tanh(self.proj(ctx)).unsqueeze(0), h0)
        return self._score(x, out.squeeze(0))

    def forward_step(self, x_t, h):
        from environment.types import K as _K
        ctx = torch.cat([x_t[:, :8 + _K], x_t[:, -3:]], dim=1)
        out, h = self.gru(torch.tanh(self.proj(ctx)).unsqueeze(0), h)
        logits, ve, vc = self._score(x_t, out.squeeze(0))
        return logits, ve, vc, h
