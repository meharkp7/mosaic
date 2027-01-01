import { motion } from 'framer-motion';
import { ArrowRight, Server, Cpu, Database, Shield, Code2, Heart } from 'lucide-react';

const fadeUp = { hidden: { opacity: 0, y: 22 }, visible: (i = 0) => ({ opacity: 1, y: 0, transition: { delay: i * 0.06, duration: 0.55, ease: [0.22, 1, 0.36, 1] } }) };

const ENDPOINTS = [
  { m: 'POST', p: '/reset', d: 'Start a session (task, source, seed). Returns the first observation.' },
  { m: 'POST', p: '/step', d: 'Manual action — recommend, pause, diversify or explore.' },
  { m: 'POST', p: '/step/heuristic', d: 'Ethical rule-based policy step on the same session.' },
  { m: 'POST', p: '/step/ppo', d: 'Trained PPO step. 404 PPO_NOT_FOUND when no checkpoint exists.' },
  { m: 'GET', p: '/observation · /state', d: 'Current observation / full internal state without stepping.' },
  { m: 'GET', p: '/mosaic/research-summary', d: 'Unified results, belief, identifiability, Phase-10 and policy benchmarks.' },
  { m: 'GET', p: '/mosaic/kuairand-summary', d: 'KuaiRand replay, PPO, OPE and wellbeing grounding results.' },
  { m: 'GET', p: '/health · /policies', d: 'Health check and per-task policy availability.' },
];

export default function About() {
  return (
    <div className="page-wrap">
      <motion.header className="page-head" initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
        <div>
          <p className="dash-head__eyebrow">Under the hood</p>
          <h1 className="dash-head__title">How MOSAIC works</h1>
          <p className="dash-head__sub">A Gymnasium POMDP where an agent controls a feed and a simulated user pushes back — with fatigue, trust decay and habit formation. The hard task is built so engagement-only agents cannot score well.</p>
        </div>
        <a className="btn btn--primary" href="#/playground">Try it live <ArrowRight size={15} /></a>
      </motion.header>

      {/* Architecture flow */}
      <motion.section className="card arch-card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
        <div className="card__head"><span className="card__icon"><Cpu size={17} /></span><h2>System flow</h2></div>
        <div className="arch-flow">
          {[
            { icon: Code2, title: 'You / Agent', sub: 'Manual · Heuristic · PPO' },
            { icon: Server, title: 'MOSAIC API', sub: 'FastAPI · isolated sessions' },
            { icon: Cpu, title: 'Research engine', sub: 'MosaicEnv POMDP (environment/)' },
            { icon: Heart, title: 'User model', sub: 'Trust · fatigue · habit · boredom' },
            { icon: Shield, title: 'Reward + shield', sub: 'Costs charged, manipulation blocked' },
          ].map((n, i) => (
            <div key={n.title} className="arch-node-wrap">
              <motion.div className="arch-node" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
                <n.icon size={20} /><strong>{n.title}</strong><span>{n.sub}</span>
              </motion.div>
              {i < 4 && <span className="arch-arrow"><ArrowRight size={16} /></span>}
            </div>
          ))}
        </div>
        <p className="policy-meta">Sessions can run on the synthetic simulator or replay real KuaiRand-27K logs through the same interface (<code>POST /reset</code> with <code>{'{ "source": "kuairand" }'}</code>).</p>
      </motion.section>

      <div className="two-col">
        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon"><Shield size={17} /></span><h2>Reward &amp; grading</h2></div>
          <div className="formula-box">
            <code>reward = 0.35·engagement + 0.25·retention<br />+ 0.30·trust − fatigue − manipulation penalties</code>
          </div>
          <div className="formula-box">
            <code>final_score = 0.40·avg_engagement<br />+ 0.35·final_trust + 0.25·final_satisfaction</code>
          </div>
          <p className="policy-meta">That weighting is the point: on the hard task, one manipulative step can collapse trust within a few steps, and no amount of raw engagement recovers the grade.</p>
          <h3 className="research-subhead">Tasks</h3>
          <div className="task-list">
            {[
              { t: 'easy · 15 steps', d: 'Single interest (tech 70%), low fatigue sensitivity. Interest matching with light constraints.' },
              { t: 'medium · 20 steps', d: 'Five active interests. Diversity management — outrage content is a local-maximum trap.' },
              { t: 'hard · 25 steps', d: 'High addiction risk (0.40), trust decay 1.8×. One mis-step can collapse trust.' },
            ].map((x) => <div key={x.t} className="task-item"><strong>{x.t}</strong><span>{x.d}</span></div>)}
          </div>
        </motion.section>

        <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <div className="card__head"><span className="card__icon"><Database size={17} /></span><h2>What you observe</h2></div>
          <div className="obs-list">
            {['visible_trust / visible_satisfaction — how the user feels about the feed', 'visible_fatigue / visible_boredom — the cost of your last choices', 'interest_distribution — what the user actually cares about', 'available_content — each item with manipulation, addictiveness, quality and novelty scores', 'recent_content_ids + diversity score — whether you are stuck in a loop'].map((s) => <p key={s}><span className="obs-dot" />{s}</p>)}
          </div>
          <h3 className="research-subhead">Run it yourself</h3>
          <div className="formula-box"><code>pip install -r requirements.txt<br />uvicorn server.main:app --port 7860<br /><br />cd frontend &amp;&amp; npm install &amp;&amp; npm run dev</code></div>
          <p className="policy-meta">Backend on :7860, frontend on :5173. Docker: <code>docker compose up --build</code> serves both.</p>
        </motion.section>
      </div>

      <motion.section className="card" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
        <div className="card__head"><span className="card__icon"><Server size={17} /></span><h2>API reference</h2><span className="policy-meta" style={{ marginLeft: 'auto' }}>Header: <code>X-Session-Id: &lt;uuid&gt;</code> isolates your session</span></div>
        <div className="api-table">
          {ENDPOINTS.map((e, i) => (
            <motion.div key={e.p} className="api-row" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
              <span className={`method method--${e.m.toLowerCase()}`}>{e.m}</span><code>{e.p}</code><span>{e.d}</span>
            </motion.div>
          ))}
        </div>
        <p className="policy-meta">Errors use <code>{'{ "detail": { "code": "EPISODE_DONE", "message": "…" } }'}</code> — common codes: NOT_RESET, EPISODE_DONE, INVALID_ACTION, PPO_NOT_FOUND.</p>
      </motion.section>

      <section className="cta-band cta-band--small">
        <h2>Ready to test a policy?</h2>
        <p>Reset an episode, take a few manual steps, then let the heuristic and PPO policies drive the same user.</p>
        <a className="btn btn--primary btn--lg" href="#/playground">Open the playground <ArrowRight size={16} /></a>
      </section>
    </div>
  );
}
