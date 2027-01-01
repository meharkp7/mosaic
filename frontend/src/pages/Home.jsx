import { useEffect, useRef, useState } from 'react';
import { motion, useInView, useScroll, useTransform } from 'framer-motion';
import { ArrowRight, Shield, Heart, Zap, Brain, Scale, Database, Play, FlaskConical, ChevronRight, Sparkles, Target, RefreshCw } from 'lucide-react';
import Scene3D from '../components/Scene3D.jsx';
import { checkHealth } from '../api.js';
import { resolveApiBase } from '../config.js';

function Counter({ to, suffix = '', decimals = 0 }) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true, margin: '-40px' });
  const [val, setVal] = useState(0);
  useEffect(() => {
    if (!inView) return;
    let raf; const start = performance.now(); const dur = 1400;
    const tick = (now) => { const p = Math.min(1, (now - start) / dur); setVal(to * (1 - Math.pow(1 - p, 3))); if (p < 1) raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, to]);
  return <span ref={ref}>{val.toFixed(decimals)}{suffix}</span>;
}

const fadeUp = { hidden: { opacity: 0, y: 28 }, visible: (i = 0) => ({ opacity: 1, y: 0, transition: { delay: i * 0.08, duration: 0.65, ease: [0.22, 1, 0.36, 1] } }) };

export default function Home() {
  const [live, setLive] = useState(null);
  const { scrollY } = useScroll();
  const heroY = useTransform(scrollY, [0, 600], [0, 70]);
  const heroOpacity = useTransform(scrollY, [0, 500], [1, 0.35]);
  useEffect(() => { checkHealth(resolveApiBase()).then(() => setLive(true)).catch(() => setLive(false)); }, []);

  return (
    <div className="home">
      {/* ── HERO ── */}
      <section className="hero2">
        <div className="hero2__grid-bg" aria-hidden="true" />
        <div className="hero2__inner">
          <div className="hero2__copy">
            <motion.p className="hero2__kicker" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
              <Sparkles size={14} /> Multi-objective RL for ethical recommendation
            </motion.p>
            <motion.h1 initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1, duration: 0.7, ease: [0.22, 1, 0.36, 1] }}>
              Engagement that<br />doesn&apos;t cost<br /><span className="hero2__accent">the user.</span>
            </motion.h1>
            <motion.p className="hero2__sub" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.22, duration: 0.65 }}>
              MOSAIC trains agents to grow genuine engagement while protecting trust, satisfaction and autonomy. Manipulative content scores — then gets shielded. Try it live, inspect the research, and see exactly where every policy wins or breaks.
            </motion.p>
            <motion.div className="hero2__cta" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.34, duration: 0.6 }}>
              <a className="btn btn--primary btn--lg" href="#/playground"><Play size={17} /> Open the playground <ArrowRight size={16} /></a>
              <a className="btn btn--ghost btn--lg" href="#/research"><FlaskConical size={16} /> Explore research</a>
            </motion.div>
            <motion.div className="hero2__proof" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5, duration: 0.6 }}>
              <span className={`live-badge${live === false ? ' live-badge--off' : ''}`}><span className="pulse-dot" />{live == null ? 'Checking API…' : live ? 'Backend live — sessions ready' : 'Backend offline — start it to run live steps'}</span>
              <span className="hero2__proof-sep" />
              <span>Synthetic + KuaiRand-27K real logs</span>
            </motion.div>
          </div>
          <motion.div className="hero2__visual" style={{ y: heroY, opacity: heroOpacity }} initial={{ opacity: 0, scale: 0.94 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: 0.25, duration: 0.8, ease: [0.22, 1, 0.36, 1] }}>
            <Scene3D />
          </motion.div>
        </div>
        <div className="hero2__scroll" aria-hidden="true"><span />Scroll</div>
      </section>

      {/* ── MARQUEE ── */}
      <div className="marquee" aria-hidden="true">
        <div className="marquee__track">
          {[0, 1].map((n) => (
            <span key={n} className="marquee__chunk">
              {['Trust is a reward, not a byproduct', 'Manipulation gets shielded', 'Engagement ≠ well-being', '5 scenarios · B1–B5', 'KuaiRand-27K real logs', 'Heuristic vs PPO vs Causal', 'Every number traces to an artefact'].map((s) => <span key={s} className="marquee__item">{s}<i>✦</i></span>)}
            </span>
          ))}
        </div>
      </div>

      {/* ── STATS STRIP ── */}
      <section className="stats-strip">
        {[
          { v: 5, s: '', label: 'Benchmark scenarios', sub: 'B1 stationary → B5 shift' },
          { v: 27, s: 'K', label: 'Real user logs', sub: 'KuaiRand replay environment' },
          { v: 4, s: '', label: 'Policy families', sub: 'Heuristic · PPO · Lagrangian · Causal' },
          { v: 100, s: '%', label: 'Artefact-backed', sub: 'Every number traces to an experiment file' },
        ].map((s, i) => (
          <motion.div key={s.label} className="stat-cell" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true, margin: '-60px' }}>
            <strong><Counter to={s.v} suffix={s.s} /></strong>
            <span>{s.label}</span><small>{s.sub}</small>
          </motion.div>
        ))}
      </section>

      {/* ── PROBLEM / SOLUTION ── */}
      <section className="section split-section">
        <motion.div className="split-copy" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true, margin: '-80px' }}>
          <h2>Most feeds optimise one number.<br />That&apos;s the problem.</h2>
          <p>Clicks and watch time reward outrage, habit loops and fatigue — until trust collapses. MOSAIC makes the trade-off explicit: every action is scored on engagement <em>and</em> its cost to the user, so a policy can&apos;t hide behind a single metric.</p>
          <a className="text-link" href="#/about">How the reward works <ChevronRight size={15} /></a>
        </motion.div>
        <div className="tradeoff-card">
          {[
            { icon: Zap, label: 'Engagement', val: 'Rewarded', tone: 'clay', w: '72%' },
            { icon: Shield, label: 'Trust', val: 'Protected', tone: 'signal', w: '88%' },
            { icon: Heart, label: 'Satisfaction', val: 'Tracked', tone: 'rust', w: '64%' },
            { icon: Target, label: 'Manipulation', val: 'Penalised + shielded', tone: 'slate', w: '22%' },
          ].map((r, i) => (
            <motion.div key={r.label} className="tradeoff-row" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
              <r.icon size={17} /><span>{r.label}</span><strong>{r.val}</strong>
              <span className="tradeoff-bar"><motion.span initial={{ width: 0 }} whileInView={{ width: r.w }} viewport={{ once: true }} transition={{ delay: 0.3 + i * 0.12, duration: 0.9, ease: [0.22, 1, 0.36, 1] }} /></span>
            </motion.div>
          ))}
          <p className="tradeoff-note">Reward = 0.35·engagement + 0.25·retention + 0.30·trust − fatigue &amp; manipulation penalties</p>
        </div>
      </section>

      {/* ── FEATURES (varied layout, not a uniform grid) ── */}
      <section className="section">
        <motion.div className="section-head" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <h2>One environment, four ways to interrogate it</h2>
          <p>Each surface answers a different question — and they all run on the same research engine.</p>
        </motion.div>
        <div className="feature-layout">
          <motion.a href="#/playground" className="feature-main" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
            <span className="feature-main__icon"><Play size={22} /></span>
            <h3>Live Policy Playground</h3>
            <p>Step a simulated user yourself, then hand the same session to the ethical heuristic or a trained PPO policy. Watch trust, fatigue and satisfaction move with every recommendation.</p>
            <span className="feature-link">Start a session <ArrowRight size={15} /></span>
            <span className="feature-main__steps"><span>Reset</span><ChevronRight size={13} /><span>Recommend</span><ChevronRight size={13} /><span>Compare policies</span><ChevronRight size={13} /><span>Grade</span></span>
          </motion.a>
          <div className="feature-side">
            {[
              { href: '#/research', icon: FlaskConical, title: 'Research Dashboard', text: 'Scenario × policy results, belief quality, identifiability and long-session recovery — straight from experiment artefacts.' },
              { href: '#/benchmarks', icon: Scale, title: 'Benchmarks & Verdicts', text: 'RL operating points across 5 seeds, collapse rates, and the Phase-10 trade-off verdicts with frozen budgets.' },
              { href: '#/about', icon: Database, title: 'Real-data grounding', text: 'The same policies replayed on KuaiRand-27K logs — including where the wellbeing story honestly comes back negative.' },
            ].map((f, i) => (
              <motion.a key={f.title} href={f.href} className="feature-row" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
                <span className="feature-row__icon"><f.icon size={19} /></span>
                <span><strong>{f.title}</strong><small>{f.text}</small></span>
                <ArrowRight size={16} className="feature-row__arrow" />
              </motion.a>
            ))}
          </div>
        </div>
      </section>

      {/* ── HOW IT WORKS ── */}
      <section className="section how-section">
        <motion.div className="section-head" variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <h2>From action to grade in four steps</h2>
        </motion.div>
        <div className="how-steps">
          {[
            { icon: RefreshCw, title: 'Reset a user', text: 'Pick a task and data source. Each session is isolated, so concurrent visitors never collide.' },
            { icon: Brain, title: 'Agent recommends', text: 'Manual, heuristic or PPO — the user model updates fatigue, trust, habit and boredom.' },
            { icon: Shield, title: 'Costs are charged', text: 'Manipulation and fatigue reduce reward immediately. The shield blocks the worst content.' },
            { icon: Target, title: 'Episode is graded', text: 'Final score blends engagement, trust and satisfaction. High clicks with collapsed trust still fail.' },
          ].map((s, i) => (
            <motion.div key={s.title} className="how-step" custom={i} variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true, margin: '-60px' }}>
              <span className="how-step__num">0{i + 1}</span>
              <s.icon size={20} /><h3>{s.title}</h3><p>{s.text}</p>
              {i < 3 && <span className="how-step__line" aria-hidden="true" />}
            </motion.div>
          ))}
        </div>
      </section>

      {/* ── CTA ── */}
      <section className="cta-band">
        <motion.div variants={fadeUp} initial="hidden" whileInView="visible" viewport={{ once: true }}>
          <h2>See whether your policy<br />deserves the user&apos;s trust.</h2>
          <p>Run a full episode in under a minute — no setup, the backend is already wired in.</p>
          <div className="hero2__cta">
            <a className="btn btn--primary btn--lg" href="#/playground">Launch the playground <ArrowRight size={16} /></a>
            <a className="btn btn--ghost btn--lg" href="#/benchmarks">View benchmarks</a>
          </div>
        </motion.div>
      </section>
    </div>
  );
}
