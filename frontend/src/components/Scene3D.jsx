import { useRef } from 'react';
import { motion } from 'framer-motion';
import { Heart, Shield, Zap, Eye } from 'lucide-react';

const TILES = [
  { label: 'Trust', value: '0.87', icon: Shield, tone: 'signal' },
  { label: 'Engagement', value: '0.64', icon: Zap, tone: 'clay' },
  { label: 'Satisfaction', value: '0.71', icon: Heart, tone: 'rust' },
  { label: 'Fatigue', value: '0.18', icon: Eye, tone: 'slate' },
];

export default function Scene3D() {
  const ref = useRef(null);

  function onMove(e) {
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5;
    const y = (e.clientY - r.top) / r.height - 0.5;
    el.style.setProperty('--rx', `${(-y * 14).toFixed(2)}deg`);
    el.style.setProperty('--ry', `${(x * 18).toFixed(2)}deg`);
    el.style.setProperty('--mx', `${((x + 0.5) * 100).toFixed(1)}%`);
    el.style.setProperty('--my', `${((y + 0.5) * 100).toFixed(1)}%`);
  }
  function onLeave() {
    const el = ref.current;
    if (!el) return;
    el.style.setProperty('--rx', '0deg');
    el.style.setProperty('--ry', '0deg');
  }

  return (
    <div className="scene" ref={ref} onMouseMove={onMove} onMouseLeave={onLeave} aria-hidden="true">
      <div className="scene__glow" />
      <div className="scene__stage">
        <div className="scene__cube">
          {Array.from({ length: 9 }).map((_, i) => (
            <motion.span
              key={i}
              className={`cube-tile cube-tile--${i % 3}`}
              initial={{ opacity: 0, scale: 0.6, rotateX: 60 }}
              animate={{ opacity: 1, scale: 1, rotateX: 0 }}
              transition={{ delay: 0.5 + i * 0.07, type: 'spring', stiffness: 120, damping: 16 }}
            />
          ))}
        </div>
        <div className="scene__ring scene__ring--1" />
        <div className="scene__ring scene__ring--2" />
        {TILES.map((t, i) => (
          <motion.div
            key={t.label}
            className={`float-card float-card--${i} float-card--${t.tone}`}
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.9 + i * 0.15, duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
          >
            <t.icon size={15} strokeWidth={2.2} />
            <div>
              <span>{t.label}</span>
              <strong>{t.value}</strong>
            </div>
            <span className="float-card__bar"><span style={{ width: `${parseFloat(t.value) * 100}%` }} /></span>
          </motion.div>
        ))}
        <motion.div
          className="scene__chip"
          initial={{ opacity: 0, scale: 0.8 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 1.5, type: 'spring', stiffness: 160, damping: 14 }}
        >
          <span className="pulse-dot" /> Shield active — manipulation blocked
        </motion.div>
      </div>
    </div>
  );
}
