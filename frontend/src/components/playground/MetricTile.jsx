import { useEffect } from 'react';
import { motion, useSpring, useTransform } from 'framer-motion';

export const cardVariants = {
  hidden: { opacity: 0, y: 16 },
  visible: (i) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.06, duration: 0.45, ease: [0.22, 1, 0.36, 1] },
  }),
};

export function AnimatedNumber({ value, decimals = 2 }) {
  const spring = useSpring(value ?? 0, { stiffness: 120, damping: 20, mass: 0.6 });
  const text = useTransform(spring, (v) => (value == null ? '—' : v.toFixed(decimals)));
  useEffect(() => { if (value != null) spring.set(value); }, [spring, value]);
  return <motion.span>{text}</motion.span>;
}

export function MetricTile({ label, value, barClass }) {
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
