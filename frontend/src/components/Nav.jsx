import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { LayoutGrid, FlaskConical, BarChart3, BookOpen, Play, Moon, Sun, Menu, X, Activity } from 'lucide-react';
import { checkHealth } from '../api.js';
import { resolveApiBase } from '../config.js';

const LINKS = [
  { hash: '#/', label: 'Home', icon: LayoutGrid },
  { hash: '#/playground', label: 'Playground', icon: Play },
  { hash: '#/research', label: 'Research', icon: FlaskConical },
  { hash: '#/benchmarks', label: 'Benchmarks', icon: BarChart3 },
  { hash: '#/about', label: 'How it works', icon: BookOpen },
];

export function useRoute() {
  const [route, setRoute] = useState(() => window.location.hash || '#/');
  useEffect(() => {
    const on = () => { setRoute(window.location.hash || '#/'); window.scrollTo({ top: 0 }); };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return route;
}

export default function Nav({ route, theme, onToggleTheme }) {
  const [open, setOpen] = useState(false);
  const [health, setHealth] = useState('checking');
  useEffect(() => {
    let alive = true;
    const probe = async () => { try { await checkHealth(resolveApiBase()); if (alive) setHealth('online'); } catch { if (alive) setHealth('offline'); } };
    probe();
    const id = setInterval(probe, 20000);
    return () => { alive = false; clearInterval(id); };
  }, []);
  useEffect(() => setOpen(false), [route]);

  return (
    <header className="topbar">
      <div className="topbar__inner">
        <a className="brand" href="#/">
          <span className="brand__mark"><LayoutGrid size={18} /></span>
          <span className="brand__text">MOSAIC<small>Attention Economy</small></span>
        </a>
        <nav className="topbar__nav" aria-label="Primary">
          {LINKS.map((l) => (
            <a key={l.hash} href={l.hash} className={`nav-link${route === l.hash ? ' nav-link--active' : ''}`}>
              <l.icon size={15} />{l.label}
              {route === l.hash && <motion.span layoutId="nav-pill" className="nav-pill" transition={{ type: 'spring', stiffness: 380, damping: 32 }} />}
            </a>
          ))}
        </nav>
        <div className="topbar__actions">
          <span className={`health-dot health-dot--${health}`} title={health === 'online' ? 'API online' : health === 'offline' ? 'API offline — start the backend' : 'Checking API'}>
            <Activity size={13} />{health === 'online' ? 'API live' : health === 'offline' ? 'API offline' : 'Checking'}
          </span>
          <button className="icon-btn" onClick={onToggleTheme} aria-label="Toggle theme" type="button">
            {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
          </button>
          <a className="btn btn--primary btn--sm topbar__cta" href="#/playground">Launch playground</a>
          <button className="icon-btn topbar__burger" onClick={() => setOpen((v) => !v)} aria-label="Menu" type="button">
            {open ? <X size={19} /> : <Menu size={19} />}
          </button>
        </div>
      </div>
      <AnimatePresence>
        {open && (
          <motion.nav className="mobile-nav" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} aria-label="Mobile">
            {LINKS.map((l) => <a key={l.hash} href={l.hash} className={route === l.hash ? 'is-active' : ''}><l.icon size={16} />{l.label}</a>)}
          </motion.nav>
        )}
      </AnimatePresence>
    </header>
  );
}
