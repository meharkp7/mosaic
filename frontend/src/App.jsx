import { useEffect, useState } from 'react';
import { AnimatePresence, MotionConfig, motion, useScroll, useSpring } from 'framer-motion';
import { LayoutGrid, ArrowUpRight } from 'lucide-react';
import Nav, { useRoute } from './components/Nav.jsx';
import Home from './pages/Home.jsx';
import Playground from './pages/Playground.jsx';
import Research from './pages/Research.jsx';
import Benchmarks from './pages/Benchmarks.jsx';
import About from './pages/About.jsx';

function Footer() {
  return (
    <footer className="footer">
      <div className="footer__inner">
        <div className="footer__brand">
          <span className="brand__mark"><LayoutGrid size={16} /></span>
          <div><strong>MOSAIC</strong><span>Attention Economy Environment — engagement without compromising well-being.</span></div>
        </div>
        <nav className="footer__links">
          <a href="#/playground">Playground</a><a href="#/research">Research</a><a href="#/benchmarks">Benchmarks</a><a href="#/about">How it works</a>
        </nav>
        <p className="footer__note">Every metric on this site traces to a real experiment artefact in <code>experiments/</code>. Synthetic + KuaiRand-27K.</p>
      </div>
    </footer>
  );
}

export default function App() {
  const route = useRoute();
  const { scrollYProgress } = useScroll();
  const progress = useSpring(scrollYProgress, { stiffness: 90, damping: 22, mass: 0.4 });
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem('mosaic.theme') || 'dark'; } catch { return 'dark'; }
  });
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem('mosaic.theme', theme); } catch { /* ignore */ }
  }, [theme]);

  const page = route.startsWith('#/playground') ? 'playground'
    : route.startsWith('#/research') ? 'research'
    : route.startsWith('#/benchmarks') ? 'benchmarks'
    : route.startsWith('#/about') ? 'about' : 'home';

  return (
    <MotionConfig reducedMotion="user">
      <motion.div className="scroll-progress" style={{ scaleX: progress }} aria-hidden="true" />
      <Nav route={route} theme={theme} onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))} />
      <AnimatePresence mode="wait">
        <motion.main
          key={page}
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.38, ease: [0.22, 1, 0.36, 1] }}
        >
          {page === 'home' && <Home />}
          {page === 'playground' && <Playground />}
          {page === 'research' && <Research />}
          {page === 'benchmarks' && <Benchmarks />}
          {page === 'about' && <About />}
        </motion.main>
      </AnimatePresence>
      <Footer />
      <a className="back-top" href={route || '#/'} aria-label="Back to top" onClick={(e) => { e.preventDefault(); window.scrollTo({ top: 0, behavior: 'smooth' }); }}><ArrowUpRight size={16} /></a>
    </MotionConfig>
  );
}
