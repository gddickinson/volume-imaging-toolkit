// A thin light sheet sweeping slowly across the page; faint "nuclei" glow as the sheet passes through them.
// Cheap (redraws at ~15 fps, paused when the tab is hidden) and off under prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const sheet = css.getPropertyValue('--accent').trim() || '#3ee8ff';
  const cols = ['--accent2', '--accent3', '--accent'].map(v => css.getPropertyValue(v).trim() || '#a67bff');
  const pts = Array.from({ length: 46 }, (_, i) => ({ x: Math.random(), y: Math.random(), r: 2 + Math.random() * 3,
    c: cols[i % 3] }));
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 66) return;
    last = t;
    const w = canvas.width, h = canvas.height;
    const sx = ((t * 0.00004) % 1.2 - 0.1) * w;  // sheet position, sweeping left to right
    g.clearRect(0, 0, w, h);
    const grad = g.createLinearGradient(sx - 40, 0, sx + 40, 0);
    grad.addColorStop(0, 'transparent'); grad.addColorStop(0.5, sheet); grad.addColorStop(1, 'transparent');
    g.globalAlpha = 0.07; g.fillStyle = grad; g.fillRect(sx - 40, 0, 80, h);
    for (const q of pts) {
      const d = Math.abs(q.x * w - sx);
      const a = 0.06 + 0.5 * Math.exp(-(d * d) / (2 * 60 * 60));
      g.globalAlpha = a; g.fillStyle = q.c;
      g.beginPath(); g.arc(q.x * w, q.y * h, q.r, 0, 6.283); g.fill();
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}
