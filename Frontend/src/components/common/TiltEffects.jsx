import { useEffect } from 'react';

// Tilts whichever card is under the cursor. Mouse only.
export default function TiltEffects() {
  useEffect(() => {
    const canHover = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!canHover || reduced) return undefined;

    let active = null;
    const reset = () => {
      if (!active) return;
      active.style.transform = '';
      active.classList.remove('is-tilting');
      active = null;
    };
    const move = (e) => {
      const card = e.target.closest?.('.rounded-2xl.border, #home .shadow-elevated');
      if (card !== active) reset();
      if (!card) return;
      // Keep forms and tables flat so they stay easy to use
      const isHero = card.matches('#home .shadow-elevated');
      if (!isHero && (card.querySelector('input, table') || card.offsetHeight > 520)) return;
      active = card;
      const r = card.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width;
      const y = (e.clientY - r.top) / r.height;
      const max = isHero ? 4 : 8;
      card.classList.add('is-tilting');
      card.style.setProperty('--mx', `${x * 100}%`);
      card.style.setProperty('--my', `${y * 100}%`);
      card.style.transform = `perspective(900px) rotateX(${(0.5 - y) * max}deg) rotateY(${(x - 0.5) * max}deg) translateZ(8px)`;
    };

    document.addEventListener('pointermove', move);
    document.documentElement.addEventListener('pointerleave', reset);
    return () => {
      reset();
      document.removeEventListener('pointermove', move);
      document.documentElement.removeEventListener('pointerleave', reset);
    };
  }, []);

  return null;
}
