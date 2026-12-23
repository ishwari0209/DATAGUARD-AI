import React from 'react';
import { ShieldCheck } from 'lucide-react';

export default function BrandLogo({ size = 'md', darkText = true }) {
  const isCompact = size === 'sm';

  const iconBoxClass = isCompact
    ? 'h-8 w-8 rounded-lg'
    : 'h-9 w-9 rounded-xl';

  const svgClass = isCompact ? 'h-4 w-4' : 'h-5 w-5';

  const textClass = isCompact
    ? 'text-[18px] leading-none font-bold tracking-tight'
    : 'text-[22px] sm:text-[24px] leading-none font-bold tracking-tight';

  const badgeClass = isCompact
    ? 'px-1.5 py-0.5 text-[10px]'
    : 'px-2 py-0.5 text-[11px]';

  return (
    <div className="inline-flex items-center gap-2.5 select-none">
      <div
        className={`${iconBoxClass} flex shrink-0 items-center justify-center bg-gradient-to-br from-[#101828] via-[#172554] to-[#0EA5E9] text-white shadow-sm ring-1 ring-sky-400/30`}
      >
        <ShieldCheck className={svgClass} strokeWidth={2.2} />
      </div>
      <div className="flex items-center gap-1.5">
        <span className={`${textClass} ${darkText ? 'text-[#101828]' : 'text-white'}`}>
          DataGuard
        </span>
        <span
          className={`${badgeClass} inline-flex items-center rounded-md border border-sky-300/70 bg-[#EAF6FF] font-bold uppercase tracking-wider text-sky-700 shadow-[0_1px_2px_rgba(56,189,248,0.12)]`}
        >
          AI
        </span>
      </div>
    </div>
  );
}
