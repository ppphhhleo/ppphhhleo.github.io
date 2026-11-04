import type { ReactNode } from 'react';

type TechnicalTermTone = 'rose' | 'blue' | 'green' | 'amber' | 'cyan';

export default function TechnicalTerm({
  tone,
  children,
}: {
  tone: TechnicalTermTone;
  children: ReactNode;
}) {
  return (
    <span className={`technical-term technical-term--${tone}`}>
      {children}
    </span>
  );
}
