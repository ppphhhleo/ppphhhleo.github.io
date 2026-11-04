import type { CSSProperties, ReactNode } from 'react';

const linkMap: Record<string, { colorVar: string; url: string }> = {
  qianwen: {
    colorVar: 'var(--tag-qianwen)',
    url: 'https://qianwen.info/',
  },
  brian: {
    colorVar: 'var(--tag-brian)',
    url: 'https://www.comp.nus.edu.sg/cs/people/brianlim/',
  },
  fan: {
    colorVar: 'var(--tag-fan)',
    url: 'http://www.lmars.whu.edu.cn/prof_web/fanhong/index.html#/',
  },
  cse: {
    colorVar: 'var(--tag-cse)',
    url: 'https://cse.umn.edu/',
  },
  whu: {
    colorVar: 'var(--tag-whu)',
    url: 'https://en.whu.edu.cn/',
  },
};

export default function Tag({
  name,
  children,
}: {
  name: string;
  children: ReactNode;
}) {
  const link = linkMap[name];

  return (
    <a
      className="person-link"
      href={link?.url}
      target="_blank"
      rel="noreferrer"
      style={{ '--person-accent': link?.colorVar } as CSSProperties}
    >
      {children}
    </a>
  );
}
