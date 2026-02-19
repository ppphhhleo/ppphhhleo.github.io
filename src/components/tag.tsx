'use client';

import { useState } from 'react';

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
  children: any;
}) {
  const [isHovered, setIsHovered] = useState(false);
  const link = linkMap[name];

  return (
    <a
      className="font-[640] transition-all duration-[0.1s]"
      href={link?.url}
      target="_blank"
      rel="noreferrer"
      style={{
        color: isHovered ? link?.colorVar : '',
        fontWeight: isHovered ? 680 : 640,
      }}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      {children}
    </a>
  );
}
