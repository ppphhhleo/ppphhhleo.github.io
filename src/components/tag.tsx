'use client';

import { useEffect, useState } from 'react';

export default function Tag({
  name,
  children,
}: {
  name: string;
  children: any;
}) {
  const [isHovered, setIsHovered] = useState(false);
  const [isDarkMode, setIsDarkMode] = useState(false);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      const darkMode =
        window.matchMedia &&
        window.matchMedia('(prefers-color-scheme: dark)').matches;
      setIsDarkMode(darkMode);
    }
  }, []);
  const linkMap: {
    [key: string]: {
      color: string;
      url: string;
    };
  } = {
    qianwen: {
      color: '#bd2f4d',
      url: 'https://qianwen.info/',
    },
    brian: {
      color: '#107c7a',
      url: 'https://www.comp.nus.edu.sg/cs/people/brianlim/',
    },
    fan: {
      color: '#107c7a',
      url: 'http://www.lmars.whu.edu.cn/prof_web/fanhong/index.html#/',
    },
    // umn: {
    //   color: '#bd2f4d',
    //   url: 'https://www.umn.edu/',
    // },
    cse: {
      color: '#2f4488',
      url: 'https://cse.umn.edu/',
    },
    whu: {
      color: '#2f4488',
      url: 'https://en.whu.edu.cn/',
    },
  };

  const link = linkMap[name];

  return (
    <a
      className="font-[640] transition-all duration-[0.1s]"
      href={link?.url}
      target="_blank"
      rel="noreferrer"
      style={{
        color: isHovered ? link?.color : '',
        fontWeight: isHovered ? 680 : 640,
      }}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      {children}
    </a>
  );
}
