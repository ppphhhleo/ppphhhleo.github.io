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
      color: isDarkMode ? '#F48175' : '#EC6556',
      url: 'https://qianwen.info/',
    },
    brian: {
      color: isDarkMode ? '#D7CAC3' : '#A19792',
      url: 'https://www.comp.nus.edu.sg/cs/people/brianlim/',
    },
    fan: {
      color: isDarkMode ? '#D7CAC3' : '#A19792',
      url: 'http://www.lmars.whu.edu.cn/prof_web/fanhong/index.html#/',
    },
    // umn: {
    //   color: isDarkMode ? '#F48175' : '#EC6556',
    //   url: 'https://www.umn.edu/',
    // },
    cse: {
      color: isDarkMode ? '#F48175' : '#EC6556',
      url: 'https://cse.umn.edu/',
    },
    whu: {
      color: isDarkMode ? '#D7CAC3' : '#A19792',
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
