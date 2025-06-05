'use client';

import { serif } from '@/app/fonts';
import { useEffect, useState } from 'react';

export default function NewsPage() {
  const [isDarkMode, setIsDarkMode] = useState(false);
  useEffect(() => {
    if (typeof window !== 'undefined') {
      setIsDarkMode(
        window.matchMedia('(prefers-color-scheme: dark)').matches
      );
    }
  }, []);

  return (
    <div className="flex flex-col gap-5 mt-20">
      <div className={`mb-1 font-semibold text-[1.5rem] ${serif.className} text-center`}>
        What's new
      </div>
      <div className="flex flex-col gap-2">

        {/* <p> 
            2025/07 - FlowForge is accepted by VIS'25!
        </p> */}

        {/* <p>
          2025/06 - We are calling the 
          <a href="https://visxgenai.github.io/" rel="noopener noreferrer" className="underline">1st Workshop on GenAI, Agents, and the Future of VIS</a>{" "}
          at VIS'25, calling for submissions!
        </p> */}
        
        <p>
          2024/08 - I started my PhD at University of Minnesota, Twin Cities! 
        </p>
        <p>
          2024/01 - <a href="https://arxiv.org/abs/2404.06733" rel="noopener noreferrer" className="underline">Incremental XAI</a>{" "}  
          at NUS is accepted by CHI'24.
        </p>
        <p>
          2023/06 - I graduated from Wuhan University ❀
        </p>
      </div>
    </div>
  );
}
