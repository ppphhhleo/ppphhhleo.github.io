'use client';
import { useEffect, useState } from 'react';
import { serif, chinese, notoSerifSC } from '@/app/fonts';
import { Volume2 } from 'lucide-react';

export default function HeaderWithVoice() {
  const [isDarkMode, setIsDarkMode] = useState(false);
  useEffect(() => {
    if (typeof window !== 'undefined') {
      setIsDarkMode(
        window.matchMedia?.('(prefers-color-scheme: dark)')?.matches ?? false
      );
    }
  }, []);

  function speakEn() {
    const en = new SpeechSynthesisUtterance('Pan Hao');
    en.lang = 'en-US';
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(en);
  }

  function speakZh() {
    const zh = new SpeechSynthesisUtterance('潘 昊');
    zh.lang = 'zh-CN';
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(zh);
  }

  return (
    <div className="flex flex-col gap-1">
      <h1 className={`font-semibold text-4xl ${serif.className}`}>
        <span className="inline-block relative">
          Pan Hao
          {/* <button
            onClick={speakEn}
            aria-label="Hear English"
            className="absolute -bottom-1 -right-3 p-0.5 rounded-full"
          >
            <Volume2 className="w-4 h-4 text-gray-600 dark:text-gray-300" />
          </button> */}
        </span>

        {/* <span className={`${notoSerifSC.className} text-3xl pl-6 inline-block relative`}>
          潘 昊
          <button
            onClick={speakZh}
            aria-label="听中文"
            className="absolute -bottom-1 -right-3 p-0.5 rounded-full"
          >
            <Volume2 className="w-4 h-4 text-gray-600 dark:text-gray-300" />
          </button>
        </span> */}
      </h1>
    </div>
  );
}
