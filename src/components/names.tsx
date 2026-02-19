'use client';
import { serif } from '@/app/fonts';

export default function HeaderWithVoice() {
  return (
    <div className="flex flex-col gap-1">
      <h1 className={`font-semibold text-4xl ${serif.className}`}>
        <span className="inline-block relative">
          Pan Hao
        </span>
      </h1>
    </div>
  );
}
