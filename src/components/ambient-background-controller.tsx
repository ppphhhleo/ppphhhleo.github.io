'use client';

import { useEffect } from 'react';

const START_HUE = 212;
const HUE_STEP = 3;
const STEP_MS = 250;
const BODY_STYLE_KEYS = [
  '--ambient-hue',
  '--fontColor',
  '--highlightColor',
  '--artForeground',
  '--selection-bg',
  '--selection-text',
  '--ambient-glow-a',
  '--ambient-glow-b',
  '--ambient-glow-c',
  '--ambient-grid-color',
  '--ambient-sheen',
  'background-image',
] as const;

function normalizeHue(hue: number) {
  return ((hue % 360) + 360) % 360;
}

function hslToRgb(hue: number, saturation: number, lightness: number) {
  const h = normalizeHue(hue);
  const s = saturation / 100;
  const l = lightness / 100;
  const chroma = (1 - Math.abs(2 * l - 1)) * s;
  const segment = h / 60;
  const second = chroma * (1 - Math.abs((segment % 2) - 1));
  const match = l - chroma / 2;

  let red = 0;
  let green = 0;
  let blue = 0;

  if (segment >= 0 && segment < 1) {
    red = chroma;
    green = second;
  } else if (segment < 2) {
    red = second;
    green = chroma;
  } else if (segment < 3) {
    green = chroma;
    blue = second;
  } else if (segment < 4) {
    green = second;
    blue = chroma;
  } else if (segment < 5) {
    red = second;
    blue = chroma;
  } else {
    red = chroma;
    blue = second;
  }

  const toChannel = (value: number) => Math.round((value + match) * 255);
  return `rgb(${toChannel(red)}, ${toChannel(green)}, ${toChannel(blue)})`;
}

function applyAmbientStyles(hue: number) {
  const body = document.body;
  const normalizedHue = normalizeHue(hue);

  body.style.setProperty('--ambient-hue', `${normalizedHue}deg`);
  body.style.setProperty('--fontColor', `hsl(${normalizedHue}deg, 30%, 10%)`);
  body.style.setProperty('--highlightColor', `hsl(${normalizedHue}deg, 80%, 70%)`);
  body.style.setProperty('--artForeground', `hsl(${normalizedHue}deg, 40%, 96%)`);
  body.style.setProperty('--selection-bg', `hsl(${normalizedHue}deg, 86%, 72%)`);
  body.style.setProperty('--selection-text', 'hsl(0deg, 0%, 12%)');
  body.style.setProperty('--ambient-glow-a', `hsl(${normalizeHue(normalizedHue + 18)}deg 92% 85% / 0.54)`);
  body.style.setProperty('--ambient-glow-b', `hsl(${normalizeHue(normalizedHue + 128)}deg 88% 86% / 0.36)`);
  body.style.setProperty('--ambient-glow-c', `hsl(${normalizeHue(normalizedHue + 254)}deg 82% 88% / 0.48)`);
  body.style.setProperty('--ambient-grid-color', `hsl(${normalizeHue(normalizedHue + 40)}deg 52% 32% / 0.12)`);
  body.style.setProperty('--ambient-sheen', `hsl(${normalizeHue(normalizedHue + 96)}deg 70% 72% / 0.08)`);
  body.style.setProperty(
    'background-image',
    `linear-gradient(20deg, ${hslToRgb(normalizedHue + 120, 44, 96)}, ${hslToRgb(normalizedHue, 44, 96)}, ${hslToRgb(normalizedHue + 240, 44, 96)})`,
  );
}

export default function AmbientBackgroundController() {
  useEffect(() => {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    applyAmbientStyles(START_HUE);

    if (reducedMotion) {
      return () => {
        BODY_STYLE_KEYS.forEach((key) => document.body.style.removeProperty(key));
      };
    }

    let hue = START_HUE;
    const intervalId = window.setInterval(() => {
      hue += HUE_STEP;
      applyAmbientStyles(hue);
    }, STEP_MS);

    return () => {
      window.clearInterval(intervalId);
      BODY_STYLE_KEYS.forEach((key) => document.body.style.removeProperty(key));
    };
  }, []);

  return null;
}
