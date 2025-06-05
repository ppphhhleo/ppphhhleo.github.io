import { Source_Sans_3, Lora, Zen_Old_Mincho } from 'next/font/google';
import { Ma_Shan_Zheng } from 'next/font/google';
import { DotGothic16 } from 'next/font/google';
import { Noto_Serif_SC } from 'next/font/google';

export const sansSerif = Source_Sans_3({ subsets: ['latin'] });
export const serif = Lora({ subsets: ['latin'] });
export const chinese = Ma_Shan_Zheng({ subsets: ["latin"], weight: "400"});
export const notoSerifSC = Noto_Serif_SC({ subsets: ["latin"], weight: "400"});
export const dotGothic16 = DotGothic16({ subsets: ["latin"], weight: "400"});
