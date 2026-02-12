import type { Metadata } from 'next';
import './globals.css';
import { sansSerif } from './fonts';

export const metadata: Metadata = {
  title: 'Pan Hao',
  description: "Pan Hao's Portfolio",
  metadataBase: new URL('https://ppphhhleo.github.io'),
  openGraph: {
    title: 'Pan Hao',
    description: "Pan Hao's Portfolio",
    url: 'https://ppphhhleo.github.io',
    siteName: 'Pan Hao',
    images: [
      {
        url: '/portrait/portrait2024-12.JPG',
      },
    ],
    type: 'website',
  },
  icons: {
    icon: '/icons/ini.png',
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${sansSerif.className} antialiased`}>{children}</body>
    </html>
  );
}
