import type { Metadata } from 'next';
import './globals.css';
import { sansSerif } from './fonts';

export const metadata: Metadata = {
  title: 'Pan Hao',
  description: "Pan Hao's Portfolio",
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
