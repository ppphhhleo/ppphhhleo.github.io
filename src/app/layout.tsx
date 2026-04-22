import type { Metadata } from 'next';
import AmbientBackgroundController from '@/components/ambient-background-controller';
import './globals.css';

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
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link href="https://fonts.googleapis.com/css2?family=Google+Sans:ital,opsz,wght@0,17..18,400..700;1,17..18,400..700&display=swap" rel="stylesheet" />
      </head>
      <body className="antialiased">
        <AmbientBackgroundController />
        <div className="site-shell">
          <div className="site-content">{children}</div>
        </div>
      </body>
    </html>
  );
}
