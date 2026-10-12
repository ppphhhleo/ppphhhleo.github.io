import type { Metadata } from 'next';
import AmbientBackgroundController from '@/components/ambient-background-controller';
import 'charter-webfont/charter.css';
import './globals.css';

const description =
  'Pan Hao (潘昊) is a Computer Science Ph.D. student at the University of Minnesota, Twin Cities. ' +
  'His research designs interactive visualizations and interfaces for Human-Agent Alignment.';

export const metadata: Metadata = {
  title: {
    default: 'Pan Hao | Human–AI Interaction & Visualization Researcher',
    template: '%s | Pan Hao',
  },
  description,
  metadataBase: new URL('https://ppphhhleo.github.io'),
  authors: [{ name: 'Pan Hao', url: 'https://ppphhhleo.github.io' }],
  creator: 'Pan Hao',
  keywords: [
    'Pan Hao',
    '潘昊',
    'Human–AI Interaction',
    'Human–AI Alignment',
    'Human–AI Collaboration',
    'Interactivity',
    'Interactive Visualization',
    'Human-Computer Interaction',
    'Data Visualization',
    'Visual Analytics',
    'Generative AI',
    'LLM Agents',
    'GUI Agents',
    'Explainable AI',
    'University of Minnesota',
    'Visual Intelligence Lab',
  ],
  alternates: {
    canonical: '/',
  },
  openGraph: {
    title: 'Pan Hao | Human–AI Interaction & Visualization Researcher',
    description,
    url: 'https://ppphhhleo.github.io',
    siteName: 'Pan Hao',
    locale: 'en_US',
    images: [
      {
        url: '/portrait/portrait2026-4.jpg',
        width: 3264,
        height: 4080,
        alt: 'A photo of Pan Hao',
      },
    ],
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Pan Hao | Human–AI Interaction & Visualization Researcher',
    description,
    images: ['/portrait/portrait2026-4.jpg'],
  },
  icons: {
    icon: '/icons/ini.png',
  },
};

const jsonLd = {
  '@context': 'https://schema.org',
  '@type': 'Person',
  name: 'Pan Hao',
  alternateName: '潘昊',
  url: 'https://ppphhhleo.github.io',
  image: 'https://ppphhhleo.github.io/portrait/portrait2026-4.jpg',
  jobTitle: 'Computer Science Ph.D. Student',
  affiliation: {
    '@type': 'CollegeOrUniversity',
    name: 'University of Minnesota, Twin Cities',
  },
  knowsAbout: [
    'Human–AI Interaction',
    'Human–AI Alignment',
    'Human–AI Collaboration',
    'Interactivity',
    'Interactive Visualization',
    'Human-Computer Interaction',
    'Data Visualization',
    'Generative AI',
    'LLM Agents',
    'Explainable AI',
  ],
  sameAs: [
    'https://scholar.google.com/citations?user=xLWLJiYAAAAJ&hl=en',
    'https://github.com/ppphhhleo',
    'https://www.instagram.com/ppphhhleo/',
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
        />
        <AmbientBackgroundController />
        <div className="site-shell">
          <div className="site-content">{children}</div>
        </div>
      </body>
    </html>
  );
}
