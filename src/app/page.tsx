import About from '@/pages/about';
import Publications from '@/pages/publications';
import News from '@/pages/news';

export default function Home() {
  return (
    <div className="flex flex-col items-center min-h-screen ">
      <main className="max-w-[1000px] w-full flex-1 flex flex-col p-8 pt-12 lg:pt-20 lg:p-20items-start">
        <About />
        <News />
        <Publications />
      </main>
      <footer className="flex flex-wrap items-center p-8 text-sm" style={{ color: 'var(--muted-light)' }}>
        Nanning, Minneapolis<br/>
        Last Updated: June, 2025
      </footer>
    </div>
  );
}
