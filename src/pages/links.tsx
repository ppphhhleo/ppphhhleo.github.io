'use client';

import Link from '@/assets/link.svg';

export default function Links() {
  return (
    <div className="flex flex-wrap gap-4 mt-2">
      {[
        {
          name: 'Scholar',
          link: 'https://scholar.google.com/citations?user=xLWLJiYAAAAJ&hl=en',
        },
        {
          name: 'Github',
          link: 'https://github.com/ppphhhleo',
        },
        {
          name: 'Insta',
          link: 'https://www.instagram.com/ppphhhleo/',
        }
      ].map((u) => (
        <a
          key={u.name}
          className="flex items-center gap-1 transition"
          style={{ }}
          onMouseEnter={(e) => e.currentTarget.style.color = 'var(--link-hover)'}
          onMouseLeave={(e) => e.currentTarget.style.color = ''}
          href={u.link}
          target="_blank"
          rel="noopener noreferrer"
        >
          {u.name}
          <span className="opacity-100 hover:opacity-30 transition">
            <Link />
          </span>
        </a>
      ))}
    </div>
  );
}