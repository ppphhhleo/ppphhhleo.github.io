'use client';

import { serif } from '@/app/fonts';
import { papers } from '@/lib/portfolio-data';
import { useEffect, useState } from 'react';

const venueColorVar: Record<string, string> = {
  Preprint: 'var(--badge-preprint)',
  VIS: 'var(--badge-vis)',
  CHI: 'var(--badge-chi)',
  'ACL Findings': 'var(--badge-acl-findings)',
};

export default function Publications() {
  const [visibleItems, setVisibleItems] = useState<Set<number>>(new Set());

  useEffect(() => {
    const count = papers.filter((p) => p.tags.includes('portfolio')).length;
    for (let i = 0; i < count; i++) {
      setTimeout(() => {
        setVisibleItems((prev) => new Set(prev).add(i));
      }, i * 150);
    }
  }, []);

  const allPapers = papers.filter((paper) => paper.tags.includes('portfolio'));
  const sortedPapers = [...allPapers].sort((a, b) => {
    const aIsPreprint = a.venue.toLowerCase() === 'preprint';
    const bIsPreprint = b.venue.toLowerCase() === 'preprint';
    if (aIsPreprint && !bIsPreprint) return -1;
    if (!aIsPreprint && bIsPreprint) return 1;
    return (parseInt(b.year) || 0) - (parseInt(a.year) || 0);
  });

  const portfolio = [
    {
      name: 'Portfolio',
      papers: sortedPapers,
    },
  ];

  return (
    <div className="flex flex-col gap-25 mt-25">
      {portfolio.map((topic) => (
        <div key={topic.name}>
          <div className={`mb-8 font-semibold text-2xl ${serif.className} text-center text-[#2f4488] dark:text-[#ffc242]`}>
            {topic.name}
          </div>
          <div className="flex flex-col gap-12 md:gap-6">
            {topic.papers.map((publication, index) => (
              <div
                key={publication.subtitle}
                className="flex flex-col md:flex-row-reverse items-start w-full gap-4 md:gap-8"
                style={{
                  opacity: visibleItems.has(index) ? 1 : 0,
                  transform: visibleItems.has(index) ? 'translateY(0)' : 'translateY(20px)',
                  transition: 'opacity 0.5s ease-out, transform 0.5s ease-out',
                }}
              >
                {/* Image */}
                <div
                  className={`max-w-[420px] ${publication.thumbnailSize === 'large' ? 'md:w-[300px] md:min-w-[300px]' : 'md:w-[260px] md:min-w-[260px]'}`}
                >
                  <img
                    className="w-full rounded-2xl"
                    style={{
                      borderWidth: 1,
                      borderColor: 'var(--thumb-border)',
                    }}
                    src={publication.thumbnail}
                    alt={publication.title}
                  />
                </div>

                {/* Text content */}
                <div className="flex flex-col gap-1 w-full">
                  {/* Venue */}
                  <div className="flex items-center gap-2">
                    <span
                      className="text-sm font-bold px-3 py-1 rounded-full backdrop-blur-md shadow-sm"
                      style={{
                        backgroundColor: 'var(--badge-bg)',
                        borderWidth: 1,
                        borderColor: 'var(--badge-border)',
                        color: venueColorVar[publication.venue] || 'var(--badge-default)',
                      }}
                    >
                      {publication.venue}{publication.year ? ` ${publication.year}` : ''}
                    </span>
                  </div>

                  {/* Title + Subtitle */}
                  <h3 className="text-[1.15rem] leading-snug font-[570] mt-1">
                    {publication.title && publication.subtitle ? (
                      <>
                        {publication.title}: {publication.subtitle}
                      </>
                    ) : publication.title ? (
                      <>{publication.title}</>
                    ) : (
                      <>{publication.subtitle}</>
                    )}
                  </h3>

                  {/* Authors */}
                  <div>
                    {publication.authors.map((author, index) => (
                      <span key={index}>
                        <span
                          className= {author === 'Hao Pan' ? 'underline' : ''}
                          style={{
                            fontWeight: author === 'Hao Pan' ? 640 : 400,
                          }}
                        >
                          {author}
                        </span>
                        <span style={{ color: 'var(--muted-light)' }}>
                          {index < publication.authors.length - 1 ? ', ' : ''}
                        </span>
                      </span>
                    ))}
                  </div>

                  <p
                    className="mt-1 text-[0.9rem] leading-snug"
                    style={{ color: 'var(--muted)' }}
                  >
                    {publication.summary}
                  </p>

                  <div className="h-[6px]" />

                  {/* Awards */}
                  {publication.award && (
                    <h5 className="font-semibold text-[#f19a21]">
                      {publication.award}
                    </h5>
                  )}

                  {/* Resources*/}
                  <div className="flex gap-10">
                    {publication.resources.length === 0 ? (
                      <p style={{ color: 'var(--muted-light)' }}>Coming Soon</p>
                    ) : (
                      publication.resources.map((resource) => (
                        <a
                          key={resource.type}
                          href={resource.link}
                          target="_blank"
                          rel={`${resource.type === 'Paper' ? 'noopener' : ''} noreferrer`}
                          className="transition-all duration-100"
                          style={{ color: 'var(--muted)' }}
                          onMouseEnter={(e) => e.currentTarget.style.color = 'var(--link-hover)'}
                          onMouseLeave={(e) => e.currentTarget.style.color = ''}
                        >
                          {resource.type}
                        </a>
                      ))
                    )}
                  </div>

                </div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
