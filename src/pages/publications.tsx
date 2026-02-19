'use client';

import { serif } from '@/app/fonts';
import { papers } from '@/lib/portfolio-data';
import { useEffect, useState } from 'react';

const venueStylesLight: Record<string, { bg: string; border: string; text: string; shadow: string }> = {
  Preprint: { bg: '#f7f4f560', border: '#f7f4f580', text: '#393348', shadow: '#f7f4f5' },
  VIS:      { bg: '#f7f4f560', border: '#f7f4f580', text: '#40658c', shadow: '#f7f4f5' },
  CHI:      { bg: '#f7f4f560', border: '#f7f4f580', text: '#e7494b', shadow: '#f7f4f5' },
};

const venueStylesDark: Record<string, { bg: string; border: string; text: string; shadow: string }> = {
  Preprint: { bg: '#f7f4f515', border: '#f7f4f530', text: '#393348', shadow: '#f7f4f5' },
  VIS:      { bg: '#f7f4f515', border: '#f7f4f530', text: '#40658c', shadow: '#f7f4f5' },
  CHI:      { bg: '#f7f4f515', border: '#f7f4f530', text: '#e7494b', shadow: '#f7f4f5' },
};

const defaultStyleLight = { bg: '#f7f4f560', border: '#f7f4f580', text: '#393348', shadow: '#f7f4f5' };
const defaultStyleDark = { bg: '#f7f4f515', border: '#f7f4f530', text: '#393348', shadow: '#f7f4f5' };

export default function Publications() {
  const [isDarkMode, setIsDarkMode] = useState(false);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      const darkMode =
        window.matchMedia &&
        window.matchMedia('(prefers-color-scheme: dark)').matches;
      setIsDarkMode(darkMode);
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
          <div className={`mb-8 font-semibold text-2xl ${serif.className} text-center text-[#2f4488] dark:text-[#e3f0f2]`}>
            {topic.name}
          </div>
          <div className="flex flex-col gap-12 md:gap-6">
            {topic.papers.map((publication) => (
              <div
                key={publication.subtitle}
                className="flex flex-col md:flex-row-reverse items-start w-full gap-4 md:gap-8"
              >
                {/* Image */}
                {(() => {
                  const styles = isDarkMode ? venueStylesDark : venueStylesLight;
                      const defaultStyle = isDarkMode ? defaultStyleDark : defaultStyleLight;
                      const style = styles[publication.venue] || defaultStyle;
                  return (
                    <div
                      className="max-w-[400px] md:w-[260px] md:min-w-[260px]"
                      style={{
                        filter: `drop-shadow(0 2px 4px ${style.shadow})`,
                      }}
                    >
                      <img
                        className="w-full rounded-sm"
                        src={publication.thumbnail}
                        alt={publication.title}
                      />
                    </div>
                  );
                })()}

                {/* Text content */}
                <div className="flex flex-col gap-1 w-full">
                  {/* Venue */}
                  <div className="flex items-center gap-2">
                    {(() => {
                      const styles = isDarkMode ? venueStylesDark : venueStylesLight;
                      const defaultStyle = isDarkMode ? defaultStyleDark : defaultStyleLight;
                      const style = styles[publication.venue] || defaultStyle;
                      return (
                        <span
                          className="text-sm font-bold px-3 py-1 rounded-full backdrop-blur-md shadow-sm"
                          style={{
                            backgroundColor: style.bg,
                            borderWidth: 1,
                            borderColor: style.border,
                            color: style.text,
                          }}
                        >
                          {publication.venue}{publication.year ? ` ${publication.year}` : ''}
                        </span>
                      );
                    })()}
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
                          className= {author === 'Pan Hao' ? 'underline' : ''}
                          style={{
                            fontWeight: author === 'Pan Hao' ? 640 : 400,
                          }}
                        >
                          {author}
                        </span>
                        <span className="text-zinc-400">
                          {index < publication.authors.length - 1 ? ', ' : ''}
                        </span>
                      </span>
                    ))}
                  </div>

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
                      <p className="text-zinc-400">Coming Soon</p>
                    ) : (
                      publication.resources.map((resource) => (
                        <a
                          key={resource.type}
                          href={resource.link}
                          target="_blank"
                          rel={`${resource.type === 'Paper' ? 'noopener' : ''} noreferrer`}
                          className="
                            text-zinc-400 
                            hover:text-emerald-600 
                            dark:hover:text-emerald-300 
                            transition-all duration-100
                          "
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
