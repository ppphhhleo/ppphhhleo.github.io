'use client';

import { serif } from '@/app/fonts';
import { papers } from '@/lib/portfolio-data';
import { useEffect, useState } from 'react';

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

  const portfolio = [
    {
      name: 'Portfolio',
      papers: papers.filter((paper) => paper.tags.includes('portfolio')),
    },
  ];

  return (
    <div className="flex flex-col gap-25 mt-25">
      {portfolio.map((topic) => (
        <div key={topic.name}>
          <div className={`mb-8 font-semibold text-2xl ${serif.className} text-center`}>
            {topic.name}
          </div>
          <div className="flex flex-col gap-12 md:gap-6">
            {topic.papers.map((publication) => (
              <div
                key={publication.subtitle}
                className="flex flex-col md:flex-row-reverse items-start w-full gap-4 md:gap-8"
              >
                {/* Image */}
                <div className="max-w-[400px] md:w-[260px] md:min-w-[260px] border border-zinc-100 overflow-hidden rounded-sm">
                  <img
                    className="w-full"
                    src={publication.thumbnail}
                    alt={publication.title}
                  />
                </div>

                {/* Text content */}
                <div className="flex flex-col gap-1 w-full">
                  {/* Venue */}
                  <h3 className="text-[1.15rem] text-zinc-600">
                    {publication.venue}
                  </h3>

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
