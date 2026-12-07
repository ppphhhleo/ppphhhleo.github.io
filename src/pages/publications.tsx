'use client';

import { serif } from '@/app/fonts';
import PublicationThumbnail from '@/components/publication-thumbnail';
import { papers, type Paper } from '@/lib/portfolio-data';
import { ChevronDown } from 'lucide-react';
import { useEffect, useId, useState } from 'react';

const venueColorVar: Record<string, string> = {
  Preprint: 'var(--badge-preprint)',
  VIS: 'var(--badge-vis)',
  CHI: 'var(--badge-chi)',
  'ACL Findings': 'var(--badge-acl-findings)',
};

const VIDEO_TRANSITION_MS = 200;

function PublicationVideo({ id, title, video, expanded }: {
  id: string;
  title: string;
  video: NonNullable<Paper['video']>;
  expanded: boolean;
}) {
  const [keepPlayer, setKeepPlayer] = useState(false);

  useEffect(() => {
    if (expanded) {
      setKeepPlayer(true);
    } else if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setKeepPlayer(false);
    } else if (keepPlayer) {
      const timeout = window.setTimeout(() => setKeepPlayer(false), VIDEO_TRANSITION_MS);
      return () => window.clearTimeout(timeout);
    }
  }, [expanded, keepPlayer]);

  return (
    <div
      id={id}
      aria-hidden={!expanded}
      className={`col-span-full grid min-w-0 self-start transition-[grid-template-rows,opacity] ease-out motion-reduce:transition-none ${expanded ? 'grid-rows-[1fr] opacity-100' : 'pointer-events-none grid-rows-[0fr] opacity-0'}`}
      style={{ transitionDuration: `${VIDEO_TRANSITION_MS}ms` }}
    >
      <div className="min-h-0 overflow-hidden">
        {(expanded || keepPlayer) && (
          <div className="pt-4">
            {video.kind === 'youtube' ? (
              <>
                <iframe
                  className="block aspect-video min-h-[200px] w-full rounded-2xl border border-[color:var(--thumb-border)]"
                  src={`https://www.youtube-nocookie.com/embed/${video.id}`}
                  title={`${title} video on YouTube`}
                  referrerPolicy="strict-origin-when-cross-origin"
                  allow="encrypted-media; picture-in-picture"
                  allowFullScreen
                  tabIndex={expanded ? undefined : -1}
                />
                <a
                  className="mt-2 inline-block text-sm text-[color:var(--muted)] underline hover:text-[color:var(--link-hover)]"
                  href={`https://www.youtube.com/watch?v=${video.id}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  tabIndex={expanded ? undefined : -1}
                >
                  Watch on YouTube
                </a>
              </>
            ) : (
              <video
                className="block w-full rounded-2xl border border-[color:var(--thumb-border)]"
                src={video.src}
                controls
                playsInline
                preload="metadata"
                tabIndex={expanded ? undefined : -1}
                aria-label={`${title} demo`}
              >
                <a href={video.src} tabIndex={expanded ? undefined : -1}>Watch the demo</a>
              </video>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function Publications() {
  const [visibleItems, setVisibleItems] = useState<Set<number>>(new Set());
  const [openVideo, setOpenVideo] = useState<string | null>(null);
  const videoId = useId();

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
                className="relative grid w-full items-start hover:z-10 md:grid-cols-[minmax(0,1fr)_auto] md:gap-x-8"
                style={{
                  opacity: visibleItems.has(index) ? 1 : 0,
                  transform: visibleItems.has(index) ? 'translateY(0)' : 'translateY(20px)',
                  transition: 'opacity 0.5s ease-out, transform 0.5s ease-out',
                }}
              >
                {/* Image */}
                <div
                  className="mb-4 w-full max-w-[420px] md:col-start-2 md:row-start-1 md:mb-0 md:w-[300px]"
                >
                  <PublicationThumbnail
                    src={publication.thumbnail}
                    title={publication.title}
                    inset={publication.thumbnailInset}
                  />
                </div>

                {/* Text content */}
                <div className="flex w-full flex-col gap-1 md:col-start-1 md:row-start-1">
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
                        {publication.title}{publication.title.endsWith('?') ? ' ' : ': '}{publication.subtitle}
                      </>
                    ) : publication.title ? (
                      <>{publication.title}</>
                    ) : (
                      <>{publication.subtitle}</>
                    )}
                  </h3>

                  {/* Authors */}
                  {publication.authors.length > 0 && <div>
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
                  </div>}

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
                  <div className="flex flex-wrap gap-x-10 gap-y-2">
                    {publication.resources.length === 0 && !publication.video ? (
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
                    {publication.video && (
                      <button
                        type="button"
                        aria-expanded={openVideo === publication.subtitle}
                        aria-controls={`${videoId}-${index}`}
                        className="group inline-flex items-center gap-1 text-[color:var(--muted)] transition-colors duration-100 hover:text-[color:var(--link-hover)] focus-visible:underline aria-expanded:underline"
                        onClick={() => setOpenVideo((current) => current === publication.subtitle ? null : publication.subtitle)}
                      >
                        Video
                        <ChevronDown aria-hidden="true" className="size-3.5 transition-transform duration-200 ease-out group-aria-expanded:rotate-180 motion-reduce:transition-none" />
                      </button>
                    )}
                  </div>

                </div>
                {publication.video && (
                  <PublicationVideo
                    id={`${videoId}-${index}`}
                    title={publication.title}
                    video={publication.video}
                    expanded={openVideo === publication.subtitle}
                  />
                )}
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
