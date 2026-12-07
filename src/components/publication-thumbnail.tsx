'use client';

import { X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

export default function PublicationThumbnail({ src, title, inset }: {
  src: string;
  title: string;
  inset?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [preview, setPreview] = useState<{ top: number; left: number; width: number } | null>(null);
  const showingPreview = preview !== null;

  useEffect(() => {
    if (!showingPreview) return;

    function hidePreview() {
      setPreview(null);
    }

    function dismiss(event: KeyboardEvent) {
      if (event.key === 'Escape') hidePreview();
    }

    window.addEventListener('keydown', dismiss);
    window.addEventListener('scroll', hidePreview);
    window.addEventListener('resize', hidePreview);
    return () => {
      window.removeEventListener('keydown', dismiss);
      window.removeEventListener('scroll', hidePreview);
      window.removeEventListener('resize', hidePreview);
    };
  }, [showingPreview]);

  return (
    <>
      <button
        type="button"
        className="teaser-frame relative block w-full cursor-zoom-in rounded-2xl border border-[color:var(--thumb-border)] p-[3px] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[color:var(--link-hover)]"
        aria-label={`Enlarge teaser for ${title}`}
        aria-haspopup="dialog"
        onPointerEnter={(event) => {
          if (event.pointerType !== 'mouse' || !window.matchMedia('(min-width: 768px)').matches) return;

          const { top, left, right, width, height } = event.currentTarget.getBoundingClientRect();
          const viewportWidth = document.documentElement.clientWidth;
          const gutter = 16;
          const preferredWidth = Math.min(592, viewportWidth * 0.67);
          const fitsBeside = viewportWidth - right - gutter >= preferredWidth;
          const previewWidth = Math.min(preferredWidth, Math.max(width * 1.4, viewportWidth - left - gutter));
          const previewLeft = fitsBeside ? right : Math.min(left, viewportWidth - gutter - previewWidth);

          // Reserve space for half the preview's maximum height, padding, and a viewport margin.
          const edgeSpace = window.innerHeight * 0.24 + 24;
          const center = Math.max(edgeSpace, Math.min(top + height / 2, window.innerHeight - edgeSpace));
          setPreview({ top: center - top, left: previewLeft - left, width: previewWidth });
        }}
        onPointerLeave={() => setPreview(null)}
        onClick={() => {
          setPreview(null);
          dialog.current?.showModal();
        }}
      >
        <img
          className={`block w-full rounded-xl bg-white ${inset ? 'p-4' : ''}`}
          src={src}
          alt={title}
        />
        {preview && (
          <span className="absolute z-10 block -translate-y-1/2 rounded-2xl border border-[color:var(--thumb-border)] bg-white p-3 shadow-xl" style={preview} aria-hidden="true">
            <img className="block max-h-[48vh] w-full object-contain" src={src} alt="" />
          </span>
        )}
      </button>

      <dialog
        ref={dialog}
        aria-label={`Teaser for ${title}`}
        className="m-auto max-h-[calc(100dvh-2rem)] w-max max-w-[calc(100vw-2rem)] rounded-2xl border border-[color:var(--thumb-border)] bg-white p-0 text-slate-900 shadow-xl backdrop:bg-slate-950/75"
        onClick={(event) => {
          if (event.target === event.currentTarget) event.currentTarget.close();
        }}
      >
        <div className="flex flex-col gap-2 p-3 sm:p-4">
          <div className="flex items-center justify-between gap-4">
            <p className="text-sm font-semibold">{title}</p>
            <button type="button" className="shrink-0 rounded-full p-2 hover:bg-slate-100" aria-label="Close teaser" onClick={() => dialog.current?.close()}>
              <X className="size-5" aria-hidden="true" />
            </button>
          </div>
          <img className="max-h-[calc(100dvh-7rem)] max-w-full self-center object-contain" src={src} alt={`${title} teaser`} />
        </div>
      </dialog>
    </>
  );
}
