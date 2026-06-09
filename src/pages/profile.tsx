import Links from '@/pages/links';

export default function Profile() {

  return (
    <div className="flex flex-col items-center space-y-2">
      <div className="group w-full max-w-[380px] md:w-[240px] rounded-lg overflow-hidden relative">
        <img
          className="w-full h-[300px] object-cover rounded-lg"
          src="portrait/portrait2026-4.jpg"
          alt="A photo of Pan Hao"
        />
        <div className="mt-2 text-center text-sm opacity-0 group-hover:opacity-100 transition-opacity" style={{ color: 'var(--muted)' }}>
          Minneapolis, 2026
        </div>
      </div>
      <Links />
    </div>
  );
}
