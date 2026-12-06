import { serif } from '@/app/fonts';

export default function NewsPage() {
  return (
    <div className="flex flex-col gap-5 mt-20">
      <div className={`mb-1 font-semibold text-[1.5rem] ${serif.className} text-center text-[#2f4488] dark:text-[#ffc242]`}>
        What&apos;s new
      </div>
      <div className="flex flex-col gap-2 text-[0.95rem]">

        <p>
          2026/11 - Served as a student volunteer at the IEEE VIS 2026 Tianjin satellite and hosted the second{' '}
          <a href="https://visxgenai.github.io/" target="_blank" rel="noopener noreferrer" className="underline">VISxGenAI workshop</a>{' '}
          in Boston.
        </p>

        <p>
            2025/07 - <a href="https://arxiv.org/abs/2507.15559" target="_blank" rel="noopener noreferrer" className="underline">FlowForge</a>{" "}
            is accepted to VIS&apos;25, Vienna, Austria.
        </p>

        <p>
          2025/06 - Our workshop on {" "}
          <a href="https://visxgenai.github.io/" target="_blank" className="underline">GenAI, Agents, and the Future of VIS</a>{" "}
          is calling for participation on <b>short papers and challenges</b>!
        </p>
        <p>
          2024/09 - Received the GAGE fellowship from College of Science & Engineering.
        </p>
        <p>
          2024/08 - Started my PhD at University of Minnesota, Twin Cities!
        </p>
        <p>
          2024/01 - <a href="https://arxiv.org/abs/2404.06733" target="_blank" rel="noopener noreferrer" className="underline">Incremental XAI</a>{" "}
          at NUS is accepted to CHI&apos;24.
        </p>
        <p>
          2023/06 - I graduated from Wuhan University ❀
        </p>
      </div>
    </div>
  );
}
