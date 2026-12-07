export interface Paper {
  title: string;
  subtitle: string;
  summary: string;
  type: 'publication' | 'demo';
  authors: string[];
  venue: string;
  year: string;
  resources: {
    type: string;
    link: string;
  }[];
  thumbnail: string;
  thumbnailInset?: boolean;
  video?: { kind: 'file'; src: string } | { kind: 'youtube'; id: string };
  award: string;
  note: string;
  tags: ('AI' | 'VIS' | 'HCI' | 'portfolio')[];
}

export const papers: Paper[] = [
  {
    title: 'Do AI Agents Really Conduct Visual Analytics?',
    subtitle: 'Tracing Hidden Trajectories Behind Successful Answers',
    summary: 'Auditing the faithfulness and legibility of AI agent in open-ended visual analytics.',
    type: 'publication',
    authors: ['Hao Pan', 'Jacob Sun', 'Rishi Selvakumaran', 'Qianwen Wang'],
    venue: 'Preprint',
    year: '2026',
    resources: [
      {
        type: 'Project',
        link: 'https://ppphhhleo.github.io/webVA-agent-traces/',
      },
    ],
    thumbnail: '/thumbnails/agent-traces-teaser.png',
    thumbnailInset: true,
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS', 'HCI'],
  },
  {
    title: 'Beyond Chat and Clicks',
    subtitle: 'GUI Agents for In-Situ Assistance via Live Interface Transformation',
    summary: 'Situated assistance via three GUI agent operations by modifying live interfaces: mutate, insert, and recompose.',
    type: 'publication',
    authors: ['Hao Pan', 'Rishi Selvakumaran*', 'Jacob Sun*', 'Qianwen Wang'],
    venue: 'Preprint',
    year: '2026',
    resources: [
      {
        type: 'Paper',
        link: 'https://arxiv.org/abs/2604.14668',
      },
      {
        type: 'Project',
        link: 'https://visual-intelligence-umn.github.io/DOMSteer/',
      },
    ],
    thumbnail: '/thumbnails/domsteer.png',
    video: { kind: 'file', src: '/videos/domsteer-demo.mp4' },
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS', 'HCI'],
  },
  {
    title: 'FlowForge',
    subtitle: 'Guiding the Creation of Multi-agent Workflows with Design Space Visualization as a Thinking Scaffold',
    summary: 'Exploring agentic workflows through a hierarchical and interactive design space.',
    type: 'publication',
    authors: ['Hao Pan', 'Dongyeop Kang','Nick Hinds','Qianwen Wang'],
    venue: 'VIS',
    year: '2025',
    resources: [
      {
        type: 'Paper',
        link: `http://arxiv.org/abs/2507.15559`,
      },
      {
        type: 'Project',
        link: 'https://visual-intelligence-umn.github.io/FlowForge/#/',
      },  
      // {
      //   type: 'DOI',
      //   link: `https://arxiv.org/abs/2404.06733`,
      // },
      // {
      //   type: 'Video',
      //   link: `https://www.youtube.com/watch?v=jfC0G34mLz0`,
      // },
    ],
    thumbnail: '/thumbnails/flowforge-layers.png',
    video: { kind: 'file', src: '/videos/flowforge-vis.mp4' },
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS', 'HCI'],
  },
  {
    title: 'Scaling Unverifiable Rewards',
    subtitle: 'A Case Study on Visual Insights',
    summary: 'Scaling AI training for tasks whose quality is hard to verify, using visual insights as a case study.',
    type: 'publication',
    authors: ['Shuyu Gan', 'James Mooney', 'Hao Pan', 'Renxiang Wang', 'Mingyi Hong', 'Qianwen Wang', 'Dongyeop Kang'],
    venue: 'ACL Findings',
    year: '2026',
    resources: [
      {
        type: 'Paper',
        link: 'https://arxiv.org/abs/2512.22650',
      },
      {
        type: 'Project',
        link: 'https://minnesotanlp.github.io/insight-scaling-webpage/',
      },
    ],
    thumbnail: '/thumbnails/insight-scaling.png',
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS'],
  },
  {
    title: 'Incremental XAI',
    subtitle: 'Memorable Understanding of AI with Incremental Explanations',
    summary: "Enhancing people's memorability and understanding of AI via incremental explanations.",
    type: 'publication',
    authors: ['Jessica Bo', 'Hao Pan', 'Brian Lim'],
    venue: 'CHI',
    year: '2024',
    resources: [
      {
        type: 'Paper',
        link: `https://arxiv.org/pdf/2404.06733`,
      },
      {
        type: 'DOI',
        link: `https://arxiv.org/abs/2404.06733`,
      },
    ],
    thumbnail: '/thumbnails/incremental-xai.jpg',
    video: { kind: 'youtube', id: 'jfC0G34mLz0' },
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'HCI'],
  },
  // {
  //   title: 'Augmented Reality Visualization for Cultural and Tourist Attractions',
  //   subtitle: '',
  //   type: 'demo',
  //   authors: ['Hao Pan', 'Wu Chao', 'Wu Liuyang', 'Fan Hong'],
  //   venue: 'Chinese Software Patent',
  //   year: '',
  //   resources: [
  //   ],
  //   thumbnail: '/thumbnails/cultural-ar.png',
  //   award: '',
  //   note: '',
  //   tags: ['portfolio'],
  // },

  
]
