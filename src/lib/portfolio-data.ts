export interface Paper {
  title: string;
  subtitle: string;
  type: 'publication' | 'demo';
  authors: string[];
  venue: string;
  year: string;
  resources: {
    type: string;
    link: string;
  }[];
  thumbnail: string;
  thumbnailSize?: 'default' | 'large';
  award: string;
  note: string;
  tags: ('AI' | 'VIS' | 'HCI' | 'portfolio')[];
}

export const papers: Paper[] = [
  {
    title: 'Beyond Chat and Clicks',
    subtitle: 'GUI Agents for In-Situ Assistance via Live Interface Transformation',
    type: 'publication',
    authors: ['Pan Hao', 'Rishi Selvakumaran*', 'Jacob Sun*', 'Qianwen Wang'],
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
    thumbnailSize: 'large',
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS', 'HCI'],
  },
  {
    title: 'FlowForge',
    subtitle: 'Guiding the Creation of Multi-agent Workflows with Design Space Visualization as a Thinking Scaffold',
    type: 'publication',
    authors: ['Pan Hao', 'Dongyeop Kang','Nick Hinds','Qianwen Wang'],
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
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'VIS', 'HCI'],
  },
  {
    title: 'Scaling Unverifiable Rewards',
    subtitle: 'A Case Study on Visual Insights',
    type: 'publication',
    authors: ['Shuyu Gan', 'James Mooney', 'Pan Hao', 'Renxiang Wang', 'Mingyi Hong', 'Qianwen Wang', 'Dongyeop Kang'],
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
    type: 'publication',
    authors: ['Jessica Bo', 'Pan Hao', 'Brian Lim'],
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
      {
        type: 'Video',
        link: `https://www.youtube.com/watch?v=jfC0G34mLz0`,
      },
    ],
    thumbnail: '/thumbnails/incremental-xai.jpg',
    award: '',
    note: '',
    tags: ['portfolio', 'AI', 'HCI'],
  },
  // {
  //   title: 'Augmented Reality Visualization for Cultural and Tourist Attractions',
  //   subtitle: '',
  //   type: 'demo',
  //   authors: ['Pan Hao', 'Wu Chao', 'Wu Liuyang', 'Fan Hong'],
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
