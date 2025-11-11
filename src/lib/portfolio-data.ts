export interface Paper {
  title: string;
  subtitle: string;
  type: 'publication' | 'demo';
  authors: string[];
  venue: string;
  resources: {
    type: string;
    link: string;
  }[];
  thumbnail: string;
  award: string;
  note: string;
  tags: ('visualization' | 'human-ai' | 'xai' | 'portfolio')[];
}

export const papers: Paper[] = [
  {
    title: 'FlowForge',
    subtitle: 'Guiding the Creation of Multi-agent Workflows with Design Space Visualization as a Thinking Scaffold',
    type: 'publication',
    authors: ['Pan Hao', 'Dongyeop Kang','Nick Hinds','Qianwen Wang'],
    venue: 'VIS 2025',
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
    thumbnail: '/thumbnails/flowforge.png',
    award: '',
    note: '',
    tags: ['portfolio'],
  },
  {
    title: 'Incremental XAI',
    subtitle: 'Memorable Understanding of AI with Incremental Explanations',
    type: 'publication',
    authors: ['Jessica Bo', 'Pan Hao', 'Brian Lim'],
    venue: 'CHI 2024',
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
    tags: ['portfolio'],
  },
  // {
  //   title: 'Augmented Reality Visualization for Cultural and Tourist Attractions',
  //   subtitle: '',
  //   type: 'demo',
  //   authors: ['Pan Hao', 'Wu Chao', 'Wu Liuyang', 'Fan Hong'],
  //   venue: 'Chinese Software Patent',
  //   resources: [
  //   ],
  //   thumbnail: '/thumbnails/cultural-ar.png',
  //   award: '',
  //   note: '',
  //   tags: ['portfolio'],
  // },

  
]
