import { serif, chinese, notoSerifSC } from '@/app/fonts';
import Tag from '@/components/tag';
import Profile from '@/pages/profile';
import Links from '@/pages/links';
import Email from '@/components/email';
import Names from '@/components/names';
import Pin from '@/pages/pin';

export default function About() {
  
  return (
    <div className="flex flex-col gap-6">
      <div className="w-full flex flex-col md:flex-row gap-8 justify-start">
        <Profile />
        <div className="w-full flex flex-col gap-4">
          <Names />
          {/* <div className="flex flex-col gap-1">
            <h1 className={`font-semibold text-4xl ${serif.className}`}>
              Pan Hao <span className={`${chinese.className} text-4xl pl-10`}>潘 昊</span>
            </h1>
            
          </div> */}
          <p>
            Hi! I'm Pan Hao, and I go by <span className={`${notoSerifSC.className}`}>潘 昊</span> in Chinese. I'm a second-year Ph.D. student at{' '}
            University of Minnesota, Twin Cities, College of Science and Engineering, working
            with <Tag name="qianwen">Qianwen Wang</Tag> as a member of the{' '}
            Visual Intelligence Lab. 
          </p>

          <p>
            My research centers around Human–AI Collaboration by designing and
            developing novel interactive visualizations and interfaces that make
            people intuitively engage with <b>Generative AI and LLM Agents (computer-user, GUI-based)</b> that deliver adaptive and just-in-time guidance in professional scenarios,
            including visual analytics and design authoring. 
          </p>
          <p>
            I received my B.Eng degree at Wuhan University. I’m
            honored to have worked with <Tag name="brian">Brian Lim</Tag>,
            National University of Singapore in Explainable AI; and {' '}
            <Tag name="fan">Fan Hong</Tag> at Wuhan University in Cultural
            Tourism AR Visualization. 
          </p>
          <p>
            Please reach out if you think we share ideas {':) '}          
            <Email />        
            {/* <Pin /> */}
          </p>

        </div>
      </div>
    </div>
  );
}
