import { serif, chinese, notoSerifSC } from '@/app/fonts';
import Tag from '@/components/tag';
import Profile from '@/pages/profile';
import Links from '@/pages/links';
import Email from '@/components/email';
import Names from '@/components/names';
import Pin from '@/pages/pin';
import TechnicalTerm from '@/components/technical-term';

export default function About() {
  
  return (
    <div className="flex flex-col gap-6">
      <div className="w-full flex flex-col md:flex-row gap-8 justify-start">
        <Profile />
        <div className="w-full flex flex-col gap-4 text-[0.95rem]">
          <Names />
          {/* <div className="flex flex-col gap-1">
            <h1 className={`font-semibold text-4xl ${serif.className}`}>
              Pan Hao <span className={`${chinese.className} text-4xl pl-10`}>潘 昊</span>
            </h1>
            
          </div> */}
          <p>
            Hi! I&apos;m Pan Hao, and I go by <span className={`${notoSerifSC.className}`}>潘 昊</span> in Chinese. I&apos;m a 2nd year Computer Science Ph.D. student at{' '}
            University of Minnesota, Twin Cities, working
            with <Tag name="qianwen">Qianwen Wang</Tag> as a member of the{' '}
            Visual Intelligence Lab. 
          </p>

          <p>
            My research centers on <TechnicalTerm tone="rose">Human-AI Interaction</TechnicalTerm>, where I build
            interactivity that helps people intuitively engage with <TechnicalTerm tone="blue">agentic
            systems</TechnicalTerm> across the interaction lifecycle for <TechnicalTerm tone="green">reliable alignment</TechnicalTerm>: designing, situating, auditing, and steering AI.
          </p>
          <p>
            I received my B.Eng degree at Wuhan University. I’m
            honored to have worked with <Tag name="brian">Brian Lim</Tag>,
            National University of Singapore in <TechnicalTerm tone="amber">Explainable AI</TechnicalTerm>; and {' '}
            <Tag name="fan">Fan Hong</Tag> at Wuhan University in <TechnicalTerm tone="cyan">Cultural
            Tourism AR Visualization</TechnicalTerm>.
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
