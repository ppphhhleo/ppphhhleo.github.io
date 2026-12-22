const get=s=>document.querySelector(s)
const main=get('main'),model=get('#model'),wait=get('#wait'),scrub=get('#scrub')
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))
const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches
const clock=t=>'0:'+String(Math.floor(t)).padStart(2,'0')
const labels=['灯座','灯身','人物','灯顶','总装','点灯','展灯','金檐','全景']
const titles=['拼搭灯座','装上灯窗','年节人物','搭起灯顶','花灯总装','点亮兔影','展开灯扇','金檐细节','花灯全景']
// Wire the film dialog independently so it also works in the WebGL fallback.
const films=get('#films'),saveVideo=get('#saveVideo')
saveVideo.onclick=()=>films.showModal()
films.onclick=e=>{if(e.target===films)films.close()}
try{
  const {studio,marks,seconds,shot,smooth,openAt,lightAt,slideAt}=await import('./stage.js?v=build1')
  const app=studio(model,{rabbit:true})
  const stages=marks.slice(0,-1)
  const parts=[...app.pieces].sort((a,b)=>a.at-b.at)
  const track=t=>stages.reduce((v,start,i)=>t>=start?i:v,0)
  app.scene.environmentIntensity=.531
  app.scene.children.find(q=>q.isHemisphereLight).intensity=.98
  app.scene.children.find(q=>q.geometry?.parameters?.width===53).material.color.set('#ad7389')
  const pointers=new Map()
  const home={yaw:0,el:0,zoom:1,x:0,y:0,open:1,lit:1}
  const v={...home},target={...home}
  let t=seconds,playing=false,spin=false,rate=1,music=false,scrubbing=false
  let previousTime=-1,chapter=-1,lastTime=0,ticket=0,dirty=true
  let w,h,aw,ah,centerX,centerY,selected=null,followUntil=0
  const frame=()=>{if(!ticket)ticket=requestAnimationFrame(draw)}
  const hint=()=>get('aside').classList.add('shy')
  const chapters=stages.map((start,i)=>{
    const el=document.createElement('button')
    el.textContent=labels[i];el.title=clock(start)+' '+titles[i]
    el.onclick=()=>seek(start)
    get('#chapters').append(el)
    get('#phase').add(new Option(el.title,String(i)))
    if(i)get('.rail').insertAdjacentHTML('beforeend','<i style="left:'+100*start/seconds+'%"></i>')
    return el
  })
  function progress(){
    const index=track(t)
    if(chapter!==index){
      chapter=index
      get('#phase').value=String(index)
      get('#current').textContent=titles[index]
      chapters.forEach((b,i)=>b.setAttribute('aria-current',String(i===index)))
    }
    let lo=0,hi=parts.length
    while(lo<hi){
      const mid=(lo+hi)>>1
      if(parts[mid].at<=t)lo=mid+1
      else hi=mid
    }
    const count=lo.toLocaleString('en-US')+' / '+parts.length.toLocaleString('en-US')+' 块'
    if(get('#count').textContent!==count)get('#count').textContent=count
    get('#clock').textContent=clock(t)
    if(!scrubbing)scrub.value=t.toFixed(2)
    scrub.setAttribute('aria-valuetext',clock(t)+'，'+titles[index]+'，'+count)
    get('#scrubber').style.setProperty('--progress',(t/seconds*100)+'%')
    get('#prev').disabled=t<=0;get('#next').disabled=t>=seconds
  }
  function switches(){
    for(const [id,val,label] of [['wings',target.open>.5,'合上|展开'],['light',target.lit>.5,'熄灯|点亮'],['spin',spin,'暂停|旋转']]){
      const b=get('#'+id),txt=label.split('|')[val?0:1]
      if(b.querySelector('span').textContent!==txt)b.querySelector('span').textContent=txt
      b.setAttribute('aria-label',id==='spin'?(val?'暂停旋转':'自动旋转'):txt)
      b.classList.toggle('on',!!val)
    }
    const unavailable=t<37.54
    get('#wings').disabled=unavailable;get('#light').disabled=unavailable
    main.classList.toggle('night',t>=37.6&&target.lit<.5)
  }
  function sync(){
    switches()
    get('#minus').disabled=target.zoom<=.75
    get('#plus').disabled=target.zoom>=4
    get('#play path').setAttribute('d',playing?'M4 3h6v18H4zM14 3h6v18h-6z':'M5 3v18l16-9z')
    get('#play span').textContent=playing?'暂停拼搭':t===seconds||t===0?'开始拼搭':'继续拼搭'
    get('#play').setAttribute('aria-label',get('#play span').textContent)
    get('#sound').classList.toggle('muted',!music)
    get('#sound').setAttribute('aria-label',music?'关闭配乐':'打开配乐')
    get('#rate').textContent=rate+'×'
    frame()
  }
  function bounds(){
    target.x=clamp(target.x,-.50*aw*Math.max(0,target.zoom-1),.50*aw*Math.max(0,target.zoom-1))
    target.y=clamp(target.y,-.44*ah*Math.max(0,target.zoom-1),.44*ah*Math.max(0,target.zoom-1))
    target.el=clamp(target.el,-1.15,1.32)
  }
  function fit(){
    w=main.clientWidth;h=main.clientHeight
    const footer=get('footer').getBoundingClientRect(),nav=get('nav').getBoundingClientRect()
    const side=nav.height>nav.width
    const room=footer.top
    const inset=side&&w/h<1.38?Math.max(0,w-nav.left):0
    aw=w-inset;ah=Math.max(100,room-(h<680?3:28))
    centerX=(aw-w)/2;centerY=(ah-h)/2+Math.min(9,ah*.016)
    app.renderer.setPixelRatio(Math.min(2.25,devicePixelRatio,Math.sqrt(1750000/(w*h))))
    app.renderer.setSize(w,h,false)
    app.camera.far=1800;app.camera.aspect=w/h;app.camera.updateProjectionMatrix()
    target.x=target.y=0
    dirty=true;frame()
  }
  function selectBrick(b){
    selected=b;followUntil=0
    app.markPiece(b)
    get('#picked').hidden=!b
    get('#marker').hidden=true
    if(!b)return
    hint()
    get('#piece').textContent='第 '+(b.arriveIndex+1).toLocaleString('en-US')+' 块 · '+b.id
    get('#follow').textContent='回看拼入'
  }
  function defaultPose(){
    target.open=v.open=openAt(t);target.lit=v.lit=lightAt(t)
    dirty=true
  }
  function resetView(){
    spin=false
    Object.assign(target,home);Object.assign(v,home)
    defaultPose()
  }
  // Match the film's camera, widening it enough for the viewer's usable area.
  function lens(){
    const l=[...shot(t)]
    const insert=t<32&&t%8>=7&&t%8<(t<24?7.8:7.9)
    let width
    if(t>=53){
      const u=smooth(t,53,56)
      l[1]+=.138*u;l[2]-=.008*u;l[3]=0;l[5]*=1-u
      width=42.4
    }else if(t<31.9){
      if(insert)width=[33,25,41,35][Math.floor(t/8)]
      else width=77
    }else if(t<38){
      width=84-48*smooth(t,31.96,34.42)
    }else if(t<41.1)width=17.7
    else if(t<42.2)width=11
    else if(t<44)width=10.2
    else if(t<46.15)width=42
    else if(t<50)width=16.1
    else width=19
    const vertical=t>=53?42.4:l[6]*(t<38?1.055:1.03)
    l[6]=Math.max(vertical*h/ah,width*h/aw)
    return l
  }
  function onPosition(p){
    const marker=get('#marker')
    marker.hidden=t>32||Math.abs(p.x)>1||Math.abs(p.y)>1||Math.abs(p.z)>1
    if(!marker.hidden)marker.style.transform='translate('+((p.x+1)*w*.5)+'px,'+((1-p.y)*h*.5)+'px)'
  }
  function draw(now){
    ticket=0
    if(films.open)return
    const delta=Math.max(0,(now-lastTime)/1000)
    const dt=Math.min(.1,delta)
    lastTime=now
    if(playing&&!document.hidden){
      t=Math.min(followUntil||seconds,t+Math.min(.35,delta)*rate)
      if(voice&&context.state==='running'){
        const trackTime=offset+(context.currentTime-started)*rate
        if(Math.abs(trackTime-t)>.15)audioSync()
      }
      defaultPose()
      if(t>=(followUntil||seconds)){
        playing=false;silence()
        if(followUntil){followUntil=0;get('#follow').textContent='回看拼入'}
        sync()
      }
    }
    if(spin&&!document.hidden)target.yaw+=dt*.46
    let moving=false
    const oldOpen=v.open
    bounds()
    for(const key in v){
      const delta=target[key]-v[key]
      const k=key==='open'?6.6:key==='lit'?9:pointers.size?45:14
      v[key]+=delta*(reduced?1:1-Math.exp(-dt*k))
      if(Math.abs(target[key]-v[key])<(['x','y'].includes(key)?.2:.0009))v[key]=target[key]
      else moving=true
    }
    const l=lens()
    app.camera.setViewOffset(w,h,-centerX-v.x,-centerY-v.y,w,h)
    app.draw(t,{interactive:true,ambient:false,lens:l,az:v.yaw,el:v.el,open:v.open,light:v.lit,
      slide:slideAt(t),zoom:v.zoom,alsoPile:t<31,highlight:selected,onPosition,rebuild:dirty||oldOpen!==v.open||previousTime!==t})
    if(previousTime!==t){progress();switches()}
    previousTime=t
    dirty=false
    if((moving||spin||playing)&&!document.hidden)frame()
  }
  // Decode the track once. A slow download cannot stall the 3D clock or
  // make a later chapter start playing music from an earlier one.
  let context,buffer,voice,file,decoding,started=0,offset=0
  function loadTrack(){
    return file??=fetch('./score.m4a?v=2',{priority:'low'}).then(res=>{
      if(!res.ok)throw Error('Score unavailable')
      return res.arrayBuffer()
    }).catch(()=>{file=null;return null})
  }
  if(!navigator.connection?.saveData)setTimeout(loadTrack,450)
  function silence(){
    if(!voice)return
    voice.stop()
    voice.disconnect()
    voice=null
  }
  function audioSync(){
    silence()
    if(!playing||!music||!buffer||document.hidden||films.open||t>=seconds)return
    if(context.state!=='running')context.resume().catch(()=>{})
    const node=context.createBufferSource()
    node.buffer=buffer
    node.playbackRate.value=rate
    node.connect(context.destination)
    offset=t;started=context.currentTime
    node.start(0,t)
    voice=node
  }
  async function toggleMusic(){
    music=!music;sync()
    const button=get('#sound')
    if(!music){button.removeAttribute('aria-busy');silence();return}
    try{
      context??=new (window.AudioContext||window.webkitAudioContext)()
      const ready=context.resume()
      if(!buffer){
        button.setAttribute('aria-busy','true')
        decoding??=loadTrack().then(bytes=>{
          if(!bytes)throw Error('Score unavailable')
          return context.decodeAudioData(bytes)
        })
        buffer=await decoding
      }
      await ready
      button.removeAttribute('aria-busy')
      audioSync()
    }catch{
      button.removeAttribute('aria-busy')
      file=null;decoding=null;music=false
      sync()
    }
  }
  function pause(){
    spin=false;playing=false;silence()
    if(followUntil){followUntil=0;get('#follow').textContent='回看拼入'}
    sync()
  }
  function seek(value,keepPlaying=playing){
    t=clamp(value,0,seconds)
    playing=!!keepPlaying&&t<seconds
    selectBrick(null);resetView();hint();progress();sync()
    lastTime=performance.now()
    if(!scrubbing)audioSync()
  }
  function play(){
    if(playing){pause();return}
    if(t===seconds||t===0||selected||spin){seek(t===seconds?0:t,false)}
    selectBrick(null);hint();resetView();playing=true
    lastTime=performance.now()
    audioSync();sync()
  }
  get('#play').onclick=play
  saveVideo.addEventListener('click',silence)
  films.onclose=()=>{
    lastTime=performance.now()
    audioSync()
    frame()
  }
  get('#phase').onchange=e=>seek(stages[+e.target.value])
  get('#prev').onclick=()=>seek(stages[Math.max(0,track(t)-(t-stages[track(t)]>.65?0:1))])
  get('#next').onclick=()=>seek(marks[track(t)+1])
  get('#fullModel').onclick=()=>seek(seconds,false)
  get('#speed').onchange=e=>{rate=+e.target.value;audioSync();sync()}
  get('#sound').onclick=toggleMusic
  get('#clear').onclick=()=>{pause();selectBrick(null)}
  get('#follow').onclick=()=>{
    if(!selected)return
    if(followUntil&&playing){pause();return}
    t=Math.max(0,selected.lift-.18)
    followUntil=selected.at+.002
    get('#follow').textContent='暂停'
    resetView();hint();playing=true;lastTime=performance.now()
    progress();sync();audioSync()
  }
  let resume=false
  scrub.onpointerdown=e=>{
    scrubbing=true;resume=playing;pause()
    scrub.setPointerCapture(e.pointerId)
  }
  scrub.oninput=()=>seek(Number(scrub.value),!scrubbing&&playing)
  const release=()=>{
    if(!scrubbing)return
    scrubbing=false;seek(Number(scrub.value),resume)
  }
  scrub.onpointerup=scrub.onpointercancel=scrub.onlostpointercapture=release
  function interrupt(){
    hint()
    if(playing||spin)pause()
    if(selected){selectBrick(null);frame()}
  }
  const zoomTo=(z,x=w/2+centerX,y=h/2+centerY)=>{
    const factor=clamp(z,.75,4)/target.zoom
    target.x=target.x*factor+(x-w/2-centerX)*(1-factor)
    target.y=target.y*factor+(y-h/2-centerY)*(1-factor)
    target.zoom=clamp(z,.75,4)
    bounds();sync()
  }
  get('#wings').onclick=()=>{interrupt();if(t<53)seek(seconds,false);target.open=1-target.open;sync()}
  get('#light').onclick=()=>{interrupt();if(t<53)seek(seconds,false);target.lit=1-target.lit;sync()}
  get('#spin').onclick=()=>{const turn=!spin;interrupt();spin=turn;sync()}
  get('#reset').onclick=()=>{interrupt();resetView();sync();get('aside').classList.remove('shy')}
  get('#minus').onclick=()=>{interrupt();zoomTo(target.zoom/1.32)}
  get('#plus').onclick=()=>{interrupt();zoomTo(target.zoom*1.32)}
  let tap=null,prev=null
  const pair=()=>{
    const [a,b]=Array.from(pointers.values())
    if(!b)return
    return {x:(a.x+b.x)*.5,y:(a.y+b.y)*.5,d:Math.max(4,Math.hypot(a.x-b.x,a.y-b.y))}
  }
  model.onpointerdown=e=>{
    e.preventDefault()
    if(pointers.size>=2)return
    model.setPointerCapture(e.pointerId)
    pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})
    interrupt()
    tap=pointers.size===1?{x:e.clientX,y:e.clientY,t:e.timeStamp}:null
  }
  model.onpointermove=e=>{
    const p=pointers.get(e.pointerId)
    if(!p)return
    const a=pair(),dx=e.clientX-p.x,dy=e.clientY-p.y
    p.x=e.clientX;p.y=e.clientY
    if(tap&&Math.hypot(p.x-tap.x,p.y-tap.y)>6)tap=null
    if(a){
      const b=pair()
      zoomTo(target.zoom*b.d/a.d,a.x,a.y)
      target.x+=b.x-a.x;target.y+=b.y-a.y
    }else if(e.shiftKey||e.buttons===2){
      target.x+=dx;target.y+=dy
    }else{
      target.yaw-=dx*4.4/Math.min(aw,ah)/Math.sqrt(target.zoom)
      target.el+=dy*2.6/Math.min(aw,ah)/Math.sqrt(target.zoom)
    }
    bounds();frame()
  }
  model.onpointerup=e=>{
    pointers.delete(e.pointerId)
    if(tap&&e.timeStamp-tap.t<360){
      if(prev&&tap.t-prev.t<360&&Math.hypot(tap.x-prev.x,tap.y-prev.y)<35){
        zoomTo(target.zoom>1.25?1:2.15,tap.x,tap.y);prev=null
      }else{
        prev=tap
        const b=app.pick(tap.x/w*2-1,1-tap.y/h*2)
        if(b){selectBrick(b);frame()}
      }
    }
    tap=null
  }
  model.onpointercancel=model.onlostpointercapture=e=>{pointers.delete(e.pointerId);tap=null}
  model.oncontextmenu=e=>e.preventDefault()
  model.addEventListener('wheel',e=>{e.preventDefault();interrupt();zoomTo(target.zoom*Math.exp(-e.deltaY*.0019),e.clientX,e.clientY)},{passive:false})
  model.onkeydown=e=>{
    const acts={ArrowLeft:()=>target.yaw+=.21,ArrowRight:()=>target.yaw-=.21,ArrowDown:()=>target.el+=.12,ArrowUp:()=>target.el-=.12,'=':()=>get('#plus').click(),'+':()=>get('#plus').click(),'-':()=>get('#minus').click(),Home:()=>get('#reset').click()}
    if(acts[e.key]){e.preventDefault();interrupt();acts[e.key]();sync()}
  }
  addEventListener('keydown',e=>{
    if(films.open||e.defaultPrevented||['INPUT','BUTTON','SELECT'].includes(e.target.tagName))return
    if(e.code==='Space'){e.preventDefault();play()}
    if(e.code==='ArrowRight')seek(t+.5)
    if(e.code==='ArrowLeft')seek(t-.5)
    if(e.code==='Escape')interrupt()
  })
  addEventListener('resize',fit)
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();else frame()})
  model.addEventListener('webglcontextrestored',()=>{dirty=true;frame()})
  fit();sync()
  cancelAnimationFrame(ticket);draw(performance.now())
  main.classList.add('done');wait.hidden=true
} catch(error){
  console.error(error)
  wait.innerHTML='<img alt="乐高花灯" src="./lantern.webp"><p>请用支持 WebGL 2 的浏览器打开互动花灯</p>'
  wait.append(saveVideo)
  get('.controls').hidden=true
}
