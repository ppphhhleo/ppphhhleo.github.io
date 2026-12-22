const get=s=>document.querySelector(s)
const main=get('main'),model=get('#model'),wait=get('#wait')
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))
const motion=matchMedia('(prefers-reduced-motion:reduce)').matches
try {
  const {studio}=await import('./stage.js')
  const app=studio(model,{rabbit:true})
  app.scene.environmentIntensity=.531
  app.scene.children.find(q=>q.isHemisphereLight).intensity=.98
  app.scene.children.find(q=>q.geometry?.parameters?.width===53).material.color.set('#ad7389')
  const initial={yaw:.05,el:.19,zoom:1,x:0,y:0,open:1,lit:1}
  const v={...initial},target={...initial}
  let spin=false,lastTime=0,ticket=0,dirty=true,w,h,span,centerX,centerY
  const pointers=new Map()
  const schedule=()=>{if(!ticket)ticket=requestAnimationFrame(draw)}
  const sync=()=>{
    for(const [id,val,label] of [['wings',target.open,'合上|展开'],['light',target.lit,'熄灯|点亮'],['spin',spin,'暂停|旋转']]){
      const b=get('#'+id)
      b.querySelector('span').textContent=label.split('|')[val?0:1]
      b.classList.toggle('on',!!val)
    }
    main.classList.toggle('night',!target.lit)
    get('#minus').disabled=target.zoom<=.75
    get('#plus').disabled=target.zoom>=4
    schedule()
  }
  function bounds(){
    target.x=clamp(target.x,-.50*w*Math.max(0,target.zoom-1),.50*w*Math.max(0,target.zoom-1))
    target.y=clamp(target.y,-.40*h*Math.max(0,target.zoom-1),.40*h*Math.max(0,target.zoom-1))
    target.el=clamp(target.el,.055,1.34)
  }
  function draw(now){
    ticket=0
    const dt=Math.min(.075,(now-lastTime)*.001||.016)
    lastTime=now
    if(spin&&!document.hidden)target.yaw+=dt*.46
    let moving=false
    const oldOpen=v.open
    bounds()
    for(const key in v){
      const delta=target[key]-v[key]
      const k=key==='open'?6.6:key==='lit'?9:pointers.size?45:14
      v[key]+=delta*(motion?1:1-Math.exp(-dt*k))
      if(Math.abs(target[key]-v[key])<(key==='x'||key==='y'?.2:.0009))v[key]=target[key]
      else moving=true
    }
    app.camera.setViewOffset(w,h,-centerX-v.x,-centerY-v.y,w,h)
    app.draw(56,{interactive:true,ambient:false,lens:[0,v.yaw,v.el,0,15.18,0,span],open:v.open,light:v.lit,slide:1,zoom:v.zoom,updateShadow:dirty||oldOpen!==v.open})
    dirty=false
    if((moving||spin)&&!document.hidden)schedule()
  }
  function fit(){
    w=main.clientWidth;h=main.clientHeight
    const side=get('nav').clientHeight>get('nav').clientWidth
    const availW=side?w-76:w
    centerX=side?-35:0
    centerY=side?0:-Math.min(44,.059*h)
    const tall=w/h<.81
    span=Math.max((side?43.5:tall?50:51.8),43.25*h/availW,side?0:19.3*h/Math.max(105,h*.5-centerY-132))
    app.renderer.setPixelRatio(Math.min(2.4,devicePixelRatio,Math.sqrt(1800000/(w*h))))
    app.renderer.setSize(w,h,false)
    app.camera.aspect=w/h
    app.camera.updateProjectionMatrix()
    target.x=target.y=0
    dirty=true;schedule()
  }
  const hint=()=>get('aside').classList.add('shy')
  const stop=()=>{spin=false;hint()}
  const zoomTo=(z,x=w/2+centerX,y=h/2+centerY)=>{
    const factor=clamp(z,.75,4)/target.zoom
    target.x=target.x*factor+(x-w/2-centerX)*(1-factor)
    target.y=target.y*factor+(y-h/2-centerY)*(1-factor)
    target.zoom=clamp(z,.75,4)
    bounds();sync()
  }
  get('#wings').onclick=()=>{stop();target.open=1-target.open;sync()}
  get('#light').onclick=()=>{hint();target.lit=1-target.lit;sync()}
  get('#spin').onclick=()=>{hint();spin=!spin;sync()}
  get('#reset').onclick=()=>{
    spin=false
    v.yaw=initial.yaw+Math.atan2(Math.sin(v.yaw-initial.yaw),Math.cos(v.yaw-initial.yaw))
    Object.assign(target,initial);sync()
    get('aside').classList.remove('shy')
  }
  get('#minus').onclick=()=>{stop();zoomTo(target.zoom/1.32)}
  get('#plus').onclick=()=>{stop();zoomTo(target.zoom*1.32)}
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
    stop();sync()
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
      target.yaw-=dx*4.4/Math.min(w,h)/Math.sqrt(target.zoom)
      target.el+=dy*2.6/Math.min(w,h)/Math.sqrt(target.zoom)
    }
    bounds();schedule()
  }
  model.onpointerup=e=>{
    pointers.delete(e.pointerId)
    if(tap&&e.timeStamp-tap.t<360){
      if(prev&&tap.t-prev.t<360&&Math.hypot(tap.x-prev.x,tap.y-prev.y)<35){
        zoomTo(target.zoom>1.25?1:2.15,tap.x,tap.y)
        prev=null
      }else prev=tap
    }
    tap=null
  }
  model.onpointercancel=model.onlostpointercapture=e=>{pointers.delete(e.pointerId);tap=null}
  model.oncontextmenu=e=>e.preventDefault()
  model.addEventListener('wheel',e=>{e.preventDefault();stop();zoomTo(target.zoom*Math.exp(-e.deltaY*.0019),e.clientX,e.clientY)},{passive:false})
  model.onkeydown=e=>{
    const acts={ArrowLeft:()=>target.yaw+=.21,ArrowRight:()=>target.yaw-=.21,ArrowDown:()=>target.el+=.12,ArrowUp:()=>target.el-=.12,'=':()=>get('#plus').click(),'+':()=>get('#plus').click(),'-':()=>get('#minus').click(),Home:()=>get('#reset').click()}
    if(acts[e.key]){e.preventDefault();stop();acts[e.key]();sync()}
  }
  addEventListener('resize',fit)
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)schedule()})
  model.addEventListener('webglcontextrestored',()=>{dirty=true;schedule()})
  fit();sync()
  cancelAnimationFrame(ticket);draw(performance.now())
  main.classList.add('done');wait.hidden=true
} catch(error){
  console.error(error)
  wait.innerHTML='<img alt="乐高花灯" src="./lantern.webp"><p>请用支持 WebGL 2 的浏览器打开互动花灯</p>'
  get('footer').hidden=true
}
