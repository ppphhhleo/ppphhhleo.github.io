/*! Three.js · MIT · see THREE-LICENSE.txt */
var Ol=0,ic=1,Bl=2;var sc=1,na=2,Un=3,$n=0,Ne=1,Nn=2,jn=0,Li=1,Dr=2,rc=3,oc=4,zl=5,hi=100,kl=101,Vl=102,Hl=103,Gl=104,Wl=200,Xl=201,ql=202,Yl=203,wo=204,Eo=205,Zl=206,Jl=207,$l=208,Kl=209,Ql=210,jl=211,th=212,eh=213,nh=214,ia=0,sa=1,ra=2,Di=3,oa=4,aa=5,ca=6,la=7,ha=0,ih=1,sh=2,ti=0,rh=1,oh=2,ah=3,ch=4,lh=5,hh=6,uh=7;var ac=300,Gi=301,Wi=302,ua=303,fa=304,Ur=306,Ao=1e3,li=1001,Co=1002,qe=1003,fh=1004;var Nr=1005;var yn=1006,da=1007;var xi=1008;var bn=1009,cc=1010,lc=1011,Rs=1012,pa=1013,yi=1014,Tn=1015,Is=1016,ma=1017,ga=1018,Ps=1020,hc=35902,uc=35899,fc=1021,dc=1022,fn=1023,_s=1026,Ls=1027,_a=1028,xa=1029,pc=1030,ya=1031;var va=1033,Fr=33776,Or=33777,Br=33778,zr=33779,Ma=35840,Sa=35841,ba=35842,Ta=35843,wa=36196,Ea=37492,Aa=37496,Ca=37808,Ra=37809,Ia=37810,Pa=37811,La=37812,Da=37813,Ua=37814,Na=37815,Fa=37816,Oa=37817,Ba=37818,za=37819,ka=37820,Va=37821,Ha=36492,Ga=36494,Wa=36495,Xa=36283,qa=36284,Ya=36285,Za=36286;var ir=2300,Ro=2301,To=2302,q0=2400,Y0=2401,Z0=2402;var dh=3200,ph=3201;var Ja=0,mh=1,ei="",ve="srgb",Ui="srgb-linear",sr="linear",oe="srgb";var Pi=7680;var J0=519,gh=512,_h=513,xh=514,mc=515,yh=516,vh=517,Mh=518,Sh=519,Io=35044;var gc="300 es",xn=2e3,rr=2001;var Kn=class{addEventListener(t,e){this._listeners===void 0&&(this._listeners={});let n=this._listeners;n[t]===void 0&&(n[t]=[]),n[t].indexOf(e)===-1&&n[t].push(e)}hasEventListener(t,e){let n=this._listeners;return n===void 0?!1:n[t]!==void 0&&n[t].indexOf(e)!==-1}removeEventListener(t,e){let n=this._listeners;if(n===void 0)return;let s=n[t];if(s!==void 0){let r=s.indexOf(e);r!==-1&&s.splice(r,1)}}dispatchEvent(t){let e=this._listeners;if(e===void 0)return;let n=e[t.type];if(n!==void 0){t.target=this;let s=n.slice(0);for(let r=0,o=s.length;r<o;r++)s[r].call(this,t);t.target=null}}},Oe=["00","01","02","03","04","05","06","07","08","09","0a","0b","0c","0d","0e","0f","10","11","12","13","14","15","16","17","18","19","1a","1b","1c","1d","1e","1f","20","21","22","23","24","25","26","27","28","29","2a","2b","2c","2d","2e","2f","30","31","32","33","34","35","36","37","38","39","3a","3b","3c","3d","3e","3f","40","41","42","43","44","45","46","47","48","49","4a","4b","4c","4d","4e","4f","50","51","52","53","54","55","56","57","58","59","5a","5b","5c","5d","5e","5f","60","61","62","63","64","65","66","67","68","69","6a","6b","6c","6d","6e","6f","70","71","72","73","74","75","76","77","78","79","7a","7b","7c","7d","7e","7f","80","81","82","83","84","85","86","87","88","89","8a","8b","8c","8d","8e","8f","90","91","92","93","94","95","96","97","98","99","9a","9b","9c","9d","9e","9f","a0","a1","a2","a3","a4","a5","a6","a7","a8","a9","aa","ab","ac","ad","ae","af","b0","b1","b2","b3","b4","b5","b6","b7","b8","b9","ba","bb","bc","bd","be","bf","c0","c1","c2","c3","c4","c5","c6","c7","c8","c9","ca","cb","cc","cd","ce","cf","d0","d1","d2","d3","d4","d5","d6","d7","d8","d9","da","db","dc","dd","de","df","e0","e1","e2","e3","e4","e5","e6","e7","e8","e9","ea","eb","ec","ed","ee","ef","f0","f1","f2","f3","f4","f5","f6","f7","f8","f9","fa","fb","fc","fd","fe","ff"];var _0=Math.PI/180,Po=180/Math.PI;function Zn(){let i=Math.random()*4294967295|0,t=Math.random()*4294967295|0,e=Math.random()*4294967295|0,n=Math.random()*4294967295|0;return(Oe[i&255]+Oe[i>>8&255]+Oe[i>>16&255]+Oe[i>>24&255]+"-"+Oe[t&255]+Oe[t>>8&255]+"-"+Oe[t>>16&15|64]+Oe[t>>24&255]+"-"+Oe[e&63|128]+Oe[e>>8&255]+"-"+Oe[e>>16&255]+Oe[e>>24&255]+Oe[n&255]+Oe[n>>8&255]+Oe[n>>16&255]+Oe[n>>24&255]).toLowerCase()}function Jt(i,t,e){return Math.max(t,Math.min(e,i))}function Nu(i,t){return(i%t+t)%t}function x0(i,t,e){return(1-e)*i+e*t}function Rn(i,t){switch(t.constructor){case Float32Array:return i;case Uint32Array:return i/4294967295;case Uint16Array:return i/65535;case Uint8Array:return i/255;case Int32Array:return Math.max(i/2147483647,-1);case Int16Array:return Math.max(i/32767,-1);case Int8Array:return Math.max(i/127,-1);default:throw new Error("Invalid component type.")}}function ce(i,t){switch(t.constructor){case Float32Array:return i;case Uint32Array:return Math.round(i*4294967295);case Uint16Array:return Math.round(i*65535);case Uint8Array:return Math.round(i*255);case Int32Array:return Math.round(i*2147483647);case Int16Array:return Math.round(i*32767);case Int8Array:return Math.round(i*127);default:throw new Error("Invalid component type.")}}var it=class i{constructor(t=0,e=0){i.prototype.isVector2=!0,this.x=t,this.y=e}get width(){return this.x}set width(t){this.x=t}get height(){return this.y}set height(t){this.y=t}set(t,e){return this.x=t,this.y=e,this}setScalar(t){return this.x=t,this.y=t,this}setX(t){return this.x=t,this}setY(t){return this.y=t,this}setComponent(t,e){switch(t){case 0:this.x=e;break;case 1:this.y=e;break;default:throw new Error("index is out of range: "+t)}return this}getComponent(t){switch(t){case 0:return this.x;case 1:return this.y;default:throw new Error("index is out of range: "+t)}}clone(){return new this.constructor(this.x,this.y)}copy(t){return this.x=t.x,this.y=t.y,this}add(t){return this.x+=t.x,this.y+=t.y,this}addScalar(t){return this.x+=t,this.y+=t,this}addVectors(t,e){return this.x=t.x+e.x,this.y=t.y+e.y,this}addScaledVector(t,e){return this.x+=t.x*e,this.y+=t.y*e,this}sub(t){return this.x-=t.x,this.y-=t.y,this}subScalar(t){return this.x-=t,this.y-=t,this}subVectors(t,e){return this.x=t.x-e.x,this.y=t.y-e.y,this}multiply(t){return this.x*=t.x,this.y*=t.y,this}multiplyScalar(t){return this.x*=t,this.y*=t,this}divide(t){return this.x/=t.x,this.y/=t.y,this}divideScalar(t){return this.multiplyScalar(1/t)}applyMatrix3(t){let e=this.x,n=this.y,s=t.elements;return this.x=s[0]*e+s[3]*n+s[6],this.y=s[1]*e+s[4]*n+s[7],this}min(t){return this.x=Math.min(this.x,t.x),this.y=Math.min(this.y,t.y),this}max(t){return this.x=Math.max(this.x,t.x),this.y=Math.max(this.y,t.y),this}clamp(t,e){return this.x=Jt(this.x,t.x,e.x),this.y=Jt(this.y,t.y,e.y),this}clampScalar(t,e){return this.x=Jt(this.x,t,e),this.y=Jt(this.y,t,e),this}clampLength(t,e){let n=this.length();return this.divideScalar(n||1).multiplyScalar(Jt(n,t,e))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this}negate(){return this.x=-this.x,this.y=-this.y,this}dot(t){return this.x*t.x+this.y*t.y}cross(t){return this.x*t.y-this.y*t.x}lengthSq(){return this.x*this.x+this.y*this.y}length(){return Math.sqrt(this.x*this.x+this.y*this.y)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)}normalize(){return this.divideScalar(this.length()||1)}angle(){return Math.atan2(-this.y,-this.x)+Math.PI}angleTo(t){let e=Math.sqrt(this.lengthSq()*t.lengthSq());if(e===0)return Math.PI/2;let n=this.dot(t)/e;return Math.acos(Jt(n,-1,1))}distanceTo(t){return Math.sqrt(this.distanceToSquared(t))}distanceToSquared(t){let e=this.x-t.x,n=this.y-t.y;return e*e+n*n}manhattanDistanceTo(t){return Math.abs(this.x-t.x)+Math.abs(this.y-t.y)}setLength(t){return this.normalize().multiplyScalar(t)}lerp(t,e){return this.x+=(t.x-this.x)*e,this.y+=(t.y-this.y)*e,this}lerpVectors(t,e,n){return this.x=t.x+(e.x-t.x)*n,this.y=t.y+(e.y-t.y)*n,this}equals(t){return t.x===this.x&&t.y===this.y}fromArray(t,e=0){return this.x=t[e],this.y=t[e+1],this}toArray(t=[],e=0){return t[e]=this.x,t[e+1]=this.y,t}fromBufferAttribute(t,e){return this.x=t.getX(e),this.y=t.getY(e),this}rotateAround(t,e){let n=Math.cos(e),s=Math.sin(e),r=this.x-t.x,o=this.y-t.y;return this.x=r*n-o*s+t.x,this.y=r*s+o*n+t.y,this}random(){return this.x=Math.random(),this.y=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y}},Te=class{constructor(t=0,e=0,n=0,s=1){this.isQuaternion=!0,this._x=t,this._y=e,this._z=n,this._w=s}static slerpFlat(t,e,n,s,r,o,a){let c=n[s+0],l=n[s+1],h=n[s+2],u=n[s+3],f=r[o+0],d=r[o+1],x=r[o+2],_=r[o+3];if(a===0){t[e+0]=c,t[e+1]=l,t[e+2]=h,t[e+3]=u;return}if(a===1){t[e+0]=f,t[e+1]=d,t[e+2]=x,t[e+3]=_;return}if(u!==_||c!==f||l!==d||h!==x){let m=1-a,p=c*f+l*d+h*x+u*_,b=p>=0?1:-1,S=1-p*p;if(S>Number.EPSILON){let T=Math.sqrt(S),E=Math.atan2(T,p*b);m=Math.sin(m*E)/T,a=Math.sin(a*E)/T}let g=a*b;if(c=c*m+f*g,l=l*m+d*g,h=h*m+x*g,u=u*m+_*g,m===1-a){let T=1/Math.sqrt(c*c+l*l+h*h+u*u);c*=T,l*=T,h*=T,u*=T}}t[e]=c,t[e+1]=l,t[e+2]=h,t[e+3]=u}static multiplyQuaternionsFlat(t,e,n,s,r,o){let a=n[s],c=n[s+1],l=n[s+2],h=n[s+3],u=r[o],f=r[o+1],d=r[o+2],x=r[o+3];return t[e]=a*x+h*u+c*d-l*f,t[e+1]=c*x+h*f+l*u-a*d,t[e+2]=l*x+h*d+a*f-c*u,t[e+3]=h*x-a*u-c*f-l*d,t}get x(){return this._x}set x(t){this._x=t,this._onChangeCallback()}get y(){return this._y}set y(t){this._y=t,this._onChangeCallback()}get z(){return this._z}set z(t){this._z=t,this._onChangeCallback()}get w(){return this._w}set w(t){this._w=t,this._onChangeCallback()}set(t,e,n,s){return this._x=t,this._y=e,this._z=n,this._w=s,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._w)}copy(t){return this._x=t.x,this._y=t.y,this._z=t.z,this._w=t.w,this._onChangeCallback(),this}setFromEuler(t,e=!0){let n=t._x,s=t._y,r=t._z,o=t._order,a=Math.cos,c=Math.sin,l=a(n/2),h=a(s/2),u=a(r/2),f=c(n/2),d=c(s/2),x=c(r/2);switch(o){case"XYZ":this._x=f*h*u+l*d*x,this._y=l*d*u-f*h*x,this._z=l*h*x+f*d*u,this._w=l*h*u-f*d*x;break;case"YXZ":this._x=f*h*u+l*d*x,this._y=l*d*u-f*h*x,this._z=l*h*x-f*d*u,this._w=l*h*u+f*d*x;break;case"ZXY":this._x=f*h*u-l*d*x,this._y=l*d*u+f*h*x,this._z=l*h*x+f*d*u,this._w=l*h*u-f*d*x;break;case"ZYX":this._x=f*h*u-l*d*x,this._y=l*d*u+f*h*x,this._z=l*h*x-f*d*u,this._w=l*h*u+f*d*x;break;case"YZX":this._x=f*h*u+l*d*x,this._y=l*d*u+f*h*x,this._z=l*h*x-f*d*u,this._w=l*h*u-f*d*x;break;case"XZY":this._x=f*h*u-l*d*x,this._y=l*d*u-f*h*x,this._z=l*h*x+f*d*u,this._w=l*h*u+f*d*x;break;default:console.warn("THREE.Quaternion: .setFromEuler() encountered an unknown order: "+o)}return e===!0&&this._onChangeCallback(),this}setFromAxisAngle(t,e){let n=e/2,s=Math.sin(n);return this._x=t.x*s,this._y=t.y*s,this._z=t.z*s,this._w=Math.cos(n),this._onChangeCallback(),this}setFromRotationMatrix(t){let e=t.elements,n=e[0],s=e[4],r=e[8],o=e[1],a=e[5],c=e[9],l=e[2],h=e[6],u=e[10],f=n+a+u;if(f>0){let d=.5/Math.sqrt(f+1);this._w=.25/d,this._x=(h-c)*d,this._y=(r-l)*d,this._z=(o-s)*d}else if(n>a&&n>u){let d=2*Math.sqrt(1+n-a-u);this._w=(h-c)/d,this._x=.25*d,this._y=(s+o)/d,this._z=(r+l)/d}else if(a>u){let d=2*Math.sqrt(1+a-n-u);this._w=(r-l)/d,this._x=(s+o)/d,this._y=.25*d,this._z=(c+h)/d}else{let d=2*Math.sqrt(1+u-n-a);this._w=(o-s)/d,this._x=(r+l)/d,this._y=(c+h)/d,this._z=.25*d}return this._onChangeCallback(),this}setFromUnitVectors(t,e){let n=t.dot(e)+1;return n<1e-8?(n=0,Math.abs(t.x)>Math.abs(t.z)?(this._x=-t.y,this._y=t.x,this._z=0,this._w=n):(this._x=0,this._y=-t.z,this._z=t.y,this._w=n)):(this._x=t.y*e.z-t.z*e.y,this._y=t.z*e.x-t.x*e.z,this._z=t.x*e.y-t.y*e.x,this._w=n),this.normalize()}angleTo(t){return 2*Math.acos(Math.abs(Jt(this.dot(t),-1,1)))}rotateTowards(t,e){let n=this.angleTo(t);if(n===0)return this;let s=Math.min(1,e/n);return this.slerp(t,s),this}identity(){return this.set(0,0,0,1)}invert(){return this.conjugate()}conjugate(){return this._x*=-1,this._y*=-1,this._z*=-1,this._onChangeCallback(),this}dot(t){return this._x*t._x+this._y*t._y+this._z*t._z+this._w*t._w}lengthSq(){return this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w}length(){return Math.sqrt(this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w)}normalize(){let t=this.length();return t===0?(this._x=0,this._y=0,this._z=0,this._w=1):(t=1/t,this._x=this._x*t,this._y=this._y*t,this._z=this._z*t,this._w=this._w*t),this._onChangeCallback(),this}multiply(t){return this.multiplyQuaternions(this,t)}premultiply(t){return this.multiplyQuaternions(t,this)}multiplyQuaternions(t,e){let n=t._x,s=t._y,r=t._z,o=t._w,a=e._x,c=e._y,l=e._z,h=e._w;return this._x=n*h+o*a+s*l-r*c,this._y=s*h+o*c+r*a-n*l,this._z=r*h+o*l+n*c-s*a,this._w=o*h-n*a-s*c-r*l,this._onChangeCallback(),this}slerp(t,e){if(e===0)return this;if(e===1)return this.copy(t);let n=this._x,s=this._y,r=this._z,o=this._w,a=o*t._w+n*t._x+s*t._y+r*t._z;if(a<0?(this._w=-t._w,this._x=-t._x,this._y=-t._y,this._z=-t._z,a=-a):this.copy(t),a>=1)return this._w=o,this._x=n,this._y=s,this._z=r,this;let c=1-a*a;if(c<=Number.EPSILON){let d=1-e;return this._w=d*o+e*this._w,this._x=d*n+e*this._x,this._y=d*s+e*this._y,this._z=d*r+e*this._z,this.normalize(),this}let l=Math.sqrt(c),h=Math.atan2(l,a),u=Math.sin((1-e)*h)/l,f=Math.sin(e*h)/l;return this._w=o*u+this._w*f,this._x=n*u+this._x*f,this._y=s*u+this._y*f,this._z=r*u+this._z*f,this._onChangeCallback(),this}slerpQuaternions(t,e,n){return this.copy(t).slerp(e,n)}random(){let t=2*Math.PI*Math.random(),e=2*Math.PI*Math.random(),n=Math.random(),s=Math.sqrt(1-n),r=Math.sqrt(n);return this.set(s*Math.sin(t),s*Math.cos(t),r*Math.sin(e),r*Math.cos(e))}equals(t){return t._x===this._x&&t._y===this._y&&t._z===this._z&&t._w===this._w}fromArray(t,e=0){return this._x=t[e],this._y=t[e+1],this._z=t[e+2],this._w=t[e+3],this._onChangeCallback(),this}toArray(t=[],e=0){return t[e]=this._x,t[e+1]=this._y,t[e+2]=this._z,t[e+3]=this._w,t}fromBufferAttribute(t,e){return this._x=t.getX(e),this._y=t.getY(e),this._z=t.getZ(e),this._w=t.getW(e),this._onChangeCallback(),this}toJSON(){return this.toArray()}_onChange(t){return this._onChangeCallback=t,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._w}},I=class i{constructor(t=0,e=0,n=0){i.prototype.isVector3=!0,this.x=t,this.y=e,this.z=n}set(t,e,n){return n===void 0&&(n=this.z),this.x=t,this.y=e,this.z=n,this}setScalar(t){return this.x=t,this.y=t,this.z=t,this}setX(t){return this.x=t,this}setY(t){return this.y=t,this}setZ(t){return this.z=t,this}setComponent(t,e){switch(t){case 0:this.x=e;break;case 1:this.y=e;break;case 2:this.z=e;break;default:throw new Error("index is out of range: "+t)}return this}getComponent(t){switch(t){case 0:return this.x;case 1:return this.y;case 2:return this.z;default:throw new Error("index is out of range: "+t)}}clone(){return new this.constructor(this.x,this.y,this.z)}copy(t){return this.x=t.x,this.y=t.y,this.z=t.z,this}add(t){return this.x+=t.x,this.y+=t.y,this.z+=t.z,this}addScalar(t){return this.x+=t,this.y+=t,this.z+=t,this}addVectors(t,e){return this.x=t.x+e.x,this.y=t.y+e.y,this.z=t.z+e.z,this}addScaledVector(t,e){return this.x+=t.x*e,this.y+=t.y*e,this.z+=t.z*e,this}sub(t){return this.x-=t.x,this.y-=t.y,this.z-=t.z,this}subScalar(t){return this.x-=t,this.y-=t,this.z-=t,this}subVectors(t,e){return this.x=t.x-e.x,this.y=t.y-e.y,this.z=t.z-e.z,this}multiply(t){return this.x*=t.x,this.y*=t.y,this.z*=t.z,this}multiplyScalar(t){return this.x*=t,this.y*=t,this.z*=t,this}multiplyVectors(t,e){return this.x=t.x*e.x,this.y=t.y*e.y,this.z=t.z*e.z,this}applyEuler(t){return this.applyQuaternion(al.setFromEuler(t))}applyAxisAngle(t,e){return this.applyQuaternion(al.setFromAxisAngle(t,e))}applyMatrix3(t){let e=this.x,n=this.y,s=this.z,r=t.elements;return this.x=r[0]*e+r[3]*n+r[6]*s,this.y=r[1]*e+r[4]*n+r[7]*s,this.z=r[2]*e+r[5]*n+r[8]*s,this}applyNormalMatrix(t){return this.applyMatrix3(t).normalize()}applyMatrix4(t){let e=this.x,n=this.y,s=this.z,r=t.elements,o=1/(r[3]*e+r[7]*n+r[11]*s+r[15]);return this.x=(r[0]*e+r[4]*n+r[8]*s+r[12])*o,this.y=(r[1]*e+r[5]*n+r[9]*s+r[13])*o,this.z=(r[2]*e+r[6]*n+r[10]*s+r[14])*o,this}applyQuaternion(t){let e=this.x,n=this.y,s=this.z,r=t.x,o=t.y,a=t.z,c=t.w,l=2*(o*s-a*n),h=2*(a*e-r*s),u=2*(r*n-o*e);return this.x=e+c*l+o*u-a*h,this.y=n+c*h+a*l-r*u,this.z=s+c*u+r*h-o*l,this}project(t){return this.applyMatrix4(t.matrixWorldInverse).applyMatrix4(t.projectionMatrix)}unproject(t){return this.applyMatrix4(t.projectionMatrixInverse).applyMatrix4(t.matrixWorld)}transformDirection(t){let e=this.x,n=this.y,s=this.z,r=t.elements;return this.x=r[0]*e+r[4]*n+r[8]*s,this.y=r[1]*e+r[5]*n+r[9]*s,this.z=r[2]*e+r[6]*n+r[10]*s,this.normalize()}divide(t){return this.x/=t.x,this.y/=t.y,this.z/=t.z,this}divideScalar(t){return this.multiplyScalar(1/t)}min(t){return this.x=Math.min(this.x,t.x),this.y=Math.min(this.y,t.y),this.z=Math.min(this.z,t.z),this}max(t){return this.x=Math.max(this.x,t.x),this.y=Math.max(this.y,t.y),this.z=Math.max(this.z,t.z),this}clamp(t,e){return this.x=Jt(this.x,t.x,e.x),this.y=Jt(this.y,t.y,e.y),this.z=Jt(this.z,t.z,e.z),this}clampScalar(t,e){return this.x=Jt(this.x,t,e),this.y=Jt(this.y,t,e),this.z=Jt(this.z,t,e),this}clampLength(t,e){let n=this.length();return this.divideScalar(n||1).multiplyScalar(Jt(n,t,e))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this}dot(t){return this.x*t.x+this.y*t.y+this.z*t.z}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)}normalize(){return this.divideScalar(this.length()||1)}setLength(t){return this.normalize().multiplyScalar(t)}lerp(t,e){return this.x+=(t.x-this.x)*e,this.y+=(t.y-this.y)*e,this.z+=(t.z-this.z)*e,this}lerpVectors(t,e,n){return this.x=t.x+(e.x-t.x)*n,this.y=t.y+(e.y-t.y)*n,this.z=t.z+(e.z-t.z)*n,this}cross(t){return this.crossVectors(this,t)}crossVectors(t,e){let n=t.x,s=t.y,r=t.z,o=e.x,a=e.y,c=e.z;return this.x=s*c-r*a,this.y=r*o-n*c,this.z=n*a-s*o,this}projectOnVector(t){let e=t.lengthSq();if(e===0)return this.set(0,0,0);let n=t.dot(this)/e;return this.copy(t).multiplyScalar(n)}projectOnPlane(t){return y0.copy(this).projectOnVector(t),this.sub(y0)}reflect(t){return this.sub(y0.copy(t).multiplyScalar(2*this.dot(t)))}angleTo(t){let e=Math.sqrt(this.lengthSq()*t.lengthSq());if(e===0)return Math.PI/2;let n=this.dot(t)/e;return Math.acos(Jt(n,-1,1))}distanceTo(t){return Math.sqrt(this.distanceToSquared(t))}distanceToSquared(t){let e=this.x-t.x,n=this.y-t.y,s=this.z-t.z;return e*e+n*n+s*s}manhattanDistanceTo(t){return Math.abs(this.x-t.x)+Math.abs(this.y-t.y)+Math.abs(this.z-t.z)}setFromSpherical(t){return this.setFromSphericalCoords(t.radius,t.phi,t.theta)}setFromSphericalCoords(t,e,n){let s=Math.sin(e)*t;return this.x=s*Math.sin(n),this.y=Math.cos(e)*t,this.z=s*Math.cos(n),this}setFromCylindrical(t){return this.setFromCylindricalCoords(t.radius,t.theta,t.y)}setFromCylindricalCoords(t,e,n){return this.x=t*Math.sin(e),this.y=n,this.z=t*Math.cos(e),this}setFromMatrixPosition(t){let e=t.elements;return this.x=e[12],this.y=e[13],this.z=e[14],this}setFromMatrixScale(t){let e=this.setFromMatrixColumn(t,0).length(),n=this.setFromMatrixColumn(t,1).length(),s=this.setFromMatrixColumn(t,2).length();return this.x=e,this.y=n,this.z=s,this}setFromMatrixColumn(t,e){return this.fromArray(t.elements,e*4)}setFromMatrix3Column(t,e){return this.fromArray(t.elements,e*3)}setFromEuler(t){return this.x=t._x,this.y=t._y,this.z=t._z,this}setFromColor(t){return this.x=t.r,this.y=t.g,this.z=t.b,this}equals(t){return t.x===this.x&&t.y===this.y&&t.z===this.z}fromArray(t,e=0){return this.x=t[e],this.y=t[e+1],this.z=t[e+2],this}toArray(t=[],e=0){return t[e]=this.x,t[e+1]=this.y,t[e+2]=this.z,t}fromBufferAttribute(t,e){return this.x=t.getX(e),this.y=t.getY(e),this.z=t.getZ(e),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this}randomDirection(){let t=Math.random()*Math.PI*2,e=Math.random()*2-1,n=Math.sqrt(1-e*e);return this.x=n*Math.cos(t),this.y=e,this.z=n*Math.sin(t),this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z}},y0=new I,al=new Te,Xt=class i{constructor(t,e,n,s,r,o,a,c,l){i.prototype.isMatrix3=!0,this.elements=[1,0,0,0,1,0,0,0,1],t!==void 0&&this.set(t,e,n,s,r,o,a,c,l)}set(t,e,n,s,r,o,a,c,l){let h=this.elements;return h[0]=t,h[1]=s,h[2]=a,h[3]=e,h[4]=r,h[5]=c,h[6]=n,h[7]=o,h[8]=l,this}identity(){return this.set(1,0,0,0,1,0,0,0,1),this}copy(t){let e=this.elements,n=t.elements;return e[0]=n[0],e[1]=n[1],e[2]=n[2],e[3]=n[3],e[4]=n[4],e[5]=n[5],e[6]=n[6],e[7]=n[7],e[8]=n[8],this}extractBasis(t,e,n){return t.setFromMatrix3Column(this,0),e.setFromMatrix3Column(this,1),n.setFromMatrix3Column(this,2),this}setFromMatrix4(t){let e=t.elements;return this.set(e[0],e[4],e[8],e[1],e[5],e[9],e[2],e[6],e[10]),this}multiply(t){return this.multiplyMatrices(this,t)}premultiply(t){return this.multiplyMatrices(t,this)}multiplyMatrices(t,e){let n=t.elements,s=e.elements,r=this.elements,o=n[0],a=n[3],c=n[6],l=n[1],h=n[4],u=n[7],f=n[2],d=n[5],x=n[8],_=s[0],m=s[3],p=s[6],b=s[1],S=s[4],g=s[7],T=s[2],E=s[5],C=s[8];return r[0]=o*_+a*b+c*T,r[3]=o*m+a*S+c*E,r[6]=o*p+a*g+c*C,r[1]=l*_+h*b+u*T,r[4]=l*m+h*S+u*E,r[7]=l*p+h*g+u*C,r[2]=f*_+d*b+x*T,r[5]=f*m+d*S+x*E,r[8]=f*p+d*g+x*C,this}multiplyScalar(t){let e=this.elements;return e[0]*=t,e[3]*=t,e[6]*=t,e[1]*=t,e[4]*=t,e[7]*=t,e[2]*=t,e[5]*=t,e[8]*=t,this}determinant(){let t=this.elements,e=t[0],n=t[1],s=t[2],r=t[3],o=t[4],a=t[5],c=t[6],l=t[7],h=t[8];return e*o*h-e*a*l-n*r*h+n*a*c+s*r*l-s*o*c}invert(){let t=this.elements,e=t[0],n=t[1],s=t[2],r=t[3],o=t[4],a=t[5],c=t[6],l=t[7],h=t[8],u=h*o-a*l,f=a*c-h*r,d=l*r-o*c,x=e*u+n*f+s*d;if(x===0)return this.set(0,0,0,0,0,0,0,0,0);let _=1/x;return t[0]=u*_,t[1]=(s*l-h*n)*_,t[2]=(a*n-s*o)*_,t[3]=f*_,t[4]=(h*e-s*c)*_,t[5]=(s*r-a*e)*_,t[6]=d*_,t[7]=(n*c-l*e)*_,t[8]=(o*e-n*r)*_,this}transpose(){let t,e=this.elements;return t=e[1],e[1]=e[3],e[3]=t,t=e[2],e[2]=e[6],e[6]=t,t=e[5],e[5]=e[7],e[7]=t,this}getNormalMatrix(t){return this.setFromMatrix4(t).invert().transpose()}transposeIntoArray(t){let e=this.elements;return t[0]=e[0],t[1]=e[3],t[2]=e[6],t[3]=e[1],t[4]=e[4],t[5]=e[7],t[6]=e[2],t[7]=e[5],t[8]=e[8],this}setUvTransform(t,e,n,s,r,o,a){let c=Math.cos(r),l=Math.sin(r);return this.set(n*c,n*l,-n*(c*o+l*a)+o+t,-s*l,s*c,-s*(-l*o+c*a)+a+e,0,0,1),this}scale(t,e){return this.premultiply(v0.makeScale(t,e)),this}rotate(t){return this.premultiply(v0.makeRotation(-t)),this}translate(t,e){return this.premultiply(v0.makeTranslation(t,e)),this}makeTranslation(t,e){return t.isVector2?this.set(1,0,t.x,0,1,t.y,0,0,1):this.set(1,0,t,0,1,e,0,0,1),this}makeRotation(t){let e=Math.cos(t),n=Math.sin(t);return this.set(e,-n,0,n,e,0,0,0,1),this}makeScale(t,e){return this.set(t,0,0,0,e,0,0,0,1),this}equals(t){let e=this.elements,n=t.elements;for(let s=0;s<9;s++)if(e[s]!==n[s])return!1;return!0}fromArray(t,e=0){for(let n=0;n<9;n++)this.elements[n]=t[n+e];return this}toArray(t=[],e=0){let n=this.elements;return t[e]=n[0],t[e+1]=n[1],t[e+2]=n[2],t[e+3]=n[3],t[e+4]=n[4],t[e+5]=n[5],t[e+6]=n[6],t[e+7]=n[7],t[e+8]=n[8],t}clone(){return new this.constructor().fromArray(this.elements)}},v0=new Xt;function _c(i){for(let t=i.length-1;t>=0;--t)if(i[t]>=65535)return!0;return!1}function or(i){return document.createElementNS("http://www.w3.org/1999/xhtml",i)}function bh(){let i=or("canvas");return i.style.display="block",i}var cl={};function xs(i){i in cl||(cl[i]=!0,console.warn(i))}function Th(i,t,e){return new Promise(function(n,s){function r(){switch(i.clientWaitSync(t,i.SYNC_FLUSH_COMMANDS_BIT,0)){case i.WAIT_FAILED:s();break;case i.TIMEOUT_EXPIRED:setTimeout(r,e);break;default:n()}}setTimeout(r,e)})}var ll=new Xt().set(.4123908,.3575843,.1804808,.212639,.7151687,.0721923,.0193308,.1191948,.9505322),hl=new Xt().set(3.2409699,-1.5373832,-.4986108,-.9692436,1.8759675,.0415551,.0556301,-.203977,1.0569715);function Fu(){let i={enabled:!0,workingColorSpace:Ui,spaces:{},convert:function(s,r,o){return this.enabled===!1||r===o||!r||!o||(this.spaces[r].transfer===oe&&(s.r=Jn(s.r),s.g=Jn(s.g),s.b=Jn(s.b)),this.spaces[r].primaries!==this.spaces[o].primaries&&(s.applyMatrix3(this.spaces[r].toXYZ),s.applyMatrix3(this.spaces[o].fromXYZ)),this.spaces[o].transfer===oe&&(s.r=gs(s.r),s.g=gs(s.g),s.b=gs(s.b))),s},workingToColorSpace:function(s,r){return this.convert(s,this.workingColorSpace,r)},colorSpaceToWorking:function(s,r){return this.convert(s,r,this.workingColorSpace)},getPrimaries:function(s){return this.spaces[s].primaries},getTransfer:function(s){return s===ei?sr:this.spaces[s].transfer},getToneMappingMode:function(s){return this.spaces[s].outputColorSpaceConfig.toneMappingMode||"standard"},getLuminanceCoefficients:function(s,r=this.workingColorSpace){return s.fromArray(this.spaces[r].luminanceCoefficients)},define:function(s){Object.assign(this.spaces,s)},_getMatrix:function(s,r,o){return s.copy(this.spaces[r].toXYZ).multiply(this.spaces[o].fromXYZ)},_getDrawingBufferColorSpace:function(s){return this.spaces[s].outputColorSpaceConfig.drawingBufferColorSpace},_getUnpackColorSpace:function(s=this.workingColorSpace){return this.spaces[s].workingColorSpaceConfig.unpackColorSpace},fromWorkingColorSpace:function(s,r){return xs("THREE.ColorManagement: .fromWorkingColorSpace() has been renamed to .workingToColorSpace()."),i.workingToColorSpace(s,r)},toWorkingColorSpace:function(s,r){return xs("THREE.ColorManagement: .toWorkingColorSpace() has been renamed to .colorSpaceToWorking()."),i.colorSpaceToWorking(s,r)}},t=[.64,.33,.3,.6,.15,.06],e=[.2126,.7152,.0722],n=[.3127,.329];return i.define({[Ui]:{primaries:t,whitePoint:n,transfer:sr,toXYZ:ll,fromXYZ:hl,luminanceCoefficients:e,workingColorSpaceConfig:{unpackColorSpace:ve},outputColorSpaceConfig:{drawingBufferColorSpace:ve}},[ve]:{primaries:t,whitePoint:n,transfer:oe,toXYZ:ll,fromXYZ:hl,luminanceCoefficients:e,outputColorSpaceConfig:{drawingBufferColorSpace:ve}}}),i}var ee=Fu();function Jn(i){return i<.04045?i*.0773993808:Math.pow(i*.9478672986+.0521327014,2.4)}function gs(i){return i<.0031308?i*12.92:1.055*Math.pow(i,.41666)-.055}var ji,Lo=class{static getDataURL(t,e="image/png"){if(/^data:/i.test(t.src)||typeof HTMLCanvasElement>"u")return t.src;let n;if(t instanceof HTMLCanvasElement)n=t;else{ji===void 0&&(ji=or("canvas")),ji.width=t.width,ji.height=t.height;let s=ji.getContext("2d");t instanceof ImageData?s.putImageData(t,0,0):s.drawImage(t,0,0,t.width,t.height),n=ji}return n.toDataURL(e)}static sRGBToLinear(t){if(typeof HTMLImageElement<"u"&&t instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&t instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&t instanceof ImageBitmap){let e=or("canvas");e.width=t.width,e.height=t.height;let n=e.getContext("2d");n.drawImage(t,0,0,t.width,t.height);let s=n.getImageData(0,0,t.width,t.height),r=s.data;for(let o=0;o<r.length;o++)r[o]=Jn(r[o]/255)*255;return n.putImageData(s,0,0),e}else if(t.data){let e=t.data.slice(0);for(let n=0;n<e.length;n++)e instanceof Uint8Array||e instanceof Uint8ClampedArray?e[n]=Math.floor(Jn(e[n]/255)*255):e[n]=Jn(e[n]);return{data:e,width:t.width,height:t.height}}else return console.warn("THREE.ImageUtils.sRGBToLinear(): Unsupported image type. No color space conversion applied."),t}},Ou=0,ys=class{constructor(t=null){this.isSource=!0,Object.defineProperty(this,"id",{value:Ou++}),this.uuid=Zn(),this.data=t,this.dataReady=!0,this.version=0}getSize(t){let e=this.data;return typeof HTMLVideoElement<"u"&&e instanceof HTMLVideoElement?t.set(e.videoWidth,e.videoHeight,0):e instanceof VideoFrame?t.set(e.displayHeight,e.displayWidth,0):e!==null?t.set(e.width,e.height,e.depth||0):t.set(0,0,0),t}set needsUpdate(t){t===!0&&this.version++}toJSON(t){let e=t===void 0||typeof t=="string";if(!e&&t.images[this.uuid]!==void 0)return t.images[this.uuid];let n={uuid:this.uuid,url:""},s=this.data;if(s!==null){let r;if(Array.isArray(s)){r=[];for(let o=0,a=s.length;o<a;o++)s[o].isDataTexture?r.push(M0(s[o].image)):r.push(M0(s[o]))}else r=M0(s);n.url=r}return e||(t.images[this.uuid]=n),n}};function M0(i){return typeof HTMLImageElement<"u"&&i instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&i instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&i instanceof ImageBitmap?Lo.getDataURL(i):i.data?{data:Array.from(i.data),width:i.width,height:i.height,type:i.data.constructor.name}:(console.warn("THREE.Texture: Unable to serialize Texture."),{})}var Bu=0,S0=new I,De=class i extends Kn{constructor(t=i.DEFAULT_IMAGE,e=i.DEFAULT_MAPPING,n=li,s=li,r=yn,o=xi,a=fn,c=bn,l=i.DEFAULT_ANISOTROPY,h=ei){super(),this.isTexture=!0,Object.defineProperty(this,"id",{value:Bu++}),this.uuid=Zn(),this.name="",this.source=new ys(t),this.mipmaps=[],this.mapping=e,this.channel=0,this.wrapS=n,this.wrapT=s,this.magFilter=r,this.minFilter=o,this.anisotropy=l,this.format=a,this.internalFormat=null,this.type=c,this.offset=new it(0,0),this.repeat=new it(1,1),this.center=new it(0,0),this.rotation=0,this.matrixAutoUpdate=!0,this.matrix=new Xt,this.generateMipmaps=!0,this.premultiplyAlpha=!1,this.flipY=!0,this.unpackAlignment=4,this.colorSpace=h,this.userData={},this.updateRanges=[],this.version=0,this.onUpdate=null,this.renderTarget=null,this.isRenderTargetTexture=!1,this.isArrayTexture=!!(t&&t.depth&&t.depth>1),this.pmremVersion=0}get width(){return this.source.getSize(S0).x}get height(){return this.source.getSize(S0).y}get depth(){return this.source.getSize(S0).z}get image(){return this.source.data}set image(t=null){this.source.data=t}updateMatrix(){this.matrix.setUvTransform(this.offset.x,this.offset.y,this.repeat.x,this.repeat.y,this.rotation,this.center.x,this.center.y)}addUpdateRange(t,e){this.updateRanges.push({start:t,count:e})}clearUpdateRanges(){this.updateRanges.length=0}clone(){return new this.constructor().copy(this)}copy(t){return this.name=t.name,this.source=t.source,this.mipmaps=t.mipmaps.slice(0),this.mapping=t.mapping,this.channel=t.channel,this.wrapS=t.wrapS,this.wrapT=t.wrapT,this.magFilter=t.magFilter,this.minFilter=t.minFilter,this.anisotropy=t.anisotropy,this.format=t.format,this.internalFormat=t.internalFormat,this.type=t.type,this.offset.copy(t.offset),this.repeat.copy(t.repeat),this.center.copy(t.center),this.rotation=t.rotation,this.matrixAutoUpdate=t.matrixAutoUpdate,this.matrix.copy(t.matrix),this.generateMipmaps=t.generateMipmaps,this.premultiplyAlpha=t.premultiplyAlpha,this.flipY=t.flipY,this.unpackAlignment=t.unpackAlignment,this.colorSpace=t.colorSpace,this.renderTarget=t.renderTarget,this.isRenderTargetTexture=t.isRenderTargetTexture,this.isArrayTexture=t.isArrayTexture,this.userData=JSON.parse(JSON.stringify(t.userData)),this.needsUpdate=!0,this}setValues(t){for(let e in t){let n=t[e];if(n===void 0){console.warn(`THREE.Texture.setValues(): parameter '${e}' has value of undefined.`);continue}let s=this[e];if(s===void 0){console.warn(`THREE.Texture.setValues(): property '${e}' does not exist.`);continue}s&&n&&s.isVector2&&n.isVector2||s&&n&&s.isVector3&&n.isVector3||s&&n&&s.isMatrix3&&n.isMatrix3?s.copy(n):this[e]=n}}toJSON(t){let e=t===void 0||typeof t=="string";if(!e&&t.textures[this.uuid]!==void 0)return t.textures[this.uuid];let n={metadata:{version:4.7,type:"Texture",generator:"Texture.toJSON"},uuid:this.uuid,name:this.name,image:this.source.toJSON(t).uuid,mapping:this.mapping,channel:this.channel,repeat:[this.repeat.x,this.repeat.y],offset:[this.offset.x,this.offset.y],center:[this.center.x,this.center.y],rotation:this.rotation,wrap:[this.wrapS,this.wrapT],format:this.format,internalFormat:this.internalFormat,type:this.type,colorSpace:this.colorSpace,minFilter:this.minFilter,magFilter:this.magFilter,anisotropy:this.anisotropy,flipY:this.flipY,generateMipmaps:this.generateMipmaps,premultiplyAlpha:this.premultiplyAlpha,unpackAlignment:this.unpackAlignment};return Object.keys(this.userData).length>0&&(n.userData=this.userData),e||(t.textures[this.uuid]=n),n}dispose(){this.dispatchEvent({type:"dispose"})}transformUv(t){if(this.mapping!==ac)return t;if(t.applyMatrix3(this.matrix),t.x<0||t.x>1)switch(this.wrapS){case Ao:t.x=t.x-Math.floor(t.x);break;case li:t.x=t.x<0?0:1;break;case Co:Math.abs(Math.floor(t.x)%2)===1?t.x=Math.ceil(t.x)-t.x:t.x=t.x-Math.floor(t.x);break}if(t.y<0||t.y>1)switch(this.wrapT){case Ao:t.y=t.y-Math.floor(t.y);break;case li:t.y=t.y<0?0:1;break;case Co:Math.abs(Math.floor(t.y)%2)===1?t.y=Math.ceil(t.y)-t.y:t.y=t.y-Math.floor(t.y);break}return this.flipY&&(t.y=1-t.y),t}set needsUpdate(t){t===!0&&(this.version++,this.source.needsUpdate=!0)}set needsPMREMUpdate(t){t===!0&&this.pmremVersion++}};De.DEFAULT_IMAGE=null;De.DEFAULT_MAPPING=ac;De.DEFAULT_ANISOTROPY=1;var re=class i{constructor(t=0,e=0,n=0,s=1){i.prototype.isVector4=!0,this.x=t,this.y=e,this.z=n,this.w=s}get width(){return this.z}set width(t){this.z=t}get height(){return this.w}set height(t){this.w=t}set(t,e,n,s){return this.x=t,this.y=e,this.z=n,this.w=s,this}setScalar(t){return this.x=t,this.y=t,this.z=t,this.w=t,this}setX(t){return this.x=t,this}setY(t){return this.y=t,this}setZ(t){return this.z=t,this}setW(t){return this.w=t,this}setComponent(t,e){switch(t){case 0:this.x=e;break;case 1:this.y=e;break;case 2:this.z=e;break;case 3:this.w=e;break;default:throw new Error("index is out of range: "+t)}return this}getComponent(t){switch(t){case 0:return this.x;case 1:return this.y;case 2:return this.z;case 3:return this.w;default:throw new Error("index is out of range: "+t)}}clone(){return new this.constructor(this.x,this.y,this.z,this.w)}copy(t){return this.x=t.x,this.y=t.y,this.z=t.z,this.w=t.w!==void 0?t.w:1,this}add(t){return this.x+=t.x,this.y+=t.y,this.z+=t.z,this.w+=t.w,this}addScalar(t){return this.x+=t,this.y+=t,this.z+=t,this.w+=t,this}addVectors(t,e){return this.x=t.x+e.x,this.y=t.y+e.y,this.z=t.z+e.z,this.w=t.w+e.w,this}addScaledVector(t,e){return this.x+=t.x*e,this.y+=t.y*e,this.z+=t.z*e,this.w+=t.w*e,this}sub(t){return this.x-=t.x,this.y-=t.y,this.z-=t.z,this.w-=t.w,this}subScalar(t){return this.x-=t,this.y-=t,this.z-=t,this.w-=t,this}subVectors(t,e){return this.x=t.x-e.x,this.y=t.y-e.y,this.z=t.z-e.z,this.w=t.w-e.w,this}multiply(t){return this.x*=t.x,this.y*=t.y,this.z*=t.z,this.w*=t.w,this}multiplyScalar(t){return this.x*=t,this.y*=t,this.z*=t,this.w*=t,this}applyMatrix4(t){let e=this.x,n=this.y,s=this.z,r=this.w,o=t.elements;return this.x=o[0]*e+o[4]*n+o[8]*s+o[12]*r,this.y=o[1]*e+o[5]*n+o[9]*s+o[13]*r,this.z=o[2]*e+o[6]*n+o[10]*s+o[14]*r,this.w=o[3]*e+o[7]*n+o[11]*s+o[15]*r,this}divide(t){return this.x/=t.x,this.y/=t.y,this.z/=t.z,this.w/=t.w,this}divideScalar(t){return this.multiplyScalar(1/t)}setAxisAngleFromQuaternion(t){this.w=2*Math.acos(t.w);let e=Math.sqrt(1-t.w*t.w);return e<1e-4?(this.x=1,this.y=0,this.z=0):(this.x=t.x/e,this.y=t.y/e,this.z=t.z/e),this}setAxisAngleFromRotationMatrix(t){let e,n,s,r,c=t.elements,l=c[0],h=c[4],u=c[8],f=c[1],d=c[5],x=c[9],_=c[2],m=c[6],p=c[10];if(Math.abs(h-f)<.01&&Math.abs(u-_)<.01&&Math.abs(x-m)<.01){if(Math.abs(h+f)<.1&&Math.abs(u+_)<.1&&Math.abs(x+m)<.1&&Math.abs(l+d+p-3)<.1)return this.set(1,0,0,0),this;e=Math.PI;let S=(l+1)/2,g=(d+1)/2,T=(p+1)/2,E=(h+f)/4,C=(u+_)/4,L=(x+m)/4;return S>g&&S>T?S<.01?(n=0,s=.707106781,r=.707106781):(n=Math.sqrt(S),s=E/n,r=C/n):g>T?g<.01?(n=.707106781,s=0,r=.707106781):(s=Math.sqrt(g),n=E/s,r=L/s):T<.01?(n=.707106781,s=.707106781,r=0):(r=Math.sqrt(T),n=C/r,s=L/r),this.set(n,s,r,e),this}let b=Math.sqrt((m-x)*(m-x)+(u-_)*(u-_)+(f-h)*(f-h));return Math.abs(b)<.001&&(b=1),this.x=(m-x)/b,this.y=(u-_)/b,this.z=(f-h)/b,this.w=Math.acos((l+d+p-1)/2),this}setFromMatrixPosition(t){let e=t.elements;return this.x=e[12],this.y=e[13],this.z=e[14],this.w=e[15],this}min(t){return this.x=Math.min(this.x,t.x),this.y=Math.min(this.y,t.y),this.z=Math.min(this.z,t.z),this.w=Math.min(this.w,t.w),this}max(t){return this.x=Math.max(this.x,t.x),this.y=Math.max(this.y,t.y),this.z=Math.max(this.z,t.z),this.w=Math.max(this.w,t.w),this}clamp(t,e){return this.x=Jt(this.x,t.x,e.x),this.y=Jt(this.y,t.y,e.y),this.z=Jt(this.z,t.z,e.z),this.w=Jt(this.w,t.w,e.w),this}clampScalar(t,e){return this.x=Jt(this.x,t,e),this.y=Jt(this.y,t,e),this.z=Jt(this.z,t,e),this.w=Jt(this.w,t,e),this}clampLength(t,e){let n=this.length();return this.divideScalar(n||1).multiplyScalar(Jt(n,t,e))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this.w=Math.floor(this.w),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this.w=Math.ceil(this.w),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this.w=Math.round(this.w),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this.w=Math.trunc(this.w),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this.w=-this.w,this}dot(t){return this.x*t.x+this.y*t.y+this.z*t.z+this.w*t.w}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)+Math.abs(this.w)}normalize(){return this.divideScalar(this.length()||1)}setLength(t){return this.normalize().multiplyScalar(t)}lerp(t,e){return this.x+=(t.x-this.x)*e,this.y+=(t.y-this.y)*e,this.z+=(t.z-this.z)*e,this.w+=(t.w-this.w)*e,this}lerpVectors(t,e,n){return this.x=t.x+(e.x-t.x)*n,this.y=t.y+(e.y-t.y)*n,this.z=t.z+(e.z-t.z)*n,this.w=t.w+(e.w-t.w)*n,this}equals(t){return t.x===this.x&&t.y===this.y&&t.z===this.z&&t.w===this.w}fromArray(t,e=0){return this.x=t[e],this.y=t[e+1],this.z=t[e+2],this.w=t[e+3],this}toArray(t=[],e=0){return t[e]=this.x,t[e+1]=this.y,t[e+2]=this.z,t[e+3]=this.w,t}fromBufferAttribute(t,e){return this.x=t.getX(e),this.y=t.getY(e),this.z=t.getZ(e),this.w=t.getW(e),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this.w=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z,yield this.w}},Do=class extends Kn{constructor(t=1,e=1,n={}){super(),n=Object.assign({generateMipmaps:!1,internalFormat:null,minFilter:yn,depthBuffer:!0,stencilBuffer:!1,resolveDepthBuffer:!0,resolveStencilBuffer:!0,depthTexture:null,samples:0,count:1,depth:1,multiview:!1},n),this.isRenderTarget=!0,this.width=t,this.height=e,this.depth=n.depth,this.scissor=new re(0,0,t,e),this.scissorTest=!1,this.viewport=new re(0,0,t,e);let s={width:t,height:e,depth:n.depth},r=new De(s);this.textures=[];let o=n.count;for(let a=0;a<o;a++)this.textures[a]=r.clone(),this.textures[a].isRenderTargetTexture=!0,this.textures[a].renderTarget=this;this._setTextureOptions(n),this.depthBuffer=n.depthBuffer,this.stencilBuffer=n.stencilBuffer,this.resolveDepthBuffer=n.resolveDepthBuffer,this.resolveStencilBuffer=n.resolveStencilBuffer,this._depthTexture=null,this.depthTexture=n.depthTexture,this.samples=n.samples,this.multiview=n.multiview}_setTextureOptions(t={}){let e={minFilter:yn,generateMipmaps:!1,flipY:!1,internalFormat:null};t.mapping!==void 0&&(e.mapping=t.mapping),t.wrapS!==void 0&&(e.wrapS=t.wrapS),t.wrapT!==void 0&&(e.wrapT=t.wrapT),t.wrapR!==void 0&&(e.wrapR=t.wrapR),t.magFilter!==void 0&&(e.magFilter=t.magFilter),t.minFilter!==void 0&&(e.minFilter=t.minFilter),t.format!==void 0&&(e.format=t.format),t.type!==void 0&&(e.type=t.type),t.anisotropy!==void 0&&(e.anisotropy=t.anisotropy),t.colorSpace!==void 0&&(e.colorSpace=t.colorSpace),t.flipY!==void 0&&(e.flipY=t.flipY),t.generateMipmaps!==void 0&&(e.generateMipmaps=t.generateMipmaps),t.internalFormat!==void 0&&(e.internalFormat=t.internalFormat);for(let n=0;n<this.textures.length;n++)this.textures[n].setValues(e)}get texture(){return this.textures[0]}set texture(t){this.textures[0]=t}set depthTexture(t){this._depthTexture!==null&&(this._depthTexture.renderTarget=null),t!==null&&(t.renderTarget=this),this._depthTexture=t}get depthTexture(){return this._depthTexture}setSize(t,e,n=1){if(this.width!==t||this.height!==e||this.depth!==n){this.width=t,this.height=e,this.depth=n;for(let s=0,r=this.textures.length;s<r;s++)this.textures[s].image.width=t,this.textures[s].image.height=e,this.textures[s].image.depth=n,this.textures[s].isArrayTexture=this.textures[s].image.depth>1;this.dispose()}this.viewport.set(0,0,t,e),this.scissor.set(0,0,t,e)}clone(){return new this.constructor().copy(this)}copy(t){this.width=t.width,this.height=t.height,this.depth=t.depth,this.scissor.copy(t.scissor),this.scissorTest=t.scissorTest,this.viewport.copy(t.viewport),this.textures.length=0;for(let e=0,n=t.textures.length;e<n;e++){this.textures[e]=t.textures[e].clone(),this.textures[e].isRenderTargetTexture=!0,this.textures[e].renderTarget=this;let s=Object.assign({},t.textures[e].image);this.textures[e].source=new ys(s)}return this.depthBuffer=t.depthBuffer,this.stencilBuffer=t.stencilBuffer,this.resolveDepthBuffer=t.resolveDepthBuffer,this.resolveStencilBuffer=t.resolveStencilBuffer,t.depthTexture!==null&&(this.depthTexture=t.depthTexture.clone()),this.samples=t.samples,this}dispose(){this.dispatchEvent({type:"dispose"})}},Pn=class extends Do{constructor(t=1,e=1,n={}){super(t,e,n),this.isWebGLRenderTarget=!0}},ar=class extends De{constructor(t=null,e=1,n=1,s=1){super(null),this.isDataArrayTexture=!0,this.image={data:t,width:e,height:n,depth:s},this.magFilter=qe,this.minFilter=qe,this.wrapR=li,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1,this.layerUpdates=new Set}addLayerUpdate(t){this.layerUpdates.add(t)}clearLayerUpdates(){this.layerUpdates.clear()}};var Uo=class extends De{constructor(t=null,e=1,n=1,s=1){super(null),this.isData3DTexture=!0,this.image={data:t,width:e,height:n,depth:s},this.magFilter=qe,this.minFilter=qe,this.wrapR=li,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}};var cn=class{constructor(t=new I(1/0,1/0,1/0),e=new I(-1/0,-1/0,-1/0)){this.isBox3=!0,this.min=t,this.max=e}set(t,e){return this.min.copy(t),this.max.copy(e),this}setFromArray(t){this.makeEmpty();for(let e=0,n=t.length;e<n;e+=3)this.expandByPoint(mn.fromArray(t,e));return this}setFromBufferAttribute(t){this.makeEmpty();for(let e=0,n=t.count;e<n;e++)this.expandByPoint(mn.fromBufferAttribute(t,e));return this}setFromPoints(t){this.makeEmpty();for(let e=0,n=t.length;e<n;e++)this.expandByPoint(t[e]);return this}setFromCenterAndSize(t,e){let n=mn.copy(e).multiplyScalar(.5);return this.min.copy(t).sub(n),this.max.copy(t).add(n),this}setFromObject(t,e=!1){return this.makeEmpty(),this.expandByObject(t,e)}clone(){return new this.constructor().copy(this)}copy(t){return this.min.copy(t.min),this.max.copy(t.max),this}makeEmpty(){return this.min.x=this.min.y=this.min.z=1/0,this.max.x=this.max.y=this.max.z=-1/0,this}isEmpty(){return this.max.x<this.min.x||this.max.y<this.min.y||this.max.z<this.min.z}getCenter(t){return this.isEmpty()?t.set(0,0,0):t.addVectors(this.min,this.max).multiplyScalar(.5)}getSize(t){return this.isEmpty()?t.set(0,0,0):t.subVectors(this.max,this.min)}expandByPoint(t){return this.min.min(t),this.max.max(t),this}expandByVector(t){return this.min.sub(t),this.max.add(t),this}expandByScalar(t){return this.min.addScalar(-t),this.max.addScalar(t),this}expandByObject(t,e=!1){t.updateWorldMatrix(!1,!1);let n=t.geometry;if(n!==void 0){let r=n.getAttribute("position");if(e===!0&&r!==void 0&&t.isInstancedMesh!==!0)for(let o=0,a=r.count;o<a;o++)t.isMesh===!0?t.getVertexPosition(o,mn):mn.fromBufferAttribute(r,o),mn.applyMatrix4(t.matrixWorld),this.expandByPoint(mn);else t.boundingBox!==void 0?(t.boundingBox===null&&t.computeBoundingBox(),Qr.copy(t.boundingBox)):(n.boundingBox===null&&n.computeBoundingBox(),Qr.copy(n.boundingBox)),Qr.applyMatrix4(t.matrixWorld),this.union(Qr)}let s=t.children;for(let r=0,o=s.length;r<o;r++)this.expandByObject(s[r],e);return this}containsPoint(t){return t.x>=this.min.x&&t.x<=this.max.x&&t.y>=this.min.y&&t.y<=this.max.y&&t.z>=this.min.z&&t.z<=this.max.z}containsBox(t){return this.min.x<=t.min.x&&t.max.x<=this.max.x&&this.min.y<=t.min.y&&t.max.y<=this.max.y&&this.min.z<=t.min.z&&t.max.z<=this.max.z}getParameter(t,e){return e.set((t.x-this.min.x)/(this.max.x-this.min.x),(t.y-this.min.y)/(this.max.y-this.min.y),(t.z-this.min.z)/(this.max.z-this.min.z))}intersectsBox(t){return t.max.x>=this.min.x&&t.min.x<=this.max.x&&t.max.y>=this.min.y&&t.min.y<=this.max.y&&t.max.z>=this.min.z&&t.min.z<=this.max.z}intersectsSphere(t){return this.clampPoint(t.center,mn),mn.distanceToSquared(t.center)<=t.radius*t.radius}intersectsPlane(t){let e,n;return t.normal.x>0?(e=t.normal.x*this.min.x,n=t.normal.x*this.max.x):(e=t.normal.x*this.max.x,n=t.normal.x*this.min.x),t.normal.y>0?(e+=t.normal.y*this.min.y,n+=t.normal.y*this.max.y):(e+=t.normal.y*this.max.y,n+=t.normal.y*this.min.y),t.normal.z>0?(e+=t.normal.z*this.min.z,n+=t.normal.z*this.max.z):(e+=t.normal.z*this.max.z,n+=t.normal.z*this.min.z),e<=-t.constant&&n>=-t.constant}intersectsTriangle(t){if(this.isEmpty())return!1;this.getCenter(Ws),jr.subVectors(this.max,Ws),ts.subVectors(t.a,Ws),es.subVectors(t.b,Ws),ns.subVectors(t.c,Ws),ii.subVectors(es,ts),si.subVectors(ns,es),Ai.subVectors(ts,ns);let e=[0,-ii.z,ii.y,0,-si.z,si.y,0,-Ai.z,Ai.y,ii.z,0,-ii.x,si.z,0,-si.x,Ai.z,0,-Ai.x,-ii.y,ii.x,0,-si.y,si.x,0,-Ai.y,Ai.x,0];return!b0(e,ts,es,ns,jr)||(e=[1,0,0,0,1,0,0,0,1],!b0(e,ts,es,ns,jr))?!1:(to.crossVectors(ii,si),e=[to.x,to.y,to.z],b0(e,ts,es,ns,jr))}clampPoint(t,e){return e.copy(t).clamp(this.min,this.max)}distanceToPoint(t){return this.clampPoint(t,mn).distanceTo(t)}getBoundingSphere(t){return this.isEmpty()?t.makeEmpty():(this.getCenter(t.center),t.radius=this.getSize(mn).length()*.5),t}intersect(t){return this.min.max(t.min),this.max.min(t.max),this.isEmpty()&&this.makeEmpty(),this}union(t){return this.min.min(t.min),this.max.max(t.max),this}applyMatrix4(t){return this.isEmpty()?this:(Hn[0].set(this.min.x,this.min.y,this.min.z).applyMatrix4(t),Hn[1].set(this.min.x,this.min.y,this.max.z).applyMatrix4(t),Hn[2].set(this.min.x,this.max.y,this.min.z).applyMatrix4(t),Hn[3].set(this.min.x,this.max.y,this.max.z).applyMatrix4(t),Hn[4].set(this.max.x,this.min.y,this.min.z).applyMatrix4(t),Hn[5].set(this.max.x,this.min.y,this.max.z).applyMatrix4(t),Hn[6].set(this.max.x,this.max.y,this.min.z).applyMatrix4(t),Hn[7].set(this.max.x,this.max.y,this.max.z).applyMatrix4(t),this.setFromPoints(Hn),this)}translate(t){return this.min.add(t),this.max.add(t),this}equals(t){return t.min.equals(this.min)&&t.max.equals(this.max)}toJSON(){return{min:this.min.toArray(),max:this.max.toArray()}}fromJSON(t){return this.min.fromArray(t.min),this.max.fromArray(t.max),this}},Hn=[new I,new I,new I,new I,new I,new I,new I,new I],mn=new I,Qr=new cn,ts=new I,es=new I,ns=new I,ii=new I,si=new I,Ai=new I,Ws=new I,jr=new I,to=new I,Ci=new I;function b0(i,t,e,n,s){for(let r=0,o=i.length-3;r<=o;r+=3){Ci.fromArray(i,r);let a=s.x*Math.abs(Ci.x)+s.y*Math.abs(Ci.y)+s.z*Math.abs(Ci.z),c=t.dot(Ci),l=e.dot(Ci),h=n.dot(Ci);if(Math.max(-Math.max(c,l,h),Math.min(c,l,h))>a)return!1}return!0}var zu=new cn,Xs=new I,T0=new I,ui=class{constructor(t=new I,e=-1){this.isSphere=!0,this.center=t,this.radius=e}set(t,e){return this.center.copy(t),this.radius=e,this}setFromPoints(t,e){let n=this.center;e!==void 0?n.copy(e):zu.setFromPoints(t).getCenter(n);let s=0;for(let r=0,o=t.length;r<o;r++)s=Math.max(s,n.distanceToSquared(t[r]));return this.radius=Math.sqrt(s),this}copy(t){return this.center.copy(t.center),this.radius=t.radius,this}isEmpty(){return this.radius<0}makeEmpty(){return this.center.set(0,0,0),this.radius=-1,this}containsPoint(t){return t.distanceToSquared(this.center)<=this.radius*this.radius}distanceToPoint(t){return t.distanceTo(this.center)-this.radius}intersectsSphere(t){let e=this.radius+t.radius;return t.center.distanceToSquared(this.center)<=e*e}intersectsBox(t){return t.intersectsSphere(this)}intersectsPlane(t){return Math.abs(t.distanceToPoint(this.center))<=this.radius}clampPoint(t,e){let n=this.center.distanceToSquared(t);return e.copy(t),n>this.radius*this.radius&&(e.sub(this.center).normalize(),e.multiplyScalar(this.radius).add(this.center)),e}getBoundingBox(t){return this.isEmpty()?(t.makeEmpty(),t):(t.set(this.center,this.center),t.expandByScalar(this.radius),t)}applyMatrix4(t){return this.center.applyMatrix4(t),this.radius=this.radius*t.getMaxScaleOnAxis(),this}translate(t){return this.center.add(t),this}expandByPoint(t){if(this.isEmpty())return this.center.copy(t),this.radius=0,this;Xs.subVectors(t,this.center);let e=Xs.lengthSq();if(e>this.radius*this.radius){let n=Math.sqrt(e),s=(n-this.radius)*.5;this.center.addScaledVector(Xs,s/n),this.radius+=s}return this}union(t){return t.isEmpty()?this:this.isEmpty()?(this.copy(t),this):(this.center.equals(t.center)===!0?this.radius=Math.max(this.radius,t.radius):(T0.subVectors(t.center,this.center).setLength(t.radius),this.expandByPoint(Xs.copy(t.center).add(T0)),this.expandByPoint(Xs.copy(t.center).sub(T0))),this)}equals(t){return t.center.equals(this.center)&&t.radius===this.radius}clone(){return new this.constructor().copy(this)}toJSON(){return{radius:this.radius,center:this.center.toArray()}}fromJSON(t){return this.radius=t.radius,this.center.fromArray(t.center),this}},Gn=new I,w0=new I,eo=new I,ri=new I,E0=new I,no=new I,A0=new I,cr=class{constructor(t=new I,e=new I(0,0,-1)){this.origin=t,this.direction=e}set(t,e){return this.origin.copy(t),this.direction.copy(e),this}copy(t){return this.origin.copy(t.origin),this.direction.copy(t.direction),this}at(t,e){return e.copy(this.origin).addScaledVector(this.direction,t)}lookAt(t){return this.direction.copy(t).sub(this.origin).normalize(),this}recast(t){return this.origin.copy(this.at(t,Gn)),this}closestPointToPoint(t,e){e.subVectors(t,this.origin);let n=e.dot(this.direction);return n<0?e.copy(this.origin):e.copy(this.origin).addScaledVector(this.direction,n)}distanceToPoint(t){return Math.sqrt(this.distanceSqToPoint(t))}distanceSqToPoint(t){let e=Gn.subVectors(t,this.origin).dot(this.direction);return e<0?this.origin.distanceToSquared(t):(Gn.copy(this.origin).addScaledVector(this.direction,e),Gn.distanceToSquared(t))}distanceSqToSegment(t,e,n,s){w0.copy(t).add(e).multiplyScalar(.5),eo.copy(e).sub(t).normalize(),ri.copy(this.origin).sub(w0);let r=t.distanceTo(e)*.5,o=-this.direction.dot(eo),a=ri.dot(this.direction),c=-ri.dot(eo),l=ri.lengthSq(),h=Math.abs(1-o*o),u,f,d,x;if(h>0)if(u=o*c-a,f=o*a-c,x=r*h,u>=0)if(f>=-x)if(f<=x){let _=1/h;u*=_,f*=_,d=u*(u+o*f+2*a)+f*(o*u+f+2*c)+l}else f=r,u=Math.max(0,-(o*f+a)),d=-u*u+f*(f+2*c)+l;else f=-r,u=Math.max(0,-(o*f+a)),d=-u*u+f*(f+2*c)+l;else f<=-x?(u=Math.max(0,-(-o*r+a)),f=u>0?-r:Math.min(Math.max(-r,-c),r),d=-u*u+f*(f+2*c)+l):f<=x?(u=0,f=Math.min(Math.max(-r,-c),r),d=f*(f+2*c)+l):(u=Math.max(0,-(o*r+a)),f=u>0?r:Math.min(Math.max(-r,-c),r),d=-u*u+f*(f+2*c)+l);else f=o>0?-r:r,u=Math.max(0,-(o*f+a)),d=-u*u+f*(f+2*c)+l;return n&&n.copy(this.origin).addScaledVector(this.direction,u),s&&s.copy(w0).addScaledVector(eo,f),d}intersectSphere(t,e){Gn.subVectors(t.center,this.origin);let n=Gn.dot(this.direction),s=Gn.dot(Gn)-n*n,r=t.radius*t.radius;if(s>r)return null;let o=Math.sqrt(r-s),a=n-o,c=n+o;return c<0?null:a<0?this.at(c,e):this.at(a,e)}intersectsSphere(t){return t.radius<0?!1:this.distanceSqToPoint(t.center)<=t.radius*t.radius}distanceToPlane(t){let e=t.normal.dot(this.direction);if(e===0)return t.distanceToPoint(this.origin)===0?0:null;let n=-(this.origin.dot(t.normal)+t.constant)/e;return n>=0?n:null}intersectPlane(t,e){let n=this.distanceToPlane(t);return n===null?null:this.at(n,e)}intersectsPlane(t){let e=t.distanceToPoint(this.origin);return e===0||t.normal.dot(this.direction)*e<0}intersectBox(t,e){let n,s,r,o,a,c,l=1/this.direction.x,h=1/this.direction.y,u=1/this.direction.z,f=this.origin;return l>=0?(n=(t.min.x-f.x)*l,s=(t.max.x-f.x)*l):(n=(t.max.x-f.x)*l,s=(t.min.x-f.x)*l),h>=0?(r=(t.min.y-f.y)*h,o=(t.max.y-f.y)*h):(r=(t.max.y-f.y)*h,o=(t.min.y-f.y)*h),n>o||r>s||((r>n||isNaN(n))&&(n=r),(o<s||isNaN(s))&&(s=o),u>=0?(a=(t.min.z-f.z)*u,c=(t.max.z-f.z)*u):(a=(t.max.z-f.z)*u,c=(t.min.z-f.z)*u),n>c||a>s)||((a>n||n!==n)&&(n=a),(c<s||s!==s)&&(s=c),s<0)?null:this.at(n>=0?n:s,e)}intersectsBox(t){return this.intersectBox(t,Gn)!==null}intersectTriangle(t,e,n,s,r){E0.subVectors(e,t),no.subVectors(n,t),A0.crossVectors(E0,no);let o=this.direction.dot(A0),a;if(o>0){if(s)return null;a=1}else if(o<0)a=-1,o=-o;else return null;ri.subVectors(this.origin,t);let c=a*this.direction.dot(no.crossVectors(ri,no));if(c<0)return null;let l=a*this.direction.dot(E0.cross(ri));if(l<0||c+l>o)return null;let h=-a*ri.dot(A0);return h<0?null:this.at(h/o,r)}applyMatrix4(t){return this.origin.applyMatrix4(t),this.direction.transformDirection(t),this}equals(t){return t.origin.equals(this.origin)&&t.direction.equals(this.direction)}clone(){return new this.constructor().copy(this)}},$t=class i{constructor(t,e,n,s,r,o,a,c,l,h,u,f,d,x,_,m){i.prototype.isMatrix4=!0,this.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],t!==void 0&&this.set(t,e,n,s,r,o,a,c,l,h,u,f,d,x,_,m)}set(t,e,n,s,r,o,a,c,l,h,u,f,d,x,_,m){let p=this.elements;return p[0]=t,p[4]=e,p[8]=n,p[12]=s,p[1]=r,p[5]=o,p[9]=a,p[13]=c,p[2]=l,p[6]=h,p[10]=u,p[14]=f,p[3]=d,p[7]=x,p[11]=_,p[15]=m,this}identity(){return this.set(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1),this}clone(){return new i().fromArray(this.elements)}copy(t){let e=this.elements,n=t.elements;return e[0]=n[0],e[1]=n[1],e[2]=n[2],e[3]=n[3],e[4]=n[4],e[5]=n[5],e[6]=n[6],e[7]=n[7],e[8]=n[8],e[9]=n[9],e[10]=n[10],e[11]=n[11],e[12]=n[12],e[13]=n[13],e[14]=n[14],e[15]=n[15],this}copyPosition(t){let e=this.elements,n=t.elements;return e[12]=n[12],e[13]=n[13],e[14]=n[14],this}setFromMatrix3(t){let e=t.elements;return this.set(e[0],e[3],e[6],0,e[1],e[4],e[7],0,e[2],e[5],e[8],0,0,0,0,1),this}extractBasis(t,e,n){return t.setFromMatrixColumn(this,0),e.setFromMatrixColumn(this,1),n.setFromMatrixColumn(this,2),this}makeBasis(t,e,n){return this.set(t.x,e.x,n.x,0,t.y,e.y,n.y,0,t.z,e.z,n.z,0,0,0,0,1),this}extractRotation(t){let e=this.elements,n=t.elements,s=1/is.setFromMatrixColumn(t,0).length(),r=1/is.setFromMatrixColumn(t,1).length(),o=1/is.setFromMatrixColumn(t,2).length();return e[0]=n[0]*s,e[1]=n[1]*s,e[2]=n[2]*s,e[3]=0,e[4]=n[4]*r,e[5]=n[5]*r,e[6]=n[6]*r,e[7]=0,e[8]=n[8]*o,e[9]=n[9]*o,e[10]=n[10]*o,e[11]=0,e[12]=0,e[13]=0,e[14]=0,e[15]=1,this}makeRotationFromEuler(t){let e=this.elements,n=t.x,s=t.y,r=t.z,o=Math.cos(n),a=Math.sin(n),c=Math.cos(s),l=Math.sin(s),h=Math.cos(r),u=Math.sin(r);if(t.order==="XYZ"){let f=o*h,d=o*u,x=a*h,_=a*u;e[0]=c*h,e[4]=-c*u,e[8]=l,e[1]=d+x*l,e[5]=f-_*l,e[9]=-a*c,e[2]=_-f*l,e[6]=x+d*l,e[10]=o*c}else if(t.order==="YXZ"){let f=c*h,d=c*u,x=l*h,_=l*u;e[0]=f+_*a,e[4]=x*a-d,e[8]=o*l,e[1]=o*u,e[5]=o*h,e[9]=-a,e[2]=d*a-x,e[6]=_+f*a,e[10]=o*c}else if(t.order==="ZXY"){let f=c*h,d=c*u,x=l*h,_=l*u;e[0]=f-_*a,e[4]=-o*u,e[8]=x+d*a,e[1]=d+x*a,e[5]=o*h,e[9]=_-f*a,e[2]=-o*l,e[6]=a,e[10]=o*c}else if(t.order==="ZYX"){let f=o*h,d=o*u,x=a*h,_=a*u;e[0]=c*h,e[4]=x*l-d,e[8]=f*l+_,e[1]=c*u,e[5]=_*l+f,e[9]=d*l-x,e[2]=-l,e[6]=a*c,e[10]=o*c}else if(t.order==="YZX"){let f=o*c,d=o*l,x=a*c,_=a*l;e[0]=c*h,e[4]=_-f*u,e[8]=x*u+d,e[1]=u,e[5]=o*h,e[9]=-a*h,e[2]=-l*h,e[6]=d*u+x,e[10]=f-_*u}else if(t.order==="XZY"){let f=o*c,d=o*l,x=a*c,_=a*l;e[0]=c*h,e[4]=-u,e[8]=l*h,e[1]=f*u+_,e[5]=o*h,e[9]=d*u-x,e[2]=x*u-d,e[6]=a*h,e[10]=_*u+f}return e[3]=0,e[7]=0,e[11]=0,e[12]=0,e[13]=0,e[14]=0,e[15]=1,this}makeRotationFromQuaternion(t){return this.compose(ku,t,Vu)}lookAt(t,e,n){let s=this.elements;return Qe.subVectors(t,e),Qe.lengthSq()===0&&(Qe.z=1),Qe.normalize(),oi.crossVectors(n,Qe),oi.lengthSq()===0&&(Math.abs(n.z)===1?Qe.x+=1e-4:Qe.z+=1e-4,Qe.normalize(),oi.crossVectors(n,Qe)),oi.normalize(),io.crossVectors(Qe,oi),s[0]=oi.x,s[4]=io.x,s[8]=Qe.x,s[1]=oi.y,s[5]=io.y,s[9]=Qe.y,s[2]=oi.z,s[6]=io.z,s[10]=Qe.z,this}multiply(t){return this.multiplyMatrices(this,t)}premultiply(t){return this.multiplyMatrices(t,this)}multiplyMatrices(t,e){let n=t.elements,s=e.elements,r=this.elements,o=n[0],a=n[4],c=n[8],l=n[12],h=n[1],u=n[5],f=n[9],d=n[13],x=n[2],_=n[6],m=n[10],p=n[14],b=n[3],S=n[7],g=n[11],T=n[15],E=s[0],C=s[4],L=s[8],y=s[12],v=s[1],R=s[5],D=s[9],U=s[13],B=s[2],V=s[6],k=s[10],$=s[14],W=s[3],ct=s[7],gt=s[11],Mt=s[15];return r[0]=o*E+a*v+c*B+l*W,r[4]=o*C+a*R+c*V+l*ct,r[8]=o*L+a*D+c*k+l*gt,r[12]=o*y+a*U+c*$+l*Mt,r[1]=h*E+u*v+f*B+d*W,r[5]=h*C+u*R+f*V+d*ct,r[9]=h*L+u*D+f*k+d*gt,r[13]=h*y+u*U+f*$+d*Mt,r[2]=x*E+_*v+m*B+p*W,r[6]=x*C+_*R+m*V+p*ct,r[10]=x*L+_*D+m*k+p*gt,r[14]=x*y+_*U+m*$+p*Mt,r[3]=b*E+S*v+g*B+T*W,r[7]=b*C+S*R+g*V+T*ct,r[11]=b*L+S*D+g*k+T*gt,r[15]=b*y+S*U+g*$+T*Mt,this}multiplyScalar(t){let e=this.elements;return e[0]*=t,e[4]*=t,e[8]*=t,e[12]*=t,e[1]*=t,e[5]*=t,e[9]*=t,e[13]*=t,e[2]*=t,e[6]*=t,e[10]*=t,e[14]*=t,e[3]*=t,e[7]*=t,e[11]*=t,e[15]*=t,this}determinant(){let t=this.elements,e=t[0],n=t[4],s=t[8],r=t[12],o=t[1],a=t[5],c=t[9],l=t[13],h=t[2],u=t[6],f=t[10],d=t[14],x=t[3],_=t[7],m=t[11],p=t[15];return x*(+r*c*u-s*l*u-r*a*f+n*l*f+s*a*d-n*c*d)+_*(+e*c*d-e*l*f+r*o*f-s*o*d+s*l*h-r*c*h)+m*(+e*l*u-e*a*d-r*o*u+n*o*d+r*a*h-n*l*h)+p*(-s*a*h-e*c*u+e*a*f+s*o*u-n*o*f+n*c*h)}transpose(){let t=this.elements,e;return e=t[1],t[1]=t[4],t[4]=e,e=t[2],t[2]=t[8],t[8]=e,e=t[6],t[6]=t[9],t[9]=e,e=t[3],t[3]=t[12],t[12]=e,e=t[7],t[7]=t[13],t[13]=e,e=t[11],t[11]=t[14],t[14]=e,this}setPosition(t,e,n){let s=this.elements;return t.isVector3?(s[12]=t.x,s[13]=t.y,s[14]=t.z):(s[12]=t,s[13]=e,s[14]=n),this}invert(){let t=this.elements,e=t[0],n=t[1],s=t[2],r=t[3],o=t[4],a=t[5],c=t[6],l=t[7],h=t[8],u=t[9],f=t[10],d=t[11],x=t[12],_=t[13],m=t[14],p=t[15],b=u*m*l-_*f*l+_*c*d-a*m*d-u*c*p+a*f*p,S=x*f*l-h*m*l-x*c*d+o*m*d+h*c*p-o*f*p,g=h*_*l-x*u*l+x*a*d-o*_*d-h*a*p+o*u*p,T=x*u*c-h*_*c-x*a*f+o*_*f+h*a*m-o*u*m,E=e*b+n*S+s*g+r*T;if(E===0)return this.set(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);let C=1/E;return t[0]=b*C,t[1]=(_*f*r-u*m*r-_*s*d+n*m*d+u*s*p-n*f*p)*C,t[2]=(a*m*r-_*c*r+_*s*l-n*m*l-a*s*p+n*c*p)*C,t[3]=(u*c*r-a*f*r-u*s*l+n*f*l+a*s*d-n*c*d)*C,t[4]=S*C,t[5]=(h*m*r-x*f*r+x*s*d-e*m*d-h*s*p+e*f*p)*C,t[6]=(x*c*r-o*m*r-x*s*l+e*m*l+o*s*p-e*c*p)*C,t[7]=(o*f*r-h*c*r+h*s*l-e*f*l-o*s*d+e*c*d)*C,t[8]=g*C,t[9]=(x*u*r-h*_*r-x*n*d+e*_*d+h*n*p-e*u*p)*C,t[10]=(o*_*r-x*a*r+x*n*l-e*_*l-o*n*p+e*a*p)*C,t[11]=(h*a*r-o*u*r-h*n*l+e*u*l+o*n*d-e*a*d)*C,t[12]=T*C,t[13]=(h*_*s-x*u*s+x*n*f-e*_*f-h*n*m+e*u*m)*C,t[14]=(x*a*s-o*_*s-x*n*c+e*_*c+o*n*m-e*a*m)*C,t[15]=(o*u*s-h*a*s+h*n*c-e*u*c-o*n*f+e*a*f)*C,this}scale(t){let e=this.elements,n=t.x,s=t.y,r=t.z;return e[0]*=n,e[4]*=s,e[8]*=r,e[1]*=n,e[5]*=s,e[9]*=r,e[2]*=n,e[6]*=s,e[10]*=r,e[3]*=n,e[7]*=s,e[11]*=r,this}getMaxScaleOnAxis(){let t=this.elements,e=t[0]*t[0]+t[1]*t[1]+t[2]*t[2],n=t[4]*t[4]+t[5]*t[5]+t[6]*t[6],s=t[8]*t[8]+t[9]*t[9]+t[10]*t[10];return Math.sqrt(Math.max(e,n,s))}makeTranslation(t,e,n){return t.isVector3?this.set(1,0,0,t.x,0,1,0,t.y,0,0,1,t.z,0,0,0,1):this.set(1,0,0,t,0,1,0,e,0,0,1,n,0,0,0,1),this}makeRotationX(t){let e=Math.cos(t),n=Math.sin(t);return this.set(1,0,0,0,0,e,-n,0,0,n,e,0,0,0,0,1),this}makeRotationY(t){let e=Math.cos(t),n=Math.sin(t);return this.set(e,0,n,0,0,1,0,0,-n,0,e,0,0,0,0,1),this}makeRotationZ(t){let e=Math.cos(t),n=Math.sin(t);return this.set(e,-n,0,0,n,e,0,0,0,0,1,0,0,0,0,1),this}makeRotationAxis(t,e){let n=Math.cos(e),s=Math.sin(e),r=1-n,o=t.x,a=t.y,c=t.z,l=r*o,h=r*a;return this.set(l*o+n,l*a-s*c,l*c+s*a,0,l*a+s*c,h*a+n,h*c-s*o,0,l*c-s*a,h*c+s*o,r*c*c+n,0,0,0,0,1),this}makeScale(t,e,n){return this.set(t,0,0,0,0,e,0,0,0,0,n,0,0,0,0,1),this}makeShear(t,e,n,s,r,o){return this.set(1,n,r,0,t,1,o,0,e,s,1,0,0,0,0,1),this}compose(t,e,n){let s=this.elements,r=e._x,o=e._y,a=e._z,c=e._w,l=r+r,h=o+o,u=a+a,f=r*l,d=r*h,x=r*u,_=o*h,m=o*u,p=a*u,b=c*l,S=c*h,g=c*u,T=n.x,E=n.y,C=n.z;return s[0]=(1-(_+p))*T,s[1]=(d+g)*T,s[2]=(x-S)*T,s[3]=0,s[4]=(d-g)*E,s[5]=(1-(f+p))*E,s[6]=(m+b)*E,s[7]=0,s[8]=(x+S)*C,s[9]=(m-b)*C,s[10]=(1-(f+_))*C,s[11]=0,s[12]=t.x,s[13]=t.y,s[14]=t.z,s[15]=1,this}decompose(t,e,n){let s=this.elements,r=is.set(s[0],s[1],s[2]).length(),o=is.set(s[4],s[5],s[6]).length(),a=is.set(s[8],s[9],s[10]).length();this.determinant()<0&&(r=-r),t.x=s[12],t.y=s[13],t.z=s[14],gn.copy(this);let l=1/r,h=1/o,u=1/a;return gn.elements[0]*=l,gn.elements[1]*=l,gn.elements[2]*=l,gn.elements[4]*=h,gn.elements[5]*=h,gn.elements[6]*=h,gn.elements[8]*=u,gn.elements[9]*=u,gn.elements[10]*=u,e.setFromRotationMatrix(gn),n.x=r,n.y=o,n.z=a,this}makePerspective(t,e,n,s,r,o,a=xn,c=!1){let l=this.elements,h=2*r/(e-t),u=2*r/(n-s),f=(e+t)/(e-t),d=(n+s)/(n-s),x,_;if(c)x=r/(o-r),_=o*r/(o-r);else if(a===xn)x=-(o+r)/(o-r),_=-2*o*r/(o-r);else if(a===rr)x=-o/(o-r),_=-o*r/(o-r);else throw new Error("THREE.Matrix4.makePerspective(): Invalid coordinate system: "+a);return l[0]=h,l[4]=0,l[8]=f,l[12]=0,l[1]=0,l[5]=u,l[9]=d,l[13]=0,l[2]=0,l[6]=0,l[10]=x,l[14]=_,l[3]=0,l[7]=0,l[11]=-1,l[15]=0,this}makeOrthographic(t,e,n,s,r,o,a=xn,c=!1){let l=this.elements,h=2/(e-t),u=2/(n-s),f=-(e+t)/(e-t),d=-(n+s)/(n-s),x,_;if(c)x=1/(o-r),_=o/(o-r);else if(a===xn)x=-2/(o-r),_=-(o+r)/(o-r);else if(a===rr)x=-1/(o-r),_=-r/(o-r);else throw new Error("THREE.Matrix4.makeOrthographic(): Invalid coordinate system: "+a);return l[0]=h,l[4]=0,l[8]=0,l[12]=f,l[1]=0,l[5]=u,l[9]=0,l[13]=d,l[2]=0,l[6]=0,l[10]=x,l[14]=_,l[3]=0,l[7]=0,l[11]=0,l[15]=1,this}equals(t){let e=this.elements,n=t.elements;for(let s=0;s<16;s++)if(e[s]!==n[s])return!1;return!0}fromArray(t,e=0){for(let n=0;n<16;n++)this.elements[n]=t[n+e];return this}toArray(t=[],e=0){let n=this.elements;return t[e]=n[0],t[e+1]=n[1],t[e+2]=n[2],t[e+3]=n[3],t[e+4]=n[4],t[e+5]=n[5],t[e+6]=n[6],t[e+7]=n[7],t[e+8]=n[8],t[e+9]=n[9],t[e+10]=n[10],t[e+11]=n[11],t[e+12]=n[12],t[e+13]=n[13],t[e+14]=n[14],t[e+15]=n[15],t}},is=new I,gn=new $t,ku=new I(0,0,0),Vu=new I(1,1,1),oi=new I,io=new I,Qe=new I,ul=new $t,fl=new Te,Ue=class i{constructor(t=0,e=0,n=0,s=i.DEFAULT_ORDER){this.isEuler=!0,this._x=t,this._y=e,this._z=n,this._order=s}get x(){return this._x}set x(t){this._x=t,this._onChangeCallback()}get y(){return this._y}set y(t){this._y=t,this._onChangeCallback()}get z(){return this._z}set z(t){this._z=t,this._onChangeCallback()}get order(){return this._order}set order(t){this._order=t,this._onChangeCallback()}set(t,e,n,s=this._order){return this._x=t,this._y=e,this._z=n,this._order=s,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._order)}copy(t){return this._x=t._x,this._y=t._y,this._z=t._z,this._order=t._order,this._onChangeCallback(),this}setFromRotationMatrix(t,e=this._order,n=!0){let s=t.elements,r=s[0],o=s[4],a=s[8],c=s[1],l=s[5],h=s[9],u=s[2],f=s[6],d=s[10];switch(e){case"XYZ":this._y=Math.asin(Jt(a,-1,1)),Math.abs(a)<.9999999?(this._x=Math.atan2(-h,d),this._z=Math.atan2(-o,r)):(this._x=Math.atan2(f,l),this._z=0);break;case"YXZ":this._x=Math.asin(-Jt(h,-1,1)),Math.abs(h)<.9999999?(this._y=Math.atan2(a,d),this._z=Math.atan2(c,l)):(this._y=Math.atan2(-u,r),this._z=0);break;case"ZXY":this._x=Math.asin(Jt(f,-1,1)),Math.abs(f)<.9999999?(this._y=Math.atan2(-u,d),this._z=Math.atan2(-o,l)):(this._y=0,this._z=Math.atan2(c,r));break;case"ZYX":this._y=Math.asin(-Jt(u,-1,1)),Math.abs(u)<.9999999?(this._x=Math.atan2(f,d),this._z=Math.atan2(c,r)):(this._x=0,this._z=Math.atan2(-o,l));break;case"YZX":this._z=Math.asin(Jt(c,-1,1)),Math.abs(c)<.9999999?(this._x=Math.atan2(-h,l),this._y=Math.atan2(-u,r)):(this._x=0,this._y=Math.atan2(a,d));break;case"XZY":this._z=Math.asin(-Jt(o,-1,1)),Math.abs(o)<.9999999?(this._x=Math.atan2(f,l),this._y=Math.atan2(a,r)):(this._x=Math.atan2(-h,d),this._y=0);break;default:console.warn("THREE.Euler: .setFromRotationMatrix() encountered an unknown order: "+e)}return this._order=e,n===!0&&this._onChangeCallback(),this}setFromQuaternion(t,e,n){return ul.makeRotationFromQuaternion(t),this.setFromRotationMatrix(ul,e,n)}setFromVector3(t,e=this._order){return this.set(t.x,t.y,t.z,e)}reorder(t){return fl.setFromEuler(this),this.setFromQuaternion(fl,t)}equals(t){return t._x===this._x&&t._y===this._y&&t._z===this._z&&t._order===this._order}fromArray(t){return this._x=t[0],this._y=t[1],this._z=t[2],t[3]!==void 0&&(this._order=t[3]),this._onChangeCallback(),this}toArray(t=[],e=0){return t[e]=this._x,t[e+1]=this._y,t[e+2]=this._z,t[e+3]=this._order,t}_onChange(t){return this._onChangeCallback=t,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._order}};Ue.DEFAULT_ORDER="XYZ";var vs=class{constructor(){this.mask=1}set(t){this.mask=(1<<t|0)>>>0}enable(t){this.mask|=1<<t|0}enableAll(){this.mask=-1}toggle(t){this.mask^=1<<t|0}disable(t){this.mask&=~(1<<t|0)}disableAll(){this.mask=0}test(t){return(this.mask&t.mask)!==0}isEnabled(t){return(this.mask&(1<<t|0))!==0}},Hu=0,dl=new I,ss=new Te,Wn=new $t,so=new I,qs=new I,Gu=new I,Wu=new Te,pl=new I(1,0,0),ml=new I(0,1,0),gl=new I(0,0,1),_l={type:"added"},Xu={type:"removed"},rs={type:"childadded",child:null},C0={type:"childremoved",child:null},we=class i extends Kn{constructor(){super(),this.isObject3D=!0,Object.defineProperty(this,"id",{value:Hu++}),this.uuid=Zn(),this.name="",this.type="Object3D",this.parent=null,this.children=[],this.up=i.DEFAULT_UP.clone();let t=new I,e=new Ue,n=new Te,s=new I(1,1,1);function r(){n.setFromEuler(e,!1)}function o(){e.setFromQuaternion(n,void 0,!1)}e._onChange(r),n._onChange(o),Object.defineProperties(this,{position:{configurable:!0,enumerable:!0,value:t},rotation:{configurable:!0,enumerable:!0,value:e},quaternion:{configurable:!0,enumerable:!0,value:n},scale:{configurable:!0,enumerable:!0,value:s},modelViewMatrix:{value:new $t},normalMatrix:{value:new Xt}}),this.matrix=new $t,this.matrixWorld=new $t,this.matrixAutoUpdate=i.DEFAULT_MATRIX_AUTO_UPDATE,this.matrixWorldAutoUpdate=i.DEFAULT_MATRIX_WORLD_AUTO_UPDATE,this.matrixWorldNeedsUpdate=!1,this.layers=new vs,this.visible=!0,this.castShadow=!1,this.receiveShadow=!1,this.frustumCulled=!0,this.renderOrder=0,this.animations=[],this.customDepthMaterial=void 0,this.customDistanceMaterial=void 0,this.userData={}}onBeforeShadow(){}onAfterShadow(){}onBeforeRender(){}onAfterRender(){}applyMatrix4(t){this.matrixAutoUpdate&&this.updateMatrix(),this.matrix.premultiply(t),this.matrix.decompose(this.position,this.quaternion,this.scale)}applyQuaternion(t){return this.quaternion.premultiply(t),this}setRotationFromAxisAngle(t,e){this.quaternion.setFromAxisAngle(t,e)}setRotationFromEuler(t){this.quaternion.setFromEuler(t,!0)}setRotationFromMatrix(t){this.quaternion.setFromRotationMatrix(t)}setRotationFromQuaternion(t){this.quaternion.copy(t)}rotateOnAxis(t,e){return ss.setFromAxisAngle(t,e),this.quaternion.multiply(ss),this}rotateOnWorldAxis(t,e){return ss.setFromAxisAngle(t,e),this.quaternion.premultiply(ss),this}rotateX(t){return this.rotateOnAxis(pl,t)}rotateY(t){return this.rotateOnAxis(ml,t)}rotateZ(t){return this.rotateOnAxis(gl,t)}translateOnAxis(t,e){return dl.copy(t).applyQuaternion(this.quaternion),this.position.add(dl.multiplyScalar(e)),this}translateX(t){return this.translateOnAxis(pl,t)}translateY(t){return this.translateOnAxis(ml,t)}translateZ(t){return this.translateOnAxis(gl,t)}localToWorld(t){return this.updateWorldMatrix(!0,!1),t.applyMatrix4(this.matrixWorld)}worldToLocal(t){return this.updateWorldMatrix(!0,!1),t.applyMatrix4(Wn.copy(this.matrixWorld).invert())}lookAt(t,e,n){t.isVector3?so.copy(t):so.set(t,e,n);let s=this.parent;this.updateWorldMatrix(!0,!1),qs.setFromMatrixPosition(this.matrixWorld),this.isCamera||this.isLight?Wn.lookAt(qs,so,this.up):Wn.lookAt(so,qs,this.up),this.quaternion.setFromRotationMatrix(Wn),s&&(Wn.extractRotation(s.matrixWorld),ss.setFromRotationMatrix(Wn),this.quaternion.premultiply(ss.invert()))}add(t){if(arguments.length>1){for(let e=0;e<arguments.length;e++)this.add(arguments[e]);return this}return t===this?(console.error("THREE.Object3D.add: object can't be added as a child of itself.",t),this):(t&&t.isObject3D?(t.removeFromParent(),t.parent=this,this.children.push(t),t.dispatchEvent(_l),rs.child=t,this.dispatchEvent(rs),rs.child=null):console.error("THREE.Object3D.add: object not an instance of THREE.Object3D.",t),this)}remove(t){if(arguments.length>1){for(let n=0;n<arguments.length;n++)this.remove(arguments[n]);return this}let e=this.children.indexOf(t);return e!==-1&&(t.parent=null,this.children.splice(e,1),t.dispatchEvent(Xu),C0.child=t,this.dispatchEvent(C0),C0.child=null),this}removeFromParent(){let t=this.parent;return t!==null&&t.remove(this),this}clear(){return this.remove(...this.children)}attach(t){return this.updateWorldMatrix(!0,!1),Wn.copy(this.matrixWorld).invert(),t.parent!==null&&(t.parent.updateWorldMatrix(!0,!1),Wn.multiply(t.parent.matrixWorld)),t.applyMatrix4(Wn),t.removeFromParent(),t.parent=this,this.children.push(t),t.updateWorldMatrix(!1,!0),t.dispatchEvent(_l),rs.child=t,this.dispatchEvent(rs),rs.child=null,this}getObjectById(t){return this.getObjectByProperty("id",t)}getObjectByName(t){return this.getObjectByProperty("name",t)}getObjectByProperty(t,e){if(this[t]===e)return this;for(let n=0,s=this.children.length;n<s;n++){let o=this.children[n].getObjectByProperty(t,e);if(o!==void 0)return o}}getObjectsByProperty(t,e,n=[]){this[t]===e&&n.push(this);let s=this.children;for(let r=0,o=s.length;r<o;r++)s[r].getObjectsByProperty(t,e,n);return n}getWorldPosition(t){return this.updateWorldMatrix(!0,!1),t.setFromMatrixPosition(this.matrixWorld)}getWorldQuaternion(t){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(qs,t,Gu),t}getWorldScale(t){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(qs,Wu,t),t}getWorldDirection(t){this.updateWorldMatrix(!0,!1);let e=this.matrixWorld.elements;return t.set(e[8],e[9],e[10]).normalize()}raycast(){}traverse(t){t(this);let e=this.children;for(let n=0,s=e.length;n<s;n++)e[n].traverse(t)}traverseVisible(t){if(this.visible===!1)return;t(this);let e=this.children;for(let n=0,s=e.length;n<s;n++)e[n].traverseVisible(t)}traverseAncestors(t){let e=this.parent;e!==null&&(t(e),e.traverseAncestors(t))}updateMatrix(){this.matrix.compose(this.position,this.quaternion,this.scale),this.matrixWorldNeedsUpdate=!0}updateMatrixWorld(t){this.matrixAutoUpdate&&this.updateMatrix(),(this.matrixWorldNeedsUpdate||t)&&(this.matrixWorldAutoUpdate===!0&&(this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix)),this.matrixWorldNeedsUpdate=!1,t=!0);let e=this.children;for(let n=0,s=e.length;n<s;n++)e[n].updateMatrixWorld(t)}updateWorldMatrix(t,e){let n=this.parent;if(t===!0&&n!==null&&n.updateWorldMatrix(!0,!1),this.matrixAutoUpdate&&this.updateMatrix(),this.matrixWorldAutoUpdate===!0&&(this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix)),e===!0){let s=this.children;for(let r=0,o=s.length;r<o;r++)s[r].updateWorldMatrix(!1,!0)}}toJSON(t){let e=t===void 0||typeof t=="string",n={};e&&(t={geometries:{},materials:{},textures:{},images:{},shapes:{},skeletons:{},animations:{},nodes:{}},n.metadata={version:4.7,type:"Object",generator:"Object3D.toJSON"});let s={};s.uuid=this.uuid,s.type=this.type,this.name!==""&&(s.name=this.name),this.castShadow===!0&&(s.castShadow=!0),this.receiveShadow===!0&&(s.receiveShadow=!0),this.visible===!1&&(s.visible=!1),this.frustumCulled===!1&&(s.frustumCulled=!1),this.renderOrder!==0&&(s.renderOrder=this.renderOrder),Object.keys(this.userData).length>0&&(s.userData=this.userData),s.layers=this.layers.mask,s.matrix=this.matrix.toArray(),s.up=this.up.toArray(),this.matrixAutoUpdate===!1&&(s.matrixAutoUpdate=!1),this.isInstancedMesh&&(s.type="InstancedMesh",s.count=this.count,s.instanceMatrix=this.instanceMatrix.toJSON(),this.instanceColor!==null&&(s.instanceColor=this.instanceColor.toJSON())),this.isBatchedMesh&&(s.type="BatchedMesh",s.perObjectFrustumCulled=this.perObjectFrustumCulled,s.sortObjects=this.sortObjects,s.drawRanges=this._drawRanges,s.reservedRanges=this._reservedRanges,s.geometryInfo=this._geometryInfo.map(a=>({...a,boundingBox:a.boundingBox?a.boundingBox.toJSON():void 0,boundingSphere:a.boundingSphere?a.boundingSphere.toJSON():void 0})),s.instanceInfo=this._instanceInfo.map(a=>({...a})),s.availableInstanceIds=this._availableInstanceIds.slice(),s.availableGeometryIds=this._availableGeometryIds.slice(),s.nextIndexStart=this._nextIndexStart,s.nextVertexStart=this._nextVertexStart,s.geometryCount=this._geometryCount,s.maxInstanceCount=this._maxInstanceCount,s.maxVertexCount=this._maxVertexCount,s.maxIndexCount=this._maxIndexCount,s.geometryInitialized=this._geometryInitialized,s.matricesTexture=this._matricesTexture.toJSON(t),s.indirectTexture=this._indirectTexture.toJSON(t),this._colorsTexture!==null&&(s.colorsTexture=this._colorsTexture.toJSON(t)),this.boundingSphere!==null&&(s.boundingSphere=this.boundingSphere.toJSON()),this.boundingBox!==null&&(s.boundingBox=this.boundingBox.toJSON()));function r(a,c){return a[c.uuid]===void 0&&(a[c.uuid]=c.toJSON(t)),c.uuid}if(this.isScene)this.background&&(this.background.isColor?s.background=this.background.toJSON():this.background.isTexture&&(s.background=this.background.toJSON(t).uuid)),this.environment&&this.environment.isTexture&&this.environment.isRenderTargetTexture!==!0&&(s.environment=this.environment.toJSON(t).uuid);else if(this.isMesh||this.isLine||this.isPoints){s.geometry=r(t.geometries,this.geometry);let a=this.geometry.parameters;if(a!==void 0&&a.shapes!==void 0){let c=a.shapes;if(Array.isArray(c))for(let l=0,h=c.length;l<h;l++){let u=c[l];r(t.shapes,u)}else r(t.shapes,c)}}if(this.isSkinnedMesh&&(s.bindMode=this.bindMode,s.bindMatrix=this.bindMatrix.toArray(),this.skeleton!==void 0&&(r(t.skeletons,this.skeleton),s.skeleton=this.skeleton.uuid)),this.material!==void 0)if(Array.isArray(this.material)){let a=[];for(let c=0,l=this.material.length;c<l;c++)a.push(r(t.materials,this.material[c]));s.material=a}else s.material=r(t.materials,this.material);if(this.children.length>0){s.children=[];for(let a=0;a<this.children.length;a++)s.children.push(this.children[a].toJSON(t).object)}if(this.animations.length>0){s.animations=[];for(let a=0;a<this.animations.length;a++){let c=this.animations[a];s.animations.push(r(t.animations,c))}}if(e){let a=o(t.geometries),c=o(t.materials),l=o(t.textures),h=o(t.images),u=o(t.shapes),f=o(t.skeletons),d=o(t.animations),x=o(t.nodes);a.length>0&&(n.geometries=a),c.length>0&&(n.materials=c),l.length>0&&(n.textures=l),h.length>0&&(n.images=h),u.length>0&&(n.shapes=u),f.length>0&&(n.skeletons=f),d.length>0&&(n.animations=d),x.length>0&&(n.nodes=x)}return n.object=s,n;function o(a){let c=[];for(let l in a){let h=a[l];delete h.metadata,c.push(h)}return c}}clone(t){return new this.constructor().copy(this,t)}copy(t,e=!0){if(this.name=t.name,this.up.copy(t.up),this.position.copy(t.position),this.rotation.order=t.rotation.order,this.quaternion.copy(t.quaternion),this.scale.copy(t.scale),this.matrix.copy(t.matrix),this.matrixWorld.copy(t.matrixWorld),this.matrixAutoUpdate=t.matrixAutoUpdate,this.matrixWorldAutoUpdate=t.matrixWorldAutoUpdate,this.matrixWorldNeedsUpdate=t.matrixWorldNeedsUpdate,this.layers.mask=t.layers.mask,this.visible=t.visible,this.castShadow=t.castShadow,this.receiveShadow=t.receiveShadow,this.frustumCulled=t.frustumCulled,this.renderOrder=t.renderOrder,this.animations=t.animations.slice(),this.userData=JSON.parse(JSON.stringify(t.userData)),e===!0)for(let n=0;n<t.children.length;n++){let s=t.children[n];this.add(s.clone())}return this}};we.DEFAULT_UP=new I(0,1,0);we.DEFAULT_MATRIX_AUTO_UPDATE=!0;we.DEFAULT_MATRIX_WORLD_AUTO_UPDATE=!0;var _n=new I,Xn=new I,R0=new I,qn=new I,os=new I,as=new I,xl=new I,I0=new I,P0=new I,L0=new I,D0=new re,U0=new re,N0=new re,Yn=class i{constructor(t=new I,e=new I,n=new I){this.a=t,this.b=e,this.c=n}static getNormal(t,e,n,s){s.subVectors(n,e),_n.subVectors(t,e),s.cross(_n);let r=s.lengthSq();return r>0?s.multiplyScalar(1/Math.sqrt(r)):s.set(0,0,0)}static getBarycoord(t,e,n,s,r){_n.subVectors(s,e),Xn.subVectors(n,e),R0.subVectors(t,e);let o=_n.dot(_n),a=_n.dot(Xn),c=_n.dot(R0),l=Xn.dot(Xn),h=Xn.dot(R0),u=o*l-a*a;if(u===0)return r.set(0,0,0),null;let f=1/u,d=(l*c-a*h)*f,x=(o*h-a*c)*f;return r.set(1-d-x,x,d)}static containsPoint(t,e,n,s){return this.getBarycoord(t,e,n,s,qn)===null?!1:qn.x>=0&&qn.y>=0&&qn.x+qn.y<=1}static getInterpolation(t,e,n,s,r,o,a,c){return this.getBarycoord(t,e,n,s,qn)===null?(c.x=0,c.y=0,"z"in c&&(c.z=0),"w"in c&&(c.w=0),null):(c.setScalar(0),c.addScaledVector(r,qn.x),c.addScaledVector(o,qn.y),c.addScaledVector(a,qn.z),c)}static getInterpolatedAttribute(t,e,n,s,r,o){return D0.setScalar(0),U0.setScalar(0),N0.setScalar(0),D0.fromBufferAttribute(t,e),U0.fromBufferAttribute(t,n),N0.fromBufferAttribute(t,s),o.setScalar(0),o.addScaledVector(D0,r.x),o.addScaledVector(U0,r.y),o.addScaledVector(N0,r.z),o}static isFrontFacing(t,e,n,s){return _n.subVectors(n,e),Xn.subVectors(t,e),_n.cross(Xn).dot(s)<0}set(t,e,n){return this.a.copy(t),this.b.copy(e),this.c.copy(n),this}setFromPointsAndIndices(t,e,n,s){return this.a.copy(t[e]),this.b.copy(t[n]),this.c.copy(t[s]),this}setFromAttributeAndIndices(t,e,n,s){return this.a.fromBufferAttribute(t,e),this.b.fromBufferAttribute(t,n),this.c.fromBufferAttribute(t,s),this}clone(){return new this.constructor().copy(this)}copy(t){return this.a.copy(t.a),this.b.copy(t.b),this.c.copy(t.c),this}getArea(){return _n.subVectors(this.c,this.b),Xn.subVectors(this.a,this.b),_n.cross(Xn).length()*.5}getMidpoint(t){return t.addVectors(this.a,this.b).add(this.c).multiplyScalar(1/3)}getNormal(t){return i.getNormal(this.a,this.b,this.c,t)}getPlane(t){return t.setFromCoplanarPoints(this.a,this.b,this.c)}getBarycoord(t,e){return i.getBarycoord(t,this.a,this.b,this.c,e)}getInterpolation(t,e,n,s,r){return i.getInterpolation(t,this.a,this.b,this.c,e,n,s,r)}containsPoint(t){return i.containsPoint(t,this.a,this.b,this.c)}isFrontFacing(t){return i.isFrontFacing(this.a,this.b,this.c,t)}intersectsBox(t){return t.intersectsTriangle(this)}closestPointToPoint(t,e){let n=this.a,s=this.b,r=this.c,o,a;os.subVectors(s,n),as.subVectors(r,n),I0.subVectors(t,n);let c=os.dot(I0),l=as.dot(I0);if(c<=0&&l<=0)return e.copy(n);P0.subVectors(t,s);let h=os.dot(P0),u=as.dot(P0);if(h>=0&&u<=h)return e.copy(s);let f=c*u-h*l;if(f<=0&&c>=0&&h<=0)return o=c/(c-h),e.copy(n).addScaledVector(os,o);L0.subVectors(t,r);let d=os.dot(L0),x=as.dot(L0);if(x>=0&&d<=x)return e.copy(r);let _=d*l-c*x;if(_<=0&&l>=0&&x<=0)return a=l/(l-x),e.copy(n).addScaledVector(as,a);let m=h*x-d*u;if(m<=0&&u-h>=0&&d-x>=0)return xl.subVectors(r,s),a=(u-h)/(u-h+(d-x)),e.copy(s).addScaledVector(xl,a);let p=1/(m+_+f);return o=_*p,a=f*p,e.copy(n).addScaledVector(os,o).addScaledVector(as,a)}equals(t){return t.a.equals(this.a)&&t.b.equals(this.b)&&t.c.equals(this.c)}},wh={aliceblue:15792383,antiquewhite:16444375,aqua:65535,aquamarine:8388564,azure:15794175,beige:16119260,bisque:16770244,black:0,blanchedalmond:16772045,blue:255,blueviolet:9055202,brown:10824234,burlywood:14596231,cadetblue:6266528,chartreuse:8388352,chocolate:13789470,coral:16744272,cornflowerblue:6591981,cornsilk:16775388,crimson:14423100,cyan:65535,darkblue:139,darkcyan:35723,darkgoldenrod:12092939,darkgray:11119017,darkgreen:25600,darkgrey:11119017,darkkhaki:12433259,darkmagenta:9109643,darkolivegreen:5597999,darkorange:16747520,darkorchid:10040012,darkred:9109504,darksalmon:15308410,darkseagreen:9419919,darkslateblue:4734347,darkslategray:3100495,darkslategrey:3100495,darkturquoise:52945,darkviolet:9699539,deeppink:16716947,deepskyblue:49151,dimgray:6908265,dimgrey:6908265,dodgerblue:2003199,firebrick:11674146,floralwhite:16775920,forestgreen:2263842,fuchsia:16711935,gainsboro:14474460,ghostwhite:16316671,gold:16766720,goldenrod:14329120,gray:8421504,green:32768,greenyellow:11403055,grey:8421504,honeydew:15794160,hotpink:16738740,indianred:13458524,indigo:4915330,ivory:16777200,khaki:15787660,lavender:15132410,lavenderblush:16773365,lawngreen:8190976,lemonchiffon:16775885,lightblue:11393254,lightcoral:15761536,lightcyan:14745599,lightgoldenrodyellow:16448210,lightgray:13882323,lightgreen:9498256,lightgrey:13882323,lightpink:16758465,lightsalmon:16752762,lightseagreen:2142890,lightskyblue:8900346,lightslategray:7833753,lightslategrey:7833753,lightsteelblue:11584734,lightyellow:16777184,lime:65280,limegreen:3329330,linen:16445670,magenta:16711935,maroon:8388608,mediumaquamarine:6737322,mediumblue:205,mediumorchid:12211667,mediumpurple:9662683,mediumseagreen:3978097,mediumslateblue:8087790,mediumspringgreen:64154,mediumturquoise:4772300,mediumvioletred:13047173,midnightblue:1644912,mintcream:16121850,mistyrose:16770273,moccasin:16770229,navajowhite:16768685,navy:128,oldlace:16643558,olive:8421376,olivedrab:7048739,orange:16753920,orangered:16729344,orchid:14315734,palegoldenrod:15657130,palegreen:10025880,paleturquoise:11529966,palevioletred:14381203,papayawhip:16773077,peachpuff:16767673,peru:13468991,pink:16761035,plum:14524637,powderblue:11591910,purple:8388736,rebeccapurple:6697881,red:16711680,rosybrown:12357519,royalblue:4286945,saddlebrown:9127187,salmon:16416882,sandybrown:16032864,seagreen:3050327,seashell:16774638,sienna:10506797,silver:12632256,skyblue:8900331,slateblue:6970061,slategray:7372944,slategrey:7372944,snow:16775930,springgreen:65407,steelblue:4620980,tan:13808780,teal:32896,thistle:14204888,tomato:16737095,turquoise:4251856,violet:15631086,wheat:16113331,white:16777215,whitesmoke:16119285,yellow:16776960,yellowgreen:10145074},ai={h:0,s:0,l:0},ro={h:0,s:0,l:0};function F0(i,t,e){return e<0&&(e+=1),e>1&&(e-=1),e<1/6?i+(t-i)*6*e:e<1/2?t:e<2/3?i+(t-i)*6*(2/3-e):i}var Gt=class{constructor(t,e,n){return this.isColor=!0,this.r=1,this.g=1,this.b=1,this.set(t,e,n)}set(t,e,n){if(e===void 0&&n===void 0){let s=t;s&&s.isColor?this.copy(s):typeof s=="number"?this.setHex(s):typeof s=="string"&&this.setStyle(s)}else this.setRGB(t,e,n);return this}setScalar(t){return this.r=t,this.g=t,this.b=t,this}setHex(t,e=ve){return t=Math.floor(t),this.r=(t>>16&255)/255,this.g=(t>>8&255)/255,this.b=(t&255)/255,ee.colorSpaceToWorking(this,e),this}setRGB(t,e,n,s=ee.workingColorSpace){return this.r=t,this.g=e,this.b=n,ee.colorSpaceToWorking(this,s),this}setHSL(t,e,n,s=ee.workingColorSpace){if(t=Nu(t,1),e=Jt(e,0,1),n=Jt(n,0,1),e===0)this.r=this.g=this.b=n;else{let r=n<=.5?n*(1+e):n+e-n*e,o=2*n-r;this.r=F0(o,r,t+1/3),this.g=F0(o,r,t),this.b=F0(o,r,t-1/3)}return ee.colorSpaceToWorking(this,s),this}setStyle(t,e=ve){function n(r){r!==void 0&&parseFloat(r)<1&&console.warn("THREE.Color: Alpha component of "+t+" will be ignored.")}let s;if(s=/^(\w+)\(([^\)]*)\)/.exec(t)){let r,o=s[1],a=s[2];switch(o){case"rgb":case"rgba":if(r=/^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return n(r[4]),this.setRGB(Math.min(255,parseInt(r[1],10))/255,Math.min(255,parseInt(r[2],10))/255,Math.min(255,parseInt(r[3],10))/255,e);if(r=/^\s*(\d+)\%\s*,\s*(\d+)\%\s*,\s*(\d+)\%\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return n(r[4]),this.setRGB(Math.min(100,parseInt(r[1],10))/100,Math.min(100,parseInt(r[2],10))/100,Math.min(100,parseInt(r[3],10))/100,e);break;case"hsl":case"hsla":if(r=/^\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\%\s*,\s*(\d*\.?\d+)\%\s*(?:,\s*(\d*\.?\d+)\s*)?$/.exec(a))return n(r[4]),this.setHSL(parseFloat(r[1])/360,parseFloat(r[2])/100,parseFloat(r[3])/100,e);break;default:console.warn("THREE.Color: Unknown color model "+t)}}else if(s=/^\#([A-Fa-f\d]+)$/.exec(t)){let r=s[1],o=r.length;if(o===3)return this.setRGB(parseInt(r.charAt(0),16)/15,parseInt(r.charAt(1),16)/15,parseInt(r.charAt(2),16)/15,e);if(o===6)return this.setHex(parseInt(r,16),e);console.warn("THREE.Color: Invalid hex color "+t)}else if(t&&t.length>0)return this.setColorName(t,e);return this}setColorName(t,e=ve){let n=wh[t.toLowerCase()];return n!==void 0?this.setHex(n,e):console.warn("THREE.Color: Unknown color "+t),this}clone(){return new this.constructor(this.r,this.g,this.b)}copy(t){return this.r=t.r,this.g=t.g,this.b=t.b,this}copySRGBToLinear(t){return this.r=Jn(t.r),this.g=Jn(t.g),this.b=Jn(t.b),this}copyLinearToSRGB(t){return this.r=gs(t.r),this.g=gs(t.g),this.b=gs(t.b),this}convertSRGBToLinear(){return this.copySRGBToLinear(this),this}convertLinearToSRGB(){return this.copyLinearToSRGB(this),this}getHex(t=ve){return ee.workingToColorSpace(Be.copy(this),t),Math.round(Jt(Be.r*255,0,255))*65536+Math.round(Jt(Be.g*255,0,255))*256+Math.round(Jt(Be.b*255,0,255))}getHexString(t=ve){return("000000"+this.getHex(t).toString(16)).slice(-6)}getHSL(t,e=ee.workingColorSpace){ee.workingToColorSpace(Be.copy(this),e);let n=Be.r,s=Be.g,r=Be.b,o=Math.max(n,s,r),a=Math.min(n,s,r),c,l,h=(a+o)/2;if(a===o)c=0,l=0;else{let u=o-a;switch(l=h<=.5?u/(o+a):u/(2-o-a),o){case n:c=(s-r)/u+(s<r?6:0);break;case s:c=(r-n)/u+2;break;case r:c=(n-s)/u+4;break}c/=6}return t.h=c,t.s=l,t.l=h,t}getRGB(t,e=ee.workingColorSpace){return ee.workingToColorSpace(Be.copy(this),e),t.r=Be.r,t.g=Be.g,t.b=Be.b,t}getStyle(t=ve){ee.workingToColorSpace(Be.copy(this),t);let e=Be.r,n=Be.g,s=Be.b;return t!==ve?`color(${t} ${e.toFixed(3)} ${n.toFixed(3)} ${s.toFixed(3)})`:`rgb(${Math.round(e*255)},${Math.round(n*255)},${Math.round(s*255)})`}offsetHSL(t,e,n){return this.getHSL(ai),this.setHSL(ai.h+t,ai.s+e,ai.l+n)}add(t){return this.r+=t.r,this.g+=t.g,this.b+=t.b,this}addColors(t,e){return this.r=t.r+e.r,this.g=t.g+e.g,this.b=t.b+e.b,this}addScalar(t){return this.r+=t,this.g+=t,this.b+=t,this}sub(t){return this.r=Math.max(0,this.r-t.r),this.g=Math.max(0,this.g-t.g),this.b=Math.max(0,this.b-t.b),this}multiply(t){return this.r*=t.r,this.g*=t.g,this.b*=t.b,this}multiplyScalar(t){return this.r*=t,this.g*=t,this.b*=t,this}lerp(t,e){return this.r+=(t.r-this.r)*e,this.g+=(t.g-this.g)*e,this.b+=(t.b-this.b)*e,this}lerpColors(t,e,n){return this.r=t.r+(e.r-t.r)*n,this.g=t.g+(e.g-t.g)*n,this.b=t.b+(e.b-t.b)*n,this}lerpHSL(t,e){this.getHSL(ai),t.getHSL(ro);let n=x0(ai.h,ro.h,e),s=x0(ai.s,ro.s,e),r=x0(ai.l,ro.l,e);return this.setHSL(n,s,r),this}setFromVector3(t){return this.r=t.x,this.g=t.y,this.b=t.z,this}applyMatrix3(t){let e=this.r,n=this.g,s=this.b,r=t.elements;return this.r=r[0]*e+r[3]*n+r[6]*s,this.g=r[1]*e+r[4]*n+r[7]*s,this.b=r[2]*e+r[5]*n+r[8]*s,this}equals(t){return t.r===this.r&&t.g===this.g&&t.b===this.b}fromArray(t,e=0){return this.r=t[e],this.g=t[e+1],this.b=t[e+2],this}toArray(t=[],e=0){return t[e]=this.r,t[e+1]=this.g,t[e+2]=this.b,t}fromBufferAttribute(t,e){return this.r=t.getX(e),this.g=t.getY(e),this.b=t.getZ(e),this}toJSON(){return this.getHex()}*[Symbol.iterator](){yield this.r,yield this.g,yield this.b}},Be=new Gt;Gt.NAMES=wh;var qu=0,vn=class extends Kn{constructor(){super(),this.isMaterial=!0,Object.defineProperty(this,"id",{value:qu++}),this.uuid=Zn(),this.name="",this.type="Material",this.blending=Li,this.side=$n,this.vertexColors=!1,this.opacity=1,this.transparent=!1,this.alphaHash=!1,this.blendSrc=wo,this.blendDst=Eo,this.blendEquation=hi,this.blendSrcAlpha=null,this.blendDstAlpha=null,this.blendEquationAlpha=null,this.blendColor=new Gt(0,0,0),this.blendAlpha=0,this.depthFunc=Di,this.depthTest=!0,this.depthWrite=!0,this.stencilWriteMask=255,this.stencilFunc=J0,this.stencilRef=0,this.stencilFuncMask=255,this.stencilFail=Pi,this.stencilZFail=Pi,this.stencilZPass=Pi,this.stencilWrite=!1,this.clippingPlanes=null,this.clipIntersection=!1,this.clipShadows=!1,this.shadowSide=null,this.colorWrite=!0,this.precision=null,this.polygonOffset=!1,this.polygonOffsetFactor=0,this.polygonOffsetUnits=0,this.dithering=!1,this.alphaToCoverage=!1,this.premultipliedAlpha=!1,this.forceSinglePass=!1,this.allowOverride=!0,this.visible=!0,this.toneMapped=!0,this.userData={},this.version=0,this._alphaTest=0}get alphaTest(){return this._alphaTest}set alphaTest(t){this._alphaTest>0!=t>0&&this.version++,this._alphaTest=t}onBeforeRender(){}onBeforeCompile(){}customProgramCacheKey(){return this.onBeforeCompile.toString()}setValues(t){if(t!==void 0)for(let e in t){let n=t[e];if(n===void 0){console.warn(`THREE.Material: parameter '${e}' has value of undefined.`);continue}let s=this[e];if(s===void 0){console.warn(`THREE.Material: '${e}' is not a property of THREE.${this.type}.`);continue}s&&s.isColor?s.set(n):s&&s.isVector3&&n&&n.isVector3?s.copy(n):this[e]=n}}toJSON(t){let e=t===void 0||typeof t=="string";e&&(t={textures:{},images:{}});let n={metadata:{version:4.7,type:"Material",generator:"Material.toJSON"}};n.uuid=this.uuid,n.type=this.type,this.name!==""&&(n.name=this.name),this.color&&this.color.isColor&&(n.color=this.color.getHex()),this.roughness!==void 0&&(n.roughness=this.roughness),this.metalness!==void 0&&(n.metalness=this.metalness),this.sheen!==void 0&&(n.sheen=this.sheen),this.sheenColor&&this.sheenColor.isColor&&(n.sheenColor=this.sheenColor.getHex()),this.sheenRoughness!==void 0&&(n.sheenRoughness=this.sheenRoughness),this.emissive&&this.emissive.isColor&&(n.emissive=this.emissive.getHex()),this.emissiveIntensity!==void 0&&this.emissiveIntensity!==1&&(n.emissiveIntensity=this.emissiveIntensity),this.specular&&this.specular.isColor&&(n.specular=this.specular.getHex()),this.specularIntensity!==void 0&&(n.specularIntensity=this.specularIntensity),this.specularColor&&this.specularColor.isColor&&(n.specularColor=this.specularColor.getHex()),this.shininess!==void 0&&(n.shininess=this.shininess),this.clearcoat!==void 0&&(n.clearcoat=this.clearcoat),this.clearcoatRoughness!==void 0&&(n.clearcoatRoughness=this.clearcoatRoughness),this.clearcoatMap&&this.clearcoatMap.isTexture&&(n.clearcoatMap=this.clearcoatMap.toJSON(t).uuid),this.clearcoatRoughnessMap&&this.clearcoatRoughnessMap.isTexture&&(n.clearcoatRoughnessMap=this.clearcoatRoughnessMap.toJSON(t).uuid),this.clearcoatNormalMap&&this.clearcoatNormalMap.isTexture&&(n.clearcoatNormalMap=this.clearcoatNormalMap.toJSON(t).uuid,n.clearcoatNormalScale=this.clearcoatNormalScale.toArray()),this.sheenColorMap&&this.sheenColorMap.isTexture&&(n.sheenColorMap=this.sheenColorMap.toJSON(t).uuid),this.sheenRoughnessMap&&this.sheenRoughnessMap.isTexture&&(n.sheenRoughnessMap=this.sheenRoughnessMap.toJSON(t).uuid),this.dispersion!==void 0&&(n.dispersion=this.dispersion),this.iridescence!==void 0&&(n.iridescence=this.iridescence),this.iridescenceIOR!==void 0&&(n.iridescenceIOR=this.iridescenceIOR),this.iridescenceThicknessRange!==void 0&&(n.iridescenceThicknessRange=this.iridescenceThicknessRange),this.iridescenceMap&&this.iridescenceMap.isTexture&&(n.iridescenceMap=this.iridescenceMap.toJSON(t).uuid),this.iridescenceThicknessMap&&this.iridescenceThicknessMap.isTexture&&(n.iridescenceThicknessMap=this.iridescenceThicknessMap.toJSON(t).uuid),this.anisotropy!==void 0&&(n.anisotropy=this.anisotropy),this.anisotropyRotation!==void 0&&(n.anisotropyRotation=this.anisotropyRotation),this.anisotropyMap&&this.anisotropyMap.isTexture&&(n.anisotropyMap=this.anisotropyMap.toJSON(t).uuid),this.map&&this.map.isTexture&&(n.map=this.map.toJSON(t).uuid),this.matcap&&this.matcap.isTexture&&(n.matcap=this.matcap.toJSON(t).uuid),this.alphaMap&&this.alphaMap.isTexture&&(n.alphaMap=this.alphaMap.toJSON(t).uuid),this.lightMap&&this.lightMap.isTexture&&(n.lightMap=this.lightMap.toJSON(t).uuid,n.lightMapIntensity=this.lightMapIntensity),this.aoMap&&this.aoMap.isTexture&&(n.aoMap=this.aoMap.toJSON(t).uuid,n.aoMapIntensity=this.aoMapIntensity),this.bumpMap&&this.bumpMap.isTexture&&(n.bumpMap=this.bumpMap.toJSON(t).uuid,n.bumpScale=this.bumpScale),this.normalMap&&this.normalMap.isTexture&&(n.normalMap=this.normalMap.toJSON(t).uuid,n.normalMapType=this.normalMapType,n.normalScale=this.normalScale.toArray()),this.displacementMap&&this.displacementMap.isTexture&&(n.displacementMap=this.displacementMap.toJSON(t).uuid,n.displacementScale=this.displacementScale,n.displacementBias=this.displacementBias),this.roughnessMap&&this.roughnessMap.isTexture&&(n.roughnessMap=this.roughnessMap.toJSON(t).uuid),this.metalnessMap&&this.metalnessMap.isTexture&&(n.metalnessMap=this.metalnessMap.toJSON(t).uuid),this.emissiveMap&&this.emissiveMap.isTexture&&(n.emissiveMap=this.emissiveMap.toJSON(t).uuid),this.specularMap&&this.specularMap.isTexture&&(n.specularMap=this.specularMap.toJSON(t).uuid),this.specularIntensityMap&&this.specularIntensityMap.isTexture&&(n.specularIntensityMap=this.specularIntensityMap.toJSON(t).uuid),this.specularColorMap&&this.specularColorMap.isTexture&&(n.specularColorMap=this.specularColorMap.toJSON(t).uuid),this.envMap&&this.envMap.isTexture&&(n.envMap=this.envMap.toJSON(t).uuid,this.combine!==void 0&&(n.combine=this.combine)),this.envMapRotation!==void 0&&(n.envMapRotation=this.envMapRotation.toArray()),this.envMapIntensity!==void 0&&(n.envMapIntensity=this.envMapIntensity),this.reflectivity!==void 0&&(n.reflectivity=this.reflectivity),this.refractionRatio!==void 0&&(n.refractionRatio=this.refractionRatio),this.gradientMap&&this.gradientMap.isTexture&&(n.gradientMap=this.gradientMap.toJSON(t).uuid),this.transmission!==void 0&&(n.transmission=this.transmission),this.transmissionMap&&this.transmissionMap.isTexture&&(n.transmissionMap=this.transmissionMap.toJSON(t).uuid),this.thickness!==void 0&&(n.thickness=this.thickness),this.thicknessMap&&this.thicknessMap.isTexture&&(n.thicknessMap=this.thicknessMap.toJSON(t).uuid),this.attenuationDistance!==void 0&&this.attenuationDistance!==1/0&&(n.attenuationDistance=this.attenuationDistance),this.attenuationColor!==void 0&&(n.attenuationColor=this.attenuationColor.getHex()),this.size!==void 0&&(n.size=this.size),this.shadowSide!==null&&(n.shadowSide=this.shadowSide),this.sizeAttenuation!==void 0&&(n.sizeAttenuation=this.sizeAttenuation),this.blending!==Li&&(n.blending=this.blending),this.side!==$n&&(n.side=this.side),this.vertexColors===!0&&(n.vertexColors=!0),this.opacity<1&&(n.opacity=this.opacity),this.transparent===!0&&(n.transparent=!0),this.blendSrc!==wo&&(n.blendSrc=this.blendSrc),this.blendDst!==Eo&&(n.blendDst=this.blendDst),this.blendEquation!==hi&&(n.blendEquation=this.blendEquation),this.blendSrcAlpha!==null&&(n.blendSrcAlpha=this.blendSrcAlpha),this.blendDstAlpha!==null&&(n.blendDstAlpha=this.blendDstAlpha),this.blendEquationAlpha!==null&&(n.blendEquationAlpha=this.blendEquationAlpha),this.blendColor&&this.blendColor.isColor&&(n.blendColor=this.blendColor.getHex()),this.blendAlpha!==0&&(n.blendAlpha=this.blendAlpha),this.depthFunc!==Di&&(n.depthFunc=this.depthFunc),this.depthTest===!1&&(n.depthTest=this.depthTest),this.depthWrite===!1&&(n.depthWrite=this.depthWrite),this.colorWrite===!1&&(n.colorWrite=this.colorWrite),this.stencilWriteMask!==255&&(n.stencilWriteMask=this.stencilWriteMask),this.stencilFunc!==J0&&(n.stencilFunc=this.stencilFunc),this.stencilRef!==0&&(n.stencilRef=this.stencilRef),this.stencilFuncMask!==255&&(n.stencilFuncMask=this.stencilFuncMask),this.stencilFail!==Pi&&(n.stencilFail=this.stencilFail),this.stencilZFail!==Pi&&(n.stencilZFail=this.stencilZFail),this.stencilZPass!==Pi&&(n.stencilZPass=this.stencilZPass),this.stencilWrite===!0&&(n.stencilWrite=this.stencilWrite),this.rotation!==void 0&&this.rotation!==0&&(n.rotation=this.rotation),this.polygonOffset===!0&&(n.polygonOffset=!0),this.polygonOffsetFactor!==0&&(n.polygonOffsetFactor=this.polygonOffsetFactor),this.polygonOffsetUnits!==0&&(n.polygonOffsetUnits=this.polygonOffsetUnits),this.linewidth!==void 0&&this.linewidth!==1&&(n.linewidth=this.linewidth),this.dashSize!==void 0&&(n.dashSize=this.dashSize),this.gapSize!==void 0&&(n.gapSize=this.gapSize),this.scale!==void 0&&(n.scale=this.scale),this.dithering===!0&&(n.dithering=!0),this.alphaTest>0&&(n.alphaTest=this.alphaTest),this.alphaHash===!0&&(n.alphaHash=!0),this.alphaToCoverage===!0&&(n.alphaToCoverage=!0),this.premultipliedAlpha===!0&&(n.premultipliedAlpha=!0),this.forceSinglePass===!0&&(n.forceSinglePass=!0),this.wireframe===!0&&(n.wireframe=!0),this.wireframeLinewidth>1&&(n.wireframeLinewidth=this.wireframeLinewidth),this.wireframeLinecap!=="round"&&(n.wireframeLinecap=this.wireframeLinecap),this.wireframeLinejoin!=="round"&&(n.wireframeLinejoin=this.wireframeLinejoin),this.flatShading===!0&&(n.flatShading=!0),this.visible===!1&&(n.visible=!1),this.toneMapped===!1&&(n.toneMapped=!1),this.fog===!1&&(n.fog=!1),Object.keys(this.userData).length>0&&(n.userData=this.userData);function s(r){let o=[];for(let a in r){let c=r[a];delete c.metadata,o.push(c)}return o}if(e){let r=s(t.textures),o=s(t.images);r.length>0&&(n.textures=r),o.length>0&&(n.images=o)}return n}clone(){return new this.constructor().copy(this)}copy(t){this.name=t.name,this.blending=t.blending,this.side=t.side,this.vertexColors=t.vertexColors,this.opacity=t.opacity,this.transparent=t.transparent,this.blendSrc=t.blendSrc,this.blendDst=t.blendDst,this.blendEquation=t.blendEquation,this.blendSrcAlpha=t.blendSrcAlpha,this.blendDstAlpha=t.blendDstAlpha,this.blendEquationAlpha=t.blendEquationAlpha,this.blendColor.copy(t.blendColor),this.blendAlpha=t.blendAlpha,this.depthFunc=t.depthFunc,this.depthTest=t.depthTest,this.depthWrite=t.depthWrite,this.stencilWriteMask=t.stencilWriteMask,this.stencilFunc=t.stencilFunc,this.stencilRef=t.stencilRef,this.stencilFuncMask=t.stencilFuncMask,this.stencilFail=t.stencilFail,this.stencilZFail=t.stencilZFail,this.stencilZPass=t.stencilZPass,this.stencilWrite=t.stencilWrite;let e=t.clippingPlanes,n=null;if(e!==null){let s=e.length;n=new Array(s);for(let r=0;r!==s;++r)n[r]=e[r].clone()}return this.clippingPlanes=n,this.clipIntersection=t.clipIntersection,this.clipShadows=t.clipShadows,this.shadowSide=t.shadowSide,this.colorWrite=t.colorWrite,this.precision=t.precision,this.polygonOffset=t.polygonOffset,this.polygonOffsetFactor=t.polygonOffsetFactor,this.polygonOffsetUnits=t.polygonOffsetUnits,this.dithering=t.dithering,this.alphaTest=t.alphaTest,this.alphaHash=t.alphaHash,this.alphaToCoverage=t.alphaToCoverage,this.premultipliedAlpha=t.premultipliedAlpha,this.forceSinglePass=t.forceSinglePass,this.visible=t.visible,this.toneMapped=t.toneMapped,this.userData=JSON.parse(JSON.stringify(t.userData)),this}dispose(){this.dispatchEvent({type:"dispose"})}set needsUpdate(t){t===!0&&this.version++}},ln=class extends vn{constructor(t){super(),this.isMeshBasicMaterial=!0,this.type="MeshBasicMaterial",this.color=new Gt(16777215),this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.specularMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new Ue,this.combine=ha,this.reflectivity=1,this.refractionRatio=.98,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap="round",this.wireframeLinejoin="round",this.fog=!0,this.setValues(t)}copy(t){return super.copy(t),this.color.copy(t.color),this.map=t.map,this.lightMap=t.lightMap,this.lightMapIntensity=t.lightMapIntensity,this.aoMap=t.aoMap,this.aoMapIntensity=t.aoMapIntensity,this.specularMap=t.specularMap,this.alphaMap=t.alphaMap,this.envMap=t.envMap,this.envMapRotation.copy(t.envMapRotation),this.combine=t.combine,this.reflectivity=t.reflectivity,this.refractionRatio=t.refractionRatio,this.wireframe=t.wireframe,this.wireframeLinewidth=t.wireframeLinewidth,this.wireframeLinecap=t.wireframeLinecap,this.wireframeLinejoin=t.wireframeLinejoin,this.fog=t.fog,this}};var Se=new I,oo=new it,Yu=0,be=class{constructor(t,e,n=!1){if(Array.isArray(t))throw new TypeError("THREE.BufferAttribute: array should be a Typed Array.");this.isBufferAttribute=!0,Object.defineProperty(this,"id",{value:Yu++}),this.name="",this.array=t,this.itemSize=e,this.count=t!==void 0?t.length/e:0,this.normalized=n,this.usage=Io,this.updateRanges=[],this.gpuType=Tn,this.version=0}onUploadCallback(){}set needsUpdate(t){t===!0&&this.version++}setUsage(t){return this.usage=t,this}addUpdateRange(t,e){this.updateRanges.push({start:t,count:e})}clearUpdateRanges(){this.updateRanges.length=0}copy(t){return this.name=t.name,this.array=new t.array.constructor(t.array),this.itemSize=t.itemSize,this.count=t.count,this.normalized=t.normalized,this.usage=t.usage,this.gpuType=t.gpuType,this}copyAt(t,e,n){t*=this.itemSize,n*=e.itemSize;for(let s=0,r=this.itemSize;s<r;s++)this.array[t+s]=e.array[n+s];return this}copyArray(t){return this.array.set(t),this}applyMatrix3(t){if(this.itemSize===2)for(let e=0,n=this.count;e<n;e++)oo.fromBufferAttribute(this,e),oo.applyMatrix3(t),this.setXY(e,oo.x,oo.y);else if(this.itemSize===3)for(let e=0,n=this.count;e<n;e++)Se.fromBufferAttribute(this,e),Se.applyMatrix3(t),this.setXYZ(e,Se.x,Se.y,Se.z);return this}applyMatrix4(t){for(let e=0,n=this.count;e<n;e++)Se.fromBufferAttribute(this,e),Se.applyMatrix4(t),this.setXYZ(e,Se.x,Se.y,Se.z);return this}applyNormalMatrix(t){for(let e=0,n=this.count;e<n;e++)Se.fromBufferAttribute(this,e),Se.applyNormalMatrix(t),this.setXYZ(e,Se.x,Se.y,Se.z);return this}transformDirection(t){for(let e=0,n=this.count;e<n;e++)Se.fromBufferAttribute(this,e),Se.transformDirection(t),this.setXYZ(e,Se.x,Se.y,Se.z);return this}set(t,e=0){return this.array.set(t,e),this}getComponent(t,e){let n=this.array[t*this.itemSize+e];return this.normalized&&(n=Rn(n,this.array)),n}setComponent(t,e,n){return this.normalized&&(n=ce(n,this.array)),this.array[t*this.itemSize+e]=n,this}getX(t){let e=this.array[t*this.itemSize];return this.normalized&&(e=Rn(e,this.array)),e}setX(t,e){return this.normalized&&(e=ce(e,this.array)),this.array[t*this.itemSize]=e,this}getY(t){let e=this.array[t*this.itemSize+1];return this.normalized&&(e=Rn(e,this.array)),e}setY(t,e){return this.normalized&&(e=ce(e,this.array)),this.array[t*this.itemSize+1]=e,this}getZ(t){let e=this.array[t*this.itemSize+2];return this.normalized&&(e=Rn(e,this.array)),e}setZ(t,e){return this.normalized&&(e=ce(e,this.array)),this.array[t*this.itemSize+2]=e,this}getW(t){let e=this.array[t*this.itemSize+3];return this.normalized&&(e=Rn(e,this.array)),e}setW(t,e){return this.normalized&&(e=ce(e,this.array)),this.array[t*this.itemSize+3]=e,this}setXY(t,e,n){return t*=this.itemSize,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array)),this.array[t+0]=e,this.array[t+1]=n,this}setXYZ(t,e,n,s){return t*=this.itemSize,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array),s=ce(s,this.array)),this.array[t+0]=e,this.array[t+1]=n,this.array[t+2]=s,this}setXYZW(t,e,n,s,r){return t*=this.itemSize,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array),s=ce(s,this.array),r=ce(r,this.array)),this.array[t+0]=e,this.array[t+1]=n,this.array[t+2]=s,this.array[t+3]=r,this}onUpload(t){return this.onUploadCallback=t,this}clone(){return new this.constructor(this.array,this.itemSize).copy(this)}toJSON(){let t={itemSize:this.itemSize,type:this.array.constructor.name,array:Array.from(this.array),normalized:this.normalized};return this.name!==""&&(t.name=this.name),this.usage!==Io&&(t.usage=this.usage),t}};var lr=class extends be{constructor(t,e,n){super(new Uint16Array(t),e,n)}};var hr=class extends be{constructor(t,e,n){super(new Uint32Array(t),e,n)}};var Zt=class extends be{constructor(t,e,n){super(new Float32Array(t),e,n)}},Zu=0,an=new $t,O0=new we,cs=new I,je=new cn,Ys=new cn,Re=new I,_e=class i extends Kn{constructor(){super(),this.isBufferGeometry=!0,Object.defineProperty(this,"id",{value:Zu++}),this.uuid=Zn(),this.name="",this.type="BufferGeometry",this.index=null,this.indirect=null,this.attributes={},this.morphAttributes={},this.morphTargetsRelative=!1,this.groups=[],this.boundingBox=null,this.boundingSphere=null,this.drawRange={start:0,count:1/0},this.userData={}}getIndex(){return this.index}setIndex(t){return Array.isArray(t)?this.index=new(_c(t)?hr:lr)(t,1):this.index=t,this}setIndirect(t){return this.indirect=t,this}getIndirect(){return this.indirect}getAttribute(t){return this.attributes[t]}setAttribute(t,e){return this.attributes[t]=e,this}deleteAttribute(t){return delete this.attributes[t],this}hasAttribute(t){return this.attributes[t]!==void 0}addGroup(t,e,n=0){this.groups.push({start:t,count:e,materialIndex:n})}clearGroups(){this.groups=[]}setDrawRange(t,e){this.drawRange.start=t,this.drawRange.count=e}applyMatrix4(t){let e=this.attributes.position;e!==void 0&&(e.applyMatrix4(t),e.needsUpdate=!0);let n=this.attributes.normal;if(n!==void 0){let r=new Xt().getNormalMatrix(t);n.applyNormalMatrix(r),n.needsUpdate=!0}let s=this.attributes.tangent;return s!==void 0&&(s.transformDirection(t),s.needsUpdate=!0),this.boundingBox!==null&&this.computeBoundingBox(),this.boundingSphere!==null&&this.computeBoundingSphere(),this}applyQuaternion(t){return an.makeRotationFromQuaternion(t),this.applyMatrix4(an),this}rotateX(t){return an.makeRotationX(t),this.applyMatrix4(an),this}rotateY(t){return an.makeRotationY(t),this.applyMatrix4(an),this}rotateZ(t){return an.makeRotationZ(t),this.applyMatrix4(an),this}translate(t,e,n){return an.makeTranslation(t,e,n),this.applyMatrix4(an),this}scale(t,e,n){return an.makeScale(t,e,n),this.applyMatrix4(an),this}lookAt(t){return O0.lookAt(t),O0.updateMatrix(),this.applyMatrix4(O0.matrix),this}center(){return this.computeBoundingBox(),this.boundingBox.getCenter(cs).negate(),this.translate(cs.x,cs.y,cs.z),this}setFromPoints(t){let e=this.getAttribute("position");if(e===void 0){let n=[];for(let s=0,r=t.length;s<r;s++){let o=t[s];n.push(o.x,o.y,o.z||0)}this.setAttribute("position",new Zt(n,3))}else{let n=Math.min(t.length,e.count);for(let s=0;s<n;s++){let r=t[s];e.setXYZ(s,r.x,r.y,r.z||0)}t.length>e.count&&console.warn("THREE.BufferGeometry: Buffer size too small for points data. Use .dispose() and create a new geometry."),e.needsUpdate=!0}return this}computeBoundingBox(){this.boundingBox===null&&(this.boundingBox=new cn);let t=this.attributes.position,e=this.morphAttributes.position;if(t&&t.isGLBufferAttribute){console.error("THREE.BufferGeometry.computeBoundingBox(): GLBufferAttribute requires a manual bounding box.",this),this.boundingBox.set(new I(-1/0,-1/0,-1/0),new I(1/0,1/0,1/0));return}if(t!==void 0){if(this.boundingBox.setFromBufferAttribute(t),e)for(let n=0,s=e.length;n<s;n++){let r=e[n];je.setFromBufferAttribute(r),this.morphTargetsRelative?(Re.addVectors(this.boundingBox.min,je.min),this.boundingBox.expandByPoint(Re),Re.addVectors(this.boundingBox.max,je.max),this.boundingBox.expandByPoint(Re)):(this.boundingBox.expandByPoint(je.min),this.boundingBox.expandByPoint(je.max))}}else this.boundingBox.makeEmpty();(isNaN(this.boundingBox.min.x)||isNaN(this.boundingBox.min.y)||isNaN(this.boundingBox.min.z))&&console.error('THREE.BufferGeometry.computeBoundingBox(): Computed min/max have NaN values. The "position" attribute is likely to have NaN values.',this)}computeBoundingSphere(){this.boundingSphere===null&&(this.boundingSphere=new ui);let t=this.attributes.position,e=this.morphAttributes.position;if(t&&t.isGLBufferAttribute){console.error("THREE.BufferGeometry.computeBoundingSphere(): GLBufferAttribute requires a manual bounding sphere.",this),this.boundingSphere.set(new I,1/0);return}if(t){let n=this.boundingSphere.center;if(je.setFromBufferAttribute(t),e)for(let r=0,o=e.length;r<o;r++){let a=e[r];Ys.setFromBufferAttribute(a),this.morphTargetsRelative?(Re.addVectors(je.min,Ys.min),je.expandByPoint(Re),Re.addVectors(je.max,Ys.max),je.expandByPoint(Re)):(je.expandByPoint(Ys.min),je.expandByPoint(Ys.max))}je.getCenter(n);let s=0;for(let r=0,o=t.count;r<o;r++)Re.fromBufferAttribute(t,r),s=Math.max(s,n.distanceToSquared(Re));if(e)for(let r=0,o=e.length;r<o;r++){let a=e[r],c=this.morphTargetsRelative;for(let l=0,h=a.count;l<h;l++)Re.fromBufferAttribute(a,l),c&&(cs.fromBufferAttribute(t,l),Re.add(cs)),s=Math.max(s,n.distanceToSquared(Re))}this.boundingSphere.radius=Math.sqrt(s),isNaN(this.boundingSphere.radius)&&console.error('THREE.BufferGeometry.computeBoundingSphere(): Computed radius is NaN. The "position" attribute is likely to have NaN values.',this)}}computeTangents(){let t=this.index,e=this.attributes;if(t===null||e.position===void 0||e.normal===void 0||e.uv===void 0){console.error("THREE.BufferGeometry: .computeTangents() failed. Missing required attributes (index, position, normal or uv)");return}let n=e.position,s=e.normal,r=e.uv;this.hasAttribute("tangent")===!1&&this.setAttribute("tangent",new be(new Float32Array(4*n.count),4));let o=this.getAttribute("tangent"),a=[],c=[];for(let L=0;L<n.count;L++)a[L]=new I,c[L]=new I;let l=new I,h=new I,u=new I,f=new it,d=new it,x=new it,_=new I,m=new I;function p(L,y,v){l.fromBufferAttribute(n,L),h.fromBufferAttribute(n,y),u.fromBufferAttribute(n,v),f.fromBufferAttribute(r,L),d.fromBufferAttribute(r,y),x.fromBufferAttribute(r,v),h.sub(l),u.sub(l),d.sub(f),x.sub(f);let R=1/(d.x*x.y-x.x*d.y);isFinite(R)&&(_.copy(h).multiplyScalar(x.y).addScaledVector(u,-d.y).multiplyScalar(R),m.copy(u).multiplyScalar(d.x).addScaledVector(h,-x.x).multiplyScalar(R),a[L].add(_),a[y].add(_),a[v].add(_),c[L].add(m),c[y].add(m),c[v].add(m))}let b=this.groups;b.length===0&&(b=[{start:0,count:t.count}]);for(let L=0,y=b.length;L<y;++L){let v=b[L],R=v.start,D=v.count;for(let U=R,B=R+D;U<B;U+=3)p(t.getX(U+0),t.getX(U+1),t.getX(U+2))}let S=new I,g=new I,T=new I,E=new I;function C(L){T.fromBufferAttribute(s,L),E.copy(T);let y=a[L];S.copy(y),S.sub(T.multiplyScalar(T.dot(y))).normalize(),g.crossVectors(E,y);let R=g.dot(c[L])<0?-1:1;o.setXYZW(L,S.x,S.y,S.z,R)}for(let L=0,y=b.length;L<y;++L){let v=b[L],R=v.start,D=v.count;for(let U=R,B=R+D;U<B;U+=3)C(t.getX(U+0)),C(t.getX(U+1)),C(t.getX(U+2))}}computeVertexNormals(){let t=this.index,e=this.getAttribute("position");if(e!==void 0){let n=this.getAttribute("normal");if(n===void 0)n=new be(new Float32Array(e.count*3),3),this.setAttribute("normal",n);else for(let f=0,d=n.count;f<d;f++)n.setXYZ(f,0,0,0);let s=new I,r=new I,o=new I,a=new I,c=new I,l=new I,h=new I,u=new I;if(t)for(let f=0,d=t.count;f<d;f+=3){let x=t.getX(f+0),_=t.getX(f+1),m=t.getX(f+2);s.fromBufferAttribute(e,x),r.fromBufferAttribute(e,_),o.fromBufferAttribute(e,m),h.subVectors(o,r),u.subVectors(s,r),h.cross(u),a.fromBufferAttribute(n,x),c.fromBufferAttribute(n,_),l.fromBufferAttribute(n,m),a.add(h),c.add(h),l.add(h),n.setXYZ(x,a.x,a.y,a.z),n.setXYZ(_,c.x,c.y,c.z),n.setXYZ(m,l.x,l.y,l.z)}else for(let f=0,d=e.count;f<d;f+=3)s.fromBufferAttribute(e,f+0),r.fromBufferAttribute(e,f+1),o.fromBufferAttribute(e,f+2),h.subVectors(o,r),u.subVectors(s,r),h.cross(u),n.setXYZ(f+0,h.x,h.y,h.z),n.setXYZ(f+1,h.x,h.y,h.z),n.setXYZ(f+2,h.x,h.y,h.z);this.normalizeNormals(),n.needsUpdate=!0}}normalizeNormals(){let t=this.attributes.normal;for(let e=0,n=t.count;e<n;e++)Re.fromBufferAttribute(t,e),Re.normalize(),t.setXYZ(e,Re.x,Re.y,Re.z)}toNonIndexed(){function t(a,c){let l=a.array,h=a.itemSize,u=a.normalized,f=new l.constructor(c.length*h),d=0,x=0;for(let _=0,m=c.length;_<m;_++){a.isInterleavedBufferAttribute?d=c[_]*a.data.stride+a.offset:d=c[_]*h;for(let p=0;p<h;p++)f[x++]=l[d++]}return new be(f,h,u)}if(this.index===null)return console.warn("THREE.BufferGeometry.toNonIndexed(): BufferGeometry is already non-indexed."),this;let e=new i,n=this.index.array,s=this.attributes;for(let a in s){let c=s[a],l=t(c,n);e.setAttribute(a,l)}let r=this.morphAttributes;for(let a in r){let c=[],l=r[a];for(let h=0,u=l.length;h<u;h++){let f=l[h],d=t(f,n);c.push(d)}e.morphAttributes[a]=c}e.morphTargetsRelative=this.morphTargetsRelative;let o=this.groups;for(let a=0,c=o.length;a<c;a++){let l=o[a];e.addGroup(l.start,l.count,l.materialIndex)}return e}toJSON(){let t={metadata:{version:4.7,type:"BufferGeometry",generator:"BufferGeometry.toJSON"}};if(t.uuid=this.uuid,t.type=this.type,this.name!==""&&(t.name=this.name),Object.keys(this.userData).length>0&&(t.userData=this.userData),this.parameters!==void 0){let c=this.parameters;for(let l in c)c[l]!==void 0&&(t[l]=c[l]);return t}t.data={attributes:{}};let e=this.index;e!==null&&(t.data.index={type:e.array.constructor.name,array:Array.prototype.slice.call(e.array)});let n=this.attributes;for(let c in n){let l=n[c];t.data.attributes[c]=l.toJSON(t.data)}let s={},r=!1;for(let c in this.morphAttributes){let l=this.morphAttributes[c],h=[];for(let u=0,f=l.length;u<f;u++){let d=l[u];h.push(d.toJSON(t.data))}h.length>0&&(s[c]=h,r=!0)}r&&(t.data.morphAttributes=s,t.data.morphTargetsRelative=this.morphTargetsRelative);let o=this.groups;o.length>0&&(t.data.groups=JSON.parse(JSON.stringify(o)));let a=this.boundingSphere;return a!==null&&(t.data.boundingSphere=a.toJSON()),t}clone(){return new this.constructor().copy(this)}copy(t){this.index=null,this.attributes={},this.morphAttributes={},this.groups=[],this.boundingBox=null,this.boundingSphere=null;let e={};this.name=t.name;let n=t.index;n!==null&&this.setIndex(n.clone());let s=t.attributes;for(let l in s){let h=s[l];this.setAttribute(l,h.clone(e))}let r=t.morphAttributes;for(let l in r){let h=[],u=r[l];for(let f=0,d=u.length;f<d;f++)h.push(u[f].clone(e));this.morphAttributes[l]=h}this.morphTargetsRelative=t.morphTargetsRelative;let o=t.groups;for(let l=0,h=o.length;l<h;l++){let u=o[l];this.addGroup(u.start,u.count,u.materialIndex)}let a=t.boundingBox;a!==null&&(this.boundingBox=a.clone());let c=t.boundingSphere;return c!==null&&(this.boundingSphere=c.clone()),this.drawRange.start=t.drawRange.start,this.drawRange.count=t.drawRange.count,this.userData=t.userData,this}dispose(){this.dispatchEvent({type:"dispose"})}},yl=new $t,Ri=new cr,ao=new ui,vl=new I,co=new I,lo=new I,ho=new I,B0=new I,uo=new I,Ml=new I,fo=new I,Qt=class extends we{constructor(t=new _e,e=new ln){super(),this.isMesh=!0,this.type="Mesh",this.geometry=t,this.material=e,this.morphTargetDictionary=void 0,this.morphTargetInfluences=void 0,this.count=1,this.updateMorphTargets()}copy(t,e){return super.copy(t,e),t.morphTargetInfluences!==void 0&&(this.morphTargetInfluences=t.morphTargetInfluences.slice()),t.morphTargetDictionary!==void 0&&(this.morphTargetDictionary=Object.assign({},t.morphTargetDictionary)),this.material=Array.isArray(t.material)?t.material.slice():t.material,this.geometry=t.geometry,this}updateMorphTargets(){let e=this.geometry.morphAttributes,n=Object.keys(e);if(n.length>0){let s=e[n[0]];if(s!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let r=0,o=s.length;r<o;r++){let a=s[r].name||String(r);this.morphTargetInfluences.push(0),this.morphTargetDictionary[a]=r}}}}getVertexPosition(t,e){let n=this.geometry,s=n.attributes.position,r=n.morphAttributes.position,o=n.morphTargetsRelative;e.fromBufferAttribute(s,t);let a=this.morphTargetInfluences;if(r&&a){uo.set(0,0,0);for(let c=0,l=r.length;c<l;c++){let h=a[c],u=r[c];h!==0&&(B0.fromBufferAttribute(u,t),o?uo.addScaledVector(B0,h):uo.addScaledVector(B0.sub(e),h))}e.add(uo)}return e}raycast(t,e){let n=this.geometry,s=this.material,r=this.matrixWorld;s!==void 0&&(n.boundingSphere===null&&n.computeBoundingSphere(),ao.copy(n.boundingSphere),ao.applyMatrix4(r),Ri.copy(t.ray).recast(t.near),!(ao.containsPoint(Ri.origin)===!1&&(Ri.intersectSphere(ao,vl)===null||Ri.origin.distanceToSquared(vl)>(t.far-t.near)**2))&&(yl.copy(r).invert(),Ri.copy(t.ray).applyMatrix4(yl),!(n.boundingBox!==null&&Ri.intersectsBox(n.boundingBox)===!1)&&this._computeIntersections(t,e,Ri)))}_computeIntersections(t,e,n){let s,r=this.geometry,o=this.material,a=r.index,c=r.attributes.position,l=r.attributes.uv,h=r.attributes.uv1,u=r.attributes.normal,f=r.groups,d=r.drawRange;if(a!==null)if(Array.isArray(o))for(let x=0,_=f.length;x<_;x++){let m=f[x],p=o[m.materialIndex],b=Math.max(m.start,d.start),S=Math.min(a.count,Math.min(m.start+m.count,d.start+d.count));for(let g=b,T=S;g<T;g+=3){let E=a.getX(g),C=a.getX(g+1),L=a.getX(g+2);s=po(this,p,t,n,l,h,u,E,C,L),s&&(s.faceIndex=Math.floor(g/3),s.face.materialIndex=m.materialIndex,e.push(s))}}else{let x=Math.max(0,d.start),_=Math.min(a.count,d.start+d.count);for(let m=x,p=_;m<p;m+=3){let b=a.getX(m),S=a.getX(m+1),g=a.getX(m+2);s=po(this,o,t,n,l,h,u,b,S,g),s&&(s.faceIndex=Math.floor(m/3),e.push(s))}}else if(c!==void 0)if(Array.isArray(o))for(let x=0,_=f.length;x<_;x++){let m=f[x],p=o[m.materialIndex],b=Math.max(m.start,d.start),S=Math.min(c.count,Math.min(m.start+m.count,d.start+d.count));for(let g=b,T=S;g<T;g+=3){let E=g,C=g+1,L=g+2;s=po(this,p,t,n,l,h,u,E,C,L),s&&(s.faceIndex=Math.floor(g/3),s.face.materialIndex=m.materialIndex,e.push(s))}}else{let x=Math.max(0,d.start),_=Math.min(c.count,d.start+d.count);for(let m=x,p=_;m<p;m+=3){let b=m,S=m+1,g=m+2;s=po(this,o,t,n,l,h,u,b,S,g),s&&(s.faceIndex=Math.floor(m/3),e.push(s))}}}};function Ju(i,t,e,n,s,r,o,a){let c;if(t.side===Ne?c=n.intersectTriangle(o,r,s,!0,a):c=n.intersectTriangle(s,r,o,t.side===$n,a),c===null)return null;fo.copy(a),fo.applyMatrix4(i.matrixWorld);let l=e.ray.origin.distanceTo(fo);return l<e.near||l>e.far?null:{distance:l,point:fo.clone(),object:i}}function po(i,t,e,n,s,r,o,a,c,l){i.getVertexPosition(a,co),i.getVertexPosition(c,lo),i.getVertexPosition(l,ho);let h=Ju(i,t,e,n,co,lo,ho,Ml);if(h){let u=new I;Yn.getBarycoord(Ml,co,lo,ho,u),s&&(h.uv=Yn.getInterpolatedAttribute(s,a,c,l,u,new it)),r&&(h.uv1=Yn.getInterpolatedAttribute(r,a,c,l,u,new it)),o&&(h.normal=Yn.getInterpolatedAttribute(o,a,c,l,u,new I),h.normal.dot(n.direction)>0&&h.normal.multiplyScalar(-1));let f={a,b:c,c:l,normal:new I,materialIndex:0};Yn.getNormal(co,lo,ho,f.normal),h.face=f,h.barycoord=u}return h}var hn=class i extends _e{constructor(t=1,e=1,n=1,s=1,r=1,o=1){super(),this.type="BoxGeometry",this.parameters={width:t,height:e,depth:n,widthSegments:s,heightSegments:r,depthSegments:o};let a=this;s=Math.floor(s),r=Math.floor(r),o=Math.floor(o);let c=[],l=[],h=[],u=[],f=0,d=0;x("z","y","x",-1,-1,n,e,t,o,r,0),x("z","y","x",1,-1,n,e,-t,o,r,1),x("x","z","y",1,1,t,n,e,s,o,2),x("x","z","y",1,-1,t,n,-e,s,o,3),x("x","y","z",1,-1,t,e,n,s,r,4),x("x","y","z",-1,-1,t,e,-n,s,r,5),this.setIndex(c),this.setAttribute("position",new Zt(l,3)),this.setAttribute("normal",new Zt(h,3)),this.setAttribute("uv",new Zt(u,2));function x(_,m,p,b,S,g,T,E,C,L,y){let v=g/C,R=T/L,D=g/2,U=T/2,B=E/2,V=C+1,k=L+1,$=0,W=0,ct=new I;for(let gt=0;gt<k;gt++){let Mt=gt*R-U;for(let rt=0;rt<V;rt++){let ut=rt*v-D;ct[_]=ut*b,ct[m]=Mt*S,ct[p]=B,l.push(ct.x,ct.y,ct.z),ct[_]=0,ct[m]=0,ct[p]=E>0?1:-1,h.push(ct.x,ct.y,ct.z),u.push(rt/C),u.push(1-gt/L),$+=1}}for(let gt=0;gt<L;gt++)for(let Mt=0;Mt<C;Mt++){let rt=f+Mt+V*gt,ut=f+Mt+V*(gt+1),Vt=f+(Mt+1)+V*(gt+1),It=f+(Mt+1)+V*gt;c.push(rt,ut,It),c.push(ut,Vt,It),W+=6}a.addGroup(d,W,y),d+=W,f+=$}}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.width,t.height,t.depth,t.widthSegments,t.heightSegments,t.depthSegments)}};function Xi(i){let t={};for(let e in i){t[e]={};for(let n in i[e]){let s=i[e][n];s&&(s.isColor||s.isMatrix3||s.isMatrix4||s.isVector2||s.isVector3||s.isVector4||s.isTexture||s.isQuaternion)?s.isRenderTargetTexture?(console.warn("UniformsUtils: Textures of render targets cannot be cloned via cloneUniforms() or mergeUniforms()."),t[e][n]=null):t[e][n]=s.clone():Array.isArray(s)?t[e][n]=s.slice():t[e][n]=s}}return t}function ke(i){let t={};for(let e=0;e<i.length;e++){let n=Xi(i[e]);for(let s in n)t[s]=n[s]}return t}function $u(i){let t=[];for(let e=0;e<i.length;e++)t.push(i[e].clone());return t}function xc(i){let t=i.getRenderTarget();return t===null?i.outputColorSpace:t.isXRRenderTarget===!0?t.texture.colorSpace:ee.workingColorSpace}var Eh={clone:Xi,merge:ke},Ku=`void main() {
	gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
}`,Qu=`void main() {
	gl_FragColor = vec4( 1.0, 0.0, 0.0, 1.0 );
}`,Mn=class extends vn{constructor(t){super(),this.isShaderMaterial=!0,this.type="ShaderMaterial",this.defines={},this.uniforms={},this.uniformsGroups=[],this.vertexShader=Ku,this.fragmentShader=Qu,this.linewidth=1,this.wireframe=!1,this.wireframeLinewidth=1,this.fog=!1,this.lights=!1,this.clipping=!1,this.forceSinglePass=!0,this.extensions={clipCullDistance:!1,multiDraw:!1},this.defaultAttributeValues={color:[1,1,1],uv:[0,0],uv1:[0,0]},this.index0AttributeName=void 0,this.uniformsNeedUpdate=!1,this.glslVersion=null,t!==void 0&&this.setValues(t)}copy(t){return super.copy(t),this.fragmentShader=t.fragmentShader,this.vertexShader=t.vertexShader,this.uniforms=Xi(t.uniforms),this.uniformsGroups=$u(t.uniformsGroups),this.defines=Object.assign({},t.defines),this.wireframe=t.wireframe,this.wireframeLinewidth=t.wireframeLinewidth,this.fog=t.fog,this.lights=t.lights,this.clipping=t.clipping,this.extensions=Object.assign({},t.extensions),this.glslVersion=t.glslVersion,this}toJSON(t){let e=super.toJSON(t);e.glslVersion=this.glslVersion,e.uniforms={};for(let s in this.uniforms){let o=this.uniforms[s].value;o&&o.isTexture?e.uniforms[s]={type:"t",value:o.toJSON(t).uuid}:o&&o.isColor?e.uniforms[s]={type:"c",value:o.getHex()}:o&&o.isVector2?e.uniforms[s]={type:"v2",value:o.toArray()}:o&&o.isVector3?e.uniforms[s]={type:"v3",value:o.toArray()}:o&&o.isVector4?e.uniforms[s]={type:"v4",value:o.toArray()}:o&&o.isMatrix3?e.uniforms[s]={type:"m3",value:o.toArray()}:o&&o.isMatrix4?e.uniforms[s]={type:"m4",value:o.toArray()}:e.uniforms[s]={value:o}}Object.keys(this.defines).length>0&&(e.defines=this.defines),e.vertexShader=this.vertexShader,e.fragmentShader=this.fragmentShader,e.lights=this.lights,e.clipping=this.clipping;let n={};for(let s in this.extensions)this.extensions[s]===!0&&(n[s]=!0);return Object.keys(n).length>0&&(e.extensions=n),e}},ur=class extends we{constructor(){super(),this.isCamera=!0,this.type="Camera",this.matrixWorldInverse=new $t,this.projectionMatrix=new $t,this.projectionMatrixInverse=new $t,this.coordinateSystem=xn,this._reversedDepth=!1}get reversedDepth(){return this._reversedDepth}copy(t,e){return super.copy(t,e),this.matrixWorldInverse.copy(t.matrixWorldInverse),this.projectionMatrix.copy(t.projectionMatrix),this.projectionMatrixInverse.copy(t.projectionMatrixInverse),this.coordinateSystem=t.coordinateSystem,this}getWorldDirection(t){return super.getWorldDirection(t).negate()}updateMatrixWorld(t){super.updateMatrixWorld(t),this.matrixWorldInverse.copy(this.matrixWorld).invert()}updateWorldMatrix(t,e){super.updateWorldMatrix(t,e),this.matrixWorldInverse.copy(this.matrixWorld).invert()}clone(){return new this.constructor().copy(this)}},ci=new I,Sl=new it,bl=new it,Le=class extends ur{constructor(t=50,e=1,n=.1,s=2e3){super(),this.isPerspectiveCamera=!0,this.type="PerspectiveCamera",this.fov=t,this.zoom=1,this.near=n,this.far=s,this.focus=10,this.aspect=e,this.view=null,this.filmGauge=35,this.filmOffset=0,this.updateProjectionMatrix()}copy(t,e){return super.copy(t,e),this.fov=t.fov,this.zoom=t.zoom,this.near=t.near,this.far=t.far,this.focus=t.focus,this.aspect=t.aspect,this.view=t.view===null?null:Object.assign({},t.view),this.filmGauge=t.filmGauge,this.filmOffset=t.filmOffset,this}setFocalLength(t){let e=.5*this.getFilmHeight()/t;this.fov=Po*2*Math.atan(e),this.updateProjectionMatrix()}getFocalLength(){let t=Math.tan(_0*.5*this.fov);return .5*this.getFilmHeight()/t}getEffectiveFOV(){return Po*2*Math.atan(Math.tan(_0*.5*this.fov)/this.zoom)}getFilmWidth(){return this.filmGauge*Math.min(this.aspect,1)}getFilmHeight(){return this.filmGauge/Math.max(this.aspect,1)}getViewBounds(t,e,n){ci.set(-1,-1,.5).applyMatrix4(this.projectionMatrixInverse),e.set(ci.x,ci.y).multiplyScalar(-t/ci.z),ci.set(1,1,.5).applyMatrix4(this.projectionMatrixInverse),n.set(ci.x,ci.y).multiplyScalar(-t/ci.z)}getViewSize(t,e){return this.getViewBounds(t,Sl,bl),e.subVectors(bl,Sl)}setViewOffset(t,e,n,s,r,o){this.aspect=t/e,this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=t,this.view.fullHeight=e,this.view.offsetX=n,this.view.offsetY=s,this.view.width=r,this.view.height=o,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){let t=this.near,e=t*Math.tan(_0*.5*this.fov)/this.zoom,n=2*e,s=this.aspect*n,r=-.5*s,o=this.view;if(this.view!==null&&this.view.enabled){let c=o.fullWidth,l=o.fullHeight;r+=o.offsetX*s/c,e-=o.offsetY*n/l,s*=o.width/c,n*=o.height/l}let a=this.filmOffset;a!==0&&(r+=t*a/this.getFilmWidth()),this.projectionMatrix.makePerspective(r,r+s,e,e-n,t,this.far,this.coordinateSystem,this.reversedDepth),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(t){let e=super.toJSON(t);return e.object.fov=this.fov,e.object.zoom=this.zoom,e.object.near=this.near,e.object.far=this.far,e.object.focus=this.focus,e.object.aspect=this.aspect,this.view!==null&&(e.object.view=Object.assign({},this.view)),e.object.filmGauge=this.filmGauge,e.object.filmOffset=this.filmOffset,e}},ls=-90,hs=1,No=class extends we{constructor(t,e,n){super(),this.type="CubeCamera",this.renderTarget=n,this.coordinateSystem=null,this.activeMipmapLevel=0;let s=new Le(ls,hs,t,e);s.layers=this.layers,this.add(s);let r=new Le(ls,hs,t,e);r.layers=this.layers,this.add(r);let o=new Le(ls,hs,t,e);o.layers=this.layers,this.add(o);let a=new Le(ls,hs,t,e);a.layers=this.layers,this.add(a);let c=new Le(ls,hs,t,e);c.layers=this.layers,this.add(c);let l=new Le(ls,hs,t,e);l.layers=this.layers,this.add(l)}updateCoordinateSystem(){let t=this.coordinateSystem,e=this.children.concat(),[n,s,r,o,a,c]=e;for(let l of e)this.remove(l);if(t===xn)n.up.set(0,1,0),n.lookAt(1,0,0),s.up.set(0,1,0),s.lookAt(-1,0,0),r.up.set(0,0,-1),r.lookAt(0,1,0),o.up.set(0,0,1),o.lookAt(0,-1,0),a.up.set(0,1,0),a.lookAt(0,0,1),c.up.set(0,1,0),c.lookAt(0,0,-1);else if(t===rr)n.up.set(0,-1,0),n.lookAt(-1,0,0),s.up.set(0,-1,0),s.lookAt(1,0,0),r.up.set(0,0,1),r.lookAt(0,1,0),o.up.set(0,0,-1),o.lookAt(0,-1,0),a.up.set(0,-1,0),a.lookAt(0,0,1),c.up.set(0,-1,0),c.lookAt(0,0,-1);else throw new Error("THREE.CubeCamera.updateCoordinateSystem(): Invalid coordinate system: "+t);for(let l of e)this.add(l),l.updateMatrixWorld()}update(t,e){this.parent===null&&this.updateMatrixWorld();let{renderTarget:n,activeMipmapLevel:s}=this;this.coordinateSystem!==t.coordinateSystem&&(this.coordinateSystem=t.coordinateSystem,this.updateCoordinateSystem());let[r,o,a,c,l,h]=this.children,u=t.getRenderTarget(),f=t.getActiveCubeFace(),d=t.getActiveMipmapLevel(),x=t.xr.enabled;t.xr.enabled=!1;let _=n.texture.generateMipmaps;n.texture.generateMipmaps=!1,t.setRenderTarget(n,0,s),t.render(e,r),t.setRenderTarget(n,1,s),t.render(e,o),t.setRenderTarget(n,2,s),t.render(e,a),t.setRenderTarget(n,3,s),t.render(e,c),t.setRenderTarget(n,4,s),t.render(e,l),n.texture.generateMipmaps=_,t.setRenderTarget(n,5,s),t.render(e,h),t.setRenderTarget(u,f,d),t.xr.enabled=x,n.texture.needsPMREMUpdate=!0}},fr=class extends De{constructor(t=[],e=Gi,n,s,r,o,a,c,l,h){super(t,e,n,s,r,o,a,c,l,h),this.isCubeTexture=!0,this.flipY=!1}get images(){return this.image}set images(t){this.image=t}},Fo=class extends Pn{constructor(t=1,e={}){super(t,t,e),this.isWebGLCubeRenderTarget=!0;let n={width:t,height:t,depth:1},s=[n,n,n,n,n,n];this.texture=new fr(s),this._setTextureOptions(e),this.texture.isRenderTargetTexture=!0}fromEquirectangularTexture(t,e){this.texture.type=e.type,this.texture.colorSpace=e.colorSpace,this.texture.generateMipmaps=e.generateMipmaps,this.texture.minFilter=e.minFilter,this.texture.magFilter=e.magFilter;let n={uniforms:{tEquirect:{value:null}},vertexShader:`

				varying vec3 vWorldDirection;

				vec3 transformDirection( in vec3 dir, in mat4 matrix ) {

					return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );

				}

				void main() {

					vWorldDirection = transformDirection( position, modelMatrix );

					#include <begin_vertex>
					#include <project_vertex>

				}
			`,fragmentShader:`

				uniform sampler2D tEquirect;

				varying vec3 vWorldDirection;

				#include <common>

				void main() {

					vec3 direction = normalize( vWorldDirection );

					vec2 sampleUV = equirectUv( direction );

					gl_FragColor = texture2D( tEquirect, sampleUV );

				}
			`},s=new hn(5,5,5),r=new Mn({name:"CubemapFromEquirect",uniforms:Xi(n.uniforms),vertexShader:n.vertexShader,fragmentShader:n.fragmentShader,side:Ne,blending:jn});r.uniforms.tEquirect.value=e;let o=new Qt(s,r),a=e.minFilter;return e.minFilter===xi&&(e.minFilter=yn),new No(1,10,this).update(t,o),e.minFilter=a,o.geometry.dispose(),o.material.dispose(),this}clear(t,e=!0,n=!0,s=!0){let r=t.getRenderTarget();for(let o=0;o<6;o++)t.setRenderTarget(this,o),t.clear(e,n,s);t.setRenderTarget(r)}},Me=class extends we{constructor(){super(),this.isGroup=!0,this.type="Group"}},ju={type:"move"},Ms=class{constructor(){this._targetRay=null,this._grip=null,this._hand=null}getHandSpace(){return this._hand===null&&(this._hand=new Me,this._hand.matrixAutoUpdate=!1,this._hand.visible=!1,this._hand.joints={},this._hand.inputState={pinching:!1}),this._hand}getTargetRaySpace(){return this._targetRay===null&&(this._targetRay=new Me,this._targetRay.matrixAutoUpdate=!1,this._targetRay.visible=!1,this._targetRay.hasLinearVelocity=!1,this._targetRay.linearVelocity=new I,this._targetRay.hasAngularVelocity=!1,this._targetRay.angularVelocity=new I),this._targetRay}getGripSpace(){return this._grip===null&&(this._grip=new Me,this._grip.matrixAutoUpdate=!1,this._grip.visible=!1,this._grip.hasLinearVelocity=!1,this._grip.linearVelocity=new I,this._grip.hasAngularVelocity=!1,this._grip.angularVelocity=new I),this._grip}dispatchEvent(t){return this._targetRay!==null&&this._targetRay.dispatchEvent(t),this._grip!==null&&this._grip.dispatchEvent(t),this._hand!==null&&this._hand.dispatchEvent(t),this}connect(t){if(t&&t.hand){let e=this._hand;if(e)for(let n of t.hand.values())this._getHandJoint(e,n)}return this.dispatchEvent({type:"connected",data:t}),this}disconnect(t){return this.dispatchEvent({type:"disconnected",data:t}),this._targetRay!==null&&(this._targetRay.visible=!1),this._grip!==null&&(this._grip.visible=!1),this._hand!==null&&(this._hand.visible=!1),this}update(t,e,n){let s=null,r=null,o=null,a=this._targetRay,c=this._grip,l=this._hand;if(t&&e.session.visibilityState!=="visible-blurred"){if(l&&t.hand){o=!0;for(let _ of t.hand.values()){let m=e.getJointPose(_,n),p=this._getHandJoint(l,_);m!==null&&(p.matrix.fromArray(m.transform.matrix),p.matrix.decompose(p.position,p.rotation,p.scale),p.matrixWorldNeedsUpdate=!0,p.jointRadius=m.radius),p.visible=m!==null}let h=l.joints["index-finger-tip"],u=l.joints["thumb-tip"],f=h.position.distanceTo(u.position),d=.02,x=.005;l.inputState.pinching&&f>d+x?(l.inputState.pinching=!1,this.dispatchEvent({type:"pinchend",handedness:t.handedness,target:this})):!l.inputState.pinching&&f<=d-x&&(l.inputState.pinching=!0,this.dispatchEvent({type:"pinchstart",handedness:t.handedness,target:this}))}else c!==null&&t.gripSpace&&(r=e.getPose(t.gripSpace,n),r!==null&&(c.matrix.fromArray(r.transform.matrix),c.matrix.decompose(c.position,c.rotation,c.scale),c.matrixWorldNeedsUpdate=!0,r.linearVelocity?(c.hasLinearVelocity=!0,c.linearVelocity.copy(r.linearVelocity)):c.hasLinearVelocity=!1,r.angularVelocity?(c.hasAngularVelocity=!0,c.angularVelocity.copy(r.angularVelocity)):c.hasAngularVelocity=!1));a!==null&&(s=e.getPose(t.targetRaySpace,n),s===null&&r!==null&&(s=r),s!==null&&(a.matrix.fromArray(s.transform.matrix),a.matrix.decompose(a.position,a.rotation,a.scale),a.matrixWorldNeedsUpdate=!0,s.linearVelocity?(a.hasLinearVelocity=!0,a.linearVelocity.copy(s.linearVelocity)):a.hasLinearVelocity=!1,s.angularVelocity?(a.hasAngularVelocity=!0,a.angularVelocity.copy(s.angularVelocity)):a.hasAngularVelocity=!1,this.dispatchEvent(ju)))}return a!==null&&(a.visible=s!==null),c!==null&&(c.visible=r!==null),l!==null&&(l.visible=o!==null),this}_getHandJoint(t,e){if(t.joints[e.jointName]===void 0){let n=new Me;n.matrixAutoUpdate=!1,n.visible=!1,t.joints[e.jointName]=n,t.add(n)}return t.joints[e.jointName]}};var Ni=class extends we{constructor(){super(),this.isScene=!0,this.type="Scene",this.background=null,this.environment=null,this.fog=null,this.backgroundBlurriness=0,this.backgroundIntensity=1,this.backgroundRotation=new Ue,this.environmentIntensity=1,this.environmentRotation=new Ue,this.overrideMaterial=null,typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("observe",{detail:this}))}copy(t,e){return super.copy(t,e),t.background!==null&&(this.background=t.background.clone()),t.environment!==null&&(this.environment=t.environment.clone()),t.fog!==null&&(this.fog=t.fog.clone()),this.backgroundBlurriness=t.backgroundBlurriness,this.backgroundIntensity=t.backgroundIntensity,this.backgroundRotation.copy(t.backgroundRotation),this.environmentIntensity=t.environmentIntensity,this.environmentRotation.copy(t.environmentRotation),t.overrideMaterial!==null&&(this.overrideMaterial=t.overrideMaterial.clone()),this.matrixAutoUpdate=t.matrixAutoUpdate,this}toJSON(t){let e=super.toJSON(t);return this.fog!==null&&(e.object.fog=this.fog.toJSON()),this.backgroundBlurriness>0&&(e.object.backgroundBlurriness=this.backgroundBlurriness),this.backgroundIntensity!==1&&(e.object.backgroundIntensity=this.backgroundIntensity),e.object.backgroundRotation=this.backgroundRotation.toArray(),this.environmentIntensity!==1&&(e.object.environmentIntensity=this.environmentIntensity),e.object.environmentRotation=this.environmentRotation.toArray(),e}},dr=class{constructor(t,e){this.isInterleavedBuffer=!0,this.array=t,this.stride=e,this.count=t!==void 0?t.length/e:0,this.usage=Io,this.updateRanges=[],this.version=0,this.uuid=Zn()}onUploadCallback(){}set needsUpdate(t){t===!0&&this.version++}setUsage(t){return this.usage=t,this}addUpdateRange(t,e){this.updateRanges.push({start:t,count:e})}clearUpdateRanges(){this.updateRanges.length=0}copy(t){return this.array=new t.array.constructor(t.array),this.count=t.count,this.stride=t.stride,this.usage=t.usage,this}copyAt(t,e,n){t*=this.stride,n*=e.stride;for(let s=0,r=this.stride;s<r;s++)this.array[t+s]=e.array[n+s];return this}set(t,e=0){return this.array.set(t,e),this}clone(t){t.arrayBuffers===void 0&&(t.arrayBuffers={}),this.array.buffer._uuid===void 0&&(this.array.buffer._uuid=Zn()),t.arrayBuffers[this.array.buffer._uuid]===void 0&&(t.arrayBuffers[this.array.buffer._uuid]=this.array.slice(0).buffer);let e=new this.array.constructor(t.arrayBuffers[this.array.buffer._uuid]),n=new this.constructor(e,this.stride);return n.setUsage(this.usage),n}onUpload(t){return this.onUploadCallback=t,this}toJSON(t){return t.arrayBuffers===void 0&&(t.arrayBuffers={}),this.array.buffer._uuid===void 0&&(this.array.buffer._uuid=Zn()),t.arrayBuffers[this.array.buffer._uuid]===void 0&&(t.arrayBuffers[this.array.buffer._uuid]=Array.from(new Uint32Array(this.array.buffer))),{uuid:this.uuid,buffer:this.array.buffer._uuid,type:this.array.constructor.name,stride:this.stride}}},He=new I,Ss=class i{constructor(t,e,n,s=!1){this.isInterleavedBufferAttribute=!0,this.name="",this.data=t,this.itemSize=e,this.offset=n,this.normalized=s}get count(){return this.data.count}get array(){return this.data.array}set needsUpdate(t){this.data.needsUpdate=t}applyMatrix4(t){for(let e=0,n=this.data.count;e<n;e++)He.fromBufferAttribute(this,e),He.applyMatrix4(t),this.setXYZ(e,He.x,He.y,He.z);return this}applyNormalMatrix(t){for(let e=0,n=this.count;e<n;e++)He.fromBufferAttribute(this,e),He.applyNormalMatrix(t),this.setXYZ(e,He.x,He.y,He.z);return this}transformDirection(t){for(let e=0,n=this.count;e<n;e++)He.fromBufferAttribute(this,e),He.transformDirection(t),this.setXYZ(e,He.x,He.y,He.z);return this}getComponent(t,e){let n=this.array[t*this.data.stride+this.offset+e];return this.normalized&&(n=Rn(n,this.array)),n}setComponent(t,e,n){return this.normalized&&(n=ce(n,this.array)),this.data.array[t*this.data.stride+this.offset+e]=n,this}setX(t,e){return this.normalized&&(e=ce(e,this.array)),this.data.array[t*this.data.stride+this.offset]=e,this}setY(t,e){return this.normalized&&(e=ce(e,this.array)),this.data.array[t*this.data.stride+this.offset+1]=e,this}setZ(t,e){return this.normalized&&(e=ce(e,this.array)),this.data.array[t*this.data.stride+this.offset+2]=e,this}setW(t,e){return this.normalized&&(e=ce(e,this.array)),this.data.array[t*this.data.stride+this.offset+3]=e,this}getX(t){let e=this.data.array[t*this.data.stride+this.offset];return this.normalized&&(e=Rn(e,this.array)),e}getY(t){let e=this.data.array[t*this.data.stride+this.offset+1];return this.normalized&&(e=Rn(e,this.array)),e}getZ(t){let e=this.data.array[t*this.data.stride+this.offset+2];return this.normalized&&(e=Rn(e,this.array)),e}getW(t){let e=this.data.array[t*this.data.stride+this.offset+3];return this.normalized&&(e=Rn(e,this.array)),e}setXY(t,e,n){return t=t*this.data.stride+this.offset,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array)),this.data.array[t+0]=e,this.data.array[t+1]=n,this}setXYZ(t,e,n,s){return t=t*this.data.stride+this.offset,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array),s=ce(s,this.array)),this.data.array[t+0]=e,this.data.array[t+1]=n,this.data.array[t+2]=s,this}setXYZW(t,e,n,s,r){return t=t*this.data.stride+this.offset,this.normalized&&(e=ce(e,this.array),n=ce(n,this.array),s=ce(s,this.array),r=ce(r,this.array)),this.data.array[t+0]=e,this.data.array[t+1]=n,this.data.array[t+2]=s,this.data.array[t+3]=r,this}clone(t){if(t===void 0){console.log("THREE.InterleavedBufferAttribute.clone(): Cloning an interleaved buffer attribute will de-interleave buffer data.");let e=[];for(let n=0;n<this.count;n++){let s=n*this.data.stride+this.offset;for(let r=0;r<this.itemSize;r++)e.push(this.data.array[s+r])}return new be(new this.array.constructor(e),this.itemSize,this.normalized)}else return t.interleavedBuffers===void 0&&(t.interleavedBuffers={}),t.interleavedBuffers[this.data.uuid]===void 0&&(t.interleavedBuffers[this.data.uuid]=this.data.clone(t)),new i(t.interleavedBuffers[this.data.uuid],this.itemSize,this.offset,this.normalized)}toJSON(t){if(t===void 0){console.log("THREE.InterleavedBufferAttribute.toJSON(): Serializing an interleaved buffer attribute will de-interleave buffer data.");let e=[];for(let n=0;n<this.count;n++){let s=n*this.data.stride+this.offset;for(let r=0;r<this.itemSize;r++)e.push(this.data.array[s+r])}return{itemSize:this.itemSize,type:this.array.constructor.name,array:e,normalized:this.normalized}}else return t.interleavedBuffers===void 0&&(t.interleavedBuffers={}),t.interleavedBuffers[this.data.uuid]===void 0&&(t.interleavedBuffers[this.data.uuid]=this.data.toJSON(t)),{isInterleavedBufferAttribute:!0,itemSize:this.itemSize,data:this.data.uuid,offset:this.offset,normalized:this.normalized}}},bs=class extends vn{constructor(t){super(),this.isSpriteMaterial=!0,this.type="SpriteMaterial",this.color=new Gt(16777215),this.map=null,this.alphaMap=null,this.rotation=0,this.sizeAttenuation=!0,this.transparent=!0,this.fog=!0,this.setValues(t)}copy(t){return super.copy(t),this.color.copy(t.color),this.map=t.map,this.alphaMap=t.alphaMap,this.rotation=t.rotation,this.sizeAttenuation=t.sizeAttenuation,this.fog=t.fog,this}},us,Zs=new I,fs=new I,ds=new I,ps=new it,Js=new it,Ah=new $t,mo=new I,$s=new I,go=new I,Tl=new it,z0=new it,wl=new it,pr=class extends we{constructor(t=new bs){if(super(),this.isSprite=!0,this.type="Sprite",us===void 0){us=new _e;let e=new Float32Array([-.5,-.5,0,0,0,.5,-.5,0,1,0,.5,.5,0,1,1,-.5,.5,0,0,1]),n=new dr(e,5);us.setIndex([0,1,2,0,2,3]),us.setAttribute("position",new Ss(n,3,0,!1)),us.setAttribute("uv",new Ss(n,2,3,!1))}this.geometry=us,this.material=t,this.center=new it(.5,.5),this.count=1}raycast(t,e){t.camera===null&&console.error('THREE.Sprite: "Raycaster.camera" needs to be set in order to raycast against sprites.'),fs.setFromMatrixScale(this.matrixWorld),Ah.copy(t.camera.matrixWorld),this.modelViewMatrix.multiplyMatrices(t.camera.matrixWorldInverse,this.matrixWorld),ds.setFromMatrixPosition(this.modelViewMatrix),t.camera.isPerspectiveCamera&&this.material.sizeAttenuation===!1&&fs.multiplyScalar(-ds.z);let n=this.material.rotation,s,r;n!==0&&(r=Math.cos(n),s=Math.sin(n));let o=this.center;_o(mo.set(-.5,-.5,0),ds,o,fs,s,r),_o($s.set(.5,-.5,0),ds,o,fs,s,r),_o(go.set(.5,.5,0),ds,o,fs,s,r),Tl.set(0,0),z0.set(1,0),wl.set(1,1);let a=t.ray.intersectTriangle(mo,$s,go,!1,Zs);if(a===null&&(_o($s.set(-.5,.5,0),ds,o,fs,s,r),z0.set(0,1),a=t.ray.intersectTriangle(mo,go,$s,!1,Zs),a===null))return;let c=t.ray.origin.distanceTo(Zs);c<t.near||c>t.far||e.push({distance:c,point:Zs.clone(),uv:Yn.getInterpolation(Zs,mo,$s,go,Tl,z0,wl,new it),face:null,object:this})}copy(t,e){return super.copy(t,e),t.center!==void 0&&this.center.copy(t.center),this.material=t.material,this}};function _o(i,t,e,n,s,r){ps.subVectors(i,e).addScalar(.5).multiply(n),s!==void 0?(Js.x=r*ps.x-s*ps.y,Js.y=s*ps.x+r*ps.y):Js.copy(ps),i.copy(t),i.x+=Js.x,i.y+=Js.y,i.applyMatrix4(Ah)}var Oo=class extends De{constructor(t=null,e=1,n=1,s,r,o,a,c,l=qe,h=qe,u,f){super(null,o,a,c,l,h,s,r,u,f),this.isDataTexture=!0,this.image={data:t,width:e,height:n},this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}};var Ts=class extends be{constructor(t,e,n,s=1){super(t,e,n),this.isInstancedBufferAttribute=!0,this.meshPerAttribute=s}copy(t){return super.copy(t),this.meshPerAttribute=t.meshPerAttribute,this}toJSON(){let t=super.toJSON();return t.meshPerAttribute=this.meshPerAttribute,t.isInstancedBufferAttribute=!0,t}},ms=new $t,El=new $t,xo=[],Al=new cn,t1=new $t,Ks=new Qt,Qs=new ui,Fi=class extends Qt{constructor(t,e,n){super(t,e),this.isInstancedMesh=!0,this.instanceMatrix=new Ts(new Float32Array(n*16),16),this.instanceColor=null,this.morphTexture=null,this.count=n,this.boundingBox=null,this.boundingSphere=null;for(let s=0;s<n;s++)this.setMatrixAt(s,t1)}computeBoundingBox(){let t=this.geometry,e=this.count;this.boundingBox===null&&(this.boundingBox=new cn),t.boundingBox===null&&t.computeBoundingBox(),this.boundingBox.makeEmpty();for(let n=0;n<e;n++)this.getMatrixAt(n,ms),Al.copy(t.boundingBox).applyMatrix4(ms),this.boundingBox.union(Al)}computeBoundingSphere(){let t=this.geometry,e=this.count;this.boundingSphere===null&&(this.boundingSphere=new ui),t.boundingSphere===null&&t.computeBoundingSphere(),this.boundingSphere.makeEmpty();for(let n=0;n<e;n++)this.getMatrixAt(n,ms),Qs.copy(t.boundingSphere).applyMatrix4(ms),this.boundingSphere.union(Qs)}copy(t,e){return super.copy(t,e),this.instanceMatrix.copy(t.instanceMatrix),t.morphTexture!==null&&(this.morphTexture=t.morphTexture.clone()),t.instanceColor!==null&&(this.instanceColor=t.instanceColor.clone()),this.count=t.count,t.boundingBox!==null&&(this.boundingBox=t.boundingBox.clone()),t.boundingSphere!==null&&(this.boundingSphere=t.boundingSphere.clone()),this}getColorAt(t,e){e.fromArray(this.instanceColor.array,t*3)}getMatrixAt(t,e){e.fromArray(this.instanceMatrix.array,t*16)}getMorphAt(t,e){let n=e.morphTargetInfluences,s=this.morphTexture.source.data.data,r=n.length+1,o=t*r+1;for(let a=0;a<n.length;a++)n[a]=s[o+a]}raycast(t,e){let n=this.matrixWorld,s=this.count;if(Ks.geometry=this.geometry,Ks.material=this.material,Ks.material!==void 0&&(this.boundingSphere===null&&this.computeBoundingSphere(),Qs.copy(this.boundingSphere),Qs.applyMatrix4(n),t.ray.intersectsSphere(Qs)!==!1))for(let r=0;r<s;r++){this.getMatrixAt(r,ms),El.multiplyMatrices(n,ms),Ks.matrixWorld=El,Ks.raycast(t,xo);for(let o=0,a=xo.length;o<a;o++){let c=xo[o];c.instanceId=r,c.object=this,e.push(c)}xo.length=0}}setColorAt(t,e){this.instanceColor===null&&(this.instanceColor=new Ts(new Float32Array(this.instanceMatrix.count*3).fill(1),3)),e.toArray(this.instanceColor.array,t*3)}setMatrixAt(t,e){e.toArray(this.instanceMatrix.array,t*16)}setMorphAt(t,e){let n=e.morphTargetInfluences,s=n.length+1;this.morphTexture===null&&(this.morphTexture=new Oo(new Float32Array(s*this.count),s,this.count,_a,Tn));let r=this.morphTexture.source.data.data,o=0;for(let l=0;l<n.length;l++)o+=n[l];let a=this.geometry.morphTargetsRelative?1:1-o,c=s*t;r[c]=a,r.set(n,c+1)}updateMorphTargets(){}dispose(){this.dispatchEvent({type:"dispose"}),this.morphTexture!==null&&(this.morphTexture.dispose(),this.morphTexture=null)}},k0=new I,e1=new I,n1=new Xt,Cn=class{constructor(t=new I(1,0,0),e=0){this.isPlane=!0,this.normal=t,this.constant=e}set(t,e){return this.normal.copy(t),this.constant=e,this}setComponents(t,e,n,s){return this.normal.set(t,e,n),this.constant=s,this}setFromNormalAndCoplanarPoint(t,e){return this.normal.copy(t),this.constant=-e.dot(this.normal),this}setFromCoplanarPoints(t,e,n){let s=k0.subVectors(n,e).cross(e1.subVectors(t,e)).normalize();return this.setFromNormalAndCoplanarPoint(s,t),this}copy(t){return this.normal.copy(t.normal),this.constant=t.constant,this}normalize(){let t=1/this.normal.length();return this.normal.multiplyScalar(t),this.constant*=t,this}negate(){return this.constant*=-1,this.normal.negate(),this}distanceToPoint(t){return this.normal.dot(t)+this.constant}distanceToSphere(t){return this.distanceToPoint(t.center)-t.radius}projectPoint(t,e){return e.copy(t).addScaledVector(this.normal,-this.distanceToPoint(t))}intersectLine(t,e){let n=t.delta(k0),s=this.normal.dot(n);if(s===0)return this.distanceToPoint(t.start)===0?e.copy(t.start):null;let r=-(t.start.dot(this.normal)+this.constant)/s;return r<0||r>1?null:e.copy(t.start).addScaledVector(n,r)}intersectsLine(t){let e=this.distanceToPoint(t.start),n=this.distanceToPoint(t.end);return e<0&&n>0||n<0&&e>0}intersectsBox(t){return t.intersectsPlane(this)}intersectsSphere(t){return t.intersectsPlane(this)}coplanarPoint(t){return t.copy(this.normal).multiplyScalar(-this.constant)}applyMatrix4(t,e){let n=e||n1.getNormalMatrix(t),s=this.coplanarPoint(k0).applyMatrix4(t),r=this.normal.applyMatrix3(n).normalize();return this.constant=-s.dot(r),this}translate(t){return this.constant-=t.dot(this.normal),this}equals(t){return t.normal.equals(this.normal)&&t.constant===this.constant}clone(){return new this.constructor().copy(this)}},Ii=new ui,i1=new it(.5,.5),yo=new I,ws=class{constructor(t=new Cn,e=new Cn,n=new Cn,s=new Cn,r=new Cn,o=new Cn){this.planes=[t,e,n,s,r,o]}set(t,e,n,s,r,o){let a=this.planes;return a[0].copy(t),a[1].copy(e),a[2].copy(n),a[3].copy(s),a[4].copy(r),a[5].copy(o),this}copy(t){let e=this.planes;for(let n=0;n<6;n++)e[n].copy(t.planes[n]);return this}setFromProjectionMatrix(t,e=xn,n=!1){let s=this.planes,r=t.elements,o=r[0],a=r[1],c=r[2],l=r[3],h=r[4],u=r[5],f=r[6],d=r[7],x=r[8],_=r[9],m=r[10],p=r[11],b=r[12],S=r[13],g=r[14],T=r[15];if(s[0].setComponents(l-o,d-h,p-x,T-b).normalize(),s[1].setComponents(l+o,d+h,p+x,T+b).normalize(),s[2].setComponents(l+a,d+u,p+_,T+S).normalize(),s[3].setComponents(l-a,d-u,p-_,T-S).normalize(),n)s[4].setComponents(c,f,m,g).normalize(),s[5].setComponents(l-c,d-f,p-m,T-g).normalize();else if(s[4].setComponents(l-c,d-f,p-m,T-g).normalize(),e===xn)s[5].setComponents(l+c,d+f,p+m,T+g).normalize();else if(e===rr)s[5].setComponents(c,f,m,g).normalize();else throw new Error("THREE.Frustum.setFromProjectionMatrix(): Invalid coordinate system: "+e);return this}intersectsObject(t){if(t.boundingSphere!==void 0)t.boundingSphere===null&&t.computeBoundingSphere(),Ii.copy(t.boundingSphere).applyMatrix4(t.matrixWorld);else{let e=t.geometry;e.boundingSphere===null&&e.computeBoundingSphere(),Ii.copy(e.boundingSphere).applyMatrix4(t.matrixWorld)}return this.intersectsSphere(Ii)}intersectsSprite(t){Ii.center.set(0,0,0);let e=i1.distanceTo(t.center);return Ii.radius=.7071067811865476+e,Ii.applyMatrix4(t.matrixWorld),this.intersectsSphere(Ii)}intersectsSphere(t){let e=this.planes,n=t.center,s=-t.radius;for(let r=0;r<6;r++)if(e[r].distanceToPoint(n)<s)return!1;return!0}intersectsBox(t){let e=this.planes;for(let n=0;n<6;n++){let s=e[n];if(yo.x=s.normal.x>0?t.max.x:t.min.x,yo.y=s.normal.y>0?t.max.y:t.min.y,yo.z=s.normal.z>0?t.max.z:t.min.z,s.distanceToPoint(yo)<0)return!1}return!0}containsPoint(t){let e=this.planes;for(let n=0;n<6;n++)if(e[n].distanceToPoint(t)<0)return!1;return!0}clone(){return new this.constructor().copy(this)}};var Sn=class extends De{constructor(t,e,n,s,r,o,a,c,l){super(t,e,n,s,r,o,a,c,l),this.isCanvasTexture=!0,this.needsUpdate=!0}},mr=class extends De{constructor(t,e,n=yi,s,r,o,a=qe,c=qe,l,h=_s,u=1){if(h!==_s&&h!==Ls)throw new Error("DepthTexture format must be either THREE.DepthFormat or THREE.DepthStencilFormat");let f={width:t,height:e,depth:u};super(f,s,r,o,a,c,h,n,l),this.isDepthTexture=!0,this.flipY=!1,this.generateMipmaps=!1,this.compareFunction=null}copy(t){return super.copy(t),this.source=new ys(Object.assign({},t.image)),this.compareFunction=t.compareFunction,this}toJSON(t){let e=super.toJSON(t);return this.compareFunction!==null&&(e.compareFunction=this.compareFunction),e}},gr=class extends De{constructor(t=null){super(),this.sourceTexture=t,this.isExternalTexture=!0}copy(t){return super.copy(t),this.sourceTexture=t.sourceTexture,this}};var Qn=class i extends _e{constructor(t=1,e=32,n=0,s=Math.PI*2){super(),this.type="CircleGeometry",this.parameters={radius:t,segments:e,thetaStart:n,thetaLength:s},e=Math.max(3,e);let r=[],o=[],a=[],c=[],l=new I,h=new it;o.push(0,0,0),a.push(0,0,1),c.push(.5,.5);for(let u=0,f=3;u<=e;u++,f+=3){let d=n+u/e*s;l.x=t*Math.cos(d),l.y=t*Math.sin(d),o.push(l.x,l.y,l.z),a.push(0,0,1),h.x=(o[f]/t+1)/2,h.y=(o[f+1]/t+1)/2,c.push(h.x,h.y)}for(let u=1;u<=e;u++)r.push(u,u+1,0);this.setIndex(r),this.setAttribute("position",new Zt(o,3)),this.setAttribute("normal",new Zt(a,3)),this.setAttribute("uv",new Zt(c,2))}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.radius,t.segments,t.thetaStart,t.thetaLength)}},Ln=class i extends _e{constructor(t=1,e=1,n=1,s=32,r=1,o=!1,a=0,c=Math.PI*2){super(),this.type="CylinderGeometry",this.parameters={radiusTop:t,radiusBottom:e,height:n,radialSegments:s,heightSegments:r,openEnded:o,thetaStart:a,thetaLength:c};let l=this;s=Math.floor(s),r=Math.floor(r);let h=[],u=[],f=[],d=[],x=0,_=[],m=n/2,p=0;b(),o===!1&&(t>0&&S(!0),e>0&&S(!1)),this.setIndex(h),this.setAttribute("position",new Zt(u,3)),this.setAttribute("normal",new Zt(f,3)),this.setAttribute("uv",new Zt(d,2));function b(){let g=new I,T=new I,E=0,C=(e-t)/n;for(let L=0;L<=r;L++){let y=[],v=L/r,R=v*(e-t)+t;for(let D=0;D<=s;D++){let U=D/s,B=U*c+a,V=Math.sin(B),k=Math.cos(B);T.x=R*V,T.y=-v*n+m,T.z=R*k,u.push(T.x,T.y,T.z),g.set(V,C,k).normalize(),f.push(g.x,g.y,g.z),d.push(U,1-v),y.push(x++)}_.push(y)}for(let L=0;L<s;L++)for(let y=0;y<r;y++){let v=_[y][L],R=_[y+1][L],D=_[y+1][L+1],U=_[y][L+1];(t>0||y!==0)&&(h.push(v,R,U),E+=3),(e>0||y!==r-1)&&(h.push(R,D,U),E+=3)}l.addGroup(p,E,0),p+=E}function S(g){let T=x,E=new it,C=new I,L=0,y=g===!0?t:e,v=g===!0?1:-1;for(let D=1;D<=s;D++)u.push(0,m*v,0),f.push(0,v,0),d.push(.5,.5),x++;let R=x;for(let D=0;D<=s;D++){let B=D/s*c+a,V=Math.cos(B),k=Math.sin(B);C.x=y*k,C.y=m*v,C.z=y*V,u.push(C.x,C.y,C.z),f.push(0,v,0),E.x=V*.5+.5,E.y=k*.5*v+.5,d.push(E.x,E.y),x++}for(let D=0;D<s;D++){let U=T+D,B=R+D;g===!0?h.push(B,B+1,U):h.push(B+1,B,U),L+=3}l.addGroup(p,L,g===!0?1:2),p+=L}}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.radiusTop,t.radiusBottom,t.height,t.radialSegments,t.heightSegments,t.openEnded,t.thetaStart,t.thetaLength)}};var tn=class{constructor(){this.type="Curve",this.arcLengthDivisions=200,this.needsUpdate=!1,this.cacheArcLengths=null}getPoint(){console.warn("THREE.Curve: .getPoint() not implemented.")}getPointAt(t,e){let n=this.getUtoTmapping(t);return this.getPoint(n,e)}getPoints(t=5){let e=[];for(let n=0;n<=t;n++)e.push(this.getPoint(n/t));return e}getSpacedPoints(t=5){let e=[];for(let n=0;n<=t;n++)e.push(this.getPointAt(n/t));return e}getLength(){let t=this.getLengths();return t[t.length-1]}getLengths(t=this.arcLengthDivisions){if(this.cacheArcLengths&&this.cacheArcLengths.length===t+1&&!this.needsUpdate)return this.cacheArcLengths;this.needsUpdate=!1;let e=[],n,s=this.getPoint(0),r=0;e.push(0);for(let o=1;o<=t;o++)n=this.getPoint(o/t),r+=n.distanceTo(s),e.push(r),s=n;return this.cacheArcLengths=e,e}updateArcLengths(){this.needsUpdate=!0,this.getLengths()}getUtoTmapping(t,e=null){let n=this.getLengths(),s=0,r=n.length,o;e?o=e:o=t*n[r-1];let a=0,c=r-1,l;for(;a<=c;)if(s=Math.floor(a+(c-a)/2),l=n[s]-o,l<0)a=s+1;else if(l>0)c=s-1;else{c=s;break}if(s=c,n[s]===o)return s/(r-1);let h=n[s],f=n[s+1]-h,d=(o-h)/f;return(s+d)/(r-1)}getTangent(t,e){let s=t-1e-4,r=t+1e-4;s<0&&(s=0),r>1&&(r=1);let o=this.getPoint(s),a=this.getPoint(r),c=e||(o.isVector2?new it:new I);return c.copy(a).sub(o).normalize(),c}getTangentAt(t,e){let n=this.getUtoTmapping(t);return this.getTangent(n,e)}computeFrenetFrames(t,e=!1){let n=new I,s=[],r=[],o=[],a=new I,c=new $t;for(let d=0;d<=t;d++){let x=d/t;s[d]=this.getTangentAt(x,new I)}r[0]=new I,o[0]=new I;let l=Number.MAX_VALUE,h=Math.abs(s[0].x),u=Math.abs(s[0].y),f=Math.abs(s[0].z);h<=l&&(l=h,n.set(1,0,0)),u<=l&&(l=u,n.set(0,1,0)),f<=l&&n.set(0,0,1),a.crossVectors(s[0],n).normalize(),r[0].crossVectors(s[0],a),o[0].crossVectors(s[0],r[0]);for(let d=1;d<=t;d++){if(r[d]=r[d-1].clone(),o[d]=o[d-1].clone(),a.crossVectors(s[d-1],s[d]),a.length()>Number.EPSILON){a.normalize();let x=Math.acos(Jt(s[d-1].dot(s[d]),-1,1));r[d].applyMatrix4(c.makeRotationAxis(a,x))}o[d].crossVectors(s[d],r[d])}if(e===!0){let d=Math.acos(Jt(r[0].dot(r[t]),-1,1));d/=t,s[0].dot(a.crossVectors(r[0],r[t]))>0&&(d=-d);for(let x=1;x<=t;x++)r[x].applyMatrix4(c.makeRotationAxis(s[x],d*x)),o[x].crossVectors(s[x],r[x])}return{tangents:s,normals:r,binormals:o}}clone(){return new this.constructor().copy(this)}copy(t){return this.arcLengthDivisions=t.arcLengthDivisions,this}toJSON(){let t={metadata:{version:4.7,type:"Curve",generator:"Curve.toJSON"}};return t.arcLengthDivisions=this.arcLengthDivisions,t.type=this.type,t}fromJSON(t){return this.arcLengthDivisions=t.arcLengthDivisions,this}},Es=class extends tn{constructor(t=0,e=0,n=1,s=1,r=0,o=Math.PI*2,a=!1,c=0){super(),this.isEllipseCurve=!0,this.type="EllipseCurve",this.aX=t,this.aY=e,this.xRadius=n,this.yRadius=s,this.aStartAngle=r,this.aEndAngle=o,this.aClockwise=a,this.aRotation=c}getPoint(t,e=new it){let n=e,s=Math.PI*2,r=this.aEndAngle-this.aStartAngle,o=Math.abs(r)<Number.EPSILON;for(;r<0;)r+=s;for(;r>s;)r-=s;r<Number.EPSILON&&(o?r=0:r=s),this.aClockwise===!0&&!o&&(r===s?r=-s:r=r-s);let a=this.aStartAngle+t*r,c=this.aX+this.xRadius*Math.cos(a),l=this.aY+this.yRadius*Math.sin(a);if(this.aRotation!==0){let h=Math.cos(this.aRotation),u=Math.sin(this.aRotation),f=c-this.aX,d=l-this.aY;c=f*h-d*u+this.aX,l=f*u+d*h+this.aY}return n.set(c,l)}copy(t){return super.copy(t),this.aX=t.aX,this.aY=t.aY,this.xRadius=t.xRadius,this.yRadius=t.yRadius,this.aStartAngle=t.aStartAngle,this.aEndAngle=t.aEndAngle,this.aClockwise=t.aClockwise,this.aRotation=t.aRotation,this}toJSON(){let t=super.toJSON();return t.aX=this.aX,t.aY=this.aY,t.xRadius=this.xRadius,t.yRadius=this.yRadius,t.aStartAngle=this.aStartAngle,t.aEndAngle=this.aEndAngle,t.aClockwise=this.aClockwise,t.aRotation=this.aRotation,t}fromJSON(t){return super.fromJSON(t),this.aX=t.aX,this.aY=t.aY,this.xRadius=t.xRadius,this.yRadius=t.yRadius,this.aStartAngle=t.aStartAngle,this.aEndAngle=t.aEndAngle,this.aClockwise=t.aClockwise,this.aRotation=t.aRotation,this}},Bo=class extends Es{constructor(t,e,n,s,r,o){super(t,e,n,n,s,r,o),this.isArcCurve=!0,this.type="ArcCurve"}};function yc(){let i=0,t=0,e=0,n=0;function s(r,o,a,c){i=r,t=a,e=-3*r+3*o-2*a-c,n=2*r-2*o+a+c}return{initCatmullRom:function(r,o,a,c,l){s(o,a,l*(a-r),l*(c-o))},initNonuniformCatmullRom:function(r,o,a,c,l,h,u){let f=(o-r)/l-(a-r)/(l+h)+(a-o)/h,d=(a-o)/h-(c-o)/(h+u)+(c-a)/u;f*=h,d*=h,s(o,a,f,d)},calc:function(r){let o=r*r,a=o*r;return i+t*r+e*o+n*a}}}var vo=new I,V0=new yc,H0=new yc,G0=new yc,fi=class extends tn{constructor(t=[],e=!1,n="centripetal",s=.5){super(),this.isCatmullRomCurve3=!0,this.type="CatmullRomCurve3",this.points=t,this.closed=e,this.curveType=n,this.tension=s}getPoint(t,e=new I){let n=e,s=this.points,r=s.length,o=(r-(this.closed?0:1))*t,a=Math.floor(o),c=o-a;this.closed?a+=a>0?0:(Math.floor(Math.abs(a)/r)+1)*r:c===0&&a===r-1&&(a=r-2,c=1);let l,h;this.closed||a>0?l=s[(a-1)%r]:(vo.subVectors(s[0],s[1]).add(s[0]),l=vo);let u=s[a%r],f=s[(a+1)%r];if(this.closed||a+2<r?h=s[(a+2)%r]:(vo.subVectors(s[r-1],s[r-2]).add(s[r-1]),h=vo),this.curveType==="centripetal"||this.curveType==="chordal"){let d=this.curveType==="chordal"?.5:.25,x=Math.pow(l.distanceToSquared(u),d),_=Math.pow(u.distanceToSquared(f),d),m=Math.pow(f.distanceToSquared(h),d);_<1e-4&&(_=1),x<1e-4&&(x=_),m<1e-4&&(m=_),V0.initNonuniformCatmullRom(l.x,u.x,f.x,h.x,x,_,m),H0.initNonuniformCatmullRom(l.y,u.y,f.y,h.y,x,_,m),G0.initNonuniformCatmullRom(l.z,u.z,f.z,h.z,x,_,m)}else this.curveType==="catmullrom"&&(V0.initCatmullRom(l.x,u.x,f.x,h.x,this.tension),H0.initCatmullRom(l.y,u.y,f.y,h.y,this.tension),G0.initCatmullRom(l.z,u.z,f.z,h.z,this.tension));return n.set(V0.calc(c),H0.calc(c),G0.calc(c)),n}copy(t){super.copy(t),this.points=[];for(let e=0,n=t.points.length;e<n;e++){let s=t.points[e];this.points.push(s.clone())}return this.closed=t.closed,this.curveType=t.curveType,this.tension=t.tension,this}toJSON(){let t=super.toJSON();t.points=[];for(let e=0,n=this.points.length;e<n;e++){let s=this.points[e];t.points.push(s.toArray())}return t.closed=this.closed,t.curveType=this.curveType,t.tension=this.tension,t}fromJSON(t){super.fromJSON(t),this.points=[];for(let e=0,n=t.points.length;e<n;e++){let s=t.points[e];this.points.push(new I().fromArray(s))}return this.closed=t.closed,this.curveType=t.curveType,this.tension=t.tension,this}};function Cl(i,t,e,n,s){let r=(n-t)*.5,o=(s-e)*.5,a=i*i,c=i*a;return(2*e-2*n+r+o)*c+(-3*e+3*n-2*r-o)*a+r*i+e}function s1(i,t){let e=1-i;return e*e*t}function r1(i,t){return 2*(1-i)*i*t}function o1(i,t){return i*i*t}function er(i,t,e,n){return s1(i,t)+r1(i,e)+o1(i,n)}function a1(i,t){let e=1-i;return e*e*e*t}function c1(i,t){let e=1-i;return 3*e*e*i*t}function l1(i,t){return 3*(1-i)*i*i*t}function h1(i,t){return i*i*i*t}function nr(i,t,e,n,s){return a1(i,t)+c1(i,e)+l1(i,n)+h1(i,s)}var _r=class extends tn{constructor(t=new it,e=new it,n=new it,s=new it){super(),this.isCubicBezierCurve=!0,this.type="CubicBezierCurve",this.v0=t,this.v1=e,this.v2=n,this.v3=s}getPoint(t,e=new it){let n=e,s=this.v0,r=this.v1,o=this.v2,a=this.v3;return n.set(nr(t,s.x,r.x,o.x,a.x),nr(t,s.y,r.y,o.y,a.y)),n}copy(t){return super.copy(t),this.v0.copy(t.v0),this.v1.copy(t.v1),this.v2.copy(t.v2),this.v3.copy(t.v3),this}toJSON(){let t=super.toJSON();return t.v0=this.v0.toArray(),t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t.v3=this.v3.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v0.fromArray(t.v0),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this.v3.fromArray(t.v3),this}},zo=class extends tn{constructor(t=new I,e=new I,n=new I,s=new I){super(),this.isCubicBezierCurve3=!0,this.type="CubicBezierCurve3",this.v0=t,this.v1=e,this.v2=n,this.v3=s}getPoint(t,e=new I){let n=e,s=this.v0,r=this.v1,o=this.v2,a=this.v3;return n.set(nr(t,s.x,r.x,o.x,a.x),nr(t,s.y,r.y,o.y,a.y),nr(t,s.z,r.z,o.z,a.z)),n}copy(t){return super.copy(t),this.v0.copy(t.v0),this.v1.copy(t.v1),this.v2.copy(t.v2),this.v3.copy(t.v3),this}toJSON(){let t=super.toJSON();return t.v0=this.v0.toArray(),t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t.v3=this.v3.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v0.fromArray(t.v0),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this.v3.fromArray(t.v3),this}},xr=class extends tn{constructor(t=new it,e=new it){super(),this.isLineCurve=!0,this.type="LineCurve",this.v1=t,this.v2=e}getPoint(t,e=new it){let n=e;return t===1?n.copy(this.v2):(n.copy(this.v2).sub(this.v1),n.multiplyScalar(t).add(this.v1)),n}getPointAt(t,e){return this.getPoint(t,e)}getTangent(t,e=new it){return e.subVectors(this.v2,this.v1).normalize()}getTangentAt(t,e){return this.getTangent(t,e)}copy(t){return super.copy(t),this.v1.copy(t.v1),this.v2.copy(t.v2),this}toJSON(){let t=super.toJSON();return t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this}},ko=class extends tn{constructor(t=new I,e=new I){super(),this.isLineCurve3=!0,this.type="LineCurve3",this.v1=t,this.v2=e}getPoint(t,e=new I){let n=e;return t===1?n.copy(this.v2):(n.copy(this.v2).sub(this.v1),n.multiplyScalar(t).add(this.v1)),n}getPointAt(t,e){return this.getPoint(t,e)}getTangent(t,e=new I){return e.subVectors(this.v2,this.v1).normalize()}getTangentAt(t,e){return this.getTangent(t,e)}copy(t){return super.copy(t),this.v1.copy(t.v1),this.v2.copy(t.v2),this}toJSON(){let t=super.toJSON();return t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this}},yr=class extends tn{constructor(t=new it,e=new it,n=new it){super(),this.isQuadraticBezierCurve=!0,this.type="QuadraticBezierCurve",this.v0=t,this.v1=e,this.v2=n}getPoint(t,e=new it){let n=e,s=this.v0,r=this.v1,o=this.v2;return n.set(er(t,s.x,r.x,o.x),er(t,s.y,r.y,o.y)),n}copy(t){return super.copy(t),this.v0.copy(t.v0),this.v1.copy(t.v1),this.v2.copy(t.v2),this}toJSON(){let t=super.toJSON();return t.v0=this.v0.toArray(),t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v0.fromArray(t.v0),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this}},vr=class extends tn{constructor(t=new I,e=new I,n=new I){super(),this.isQuadraticBezierCurve3=!0,this.type="QuadraticBezierCurve3",this.v0=t,this.v1=e,this.v2=n}getPoint(t,e=new I){let n=e,s=this.v0,r=this.v1,o=this.v2;return n.set(er(t,s.x,r.x,o.x),er(t,s.y,r.y,o.y),er(t,s.z,r.z,o.z)),n}copy(t){return super.copy(t),this.v0.copy(t.v0),this.v1.copy(t.v1),this.v2.copy(t.v2),this}toJSON(){let t=super.toJSON();return t.v0=this.v0.toArray(),t.v1=this.v1.toArray(),t.v2=this.v2.toArray(),t}fromJSON(t){return super.fromJSON(t),this.v0.fromArray(t.v0),this.v1.fromArray(t.v1),this.v2.fromArray(t.v2),this}},Mr=class extends tn{constructor(t=[]){super(),this.isSplineCurve=!0,this.type="SplineCurve",this.points=t}getPoint(t,e=new it){let n=e,s=this.points,r=(s.length-1)*t,o=Math.floor(r),a=r-o,c=s[o===0?o:o-1],l=s[o],h=s[o>s.length-2?s.length-1:o+1],u=s[o>s.length-3?s.length-1:o+2];return n.set(Cl(a,c.x,l.x,h.x,u.x),Cl(a,c.y,l.y,h.y,u.y)),n}copy(t){super.copy(t),this.points=[];for(let e=0,n=t.points.length;e<n;e++){let s=t.points[e];this.points.push(s.clone())}return this}toJSON(){let t=super.toJSON();t.points=[];for(let e=0,n=this.points.length;e<n;e++){let s=this.points[e];t.points.push(s.toArray())}return t}fromJSON(t){super.fromJSON(t),this.points=[];for(let e=0,n=t.points.length;e<n;e++){let s=t.points[e];this.points.push(new it().fromArray(s))}return this}},Vo=Object.freeze({__proto__:null,ArcCurve:Bo,CatmullRomCurve3:fi,CubicBezierCurve:_r,CubicBezierCurve3:zo,EllipseCurve:Es,LineCurve:xr,LineCurve3:ko,QuadraticBezierCurve:yr,QuadraticBezierCurve3:vr,SplineCurve:Mr}),Ho=class extends tn{constructor(){super(),this.type="CurvePath",this.curves=[],this.autoClose=!1}add(t){this.curves.push(t)}closePath(){let t=this.curves[0].getPoint(0),e=this.curves[this.curves.length-1].getPoint(1);if(!t.equals(e)){let n=t.isVector2===!0?"LineCurve":"LineCurve3";this.curves.push(new Vo[n](e,t))}return this}getPoint(t,e){let n=t*this.getLength(),s=this.getCurveLengths(),r=0;for(;r<s.length;){if(s[r]>=n){let o=s[r]-n,a=this.curves[r],c=a.getLength(),l=c===0?0:1-o/c;return a.getPointAt(l,e)}r++}return null}getLength(){let t=this.getCurveLengths();return t[t.length-1]}updateArcLengths(){this.needsUpdate=!0,this.cacheLengths=null,this.getCurveLengths()}getCurveLengths(){if(this.cacheLengths&&this.cacheLengths.length===this.curves.length)return this.cacheLengths;let t=[],e=0;for(let n=0,s=this.curves.length;n<s;n++)e+=this.curves[n].getLength(),t.push(e);return this.cacheLengths=t,t}getSpacedPoints(t=40){let e=[];for(let n=0;n<=t;n++)e.push(this.getPoint(n/t));return this.autoClose&&e.push(e[0]),e}getPoints(t=12){let e=[],n;for(let s=0,r=this.curves;s<r.length;s++){let o=r[s],a=o.isEllipseCurve?t*2:o.isLineCurve||o.isLineCurve3?1:o.isSplineCurve?t*o.points.length:t,c=o.getPoints(a);for(let l=0;l<c.length;l++){let h=c[l];n&&n.equals(h)||(e.push(h),n=h)}}return this.autoClose&&e.length>1&&!e[e.length-1].equals(e[0])&&e.push(e[0]),e}copy(t){super.copy(t),this.curves=[];for(let e=0,n=t.curves.length;e<n;e++){let s=t.curves[e];this.curves.push(s.clone())}return this.autoClose=t.autoClose,this}toJSON(){let t=super.toJSON();t.autoClose=this.autoClose,t.curves=[];for(let e=0,n=this.curves.length;e<n;e++){let s=this.curves[e];t.curves.push(s.toJSON())}return t}fromJSON(t){super.fromJSON(t),this.autoClose=t.autoClose,this.curves=[];for(let e=0,n=t.curves.length;e<n;e++){let s=t.curves[e];this.curves.push(new Vo[s.type]().fromJSON(s))}return this}},Sr=class extends Ho{constructor(t){super(),this.type="Path",this.currentPoint=new it,t&&this.setFromPoints(t)}setFromPoints(t){this.moveTo(t[0].x,t[0].y);for(let e=1,n=t.length;e<n;e++)this.lineTo(t[e].x,t[e].y);return this}moveTo(t,e){return this.currentPoint.set(t,e),this}lineTo(t,e){let n=new xr(this.currentPoint.clone(),new it(t,e));return this.curves.push(n),this.currentPoint.set(t,e),this}quadraticCurveTo(t,e,n,s){let r=new yr(this.currentPoint.clone(),new it(t,e),new it(n,s));return this.curves.push(r),this.currentPoint.set(n,s),this}bezierCurveTo(t,e,n,s,r,o){let a=new _r(this.currentPoint.clone(),new it(t,e),new it(n,s),new it(r,o));return this.curves.push(a),this.currentPoint.set(r,o),this}splineThru(t){let e=[this.currentPoint.clone()].concat(t),n=new Mr(e);return this.curves.push(n),this.currentPoint.copy(t[t.length-1]),this}arc(t,e,n,s,r,o){let a=this.currentPoint.x,c=this.currentPoint.y;return this.absarc(t+a,e+c,n,s,r,o),this}absarc(t,e,n,s,r,o){return this.absellipse(t,e,n,n,s,r,o),this}ellipse(t,e,n,s,r,o,a,c){let l=this.currentPoint.x,h=this.currentPoint.y;return this.absellipse(t+l,e+h,n,s,r,o,a,c),this}absellipse(t,e,n,s,r,o,a,c){let l=new Es(t,e,n,s,r,o,a,c);if(this.curves.length>0){let u=l.getPoint(0);u.equals(this.currentPoint)||this.lineTo(u.x,u.y)}this.curves.push(l);let h=l.getPoint(1);return this.currentPoint.copy(h),this}copy(t){return super.copy(t),this.currentPoint.copy(t.currentPoint),this}toJSON(){let t=super.toJSON();return t.currentPoint=this.currentPoint.toArray(),t}fromJSON(t){return super.fromJSON(t),this.currentPoint.fromArray(t.currentPoint),this}},Dn=class extends Sr{constructor(t){super(t),this.uuid=Zn(),this.type="Shape",this.holes=[]}getPointsHoles(t){let e=[];for(let n=0,s=this.holes.length;n<s;n++)e[n]=this.holes[n].getPoints(t);return e}extractPoints(t){return{shape:this.getPoints(t),holes:this.getPointsHoles(t)}}copy(t){super.copy(t),this.holes=[];for(let e=0,n=t.holes.length;e<n;e++){let s=t.holes[e];this.holes.push(s.clone())}return this}toJSON(){let t=super.toJSON();t.uuid=this.uuid,t.holes=[];for(let e=0,n=this.holes.length;e<n;e++){let s=this.holes[e];t.holes.push(s.toJSON())}return t}fromJSON(t){super.fromJSON(t),this.uuid=t.uuid,this.holes=[];for(let e=0,n=t.holes.length;e<n;e++){let s=t.holes[e];this.holes.push(new Sr().fromJSON(s))}return this}};function u1(i,t,e=2){let n=t&&t.length,s=n?t[0]*e:i.length,r=Ch(i,0,s,e,!0),o=[];if(!r||r.next===r.prev)return o;let a,c,l;if(n&&(r=g1(i,t,r,e)),i.length>80*e){a=1/0,c=1/0;let h=-1/0,u=-1/0;for(let f=e;f<s;f+=e){let d=i[f],x=i[f+1];d<a&&(a=d),x<c&&(c=x),d>h&&(h=d),x>u&&(u=x)}l=Math.max(h-a,u-c),l=l!==0?32767/l:0}return br(r,o,e,a,c,l,0),o}function Ch(i,t,e,n,s){let r;if(s===A1(i,t,e,n)>0)for(let o=t;o<e;o+=n)r=Rl(o/n|0,i[o],i[o+1],r);else for(let o=e-n;o>=t;o-=n)r=Rl(o/n|0,i[o],i[o+1],r);return r&&As(r,r.next)&&(wr(r),r=r.next),r}function Oi(i,t){if(!i)return i;t||(t=i);let e=i,n;do if(n=!1,!e.steiner&&(As(e,e.next)||ge(e.prev,e,e.next)===0)){if(wr(e),e=t=e.prev,e===e.next)break;n=!0}else e=e.next;while(n||e!==t);return t}function br(i,t,e,n,s,r,o){if(!i)return;!o&&r&&M1(i,n,s,r);let a=i;for(;i.prev!==i.next;){let c=i.prev,l=i.next;if(r?d1(i,n,s,r):f1(i)){t.push(c.i,i.i,l.i),wr(i),i=l.next,a=l.next;continue}if(i=l,i===a){o?o===1?(i=p1(Oi(i),t),br(i,t,e,n,s,r,2)):o===2&&m1(i,t,e,n,s,r):br(Oi(i),t,e,n,s,r,1);break}}}function f1(i){let t=i.prev,e=i,n=i.next;if(ge(t,e,n)>=0)return!1;let s=t.x,r=e.x,o=n.x,a=t.y,c=e.y,l=n.y,h=Math.min(s,r,o),u=Math.min(a,c,l),f=Math.max(s,r,o),d=Math.max(a,c,l),x=n.next;for(;x!==t;){if(x.x>=h&&x.x<=f&&x.y>=u&&x.y<=d&&tr(s,a,r,c,o,l,x.x,x.y)&&ge(x.prev,x,x.next)>=0)return!1;x=x.next}return!0}function d1(i,t,e,n){let s=i.prev,r=i,o=i.next;if(ge(s,r,o)>=0)return!1;let a=s.x,c=r.x,l=o.x,h=s.y,u=r.y,f=o.y,d=Math.min(a,c,l),x=Math.min(h,u,f),_=Math.max(a,c,l),m=Math.max(h,u,f),p=$0(d,x,t,e,n),b=$0(_,m,t,e,n),S=i.prevZ,g=i.nextZ;for(;S&&S.z>=p&&g&&g.z<=b;){if(S.x>=d&&S.x<=_&&S.y>=x&&S.y<=m&&S!==s&&S!==o&&tr(a,h,c,u,l,f,S.x,S.y)&&ge(S.prev,S,S.next)>=0||(S=S.prevZ,g.x>=d&&g.x<=_&&g.y>=x&&g.y<=m&&g!==s&&g!==o&&tr(a,h,c,u,l,f,g.x,g.y)&&ge(g.prev,g,g.next)>=0))return!1;g=g.nextZ}for(;S&&S.z>=p;){if(S.x>=d&&S.x<=_&&S.y>=x&&S.y<=m&&S!==s&&S!==o&&tr(a,h,c,u,l,f,S.x,S.y)&&ge(S.prev,S,S.next)>=0)return!1;S=S.prevZ}for(;g&&g.z<=b;){if(g.x>=d&&g.x<=_&&g.y>=x&&g.y<=m&&g!==s&&g!==o&&tr(a,h,c,u,l,f,g.x,g.y)&&ge(g.prev,g,g.next)>=0)return!1;g=g.nextZ}return!0}function p1(i,t){let e=i;do{let n=e.prev,s=e.next.next;!As(n,s)&&Ih(n,e,e.next,s)&&Tr(n,s)&&Tr(s,n)&&(t.push(n.i,e.i,s.i),wr(e),wr(e.next),e=i=s),e=e.next}while(e!==i);return Oi(e)}function m1(i,t,e,n,s,r){let o=i;do{let a=o.next.next;for(;a!==o.prev;){if(o.i!==a.i&&T1(o,a)){let c=Ph(o,a);o=Oi(o,o.next),c=Oi(c,c.next),br(o,t,e,n,s,r,0),br(c,t,e,n,s,r,0);return}a=a.next}o=o.next}while(o!==i)}function g1(i,t,e,n){let s=[];for(let r=0,o=t.length;r<o;r++){let a=t[r]*n,c=r<o-1?t[r+1]*n:i.length,l=Ch(i,a,c,n,!1);l===l.next&&(l.steiner=!0),s.push(b1(l))}s.sort(_1);for(let r=0;r<s.length;r++)e=x1(s[r],e);return e}function _1(i,t){let e=i.x-t.x;if(e===0&&(e=i.y-t.y,e===0)){let n=(i.next.y-i.y)/(i.next.x-i.x),s=(t.next.y-t.y)/(t.next.x-t.x);e=n-s}return e}function x1(i,t){let e=y1(i,t);if(!e)return t;let n=Ph(e,i);return Oi(n,n.next),Oi(e,e.next)}function y1(i,t){let e=t,n=i.x,s=i.y,r=-1/0,o;if(As(i,e))return e;do{if(As(i,e.next))return e.next;if(s<=e.y&&s>=e.next.y&&e.next.y!==e.y){let u=e.x+(s-e.y)*(e.next.x-e.x)/(e.next.y-e.y);if(u<=n&&u>r&&(r=u,o=e.x<e.next.x?e:e.next,u===n))return o}e=e.next}while(e!==t);if(!o)return null;let a=o,c=o.x,l=o.y,h=1/0;e=o;do{if(n>=e.x&&e.x>=c&&n!==e.x&&Rh(s<l?n:r,s,c,l,s<l?r:n,s,e.x,e.y)){let u=Math.abs(s-e.y)/(n-e.x);Tr(e,i)&&(u<h||u===h&&(e.x>o.x||e.x===o.x&&v1(o,e)))&&(o=e,h=u)}e=e.next}while(e!==a);return o}function v1(i,t){return ge(i.prev,i,t.prev)<0&&ge(t.next,i,i.next)<0}function M1(i,t,e,n){let s=i;do s.z===0&&(s.z=$0(s.x,s.y,t,e,n)),s.prevZ=s.prev,s.nextZ=s.next,s=s.next;while(s!==i);s.prevZ.nextZ=null,s.prevZ=null,S1(s)}function S1(i){let t,e=1;do{let n=i,s;i=null;let r=null;for(t=0;n;){t++;let o=n,a=0;for(let l=0;l<e&&(a++,o=o.nextZ,!!o);l++);let c=e;for(;a>0||c>0&&o;)a!==0&&(c===0||!o||n.z<=o.z)?(s=n,n=n.nextZ,a--):(s=o,o=o.nextZ,c--),r?r.nextZ=s:i=s,s.prevZ=r,r=s;n=o}r.nextZ=null,e*=2}while(t>1);return i}function $0(i,t,e,n,s){return i=(i-e)*s|0,t=(t-n)*s|0,i=(i|i<<8)&16711935,i=(i|i<<4)&252645135,i=(i|i<<2)&858993459,i=(i|i<<1)&1431655765,t=(t|t<<8)&16711935,t=(t|t<<4)&252645135,t=(t|t<<2)&858993459,t=(t|t<<1)&1431655765,i|t<<1}function b1(i){let t=i,e=i;do(t.x<e.x||t.x===e.x&&t.y<e.y)&&(e=t),t=t.next;while(t!==i);return e}function Rh(i,t,e,n,s,r,o,a){return(s-o)*(t-a)>=(i-o)*(r-a)&&(i-o)*(n-a)>=(e-o)*(t-a)&&(e-o)*(r-a)>=(s-o)*(n-a)}function tr(i,t,e,n,s,r,o,a){return!(i===o&&t===a)&&Rh(i,t,e,n,s,r,o,a)}function T1(i,t){return i.next.i!==t.i&&i.prev.i!==t.i&&!w1(i,t)&&(Tr(i,t)&&Tr(t,i)&&E1(i,t)&&(ge(i.prev,i,t.prev)||ge(i,t.prev,t))||As(i,t)&&ge(i.prev,i,i.next)>0&&ge(t.prev,t,t.next)>0)}function ge(i,t,e){return(t.y-i.y)*(e.x-t.x)-(t.x-i.x)*(e.y-t.y)}function As(i,t){return i.x===t.x&&i.y===t.y}function Ih(i,t,e,n){let s=So(ge(i,t,e)),r=So(ge(i,t,n)),o=So(ge(e,n,i)),a=So(ge(e,n,t));return!!(s!==r&&o!==a||s===0&&Mo(i,e,t)||r===0&&Mo(i,n,t)||o===0&&Mo(e,i,n)||a===0&&Mo(e,t,n))}function Mo(i,t,e){return t.x<=Math.max(i.x,e.x)&&t.x>=Math.min(i.x,e.x)&&t.y<=Math.max(i.y,e.y)&&t.y>=Math.min(i.y,e.y)}function So(i){return i>0?1:i<0?-1:0}function w1(i,t){let e=i;do{if(e.i!==i.i&&e.next.i!==i.i&&e.i!==t.i&&e.next.i!==t.i&&Ih(e,e.next,i,t))return!0;e=e.next}while(e!==i);return!1}function Tr(i,t){return ge(i.prev,i,i.next)<0?ge(i,t,i.next)>=0&&ge(i,i.prev,t)>=0:ge(i,t,i.prev)<0||ge(i,i.next,t)<0}function E1(i,t){let e=i,n=!1,s=(i.x+t.x)/2,r=(i.y+t.y)/2;do e.y>r!=e.next.y>r&&e.next.y!==e.y&&s<(e.next.x-e.x)*(r-e.y)/(e.next.y-e.y)+e.x&&(n=!n),e=e.next;while(e!==i);return n}function Ph(i,t){let e=K0(i.i,i.x,i.y),n=K0(t.i,t.x,t.y),s=i.next,r=t.prev;return i.next=t,t.prev=i,e.next=s,s.prev=e,n.next=e,e.prev=n,r.next=n,n.prev=r,n}function Rl(i,t,e,n){let s=K0(i,t,e);return n?(s.next=n.next,s.prev=n,n.next.prev=s,n.next=s):(s.prev=s,s.next=s),s}function wr(i){i.next.prev=i.prev,i.prev.next=i.next,i.prevZ&&(i.prevZ.nextZ=i.nextZ),i.nextZ&&(i.nextZ.prevZ=i.prevZ)}function K0(i,t,e){return{i,x:t,y:e,prev:null,next:null,z:0,prevZ:null,nextZ:null,steiner:!1}}function A1(i,t,e,n){let s=0;for(let r=t,o=e-n;r<e;r+=n)s+=(i[o]-i[r])*(i[r+1]+i[o+1]),o=r;return s}var Q0=class{static triangulate(t,e,n=2){return u1(t,e,n)}},In=class i{static area(t){let e=t.length,n=0;for(let s=e-1,r=0;r<e;s=r++)n+=t[s].x*t[r].y-t[r].x*t[s].y;return n*.5}static isClockWise(t){return i.area(t)<0}static triangulateShape(t,e){let n=[],s=[],r=[];Il(t),Pl(n,t);let o=t.length;e.forEach(Il);for(let c=0;c<e.length;c++)s.push(o),o+=e[c].length,Pl(n,e[c]);let a=Q0.triangulate(n,s);for(let c=0;c<a.length;c+=3)r.push(a.slice(c,c+3));return r}};function Il(i){let t=i.length;t>2&&i[t-1].equals(i[0])&&i.pop()}function Pl(i,t){for(let e=0;e<t.length;e++)i.push(t[e].x),i.push(t[e].y)}var Bi=class i extends _e{constructor(t=new Dn([new it(.5,.5),new it(-.5,.5),new it(-.5,-.5),new it(.5,-.5)]),e={}){super(),this.type="ExtrudeGeometry",this.parameters={shapes:t,options:e},t=Array.isArray(t)?t:[t];let n=this,s=[],r=[];for(let a=0,c=t.length;a<c;a++){let l=t[a];o(l)}this.setAttribute("position",new Zt(s,3)),this.setAttribute("uv",new Zt(r,2)),this.computeVertexNormals();function o(a){let c=[],l=e.curveSegments!==void 0?e.curveSegments:12,h=e.steps!==void 0?e.steps:1,u=e.depth!==void 0?e.depth:1,f=e.bevelEnabled!==void 0?e.bevelEnabled:!0,d=e.bevelThickness!==void 0?e.bevelThickness:.2,x=e.bevelSize!==void 0?e.bevelSize:d-.1,_=e.bevelOffset!==void 0?e.bevelOffset:0,m=e.bevelSegments!==void 0?e.bevelSegments:3,p=e.extrudePath,b=e.UVGenerator!==void 0?e.UVGenerator:C1,S,g=!1,T,E,C,L;p&&(S=p.getSpacedPoints(h),g=!0,f=!1,T=p.computeFrenetFrames(h,!1),E=new I,C=new I,L=new I),f||(m=0,d=0,x=0,_=0);let y=a.extractPoints(l),v=y.shape,R=y.holes;if(!In.isClockWise(v)){v=v.reverse();for(let et=0,K=R.length;et<K;et++){let J=R[et];In.isClockWise(J)&&(R[et]=J.reverse())}}function U(et){let J=10000000000000001e-36,Z=et[0];for(let dt=1;dt<=et.length;dt++){let st=dt%et.length,Q=et[st],Dt=Q.x-Z.x,kt=Q.y-Z.y,A=Dt*Dt+kt*kt,M=Math.max(Math.abs(Q.x),Math.abs(Q.y),Math.abs(Z.x),Math.abs(Z.y)),z=J*M*M;if(A<=z){et.splice(st,1),dt--;continue}Z=Q}}U(v),R.forEach(U);let B=R.length,V=v;for(let et=0;et<B;et++){let K=R[et];v=v.concat(K)}function k(et,K,J){return K||console.error("THREE.ExtrudeGeometry: vec does not exist"),et.clone().addScaledVector(K,J)}let $=v.length;function W(et,K,J){let Z,dt,st,Q=et.x-K.x,Dt=et.y-K.y,kt=J.x-et.x,A=J.y-et.y,M=Q*Q+Dt*Dt,z=Q*A-Dt*kt;if(Math.abs(z)>Number.EPSILON){let X=Math.sqrt(M),nt=Math.sqrt(kt*kt+A*A),Y=K.x-Dt/X,Rt=K.y+Q/X,ft=J.x-A/nt,Et=J.y+kt/nt,At=((ft-Y)*A-(Et-Rt)*kt)/(Q*A-Dt*kt);Z=Y+Q*At-et.x,dt=Rt+Dt*At-et.y;let ot=Z*Z+dt*dt;if(ot<=2)return new it(Z,dt);st=Math.sqrt(ot/2)}else{let X=!1;Q>Number.EPSILON?kt>Number.EPSILON&&(X=!0):Q<-Number.EPSILON?kt<-Number.EPSILON&&(X=!0):Math.sign(Dt)===Math.sign(A)&&(X=!0),X?(Z=-Dt,dt=Q,st=Math.sqrt(M)):(Z=Q,dt=Dt,st=Math.sqrt(M/2))}return new it(Z/st,dt/st)}let ct=[];for(let et=0,K=V.length,J=K-1,Z=et+1;et<K;et++,J++,Z++)J===K&&(J=0),Z===K&&(Z=0),ct[et]=W(V[et],V[J],V[Z]);let gt=[],Mt,rt=ct.concat();for(let et=0,K=B;et<K;et++){let J=R[et];Mt=[];for(let Z=0,dt=J.length,st=dt-1,Q=Z+1;Z<dt;Z++,st++,Q++)st===dt&&(st=0),Q===dt&&(Q=0),Mt[Z]=W(J[Z],J[st],J[Q]);gt.push(Mt),rt=rt.concat(Mt)}let ut;if(m===0)ut=In.triangulateShape(V,R);else{let et=[],K=[];for(let J=0;J<m;J++){let Z=J/m,dt=d*Math.cos(Z*Math.PI/2),st=x*Math.sin(Z*Math.PI/2)+_;for(let Q=0,Dt=V.length;Q<Dt;Q++){let kt=k(V[Q],ct[Q],st);Pt(kt.x,kt.y,-dt),Z===0&&et.push(kt)}for(let Q=0,Dt=B;Q<Dt;Q++){let kt=R[Q];Mt=gt[Q];let A=[];for(let M=0,z=kt.length;M<z;M++){let X=k(kt[M],Mt[M],st);Pt(X.x,X.y,-dt),Z===0&&A.push(X)}Z===0&&K.push(A)}}ut=In.triangulateShape(et,K)}let Vt=ut.length,It=x+_;for(let et=0;et<$;et++){let K=f?k(v[et],rt[et],It):v[et];g?(C.copy(T.normals[0]).multiplyScalar(K.x),E.copy(T.binormals[0]).multiplyScalar(K.y),L.copy(S[0]).add(C).add(E),Pt(L.x,L.y,L.z)):Pt(K.x,K.y,0)}for(let et=1;et<=h;et++)for(let K=0;K<$;K++){let J=f?k(v[K],rt[K],It):v[K];g?(C.copy(T.normals[et]).multiplyScalar(J.x),E.copy(T.binormals[et]).multiplyScalar(J.y),L.copy(S[et]).add(C).add(E),Pt(L.x,L.y,L.z)):Pt(J.x,J.y,u/h*et)}for(let et=m-1;et>=0;et--){let K=et/m,J=d*Math.cos(K*Math.PI/2),Z=x*Math.sin(K*Math.PI/2)+_;for(let dt=0,st=V.length;dt<st;dt++){let Q=k(V[dt],ct[dt],Z);Pt(Q.x,Q.y,u+J)}for(let dt=0,st=R.length;dt<st;dt++){let Q=R[dt];Mt=gt[dt];for(let Dt=0,kt=Q.length;Dt<kt;Dt++){let A=k(Q[Dt],Mt[Dt],Z);g?Pt(A.x,A.y+S[h-1].y,S[h-1].x+J):Pt(A.x,A.y,u+J)}}}q(),tt();function q(){let et=s.length/3;if(f){let K=0,J=$*K;for(let Z=0;Z<Vt;Z++){let dt=ut[Z];bt(dt[2]+J,dt[1]+J,dt[0]+J)}K=h+m*2,J=$*K;for(let Z=0;Z<Vt;Z++){let dt=ut[Z];bt(dt[0]+J,dt[1]+J,dt[2]+J)}}else{for(let K=0;K<Vt;K++){let J=ut[K];bt(J[2],J[1],J[0])}for(let K=0;K<Vt;K++){let J=ut[K];bt(J[0]+$*h,J[1]+$*h,J[2]+$*h)}}n.addGroup(et,s.length/3-et,0)}function tt(){let et=s.length/3,K=0;mt(V,K),K+=V.length;for(let J=0,Z=R.length;J<Z;J++){let dt=R[J];mt(dt,K),K+=dt.length}n.addGroup(et,s.length/3-et,1)}function mt(et,K){let J=et.length;for(;--J>=0;){let Z=J,dt=J-1;dt<0&&(dt=et.length-1);for(let st=0,Q=h+m*2;st<Q;st++){let Dt=$*st,kt=$*(st+1),A=K+Z+Dt,M=K+dt+Dt,z=K+dt+kt,X=K+Z+kt;Wt(A,M,z,X)}}}function Pt(et,K,J){c.push(et),c.push(K),c.push(J)}function bt(et,K,J){ie(et),ie(K),ie(J);let Z=s.length/3,dt=b.generateTopUV(n,s,Z-3,Z-2,Z-1);P(dt[0]),P(dt[1]),P(dt[2])}function Wt(et,K,J,Z){ie(et),ie(K),ie(Z),ie(K),ie(J),ie(Z);let dt=s.length/3,st=b.generateSideWallUV(n,s,dt-6,dt-3,dt-2,dt-1);P(st[0]),P(st[1]),P(st[3]),P(st[1]),P(st[2]),P(st[3])}function ie(et){s.push(c[et*3+0]),s.push(c[et*3+1]),s.push(c[et*3+2])}function P(et){r.push(et.x),r.push(et.y)}}}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}toJSON(){let t=super.toJSON(),e=this.parameters.shapes,n=this.parameters.options;return R1(e,n,t)}static fromJSON(t,e){let n=[];for(let r=0,o=t.shapes.length;r<o;r++){let a=e[t.shapes[r]];n.push(a)}let s=t.options.extrudePath;return s!==void 0&&(t.options.extrudePath=new Vo[s.type]().fromJSON(s)),new i(n,t.options)}},C1={generateTopUV:function(i,t,e,n,s){let r=t[e*3],o=t[e*3+1],a=t[n*3],c=t[n*3+1],l=t[s*3],h=t[s*3+1];return[new it(r,o),new it(a,c),new it(l,h)]},generateSideWallUV:function(i,t,e,n,s,r){let o=t[e*3],a=t[e*3+1],c=t[e*3+2],l=t[n*3],h=t[n*3+1],u=t[n*3+2],f=t[s*3],d=t[s*3+1],x=t[s*3+2],_=t[r*3],m=t[r*3+1],p=t[r*3+2];return Math.abs(a-h)<Math.abs(o-l)?[new it(o,1-c),new it(l,1-u),new it(f,1-x),new it(_,1-p)]:[new it(a,1-c),new it(h,1-u),new it(d,1-x),new it(m,1-p)]}};function R1(i,t,e){if(e.shapes=[],Array.isArray(i))for(let n=0,s=i.length;n<s;n++){let r=i[n];e.shapes.push(r.uuid)}else e.shapes.push(i.uuid);return e.options=Object.assign({},t),t.extrudePath!==void 0&&(e.options.extrudePath=t.extrudePath.toJSON()),e}var zi=class i extends _e{constructor(t=[new it(0,-.5),new it(.5,0),new it(0,.5)],e=12,n=0,s=Math.PI*2){super(),this.type="LatheGeometry",this.parameters={points:t,segments:e,phiStart:n,phiLength:s},e=Math.floor(e),s=Jt(s,0,Math.PI*2);let r=[],o=[],a=[],c=[],l=[],h=1/e,u=new I,f=new it,d=new I,x=new I,_=new I,m=0,p=0;for(let b=0;b<=t.length-1;b++)switch(b){case 0:m=t[b+1].x-t[b].x,p=t[b+1].y-t[b].y,d.x=p*1,d.y=-m,d.z=p*0,_.copy(d),d.normalize(),c.push(d.x,d.y,d.z);break;case t.length-1:c.push(_.x,_.y,_.z);break;default:m=t[b+1].x-t[b].x,p=t[b+1].y-t[b].y,d.x=p*1,d.y=-m,d.z=p*0,x.copy(d),d.x+=_.x,d.y+=_.y,d.z+=_.z,d.normalize(),c.push(d.x,d.y,d.z),_.copy(x)}for(let b=0;b<=e;b++){let S=n+b*h*s,g=Math.sin(S),T=Math.cos(S);for(let E=0;E<=t.length-1;E++){u.x=t[E].x*g,u.y=t[E].y,u.z=t[E].x*T,o.push(u.x,u.y,u.z),f.x=b/e,f.y=E/(t.length-1),a.push(f.x,f.y);let C=c[3*E+0]*g,L=c[3*E+1],y=c[3*E+0]*T;l.push(C,L,y)}}for(let b=0;b<e;b++)for(let S=0;S<t.length-1;S++){let g=S+b*t.length,T=g,E=g+t.length,C=g+t.length+1,L=g+1;r.push(T,E,L),r.push(C,L,E)}this.setIndex(r),this.setAttribute("position",new Zt(o,3)),this.setAttribute("uv",new Zt(a,2)),this.setAttribute("normal",new Zt(l,3))}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.points,t.segments,t.phiStart,t.phiLength)}};var un=class i extends _e{constructor(t=1,e=1,n=1,s=1){super(),this.type="PlaneGeometry",this.parameters={width:t,height:e,widthSegments:n,heightSegments:s};let r=t/2,o=e/2,a=Math.floor(n),c=Math.floor(s),l=a+1,h=c+1,u=t/a,f=e/c,d=[],x=[],_=[],m=[];for(let p=0;p<h;p++){let b=p*f-o;for(let S=0;S<l;S++){let g=S*u-r;x.push(g,-b,0),_.push(0,0,1),m.push(S/a),m.push(1-p/c)}}for(let p=0;p<c;p++)for(let b=0;b<a;b++){let S=b+l*p,g=b+l*(p+1),T=b+1+l*(p+1),E=b+1+l*p;d.push(S,g,E),d.push(g,T,E)}this.setIndex(d),this.setAttribute("position",new Zt(x,3)),this.setAttribute("normal",new Zt(_,3)),this.setAttribute("uv",new Zt(m,2))}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.width,t.height,t.widthSegments,t.heightSegments)}};var Er=class i extends _e{constructor(t=new Dn([new it(0,.5),new it(-.5,-.5),new it(.5,-.5)]),e=12){super(),this.type="ShapeGeometry",this.parameters={shapes:t,curveSegments:e};let n=[],s=[],r=[],o=[],a=0,c=0;if(Array.isArray(t)===!1)l(t);else for(let h=0;h<t.length;h++)l(t[h]),this.addGroup(a,c,h),a+=c,c=0;this.setIndex(n),this.setAttribute("position",new Zt(s,3)),this.setAttribute("normal",new Zt(r,3)),this.setAttribute("uv",new Zt(o,2));function l(h){let u=s.length/3,f=h.extractPoints(e),d=f.shape,x=f.holes;In.isClockWise(d)===!1&&(d=d.reverse());for(let m=0,p=x.length;m<p;m++){let b=x[m];In.isClockWise(b)===!0&&(x[m]=b.reverse())}let _=In.triangulateShape(d,x);for(let m=0,p=x.length;m<p;m++){let b=x[m];d=d.concat(b)}for(let m=0,p=d.length;m<p;m++){let b=d[m];s.push(b.x,b.y,0),r.push(0,0,1),o.push(b.x,b.y)}for(let m=0,p=_.length;m<p;m++){let b=_[m],S=b[0]+u,g=b[1]+u,T=b[2]+u;n.push(S,g,T),c+=3}}}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}toJSON(){let t=super.toJSON(),e=this.parameters.shapes;return I1(e,t)}static fromJSON(t,e){let n=[];for(let s=0,r=t.shapes.length;s<r;s++){let o=e[t.shapes[s]];n.push(o)}return new i(n,t.curveSegments)}};function I1(i,t){if(t.shapes=[],Array.isArray(i))for(let e=0,n=i.length;e<n;e++){let s=i[e];t.shapes.push(s.uuid)}else t.shapes.push(i.uuid);return t}var ki=class i extends _e{constructor(t=1,e=32,n=16,s=0,r=Math.PI*2,o=0,a=Math.PI){super(),this.type="SphereGeometry",this.parameters={radius:t,widthSegments:e,heightSegments:n,phiStart:s,phiLength:r,thetaStart:o,thetaLength:a},e=Math.max(3,Math.floor(e)),n=Math.max(2,Math.floor(n));let c=Math.min(o+a,Math.PI),l=0,h=[],u=new I,f=new I,d=[],x=[],_=[],m=[];for(let p=0;p<=n;p++){let b=[],S=p/n,g=0;p===0&&o===0?g=.5/e:p===n&&c===Math.PI&&(g=-.5/e);for(let T=0;T<=e;T++){let E=T/e;u.x=-t*Math.cos(s+E*r)*Math.sin(o+S*a),u.y=t*Math.cos(o+S*a),u.z=t*Math.sin(s+E*r)*Math.sin(o+S*a),x.push(u.x,u.y,u.z),f.copy(u).normalize(),_.push(f.x,f.y,f.z),m.push(E+g,1-S),b.push(l++)}h.push(b)}for(let p=0;p<n;p++)for(let b=0;b<e;b++){let S=h[p][b+1],g=h[p][b],T=h[p+1][b],E=h[p+1][b+1];(p!==0||o>0)&&d.push(S,g,E),(p!==n-1||c<Math.PI)&&d.push(g,T,E)}this.setIndex(d),this.setAttribute("position",new Zt(x,3)),this.setAttribute("normal",new Zt(_,3)),this.setAttribute("uv",new Zt(m,2))}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.radius,t.widthSegments,t.heightSegments,t.phiStart,t.phiLength,t.thetaStart,t.thetaLength)}};var di=class i extends _e{constructor(t=1,e=.4,n=12,s=48,r=Math.PI*2){super(),this.type="TorusGeometry",this.parameters={radius:t,tube:e,radialSegments:n,tubularSegments:s,arc:r},n=Math.floor(n),s=Math.floor(s);let o=[],a=[],c=[],l=[],h=new I,u=new I,f=new I;for(let d=0;d<=n;d++)for(let x=0;x<=s;x++){let _=x/s*r,m=d/n*Math.PI*2;u.x=(t+e*Math.cos(m))*Math.cos(_),u.y=(t+e*Math.cos(m))*Math.sin(_),u.z=e*Math.sin(m),a.push(u.x,u.y,u.z),h.x=t*Math.cos(_),h.y=t*Math.sin(_),f.subVectors(u,h).normalize(),c.push(f.x,f.y,f.z),l.push(x/s),l.push(d/n)}for(let d=1;d<=n;d++)for(let x=1;x<=s;x++){let _=(s+1)*d+x-1,m=(s+1)*(d-1)+x-1,p=(s+1)*(d-1)+x,b=(s+1)*d+x;o.push(_,m,b),o.push(m,p,b)}this.setIndex(o),this.setAttribute("position",new Zt(a,3)),this.setAttribute("normal",new Zt(c,3)),this.setAttribute("uv",new Zt(l,2))}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}static fromJSON(t){return new i(t.radius,t.tube,t.radialSegments,t.tubularSegments,t.arc)}};var Vi=class i extends _e{constructor(t=new vr(new I(-1,-1,0),new I(-1,1,0),new I(1,1,0)),e=64,n=1,s=8,r=!1){super(),this.type="TubeGeometry",this.parameters={path:t,tubularSegments:e,radius:n,radialSegments:s,closed:r};let o=t.computeFrenetFrames(e,r);this.tangents=o.tangents,this.normals=o.normals,this.binormals=o.binormals;let a=new I,c=new I,l=new it,h=new I,u=[],f=[],d=[],x=[];_(),this.setIndex(x),this.setAttribute("position",new Zt(u,3)),this.setAttribute("normal",new Zt(f,3)),this.setAttribute("uv",new Zt(d,2));function _(){for(let S=0;S<e;S++)m(S);m(r===!1?e:0),b(),p()}function m(S){h=t.getPointAt(S/e,h);let g=o.normals[S],T=o.binormals[S];for(let E=0;E<=s;E++){let C=E/s*Math.PI*2,L=Math.sin(C),y=-Math.cos(C);c.x=y*g.x+L*T.x,c.y=y*g.y+L*T.y,c.z=y*g.z+L*T.z,c.normalize(),f.push(c.x,c.y,c.z),a.x=h.x+n*c.x,a.y=h.y+n*c.y,a.z=h.z+n*c.z,u.push(a.x,a.y,a.z)}}function p(){for(let S=1;S<=e;S++)for(let g=1;g<=s;g++){let T=(s+1)*(S-1)+(g-1),E=(s+1)*S+(g-1),C=(s+1)*S+g,L=(s+1)*(S-1)+g;x.push(T,E,L),x.push(E,C,L)}}function b(){for(let S=0;S<=e;S++)for(let g=0;g<=s;g++)l.x=S/e,l.y=g/s,d.push(l.x,l.y)}}copy(t){return super.copy(t),this.parameters=Object.assign({},t.parameters),this}toJSON(){let t=super.toJSON();return t.path=this.parameters.path.toJSON(),t}static fromJSON(t){return new i(new Vo[t.path.type]().fromJSON(t.path),t.tubularSegments,t.radius,t.radialSegments,t.closed)}};var Ar=class extends vn{constructor(t){super(),this.isShadowMaterial=!0,this.type="ShadowMaterial",this.color=new Gt(0),this.transparent=!0,this.fog=!0,this.setValues(t)}copy(t){return super.copy(t),this.color.copy(t.color),this.fog=t.fog,this}};var ze=class extends vn{constructor(t){super(),this.isMeshStandardMaterial=!0,this.type="MeshStandardMaterial",this.defines={STANDARD:""},this.color=new Gt(16777215),this.roughness=1,this.metalness=0,this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.emissive=new Gt(0),this.emissiveIntensity=1,this.emissiveMap=null,this.bumpMap=null,this.bumpScale=1,this.normalMap=null,this.normalMapType=Ja,this.normalScale=new it(1,1),this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.roughnessMap=null,this.metalnessMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new Ue,this.envMapIntensity=1,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap="round",this.wireframeLinejoin="round",this.flatShading=!1,this.fog=!0,this.setValues(t)}copy(t){return super.copy(t),this.defines={STANDARD:""},this.color.copy(t.color),this.roughness=t.roughness,this.metalness=t.metalness,this.map=t.map,this.lightMap=t.lightMap,this.lightMapIntensity=t.lightMapIntensity,this.aoMap=t.aoMap,this.aoMapIntensity=t.aoMapIntensity,this.emissive.copy(t.emissive),this.emissiveMap=t.emissiveMap,this.emissiveIntensity=t.emissiveIntensity,this.bumpMap=t.bumpMap,this.bumpScale=t.bumpScale,this.normalMap=t.normalMap,this.normalMapType=t.normalMapType,this.normalScale.copy(t.normalScale),this.displacementMap=t.displacementMap,this.displacementScale=t.displacementScale,this.displacementBias=t.displacementBias,this.roughnessMap=t.roughnessMap,this.metalnessMap=t.metalnessMap,this.alphaMap=t.alphaMap,this.envMap=t.envMap,this.envMapRotation.copy(t.envMapRotation),this.envMapIntensity=t.envMapIntensity,this.wireframe=t.wireframe,this.wireframeLinewidth=t.wireframeLinewidth,this.wireframeLinecap=t.wireframeLinecap,this.wireframeLinejoin=t.wireframeLinejoin,this.flatShading=t.flatShading,this.fog=t.fog,this}};var Cr=class extends vn{constructor(t){super(),this.isMeshLambertMaterial=!0,this.type="MeshLambertMaterial",this.color=new Gt(16777215),this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.emissive=new Gt(0),this.emissiveIntensity=1,this.emissiveMap=null,this.bumpMap=null,this.bumpScale=1,this.normalMap=null,this.normalMapType=Ja,this.normalScale=new it(1,1),this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.specularMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new Ue,this.combine=ha,this.reflectivity=1,this.refractionRatio=.98,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap="round",this.wireframeLinejoin="round",this.flatShading=!1,this.fog=!0,this.setValues(t)}copy(t){return super.copy(t),this.color.copy(t.color),this.map=t.map,this.lightMap=t.lightMap,this.lightMapIntensity=t.lightMapIntensity,this.aoMap=t.aoMap,this.aoMapIntensity=t.aoMapIntensity,this.emissive.copy(t.emissive),this.emissiveMap=t.emissiveMap,this.emissiveIntensity=t.emissiveIntensity,this.bumpMap=t.bumpMap,this.bumpScale=t.bumpScale,this.normalMap=t.normalMap,this.normalMapType=t.normalMapType,this.normalScale.copy(t.normalScale),this.displacementMap=t.displacementMap,this.displacementScale=t.displacementScale,this.displacementBias=t.displacementBias,this.specularMap=t.specularMap,this.alphaMap=t.alphaMap,this.envMap=t.envMap,this.envMapRotation.copy(t.envMapRotation),this.combine=t.combine,this.reflectivity=t.reflectivity,this.refractionRatio=t.refractionRatio,this.wireframe=t.wireframe,this.wireframeLinewidth=t.wireframeLinewidth,this.wireframeLinecap=t.wireframeLinecap,this.wireframeLinejoin=t.wireframeLinejoin,this.flatShading=t.flatShading,this.fog=t.fog,this}},Go=class extends vn{constructor(t){super(),this.isMeshDepthMaterial=!0,this.type="MeshDepthMaterial",this.depthPacking=dh,this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.wireframe=!1,this.wireframeLinewidth=1,this.setValues(t)}copy(t){return super.copy(t),this.depthPacking=t.depthPacking,this.map=t.map,this.alphaMap=t.alphaMap,this.displacementMap=t.displacementMap,this.displacementScale=t.displacementScale,this.displacementBias=t.displacementBias,this.wireframe=t.wireframe,this.wireframeLinewidth=t.wireframeLinewidth,this}},Wo=class extends vn{constructor(t){super(),this.isMeshDistanceMaterial=!0,this.type="MeshDistanceMaterial",this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.setValues(t)}copy(t){return super.copy(t),this.map=t.map,this.alphaMap=t.alphaMap,this.displacementMap=t.displacementMap,this.displacementScale=t.displacementScale,this.displacementBias=t.displacementBias,this}};function bo(i,t){return!i||i.constructor===t?i:typeof t.BYTES_PER_ELEMENT=="number"?new t(i):Array.prototype.slice.call(i)}function P1(i){return ArrayBuffer.isView(i)&&!(i instanceof DataView)}var Hi=class{constructor(t,e,n,s){this.parameterPositions=t,this._cachedIndex=0,this.resultBuffer=s!==void 0?s:new e.constructor(n),this.sampleValues=e,this.valueSize=n,this.settings=null,this.DefaultSettings_={}}evaluate(t){let e=this.parameterPositions,n=this._cachedIndex,s=e[n],r=e[n-1];n:{t:{let o;e:{i:if(!(t<s)){for(let a=n+2;;){if(s===void 0){if(t<r)break i;return n=e.length,this._cachedIndex=n,this.copySampleValue_(n-1)}if(n===a)break;if(r=s,s=e[++n],t<s)break t}o=e.length;break e}if(!(t>=r)){let a=e[1];t<a&&(n=2,r=a);for(let c=n-2;;){if(r===void 0)return this._cachedIndex=0,this.copySampleValue_(0);if(n===c)break;if(s=r,r=e[--n-1],t>=r)break t}o=n,n=0;break e}break n}for(;n<o;){let a=n+o>>>1;t<e[a]?o=a:n=a+1}if(s=e[n],r=e[n-1],r===void 0)return this._cachedIndex=0,this.copySampleValue_(0);if(s===void 0)return n=e.length,this._cachedIndex=n,this.copySampleValue_(n-1)}this._cachedIndex=n,this.intervalChanged_(n,r,s)}return this.interpolate_(n,r,t,s)}getSettings_(){return this.settings||this.DefaultSettings_}copySampleValue_(t){let e=this.resultBuffer,n=this.sampleValues,s=this.valueSize,r=t*s;for(let o=0;o!==s;++o)e[o]=n[r+o];return e}interpolate_(){throw new Error("call to abstract method")}intervalChanged_(){}},Xo=class extends Hi{constructor(t,e,n,s){super(t,e,n,s),this._weightPrev=-0,this._offsetPrev=-0,this._weightNext=-0,this._offsetNext=-0,this.DefaultSettings_={endingStart:q0,endingEnd:q0}}intervalChanged_(t,e,n){let s=this.parameterPositions,r=t-2,o=t+1,a=s[r],c=s[o];if(a===void 0)switch(this.getSettings_().endingStart){case Y0:r=t,a=2*e-n;break;case Z0:r=s.length-2,a=e+s[r]-s[r+1];break;default:r=t,a=n}if(c===void 0)switch(this.getSettings_().endingEnd){case Y0:o=t,c=2*n-e;break;case Z0:o=1,c=n+s[1]-s[0];break;default:o=t-1,c=e}let l=(n-e)*.5,h=this.valueSize;this._weightPrev=l/(e-a),this._weightNext=l/(c-n),this._offsetPrev=r*h,this._offsetNext=o*h}interpolate_(t,e,n,s){let r=this.resultBuffer,o=this.sampleValues,a=this.valueSize,c=t*a,l=c-a,h=this._offsetPrev,u=this._offsetNext,f=this._weightPrev,d=this._weightNext,x=(n-e)/(s-e),_=x*x,m=_*x,p=-f*m+2*f*_-f*x,b=(1+f)*m+(-1.5-2*f)*_+(-.5+f)*x+1,S=(-1-d)*m+(1.5+d)*_+.5*x,g=d*m-d*_;for(let T=0;T!==a;++T)r[T]=p*o[h+T]+b*o[l+T]+S*o[c+T]+g*o[u+T];return r}},qo=class extends Hi{constructor(t,e,n,s){super(t,e,n,s)}interpolate_(t,e,n,s){let r=this.resultBuffer,o=this.sampleValues,a=this.valueSize,c=t*a,l=c-a,h=(n-e)/(s-e),u=1-h;for(let f=0;f!==a;++f)r[f]=o[l+f]*u+o[c+f]*h;return r}},Yo=class extends Hi{constructor(t,e,n,s){super(t,e,n,s)}interpolate_(t){return this.copySampleValue_(t-1)}},en=class{constructor(t,e,n,s){if(t===void 0)throw new Error("THREE.KeyframeTrack: track name is undefined");if(e===void 0||e.length===0)throw new Error("THREE.KeyframeTrack: no keyframes in track named "+t);this.name=t,this.times=bo(e,this.TimeBufferType),this.values=bo(n,this.ValueBufferType),this.setInterpolation(s||this.DefaultInterpolation)}static toJSON(t){let e=t.constructor,n;if(e.toJSON!==this.toJSON)n=e.toJSON(t);else{n={name:t.name,times:bo(t.times,Array),values:bo(t.values,Array)};let s=t.getInterpolation();s!==t.DefaultInterpolation&&(n.interpolation=s)}return n.type=t.ValueTypeName,n}InterpolantFactoryMethodDiscrete(t){return new Yo(this.times,this.values,this.getValueSize(),t)}InterpolantFactoryMethodLinear(t){return new qo(this.times,this.values,this.getValueSize(),t)}InterpolantFactoryMethodSmooth(t){return new Xo(this.times,this.values,this.getValueSize(),t)}setInterpolation(t){let e;switch(t){case ir:e=this.InterpolantFactoryMethodDiscrete;break;case Ro:e=this.InterpolantFactoryMethodLinear;break;case To:e=this.InterpolantFactoryMethodSmooth;break}if(e===void 0){let n="unsupported interpolation for "+this.ValueTypeName+" keyframe track named "+this.name;if(this.createInterpolant===void 0)if(t!==this.DefaultInterpolation)this.setInterpolation(this.DefaultInterpolation);else throw new Error(n);return console.warn("THREE.KeyframeTrack:",n),this}return this.createInterpolant=e,this}getInterpolation(){switch(this.createInterpolant){case this.InterpolantFactoryMethodDiscrete:return ir;case this.InterpolantFactoryMethodLinear:return Ro;case this.InterpolantFactoryMethodSmooth:return To}}getValueSize(){return this.values.length/this.times.length}shift(t){if(t!==0){let e=this.times;for(let n=0,s=e.length;n!==s;++n)e[n]+=t}return this}scale(t){if(t!==1){let e=this.times;for(let n=0,s=e.length;n!==s;++n)e[n]*=t}return this}trim(t,e){let n=this.times,s=n.length,r=0,o=s-1;for(;r!==s&&n[r]<t;)++r;for(;o!==-1&&n[o]>e;)--o;if(++o,r!==0||o!==s){r>=o&&(o=Math.max(o,1),r=o-1);let a=this.getValueSize();this.times=n.slice(r,o),this.values=this.values.slice(r*a,o*a)}return this}validate(){let t=!0,e=this.getValueSize();e-Math.floor(e)!==0&&(console.error("THREE.KeyframeTrack: Invalid value size in track.",this),t=!1);let n=this.times,s=this.values,r=n.length;r===0&&(console.error("THREE.KeyframeTrack: Track is empty.",this),t=!1);let o=null;for(let a=0;a!==r;a++){let c=n[a];if(typeof c=="number"&&isNaN(c)){console.error("THREE.KeyframeTrack: Time is not a valid number.",this,a,c),t=!1;break}if(o!==null&&o>c){console.error("THREE.KeyframeTrack: Out of order keys.",this,a,c,o),t=!1;break}o=c}if(s!==void 0&&P1(s))for(let a=0,c=s.length;a!==c;++a){let l=s[a];if(isNaN(l)){console.error("THREE.KeyframeTrack: Value is not a valid number.",this,a,l),t=!1;break}}return t}optimize(){let t=this.times.slice(),e=this.values.slice(),n=this.getValueSize(),s=this.getInterpolation()===To,r=t.length-1,o=1;for(let a=1;a<r;++a){let c=!1,l=t[a],h=t[a+1];if(l!==h&&(a!==1||l!==t[0]))if(s)c=!0;else{let u=a*n,f=u-n,d=u+n;for(let x=0;x!==n;++x){let _=e[u+x];if(_!==e[f+x]||_!==e[d+x]){c=!0;break}}}if(c){if(a!==o){t[o]=t[a];let u=a*n,f=o*n;for(let d=0;d!==n;++d)e[f+d]=e[u+d]}++o}}if(r>0){t[o]=t[r];for(let a=r*n,c=o*n,l=0;l!==n;++l)e[c+l]=e[a+l];++o}return o!==t.length?(this.times=t.slice(0,o),this.values=e.slice(0,o*n)):(this.times=t,this.values=e),this}clone(){let t=this.times.slice(),e=this.values.slice(),n=this.constructor,s=new n(this.name,t,e);return s.createInterpolant=this.createInterpolant,s}};en.prototype.ValueTypeName="";en.prototype.TimeBufferType=Float32Array;en.prototype.ValueBufferType=Float32Array;en.prototype.DefaultInterpolation=Ro;var pi=class extends en{constructor(t,e,n){super(t,e,n)}};pi.prototype.ValueTypeName="bool";pi.prototype.ValueBufferType=Array;pi.prototype.DefaultInterpolation=ir;pi.prototype.InterpolantFactoryMethodLinear=void 0;pi.prototype.InterpolantFactoryMethodSmooth=void 0;var Zo=class extends en{constructor(t,e,n,s){super(t,e,n,s)}};Zo.prototype.ValueTypeName="color";var Jo=class extends en{constructor(t,e,n,s){super(t,e,n,s)}};Jo.prototype.ValueTypeName="number";var $o=class extends Hi{constructor(t,e,n,s){super(t,e,n,s)}interpolate_(t,e,n,s){let r=this.resultBuffer,o=this.sampleValues,a=this.valueSize,c=(n-e)/(s-e),l=t*a;for(let h=l+a;l!==h;l+=4)Te.slerpFlat(r,0,o,l-a,o,l,c);return r}},Rr=class extends en{constructor(t,e,n,s){super(t,e,n,s)}InterpolantFactoryMethodLinear(t){return new $o(this.times,this.values,this.getValueSize(),t)}};Rr.prototype.ValueTypeName="quaternion";Rr.prototype.InterpolantFactoryMethodSmooth=void 0;var mi=class extends en{constructor(t,e,n){super(t,e,n)}};mi.prototype.ValueTypeName="string";mi.prototype.ValueBufferType=Array;mi.prototype.DefaultInterpolation=ir;mi.prototype.InterpolantFactoryMethodLinear=void 0;mi.prototype.InterpolantFactoryMethodSmooth=void 0;var Ko=class extends en{constructor(t,e,n,s){super(t,e,n,s)}};Ko.prototype.ValueTypeName="vector";var Qo=class{constructor(t,e,n){let s=this,r=!1,o=0,a=0,c,l=[];this.onStart=void 0,this.onLoad=t,this.onProgress=e,this.onError=n,this.abortController=new AbortController,this.itemStart=function(h){a++,r===!1&&s.onStart!==void 0&&s.onStart(h,o,a),r=!0},this.itemEnd=function(h){o++,s.onProgress!==void 0&&s.onProgress(h,o,a),o===a&&(r=!1,s.onLoad!==void 0&&s.onLoad())},this.itemError=function(h){s.onError!==void 0&&s.onError(h)},this.resolveURL=function(h){return c?c(h):h},this.setURLModifier=function(h){return c=h,this},this.addHandler=function(h,u){return l.push(h,u),this},this.removeHandler=function(h){let u=l.indexOf(h);return u!==-1&&l.splice(u,2),this},this.getHandler=function(h){for(let u=0,f=l.length;u<f;u+=2){let d=l[u],x=l[u+1];if(d.global&&(d.lastIndex=0),d.test(h))return x}return null},this.abort=function(){return this.abortController.abort(),this.abortController=new AbortController,this}}},Lh=new Qo,jo=class{constructor(t){this.manager=t!==void 0?t:Lh,this.crossOrigin="anonymous",this.withCredentials=!1,this.path="",this.resourcePath="",this.requestHeader={}}load(){}loadAsync(t,e){let n=this;return new Promise(function(s,r){n.load(t,s,e,r)})}parse(){}setCrossOrigin(t){return this.crossOrigin=t,this}setWithCredentials(t){return this.withCredentials=t,this}setPath(t){return this.path=t,this}setResourcePath(t){return this.resourcePath=t,this}setRequestHeader(t){return this.requestHeader=t,this}abort(){return this}};jo.DEFAULT_MATERIAL_NAME="__DEFAULT";var Cs=class extends we{constructor(t,e=1){super(),this.isLight=!0,this.type="Light",this.color=new Gt(t),this.intensity=e}dispose(){}copy(t,e){return super.copy(t,e),this.color.copy(t.color),this.intensity=t.intensity,this}toJSON(t){let e=super.toJSON(t);return e.object.color=this.color.getHex(),e.object.intensity=this.intensity,this.groundColor!==void 0&&(e.object.groundColor=this.groundColor.getHex()),this.distance!==void 0&&(e.object.distance=this.distance),this.angle!==void 0&&(e.object.angle=this.angle),this.decay!==void 0&&(e.object.decay=this.decay),this.penumbra!==void 0&&(e.object.penumbra=this.penumbra),this.shadow!==void 0&&(e.object.shadow=this.shadow.toJSON()),this.target!==void 0&&(e.object.target=this.target.uuid),e}},Ir=class extends Cs{constructor(t,e,n){super(t,n),this.isHemisphereLight=!0,this.type="HemisphereLight",this.position.copy(we.DEFAULT_UP),this.updateMatrix(),this.groundColor=new Gt(e)}copy(t,e){return super.copy(t,e),this.groundColor.copy(t.groundColor),this}},W0=new $t,Ll=new I,Dl=new I,ta=class{constructor(t){this.camera=t,this.intensity=1,this.bias=0,this.normalBias=0,this.radius=1,this.blurSamples=8,this.mapSize=new it(512,512),this.mapType=bn,this.map=null,this.mapPass=null,this.matrix=new $t,this.autoUpdate=!0,this.needsUpdate=!1,this._frustum=new ws,this._frameExtents=new it(1,1),this._viewportCount=1,this._viewports=[new re(0,0,1,1)]}getViewportCount(){return this._viewportCount}getFrustum(){return this._frustum}updateMatrices(t){let e=this.camera,n=this.matrix;Ll.setFromMatrixPosition(t.matrixWorld),e.position.copy(Ll),Dl.setFromMatrixPosition(t.target.matrixWorld),e.lookAt(Dl),e.updateMatrixWorld(),W0.multiplyMatrices(e.projectionMatrix,e.matrixWorldInverse),this._frustum.setFromProjectionMatrix(W0,e.coordinateSystem,e.reversedDepth),e.reversedDepth?n.set(.5,0,0,.5,0,.5,0,.5,0,0,1,0,0,0,0,1):n.set(.5,0,0,.5,0,.5,0,.5,0,0,.5,.5,0,0,0,1),n.multiply(W0)}getViewport(t){return this._viewports[t]}getFrameExtents(){return this._frameExtents}dispose(){this.map&&this.map.dispose(),this.mapPass&&this.mapPass.dispose()}copy(t){return this.camera=t.camera.clone(),this.intensity=t.intensity,this.bias=t.bias,this.radius=t.radius,this.autoUpdate=t.autoUpdate,this.needsUpdate=t.needsUpdate,this.normalBias=t.normalBias,this.blurSamples=t.blurSamples,this.mapSize.copy(t.mapSize),this}clone(){return new this.constructor().copy(this)}toJSON(){let t={};return this.intensity!==1&&(t.intensity=this.intensity),this.bias!==0&&(t.bias=this.bias),this.normalBias!==0&&(t.normalBias=this.normalBias),this.radius!==1&&(t.radius=this.radius),(this.mapSize.x!==512||this.mapSize.y!==512)&&(t.mapSize=this.mapSize.toArray()),t.camera=this.camera.toJSON(!1).object,delete t.camera.matrix,t}};var Ul=new $t,js=new I,X0=new I,j0=class extends ta{constructor(){super(new Le(90,1,.5,500)),this.isPointLightShadow=!0,this._frameExtents=new it(4,2),this._viewportCount=6,this._viewports=[new re(2,1,1,1),new re(0,1,1,1),new re(3,1,1,1),new re(1,1,1,1),new re(3,0,1,1),new re(1,0,1,1)],this._cubeDirections=[new I(1,0,0),new I(-1,0,0),new I(0,0,1),new I(0,0,-1),new I(0,1,0),new I(0,-1,0)],this._cubeUps=[new I(0,1,0),new I(0,1,0),new I(0,1,0),new I(0,1,0),new I(0,0,1),new I(0,0,-1)]}updateMatrices(t,e=0){let n=this.camera,s=this.matrix,r=t.distance||n.far;r!==n.far&&(n.far=r,n.updateProjectionMatrix()),js.setFromMatrixPosition(t.matrixWorld),n.position.copy(js),X0.copy(n.position),X0.add(this._cubeDirections[e]),n.up.copy(this._cubeUps[e]),n.lookAt(X0),n.updateMatrixWorld(),s.makeTranslation(-js.x,-js.y,-js.z),Ul.multiplyMatrices(n.projectionMatrix,n.matrixWorldInverse),this._frustum.setFromProjectionMatrix(Ul,n.coordinateSystem,n.reversedDepth)}},gi=class extends Cs{constructor(t,e,n=0,s=2){super(t,e),this.isPointLight=!0,this.type="PointLight",this.distance=n,this.decay=s,this.shadow=new j0}get power(){return this.intensity*4*Math.PI}set power(t){this.intensity=t/(4*Math.PI)}dispose(){this.shadow.dispose()}copy(t,e){return super.copy(t,e),this.distance=t.distance,this.decay=t.decay,this.shadow=t.shadow.clone(),this}},Pr=class extends ur{constructor(t=-1,e=1,n=1,s=-1,r=.1,o=2e3){super(),this.isOrthographicCamera=!0,this.type="OrthographicCamera",this.zoom=1,this.view=null,this.left=t,this.right=e,this.top=n,this.bottom=s,this.near=r,this.far=o,this.updateProjectionMatrix()}copy(t,e){return super.copy(t,e),this.left=t.left,this.right=t.right,this.top=t.top,this.bottom=t.bottom,this.near=t.near,this.far=t.far,this.zoom=t.zoom,this.view=t.view===null?null:Object.assign({},t.view),this}setViewOffset(t,e,n,s,r,o){this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=t,this.view.fullHeight=e,this.view.offsetX=n,this.view.offsetY=s,this.view.width=r,this.view.height=o,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){let t=(this.right-this.left)/(2*this.zoom),e=(this.top-this.bottom)/(2*this.zoom),n=(this.right+this.left)/2,s=(this.top+this.bottom)/2,r=n-t,o=n+t,a=s+e,c=s-e;if(this.view!==null&&this.view.enabled){let l=(this.right-this.left)/this.view.fullWidth/this.zoom,h=(this.top-this.bottom)/this.view.fullHeight/this.zoom;r+=l*this.view.offsetX,o=r+l*this.view.width,a-=h*this.view.offsetY,c=a-h*this.view.height}this.projectionMatrix.makeOrthographic(r,o,a,c,this.near,this.far,this.coordinateSystem,this.reversedDepth),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(t){let e=super.toJSON(t);return e.object.zoom=this.zoom,e.object.left=this.left,e.object.right=this.right,e.object.top=this.top,e.object.bottom=this.bottom,e.object.near=this.near,e.object.far=this.far,this.view!==null&&(e.object.view=Object.assign({},this.view)),e}},tc=class extends ta{constructor(){super(new Pr(-5,5,5,-5,.5,500)),this.isDirectionalLightShadow=!0}},_i=class extends Cs{constructor(t,e){super(t,e),this.isDirectionalLight=!0,this.type="DirectionalLight",this.position.copy(we.DEFAULT_UP),this.updateMatrix(),this.target=new we,this.shadow=new tc}dispose(){this.shadow.dispose()}copy(t){return super.copy(t),this.target=t.target.clone(),this.shadow=t.shadow.clone(),this}};var ea=class extends Le{constructor(t=[]){super(),this.isArrayCamera=!0,this.isMultiViewCamera=!1,this.cameras=t}};var vc="\\[\\]\\.:\\/",L1=new RegExp("["+vc+"]","g"),Mc="[^"+vc+"]",D1="[^"+vc.replace("\\.","")+"]",U1=/((?:WC+[\/:])*)/.source.replace("WC",Mc),N1=/(WCOD+)?/.source.replace("WCOD",D1),F1=/(?:\.(WC+)(?:\[(.+)\])?)?/.source.replace("WC",Mc),O1=/\.(WC+)(?:\[(.+)\])?/.source.replace("WC",Mc),B1=new RegExp("^"+U1+N1+F1+O1+"$"),z1=["material","materials","bones","map"],ec=class{constructor(t,e,n){let s=n||fe.parseTrackName(e);this._targetGroup=t,this._bindings=t.subscribe_(e,s)}getValue(t,e){this.bind();let n=this._targetGroup.nCachedObjects_,s=this._bindings[n];s!==void 0&&s.getValue(t,e)}setValue(t,e){let n=this._bindings;for(let s=this._targetGroup.nCachedObjects_,r=n.length;s!==r;++s)n[s].setValue(t,e)}bind(){let t=this._bindings;for(let e=this._targetGroup.nCachedObjects_,n=t.length;e!==n;++e)t[e].bind()}unbind(){let t=this._bindings;for(let e=this._targetGroup.nCachedObjects_,n=t.length;e!==n;++e)t[e].unbind()}},fe=class i{constructor(t,e,n){this.path=e,this.parsedPath=n||i.parseTrackName(e),this.node=i.findNode(t,this.parsedPath.nodeName),this.rootNode=t,this.getValue=this._getValue_unbound,this.setValue=this._setValue_unbound}static create(t,e,n){return t&&t.isAnimationObjectGroup?new i.Composite(t,e,n):new i(t,e,n)}static sanitizeNodeName(t){return t.replace(/\s/g,"_").replace(L1,"")}static parseTrackName(t){let e=B1.exec(t);if(e===null)throw new Error("PropertyBinding: Cannot parse trackName: "+t);let n={nodeName:e[2],objectName:e[3],objectIndex:e[4],propertyName:e[5],propertyIndex:e[6]},s=n.nodeName&&n.nodeName.lastIndexOf(".");if(s!==void 0&&s!==-1){let r=n.nodeName.substring(s+1);z1.indexOf(r)!==-1&&(n.nodeName=n.nodeName.substring(0,s),n.objectName=r)}if(n.propertyName===null||n.propertyName.length===0)throw new Error("PropertyBinding: can not parse propertyName from trackName: "+t);return n}static findNode(t,e){if(e===void 0||e===""||e==="."||e===-1||e===t.name||e===t.uuid)return t;if(t.skeleton){let n=t.skeleton.getBoneByName(e);if(n!==void 0)return n}if(t.children){let n=function(r){for(let o=0;o<r.length;o++){let a=r[o];if(a.name===e||a.uuid===e)return a;let c=n(a.children);if(c)return c}return null},s=n(t.children);if(s)return s}return null}_getValue_unavailable(){}_setValue_unavailable(){}_getValue_direct(t,e){t[e]=this.targetObject[this.propertyName]}_getValue_array(t,e){let n=this.resolvedProperty;for(let s=0,r=n.length;s!==r;++s)t[e++]=n[s]}_getValue_arrayElement(t,e){t[e]=this.resolvedProperty[this.propertyIndex]}_getValue_toArray(t,e){this.resolvedProperty.toArray(t,e)}_setValue_direct(t,e){this.targetObject[this.propertyName]=t[e]}_setValue_direct_setNeedsUpdate(t,e){this.targetObject[this.propertyName]=t[e],this.targetObject.needsUpdate=!0}_setValue_direct_setMatrixWorldNeedsUpdate(t,e){this.targetObject[this.propertyName]=t[e],this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_array(t,e){let n=this.resolvedProperty;for(let s=0,r=n.length;s!==r;++s)n[s]=t[e++]}_setValue_array_setNeedsUpdate(t,e){let n=this.resolvedProperty;for(let s=0,r=n.length;s!==r;++s)n[s]=t[e++];this.targetObject.needsUpdate=!0}_setValue_array_setMatrixWorldNeedsUpdate(t,e){let n=this.resolvedProperty;for(let s=0,r=n.length;s!==r;++s)n[s]=t[e++];this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_arrayElement(t,e){this.resolvedProperty[this.propertyIndex]=t[e]}_setValue_arrayElement_setNeedsUpdate(t,e){this.resolvedProperty[this.propertyIndex]=t[e],this.targetObject.needsUpdate=!0}_setValue_arrayElement_setMatrixWorldNeedsUpdate(t,e){this.resolvedProperty[this.propertyIndex]=t[e],this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_fromArray(t,e){this.resolvedProperty.fromArray(t,e)}_setValue_fromArray_setNeedsUpdate(t,e){this.resolvedProperty.fromArray(t,e),this.targetObject.needsUpdate=!0}_setValue_fromArray_setMatrixWorldNeedsUpdate(t,e){this.resolvedProperty.fromArray(t,e),this.targetObject.matrixWorldNeedsUpdate=!0}_getValue_unbound(t,e){this.bind(),this.getValue(t,e)}_setValue_unbound(t,e){this.bind(),this.setValue(t,e)}bind(){let t=this.node,e=this.parsedPath,n=e.objectName,s=e.propertyName,r=e.propertyIndex;if(t||(t=i.findNode(this.rootNode,e.nodeName),this.node=t),this.getValue=this._getValue_unavailable,this.setValue=this._setValue_unavailable,!t){console.warn("THREE.PropertyBinding: No target node found for track: "+this.path+".");return}if(n){let l=e.objectIndex;switch(n){case"materials":if(!t.material){console.error("THREE.PropertyBinding: Can not bind to material as node does not have a material.",this);return}if(!t.material.materials){console.error("THREE.PropertyBinding: Can not bind to material.materials as node.material does not have a materials array.",this);return}t=t.material.materials;break;case"bones":if(!t.skeleton){console.error("THREE.PropertyBinding: Can not bind to bones as node does not have a skeleton.",this);return}t=t.skeleton.bones;for(let h=0;h<t.length;h++)if(t[h].name===l){l=h;break}break;case"map":if("map"in t){t=t.map;break}if(!t.material){console.error("THREE.PropertyBinding: Can not bind to material as node does not have a material.",this);return}if(!t.material.map){console.error("THREE.PropertyBinding: Can not bind to material.map as node.material does not have a map.",this);return}t=t.material.map;break;default:if(t[n]===void 0){console.error("THREE.PropertyBinding: Can not bind to objectName of node undefined.",this);return}t=t[n]}if(l!==void 0){if(t[l]===void 0){console.error("THREE.PropertyBinding: Trying to bind to objectIndex of objectName, but is undefined.",this,t);return}t=t[l]}}let o=t[s];if(o===void 0){let l=e.nodeName;console.error("THREE.PropertyBinding: Trying to update property for track: "+l+"."+s+" but it wasn't found.",t);return}let a=this.Versioning.None;this.targetObject=t,t.isMaterial===!0?a=this.Versioning.NeedsUpdate:t.isObject3D===!0&&(a=this.Versioning.MatrixWorldNeedsUpdate);let c=this.BindingType.Direct;if(r!==void 0){if(s==="morphTargetInfluences"){if(!t.geometry){console.error("THREE.PropertyBinding: Can not bind to morphTargetInfluences because node does not have a geometry.",this);return}if(!t.geometry.morphAttributes){console.error("THREE.PropertyBinding: Can not bind to morphTargetInfluences because node does not have a geometry.morphAttributes.",this);return}t.morphTargetDictionary[r]!==void 0&&(r=t.morphTargetDictionary[r])}c=this.BindingType.ArrayElement,this.resolvedProperty=o,this.propertyIndex=r}else o.fromArray!==void 0&&o.toArray!==void 0?(c=this.BindingType.HasFromToArray,this.resolvedProperty=o):Array.isArray(o)?(c=this.BindingType.EntireArray,this.resolvedProperty=o):this.propertyName=s;this.getValue=this.GetterByBindingType[c],this.setValue=this.SetterByBindingTypeAndVersioning[c][a]}unbind(){this.node=null,this.getValue=this._getValue_unbound,this.setValue=this._setValue_unbound}};fe.Composite=ec;fe.prototype.BindingType={Direct:0,EntireArray:1,ArrayElement:2,HasFromToArray:3};fe.prototype.Versioning={None:0,NeedsUpdate:1,MatrixWorldNeedsUpdate:2};fe.prototype.GetterByBindingType=[fe.prototype._getValue_direct,fe.prototype._getValue_array,fe.prototype._getValue_arrayElement,fe.prototype._getValue_toArray];fe.prototype.SetterByBindingTypeAndVersioning=[[fe.prototype._setValue_direct,fe.prototype._setValue_direct_setNeedsUpdate,fe.prototype._setValue_direct_setMatrixWorldNeedsUpdate],[fe.prototype._setValue_array,fe.prototype._setValue_array_setNeedsUpdate,fe.prototype._setValue_array_setMatrixWorldNeedsUpdate],[fe.prototype._setValue_arrayElement,fe.prototype._setValue_arrayElement_setNeedsUpdate,fe.prototype._setValue_arrayElement_setMatrixWorldNeedsUpdate],[fe.prototype._setValue_fromArray,fe.prototype._setValue_fromArray_setNeedsUpdate,fe.prototype._setValue_fromArray_setMatrixWorldNeedsUpdate]];var i4=new Float32Array(1);var Nl=new $t,Lr=class{constructor(t,e,n=0,s=1/0){this.ray=new cr(t,e),this.near=n,this.far=s,this.camera=null,this.layers=new vs,this.params={Mesh:{},Line:{threshold:1},LOD:{},Points:{threshold:1},Sprite:{}}}set(t,e){this.ray.set(t,e)}setFromCamera(t,e){e.isPerspectiveCamera?(this.ray.origin.setFromMatrixPosition(e.matrixWorld),this.ray.direction.set(t.x,t.y,.5).unproject(e).sub(this.ray.origin).normalize(),this.camera=e):e.isOrthographicCamera?(this.ray.origin.set(t.x,t.y,(e.near+e.far)/(e.near-e.far)).unproject(e),this.ray.direction.set(0,0,-1).transformDirection(e.matrixWorld),this.camera=e):console.error("THREE.Raycaster: Unsupported camera type: "+e.type)}setFromXRController(t){return Nl.identity().extractRotation(t.matrixWorld),this.ray.origin.setFromMatrixPosition(t.matrixWorld),this.ray.direction.set(0,0,-1).applyMatrix4(Nl),this}intersectObject(t,e=!0,n=[]){return nc(t,this,n,e),n.sort(Fl),n}intersectObjects(t,e=!0,n=[]){for(let s=0,r=t.length;s<r;s++)nc(t[s],this,n,e);return n.sort(Fl),n}};function Fl(i,t){return i.distance-t.distance}function nc(i,t,e,n){let s=!0;if(i.layers.test(t.layers)&&i.raycast(t,e)===!1&&(s=!1),s===!0&&n===!0){let r=i.children;for(let o=0,a=r.length;o<a;o++)nc(r[o],t,e,!0)}}function Sc(i,t,e,n){let s=k1(n);switch(e){case fc:return i*t;case _a:return i*t/s.components*s.byteLength;case xa:return i*t/s.components*s.byteLength;case pc:return i*t*2/s.components*s.byteLength;case ya:return i*t*2/s.components*s.byteLength;case dc:return i*t*3/s.components*s.byteLength;case fn:return i*t*4/s.components*s.byteLength;case va:return i*t*4/s.components*s.byteLength;case Fr:case Or:return Math.floor((i+3)/4)*Math.floor((t+3)/4)*8;case Br:case zr:return Math.floor((i+3)/4)*Math.floor((t+3)/4)*16;case Sa:case Ta:return Math.max(i,16)*Math.max(t,8)/4;case Ma:case ba:return Math.max(i,8)*Math.max(t,8)/2;case wa:case Ea:return Math.floor((i+3)/4)*Math.floor((t+3)/4)*8;case Aa:return Math.floor((i+3)/4)*Math.floor((t+3)/4)*16;case Ca:return Math.floor((i+3)/4)*Math.floor((t+3)/4)*16;case Ra:return Math.floor((i+4)/5)*Math.floor((t+3)/4)*16;case Ia:return Math.floor((i+4)/5)*Math.floor((t+4)/5)*16;case Pa:return Math.floor((i+5)/6)*Math.floor((t+4)/5)*16;case La:return Math.floor((i+5)/6)*Math.floor((t+5)/6)*16;case Da:return Math.floor((i+7)/8)*Math.floor((t+4)/5)*16;case Ua:return Math.floor((i+7)/8)*Math.floor((t+5)/6)*16;case Na:return Math.floor((i+7)/8)*Math.floor((t+7)/8)*16;case Fa:return Math.floor((i+9)/10)*Math.floor((t+4)/5)*16;case Oa:return Math.floor((i+9)/10)*Math.floor((t+5)/6)*16;case Ba:return Math.floor((i+9)/10)*Math.floor((t+7)/8)*16;case za:return Math.floor((i+9)/10)*Math.floor((t+9)/10)*16;case ka:return Math.floor((i+11)/12)*Math.floor((t+9)/10)*16;case Va:return Math.floor((i+11)/12)*Math.floor((t+11)/12)*16;case Ha:case Ga:case Wa:return Math.ceil(i/4)*Math.ceil(t/4)*16;case Xa:case qa:return Math.ceil(i/4)*Math.ceil(t/4)*8;case Ya:case Za:return Math.ceil(i/4)*Math.ceil(t/4)*16}throw new Error(`Unable to determine texture byte length for ${e} format.`)}function k1(i){switch(i){case bn:case cc:return{byteLength:1,components:1};case Rs:case lc:case Is:return{byteLength:2,components:1};case ma:case ga:return{byteLength:2,components:4};case yi:case pa:case Tn:return{byteLength:4,components:1};case hc:case uc:return{byteLength:4,components:3}}throw new Error(`Unknown texture type ${i}.`)}typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("register",{detail:{revision:"180"}}));typeof window<"u"&&(window.__THREE__?console.warn("WARNING: Multiple instances of Three.js being imported."):window.__THREE__="180");function nu(){let i=null,t=!1,e=null,n=null;function s(r,o){e(r,o),n=i.requestAnimationFrame(s)}return{start:function(){t!==!0&&e!==null&&(n=i.requestAnimationFrame(s),t=!0)},stop:function(){i.cancelAnimationFrame(n),t=!1},setAnimationLoop:function(r){e=r},setContext:function(r){i=r}}}function X1(i){let t=new WeakMap;function e(a,c){let l=a.array,h=a.usage,u=l.byteLength,f=i.createBuffer();i.bindBuffer(c,f),i.bufferData(c,l,h),a.onUploadCallback();let d;if(l instanceof Float32Array)d=i.FLOAT;else if(typeof Float16Array<"u"&&l instanceof Float16Array)d=i.HALF_FLOAT;else if(l instanceof Uint16Array)a.isFloat16BufferAttribute?d=i.HALF_FLOAT:d=i.UNSIGNED_SHORT;else if(l instanceof Int16Array)d=i.SHORT;else if(l instanceof Uint32Array)d=i.UNSIGNED_INT;else if(l instanceof Int32Array)d=i.INT;else if(l instanceof Int8Array)d=i.BYTE;else if(l instanceof Uint8Array)d=i.UNSIGNED_BYTE;else if(l instanceof Uint8ClampedArray)d=i.UNSIGNED_BYTE;else throw new Error("THREE.WebGLAttributes: Unsupported buffer data format: "+l);return{buffer:f,type:d,bytesPerElement:l.BYTES_PER_ELEMENT,version:a.version,size:u}}function n(a,c,l){let h=c.array,u=c.updateRanges;if(i.bindBuffer(l,a),u.length===0)i.bufferSubData(l,0,h);else{u.sort((d,x)=>d.start-x.start);let f=0;for(let d=1;d<u.length;d++){let x=u[f],_=u[d];_.start<=x.start+x.count+1?x.count=Math.max(x.count,_.start+_.count-x.start):(++f,u[f]=_)}u.length=f+1;for(let d=0,x=u.length;d<x;d++){let _=u[d];i.bufferSubData(l,_.start*h.BYTES_PER_ELEMENT,h,_.start,_.count)}c.clearUpdateRanges()}c.onUploadCallback()}function s(a){return a.isInterleavedBufferAttribute&&(a=a.data),t.get(a)}function r(a){a.isInterleavedBufferAttribute&&(a=a.data);let c=t.get(a);c&&(i.deleteBuffer(c.buffer),t.delete(a))}function o(a,c){if(a.isInterleavedBufferAttribute&&(a=a.data),a.isGLBufferAttribute){let h=t.get(a);(!h||h.version<a.version)&&t.set(a,{buffer:a.buffer,type:a.type,bytesPerElement:a.elementSize,version:a.version});return}let l=t.get(a);if(l===void 0)t.set(a,e(a,c));else if(l.version<a.version){if(l.size!==a.array.byteLength)throw new Error("THREE.WebGLAttributes: The size of the buffer attribute's array buffer does not match the original size. Resizing buffer attributes is not supported.");n(l.buffer,a,c),l.version=a.version}}return{get:s,remove:r,update:o}}var q1=`#ifdef USE_ALPHAHASH
	if ( diffuseColor.a < getAlphaHashThreshold( vPosition ) ) discard;
#endif`,Y1=`#ifdef USE_ALPHAHASH
	const float ALPHA_HASH_SCALE = 0.05;
	float hash2D( vec2 value ) {
		return fract( 1.0e4 * sin( 17.0 * value.x + 0.1 * value.y ) * ( 0.1 + abs( sin( 13.0 * value.y + value.x ) ) ) );
	}
	float hash3D( vec3 value ) {
		return hash2D( vec2( hash2D( value.xy ), value.z ) );
	}
	float getAlphaHashThreshold( vec3 position ) {
		float maxDeriv = max(
			length( dFdx( position.xyz ) ),
			length( dFdy( position.xyz ) )
		);
		float pixScale = 1.0 / ( ALPHA_HASH_SCALE * maxDeriv );
		vec2 pixScales = vec2(
			exp2( floor( log2( pixScale ) ) ),
			exp2( ceil( log2( pixScale ) ) )
		);
		vec2 alpha = vec2(
			hash3D( floor( pixScales.x * position.xyz ) ),
			hash3D( floor( pixScales.y * position.xyz ) )
		);
		float lerpFactor = fract( log2( pixScale ) );
		float x = ( 1.0 - lerpFactor ) * alpha.x + lerpFactor * alpha.y;
		float a = min( lerpFactor, 1.0 - lerpFactor );
		vec3 cases = vec3(
			x * x / ( 2.0 * a * ( 1.0 - a ) ),
			( x - 0.5 * a ) / ( 1.0 - a ),
			1.0 - ( ( 1.0 - x ) * ( 1.0 - x ) / ( 2.0 * a * ( 1.0 - a ) ) )
		);
		float threshold = ( x < ( 1.0 - a ) )
			? ( ( x < a ) ? cases.x : cases.y )
			: cases.z;
		return clamp( threshold , 1.0e-6, 1.0 );
	}
#endif`,Z1=`#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, vAlphaMapUv ).g;
#endif`,J1=`#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,$1=`#ifdef USE_ALPHATEST
	#ifdef ALPHA_TO_COVERAGE
	diffuseColor.a = smoothstep( alphaTest, alphaTest + fwidth( diffuseColor.a ), diffuseColor.a );
	if ( diffuseColor.a == 0.0 ) discard;
	#else
	if ( diffuseColor.a < alphaTest ) discard;
	#endif
#endif`,K1=`#ifdef USE_ALPHATEST
	uniform float alphaTest;
#endif`,Q1=`#ifdef USE_AOMAP
	float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;
	reflectedLight.indirectDiffuse *= ambientOcclusion;
	#if defined( USE_CLEARCOAT )
		clearcoatSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_SHEEN )
		sheenSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD )
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		reflectedLight.indirectSpecular *= computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness );
	#endif
#endif`,j1=`#ifdef USE_AOMAP
	uniform sampler2D aoMap;
	uniform float aoMapIntensity;
#endif`,tf=`#ifdef USE_BATCHING
	#if ! defined( GL_ANGLE_multi_draw )
	#define gl_DrawID _gl_DrawID
	uniform int _gl_DrawID;
	#endif
	uniform highp sampler2D batchingTexture;
	uniform highp usampler2D batchingIdTexture;
	mat4 getBatchingMatrix( const in float i ) {
		int size = textureSize( batchingTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( batchingTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( batchingTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( batchingTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( batchingTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
	float getIndirectIndex( const in int i ) {
		int size = textureSize( batchingIdTexture, 0 ).x;
		int x = i % size;
		int y = i / size;
		return float( texelFetch( batchingIdTexture, ivec2( x, y ), 0 ).r );
	}
#endif
#ifdef USE_BATCHING_COLOR
	uniform sampler2D batchingColorTexture;
	vec3 getBatchingColor( const in float i ) {
		int size = textureSize( batchingColorTexture, 0 ).x;
		int j = int( i );
		int x = j % size;
		int y = j / size;
		return texelFetch( batchingColorTexture, ivec2( x, y ), 0 ).rgb;
	}
#endif`,ef=`#ifdef USE_BATCHING
	mat4 batchingMatrix = getBatchingMatrix( getIndirectIndex( gl_DrawID ) );
#endif`,nf=`vec3 transformed = vec3( position );
#ifdef USE_ALPHAHASH
	vPosition = vec3( position );
#endif`,sf=`vec3 objectNormal = vec3( normal );
#ifdef USE_TANGENT
	vec3 objectTangent = vec3( tangent.xyz );
#endif`,rf=`float G_BlinnPhong_Implicit( ) {
	return 0.25;
}
float D_BlinnPhong( const in float shininess, const in float dotNH ) {
	return RECIPROCAL_PI * ( shininess * 0.5 + 1.0 ) * pow( dotNH, shininess );
}
vec3 BRDF_BlinnPhong( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in vec3 specularColor, const in float shininess ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( specularColor, 1.0, dotVH );
	float G = G_BlinnPhong_Implicit( );
	float D = D_BlinnPhong( shininess, dotNH );
	return F * ( G * D );
} // validated`,of=`#ifdef USE_IRIDESCENCE
	const mat3 XYZ_TO_REC709 = mat3(
		 3.2404542, -0.9692660,  0.0556434,
		-1.5371385,  1.8760108, -0.2040259,
		-0.4985314,  0.0415560,  1.0572252
	);
	vec3 Fresnel0ToIor( vec3 fresnel0 ) {
		vec3 sqrtF0 = sqrt( fresnel0 );
		return ( vec3( 1.0 ) + sqrtF0 ) / ( vec3( 1.0 ) - sqrtF0 );
	}
	vec3 IorToFresnel0( vec3 transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - vec3( incidentIor ) ) / ( transmittedIor + vec3( incidentIor ) ) );
	}
	float IorToFresnel0( float transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - incidentIor ) / ( transmittedIor + incidentIor ));
	}
	vec3 evalSensitivity( float OPD, vec3 shift ) {
		float phase = 2.0 * PI * OPD * 1.0e-9;
		vec3 val = vec3( 5.4856e-13, 4.4201e-13, 5.2481e-13 );
		vec3 pos = vec3( 1.6810e+06, 1.7953e+06, 2.2084e+06 );
		vec3 var = vec3( 4.3278e+09, 9.3046e+09, 6.6121e+09 );
		vec3 xyz = val * sqrt( 2.0 * PI * var ) * cos( pos * phase + shift ) * exp( - pow2( phase ) * var );
		xyz.x += 9.7470e-14 * sqrt( 2.0 * PI * 4.5282e+09 ) * cos( 2.2399e+06 * phase + shift[ 0 ] ) * exp( - 4.5282e+09 * pow2( phase ) );
		xyz /= 1.0685e-7;
		vec3 rgb = XYZ_TO_REC709 * xyz;
		return rgb;
	}
	vec3 evalIridescence( float outsideIOR, float eta2, float cosTheta1, float thinFilmThickness, vec3 baseF0 ) {
		vec3 I;
		float iridescenceIOR = mix( outsideIOR, eta2, smoothstep( 0.0, 0.03, thinFilmThickness ) );
		float sinTheta2Sq = pow2( outsideIOR / iridescenceIOR ) * ( 1.0 - pow2( cosTheta1 ) );
		float cosTheta2Sq = 1.0 - sinTheta2Sq;
		if ( cosTheta2Sq < 0.0 ) {
			return vec3( 1.0 );
		}
		float cosTheta2 = sqrt( cosTheta2Sq );
		float R0 = IorToFresnel0( iridescenceIOR, outsideIOR );
		float R12 = F_Schlick( R0, 1.0, cosTheta1 );
		float T121 = 1.0 - R12;
		float phi12 = 0.0;
		if ( iridescenceIOR < outsideIOR ) phi12 = PI;
		float phi21 = PI - phi12;
		vec3 baseIOR = Fresnel0ToIor( clamp( baseF0, 0.0, 0.9999 ) );		vec3 R1 = IorToFresnel0( baseIOR, iridescenceIOR );
		vec3 R23 = F_Schlick( R1, 1.0, cosTheta2 );
		vec3 phi23 = vec3( 0.0 );
		if ( baseIOR[ 0 ] < iridescenceIOR ) phi23[ 0 ] = PI;
		if ( baseIOR[ 1 ] < iridescenceIOR ) phi23[ 1 ] = PI;
		if ( baseIOR[ 2 ] < iridescenceIOR ) phi23[ 2 ] = PI;
		float OPD = 2.0 * iridescenceIOR * thinFilmThickness * cosTheta2;
		vec3 phi = vec3( phi21 ) + phi23;
		vec3 R123 = clamp( R12 * R23, 1e-5, 0.9999 );
		vec3 r123 = sqrt( R123 );
		vec3 Rs = pow2( T121 ) * R23 / ( vec3( 1.0 ) - R123 );
		vec3 C0 = R12 + Rs;
		I = C0;
		vec3 Cm = Rs - T121;
		for ( int m = 1; m <= 2; ++ m ) {
			Cm *= r123;
			vec3 Sm = 2.0 * evalSensitivity( float( m ) * OPD, float( m ) * phi );
			I += Cm * Sm;
		}
		return max( I, vec3( 0.0 ) );
	}
#endif`,af=`#ifdef USE_BUMPMAP
	uniform sampler2D bumpMap;
	uniform float bumpScale;
	vec2 dHdxy_fwd() {
		vec2 dSTdx = dFdx( vBumpMapUv );
		vec2 dSTdy = dFdy( vBumpMapUv );
		float Hll = bumpScale * texture2D( bumpMap, vBumpMapUv ).x;
		float dBx = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdx ).x - Hll;
		float dBy = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdy ).x - Hll;
		return vec2( dBx, dBy );
	}
	vec3 perturbNormalArb( vec3 surf_pos, vec3 surf_norm, vec2 dHdxy, float faceDirection ) {
		vec3 vSigmaX = normalize( dFdx( surf_pos.xyz ) );
		vec3 vSigmaY = normalize( dFdy( surf_pos.xyz ) );
		vec3 vN = surf_norm;
		vec3 R1 = cross( vSigmaY, vN );
		vec3 R2 = cross( vN, vSigmaX );
		float fDet = dot( vSigmaX, R1 ) * faceDirection;
		vec3 vGrad = sign( fDet ) * ( dHdxy.x * R1 + dHdxy.y * R2 );
		return normalize( abs( fDet ) * surf_norm - vGrad );
	}
#endif`,cf=`#if NUM_CLIPPING_PLANES > 0
	vec4 plane;
	#ifdef ALPHA_TO_COVERAGE
		float distanceToPlane, distanceGradient;
		float clipOpacity = 1.0;
		#pragma unroll_loop_start
		for ( int i = 0; i < UNION_CLIPPING_PLANES; i ++ ) {
			plane = clippingPlanes[ i ];
			distanceToPlane = - dot( vClipPosition, plane.xyz ) + plane.w;
			distanceGradient = fwidth( distanceToPlane ) / 2.0;
			clipOpacity *= smoothstep( - distanceGradient, distanceGradient, distanceToPlane );
			if ( clipOpacity == 0.0 ) discard;
		}
		#pragma unroll_loop_end
		#if UNION_CLIPPING_PLANES < NUM_CLIPPING_PLANES
			float unionClipOpacity = 1.0;
			#pragma unroll_loop_start
			for ( int i = UNION_CLIPPING_PLANES; i < NUM_CLIPPING_PLANES; i ++ ) {
				plane = clippingPlanes[ i ];
				distanceToPlane = - dot( vClipPosition, plane.xyz ) + plane.w;
				distanceGradient = fwidth( distanceToPlane ) / 2.0;
				unionClipOpacity *= 1.0 - smoothstep( - distanceGradient, distanceGradient, distanceToPlane );
			}
			#pragma unroll_loop_end
			clipOpacity *= 1.0 - unionClipOpacity;
		#endif
		diffuseColor.a *= clipOpacity;
		if ( diffuseColor.a == 0.0 ) discard;
	#else
		#pragma unroll_loop_start
		for ( int i = 0; i < UNION_CLIPPING_PLANES; i ++ ) {
			plane = clippingPlanes[ i ];
			if ( dot( vClipPosition, plane.xyz ) > plane.w ) discard;
		}
		#pragma unroll_loop_end
		#if UNION_CLIPPING_PLANES < NUM_CLIPPING_PLANES
			bool clipped = true;
			#pragma unroll_loop_start
			for ( int i = UNION_CLIPPING_PLANES; i < NUM_CLIPPING_PLANES; i ++ ) {
				plane = clippingPlanes[ i ];
				clipped = ( dot( vClipPosition, plane.xyz ) > plane.w ) && clipped;
			}
			#pragma unroll_loop_end
			if ( clipped ) discard;
		#endif
	#endif
#endif`,lf=`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
	uniform vec4 clippingPlanes[ NUM_CLIPPING_PLANES ];
#endif`,hf=`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
#endif`,uf=`#if NUM_CLIPPING_PLANES > 0
	vClipPosition = - mvPosition.xyz;
#endif`,ff=`#if defined( USE_COLOR_ALPHA )
	diffuseColor *= vColor;
#elif defined( USE_COLOR )
	diffuseColor.rgb *= vColor;
#endif`,df=`#if defined( USE_COLOR_ALPHA )
	varying vec4 vColor;
#elif defined( USE_COLOR )
	varying vec3 vColor;
#endif`,pf=`#if defined( USE_COLOR_ALPHA )
	varying vec4 vColor;
#elif defined( USE_COLOR ) || defined( USE_INSTANCING_COLOR ) || defined( USE_BATCHING_COLOR )
	varying vec3 vColor;
#endif`,mf=`#if defined( USE_COLOR_ALPHA )
	vColor = vec4( 1.0 );
#elif defined( USE_COLOR ) || defined( USE_INSTANCING_COLOR ) || defined( USE_BATCHING_COLOR )
	vColor = vec3( 1.0 );
#endif
#ifdef USE_COLOR
	vColor *= color;
#endif
#ifdef USE_INSTANCING_COLOR
	vColor.xyz *= instanceColor.xyz;
#endif
#ifdef USE_BATCHING_COLOR
	vec3 batchingColor = getBatchingColor( getIndirectIndex( gl_DrawID ) );
	vColor.xyz *= batchingColor.xyz;
#endif`,gf=`#define PI 3.141592653589793
#define PI2 6.283185307179586
#define PI_HALF 1.5707963267948966
#define RECIPROCAL_PI 0.3183098861837907
#define RECIPROCAL_PI2 0.15915494309189535
#define EPSILON 1e-6
#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
#define whiteComplement( a ) ( 1.0 - saturate( a ) )
float pow2( const in float x ) { return x*x; }
vec3 pow2( const in vec3 x ) { return x*x; }
float pow3( const in float x ) { return x*x*x; }
float pow4( const in float x ) { float x2 = x*x; return x2*x2; }
float max3( const in vec3 v ) { return max( max( v.x, v.y ), v.z ); }
float average( const in vec3 v ) { return dot( v, vec3( 0.3333333 ) ); }
highp float rand( const in vec2 uv ) {
	const highp float a = 12.9898, b = 78.233, c = 43758.5453;
	highp float dt = dot( uv.xy, vec2( a,b ) ), sn = mod( dt, PI );
	return fract( sin( sn ) * c );
}
#ifdef HIGH_PRECISION
	float precisionSafeLength( vec3 v ) { return length( v ); }
#else
	float precisionSafeLength( vec3 v ) {
		float maxComponent = max3( abs( v ) );
		return length( v / maxComponent ) * maxComponent;
	}
#endif
struct IncidentLight {
	vec3 color;
	vec3 direction;
	bool visible;
};
struct ReflectedLight {
	vec3 directDiffuse;
	vec3 directSpecular;
	vec3 indirectDiffuse;
	vec3 indirectSpecular;
};
#ifdef USE_ALPHAHASH
	varying vec3 vPosition;
#endif
vec3 transformDirection( in vec3 dir, in mat4 matrix ) {
	return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );
}
vec3 inverseTransformDirection( in vec3 dir, in mat4 matrix ) {
	return normalize( ( vec4( dir, 0.0 ) * matrix ).xyz );
}
mat3 transposeMat3( const in mat3 m ) {
	mat3 tmp;
	tmp[ 0 ] = vec3( m[ 0 ].x, m[ 1 ].x, m[ 2 ].x );
	tmp[ 1 ] = vec3( m[ 0 ].y, m[ 1 ].y, m[ 2 ].y );
	tmp[ 2 ] = vec3( m[ 0 ].z, m[ 1 ].z, m[ 2 ].z );
	return tmp;
}
bool isPerspectiveMatrix( mat4 m ) {
	return m[ 2 ][ 3 ] == - 1.0;
}
vec2 equirectUv( in vec3 dir ) {
	float u = atan( dir.z, dir.x ) * RECIPROCAL_PI2 + 0.5;
	float v = asin( clamp( dir.y, - 1.0, 1.0 ) ) * RECIPROCAL_PI + 0.5;
	return vec2( u, v );
}
vec3 BRDF_Lambert( const in vec3 diffuseColor ) {
	return RECIPROCAL_PI * diffuseColor;
}
vec3 F_Schlick( const in vec3 f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
}
float F_Schlick( const in float f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
} // validated`,_f=`#ifdef ENVMAP_TYPE_CUBE_UV
	#define cubeUV_minMipLevel 4.0
	#define cubeUV_minTileSize 16.0
	float getFace( vec3 direction ) {
		vec3 absDirection = abs( direction );
		float face = - 1.0;
		if ( absDirection.x > absDirection.z ) {
			if ( absDirection.x > absDirection.y )
				face = direction.x > 0.0 ? 0.0 : 3.0;
			else
				face = direction.y > 0.0 ? 1.0 : 4.0;
		} else {
			if ( absDirection.z > absDirection.y )
				face = direction.z > 0.0 ? 2.0 : 5.0;
			else
				face = direction.y > 0.0 ? 1.0 : 4.0;
		}
		return face;
	}
	vec2 getUV( vec3 direction, float face ) {
		vec2 uv;
		if ( face == 0.0 ) {
			uv = vec2( direction.z, direction.y ) / abs( direction.x );
		} else if ( face == 1.0 ) {
			uv = vec2( - direction.x, - direction.z ) / abs( direction.y );
		} else if ( face == 2.0 ) {
			uv = vec2( - direction.x, direction.y ) / abs( direction.z );
		} else if ( face == 3.0 ) {
			uv = vec2( - direction.z, direction.y ) / abs( direction.x );
		} else if ( face == 4.0 ) {
			uv = vec2( - direction.x, direction.z ) / abs( direction.y );
		} else {
			uv = vec2( direction.x, direction.y ) / abs( direction.z );
		}
		return 0.5 * ( uv + 1.0 );
	}
	vec3 bilinearCubeUV( sampler2D envMap, vec3 direction, float mipInt ) {
		float face = getFace( direction );
		float filterInt = max( cubeUV_minMipLevel - mipInt, 0.0 );
		mipInt = max( mipInt, cubeUV_minMipLevel );
		float faceSize = exp2( mipInt );
		highp vec2 uv = getUV( direction, face ) * ( faceSize - 2.0 ) + 1.0;
		if ( face > 2.0 ) {
			uv.y += faceSize;
			face -= 3.0;
		}
		uv.x += face * faceSize;
		uv.x += filterInt * 3.0 * cubeUV_minTileSize;
		uv.y += 4.0 * ( exp2( CUBEUV_MAX_MIP ) - faceSize );
		uv.x *= CUBEUV_TEXEL_WIDTH;
		uv.y *= CUBEUV_TEXEL_HEIGHT;
		#ifdef texture2DGradEXT
			return texture2DGradEXT( envMap, uv, vec2( 0.0 ), vec2( 0.0 ) ).rgb;
		#else
			return texture2D( envMap, uv ).rgb;
		#endif
	}
	#define cubeUV_r0 1.0
	#define cubeUV_m0 - 2.0
	#define cubeUV_r1 0.8
	#define cubeUV_m1 - 1.0
	#define cubeUV_r4 0.4
	#define cubeUV_m4 2.0
	#define cubeUV_r5 0.305
	#define cubeUV_m5 3.0
	#define cubeUV_r6 0.21
	#define cubeUV_m6 4.0
	float roughnessToMip( float roughness ) {
		float mip = 0.0;
		if ( roughness >= cubeUV_r1 ) {
			mip = ( cubeUV_r0 - roughness ) * ( cubeUV_m1 - cubeUV_m0 ) / ( cubeUV_r0 - cubeUV_r1 ) + cubeUV_m0;
		} else if ( roughness >= cubeUV_r4 ) {
			mip = ( cubeUV_r1 - roughness ) * ( cubeUV_m4 - cubeUV_m1 ) / ( cubeUV_r1 - cubeUV_r4 ) + cubeUV_m1;
		} else if ( roughness >= cubeUV_r5 ) {
			mip = ( cubeUV_r4 - roughness ) * ( cubeUV_m5 - cubeUV_m4 ) / ( cubeUV_r4 - cubeUV_r5 ) + cubeUV_m4;
		} else if ( roughness >= cubeUV_r6 ) {
			mip = ( cubeUV_r5 - roughness ) * ( cubeUV_m6 - cubeUV_m5 ) / ( cubeUV_r5 - cubeUV_r6 ) + cubeUV_m5;
		} else {
			mip = - 2.0 * log2( 1.16 * roughness );		}
		return mip;
	}
	vec4 textureCubeUV( sampler2D envMap, vec3 sampleDir, float roughness ) {
		float mip = clamp( roughnessToMip( roughness ), cubeUV_m0, CUBEUV_MAX_MIP );
		float mipF = fract( mip );
		float mipInt = floor( mip );
		vec3 color0 = bilinearCubeUV( envMap, sampleDir, mipInt );
		if ( mipF == 0.0 ) {
			return vec4( color0, 1.0 );
		} else {
			vec3 color1 = bilinearCubeUV( envMap, sampleDir, mipInt + 1.0 );
			return vec4( mix( color0, color1, mipF ), 1.0 );
		}
	}
#endif`,xf=`vec3 transformedNormal = objectNormal;
#ifdef USE_TANGENT
	vec3 transformedTangent = objectTangent;
#endif
#ifdef USE_BATCHING
	mat3 bm = mat3( batchingMatrix );
	transformedNormal /= vec3( dot( bm[ 0 ], bm[ 0 ] ), dot( bm[ 1 ], bm[ 1 ] ), dot( bm[ 2 ], bm[ 2 ] ) );
	transformedNormal = bm * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = bm * transformedTangent;
	#endif
#endif
#ifdef USE_INSTANCING
	mat3 im = mat3( instanceMatrix );
	transformedNormal /= vec3( dot( im[ 0 ], im[ 0 ] ), dot( im[ 1 ], im[ 1 ] ), dot( im[ 2 ], im[ 2 ] ) );
	transformedNormal = im * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = im * transformedTangent;
	#endif
#endif
transformedNormal = normalMatrix * transformedNormal;
#ifdef FLIP_SIDED
	transformedNormal = - transformedNormal;
#endif
#ifdef USE_TANGENT
	transformedTangent = ( modelViewMatrix * vec4( transformedTangent, 0.0 ) ).xyz;
	#ifdef FLIP_SIDED
		transformedTangent = - transformedTangent;
	#endif
#endif`,yf=`#ifdef USE_DISPLACEMENTMAP
	uniform sampler2D displacementMap;
	uniform float displacementScale;
	uniform float displacementBias;
#endif`,vf=`#ifdef USE_DISPLACEMENTMAP
	transformed += normalize( objectNormal ) * ( texture2D( displacementMap, vDisplacementMapUv ).x * displacementScale + displacementBias );
#endif`,Mf=`#ifdef USE_EMISSIVEMAP
	vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );
	#ifdef DECODE_VIDEO_TEXTURE_EMISSIVE
		emissiveColor = sRGBTransferEOTF( emissiveColor );
	#endif
	totalEmissiveRadiance *= emissiveColor.rgb;
#endif`,Sf=`#ifdef USE_EMISSIVEMAP
	uniform sampler2D emissiveMap;
#endif`,bf="gl_FragColor = linearToOutputTexel( gl_FragColor );",Tf=`vec4 LinearTransferOETF( in vec4 value ) {
	return value;
}
vec4 sRGBTransferEOTF( in vec4 value ) {
	return vec4( mix( pow( value.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), value.rgb * 0.0773993808, vec3( lessThanEqual( value.rgb, vec3( 0.04045 ) ) ) ), value.a );
}
vec4 sRGBTransferOETF( in vec4 value ) {
	return vec4( mix( pow( value.rgb, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), value.rgb * 12.92, vec3( lessThanEqual( value.rgb, vec3( 0.0031308 ) ) ) ), value.a );
}`,wf=`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vec3 cameraToFrag;
		if ( isOrthographic ) {
			cameraToFrag = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToFrag = normalize( vWorldPosition - cameraPosition );
		}
		vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vec3 reflectVec = reflect( cameraToFrag, worldNormal );
		#else
			vec3 reflectVec = refract( cameraToFrag, worldNormal, refractionRatio );
		#endif
	#else
		vec3 reflectVec = vReflect;
	#endif
	#ifdef ENVMAP_TYPE_CUBE
		vec4 envColor = textureCube( envMap, envMapRotation * vec3( flipEnvMap * reflectVec.x, reflectVec.yz ) );
	#else
		vec4 envColor = vec4( 0.0 );
	#endif
	#ifdef ENVMAP_BLENDING_MULTIPLY
		outgoingLight = mix( outgoingLight, outgoingLight * envColor.xyz, specularStrength * reflectivity );
	#elif defined( ENVMAP_BLENDING_MIX )
		outgoingLight = mix( outgoingLight, envColor.xyz, specularStrength * reflectivity );
	#elif defined( ENVMAP_BLENDING_ADD )
		outgoingLight += envColor.xyz * specularStrength * reflectivity;
	#endif
#endif`,Ef=`#ifdef USE_ENVMAP
	uniform float envMapIntensity;
	uniform float flipEnvMap;
	uniform mat3 envMapRotation;
	#ifdef ENVMAP_TYPE_CUBE
		uniform samplerCube envMap;
	#else
		uniform sampler2D envMap;
	#endif

#endif`,Af=`#ifdef USE_ENVMAP
	uniform float reflectivity;
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS
		varying vec3 vWorldPosition;
		uniform float refractionRatio;
	#else
		varying vec3 vReflect;
	#endif
#endif`,Cf=`#ifdef USE_ENVMAP
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS

		varying vec3 vWorldPosition;
	#else
		varying vec3 vReflect;
		uniform float refractionRatio;
	#endif
#endif`,Rf=`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vWorldPosition = worldPosition.xyz;
	#else
		vec3 cameraToVertex;
		if ( isOrthographic ) {
			cameraToVertex = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToVertex = normalize( worldPosition.xyz - cameraPosition );
		}
		vec3 worldNormal = inverseTransformDirection( transformedNormal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vReflect = reflect( cameraToVertex, worldNormal );
		#else
			vReflect = refract( cameraToVertex, worldNormal, refractionRatio );
		#endif
	#endif
#endif`,If=`#ifdef USE_FOG
	vFogDepth = - mvPosition.z;
#endif`,Pf=`#ifdef USE_FOG
	varying float vFogDepth;
#endif`,Lf=`#ifdef USE_FOG
	#ifdef FOG_EXP2
		float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
	#else
		float fogFactor = smoothstep( fogNear, fogFar, vFogDepth );
	#endif
	gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, fogFactor );
#endif`,Df=`#ifdef USE_FOG
	uniform vec3 fogColor;
	varying float vFogDepth;
	#ifdef FOG_EXP2
		uniform float fogDensity;
	#else
		uniform float fogNear;
		uniform float fogFar;
	#endif
#endif`,Uf=`#ifdef USE_GRADIENTMAP
	uniform sampler2D gradientMap;
#endif
vec3 getGradientIrradiance( vec3 normal, vec3 lightDirection ) {
	float dotNL = dot( normal, lightDirection );
	vec2 coord = vec2( dotNL * 0.5 + 0.5, 0.0 );
	#ifdef USE_GRADIENTMAP
		return vec3( texture2D( gradientMap, coord ).r );
	#else
		vec2 fw = fwidth( coord ) * 0.5;
		return mix( vec3( 0.7 ), vec3( 1.0 ), smoothstep( 0.7 - fw.x, 0.7 + fw.x, coord.x ) );
	#endif
}`,Nf=`#ifdef USE_LIGHTMAP
	uniform sampler2D lightMap;
	uniform float lightMapIntensity;
#endif`,Ff=`LambertMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularStrength = specularStrength;`,Of=`varying vec3 vViewPosition;
struct LambertMaterial {
	vec3 diffuseColor;
	float specularStrength;
};
void RE_Direct_Lambert( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Lambert( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Lambert
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Lambert`,Bf=`uniform bool receiveShadow;
uniform vec3 ambientLightColor;
#if defined( USE_LIGHT_PROBES )
	uniform vec3 lightProbe[ 9 ];
#endif
vec3 shGetIrradianceAt( in vec3 normal, in vec3 shCoefficients[ 9 ] ) {
	float x = normal.x, y = normal.y, z = normal.z;
	vec3 result = shCoefficients[ 0 ] * 0.886227;
	result += shCoefficients[ 1 ] * 2.0 * 0.511664 * y;
	result += shCoefficients[ 2 ] * 2.0 * 0.511664 * z;
	result += shCoefficients[ 3 ] * 2.0 * 0.511664 * x;
	result += shCoefficients[ 4 ] * 2.0 * 0.429043 * x * y;
	result += shCoefficients[ 5 ] * 2.0 * 0.429043 * y * z;
	result += shCoefficients[ 6 ] * ( 0.743125 * z * z - 0.247708 );
	result += shCoefficients[ 7 ] * 2.0 * 0.429043 * x * z;
	result += shCoefficients[ 8 ] * 0.429043 * ( x * x - y * y );
	return result;
}
vec3 getLightProbeIrradiance( const in vec3 lightProbe[ 9 ], const in vec3 normal ) {
	vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
	vec3 irradiance = shGetIrradianceAt( worldNormal, lightProbe );
	return irradiance;
}
vec3 getAmbientLightIrradiance( const in vec3 ambientLightColor ) {
	vec3 irradiance = ambientLightColor;
	return irradiance;
}
float getDistanceAttenuation( const in float lightDistance, const in float cutoffDistance, const in float decayExponent ) {
	float distanceFalloff = 1.0 / max( pow( lightDistance, decayExponent ), 0.01 );
	if ( cutoffDistance > 0.0 ) {
		distanceFalloff *= pow2( saturate( 1.0 - pow4( lightDistance / cutoffDistance ) ) );
	}
	return distanceFalloff;
}
float getSpotAttenuation( const in float coneCosine, const in float penumbraCosine, const in float angleCosine ) {
	return smoothstep( coneCosine, penumbraCosine, angleCosine );
}
#if NUM_DIR_LIGHTS > 0
	struct DirectionalLight {
		vec3 direction;
		vec3 color;
	};
	uniform DirectionalLight directionalLights[ NUM_DIR_LIGHTS ];
	void getDirectionalLightInfo( const in DirectionalLight directionalLight, out IncidentLight light ) {
		light.color = directionalLight.color;
		light.direction = directionalLight.direction;
		light.visible = true;
	}
#endif
#if NUM_POINT_LIGHTS > 0
	struct PointLight {
		vec3 position;
		vec3 color;
		float distance;
		float decay;
	};
	uniform PointLight pointLights[ NUM_POINT_LIGHTS ];
	void getPointLightInfo( const in PointLight pointLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = pointLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float lightDistance = length( lVector );
		light.color = pointLight.color;
		light.color *= getDistanceAttenuation( lightDistance, pointLight.distance, pointLight.decay );
		light.visible = ( light.color != vec3( 0.0 ) );
	}
#endif
#if NUM_SPOT_LIGHTS > 0
	struct SpotLight {
		vec3 position;
		vec3 direction;
		vec3 color;
		float distance;
		float decay;
		float coneCos;
		float penumbraCos;
	};
	uniform SpotLight spotLights[ NUM_SPOT_LIGHTS ];
	void getSpotLightInfo( const in SpotLight spotLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = spotLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float angleCos = dot( light.direction, spotLight.direction );
		float spotAttenuation = getSpotAttenuation( spotLight.coneCos, spotLight.penumbraCos, angleCos );
		if ( spotAttenuation > 0.0 ) {
			float lightDistance = length( lVector );
			light.color = spotLight.color * spotAttenuation;
			light.color *= getDistanceAttenuation( lightDistance, spotLight.distance, spotLight.decay );
			light.visible = ( light.color != vec3( 0.0 ) );
		} else {
			light.color = vec3( 0.0 );
			light.visible = false;
		}
	}
#endif
#if NUM_RECT_AREA_LIGHTS > 0
	struct RectAreaLight {
		vec3 color;
		vec3 position;
		vec3 halfWidth;
		vec3 halfHeight;
	};
	uniform sampler2D ltc_1;	uniform sampler2D ltc_2;
	uniform RectAreaLight rectAreaLights[ NUM_RECT_AREA_LIGHTS ];
#endif
#if NUM_HEMI_LIGHTS > 0
	struct HemisphereLight {
		vec3 direction;
		vec3 skyColor;
		vec3 groundColor;
	};
	uniform HemisphereLight hemisphereLights[ NUM_HEMI_LIGHTS ];
	vec3 getHemisphereLightIrradiance( const in HemisphereLight hemiLight, const in vec3 normal ) {
		float dotNL = dot( normal, hemiLight.direction );
		float hemiDiffuseWeight = 0.5 * dotNL + 0.5;
		vec3 irradiance = mix( hemiLight.groundColor, hemiLight.skyColor, hemiDiffuseWeight );
		return irradiance;
	}
#endif`,zf=`#ifdef USE_ENVMAP
	vec3 getIBLIrradiance( const in vec3 normal ) {
		#ifdef ENVMAP_TYPE_CUBE_UV
			vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );
			vec4 envMapColor = textureCubeUV( envMap, envMapRotation * worldNormal, 1.0 );
			return PI * envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	vec3 getIBLRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness ) {
		#ifdef ENVMAP_TYPE_CUBE_UV
			vec3 reflectVec = reflect( - viewDir, normal );
			reflectVec = normalize( mix( reflectVec, normal, roughness * roughness) );
			reflectVec = inverseTransformDirection( reflectVec, viewMatrix );
			vec4 envMapColor = textureCubeUV( envMap, envMapRotation * reflectVec, roughness );
			return envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	#ifdef USE_ANISOTROPY
		vec3 getIBLAnisotropyRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness, const in vec3 bitangent, const in float anisotropy ) {
			#ifdef ENVMAP_TYPE_CUBE_UV
				vec3 bentNormal = cross( bitangent, viewDir );
				bentNormal = normalize( cross( bentNormal, bitangent ) );
				bentNormal = normalize( mix( bentNormal, normal, pow2( pow2( 1.0 - anisotropy * ( 1.0 - roughness ) ) ) ) );
				return getIBLRadiance( viewDir, bentNormal, roughness );
			#else
				return vec3( 0.0 );
			#endif
		}
	#endif
#endif`,kf=`ToonMaterial material;
material.diffuseColor = diffuseColor.rgb;`,Vf=`varying vec3 vViewPosition;
struct ToonMaterial {
	vec3 diffuseColor;
};
void RE_Direct_Toon( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 irradiance = getGradientIrradiance( geometryNormal, directLight.direction ) * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Toon( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Toon
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Toon`,Hf=`BlinnPhongMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularColor = specular;
material.specularShininess = shininess;
material.specularStrength = specularStrength;`,Gf=`varying vec3 vViewPosition;
struct BlinnPhongMaterial {
	vec3 diffuseColor;
	vec3 specularColor;
	float specularShininess;
	float specularStrength;
};
void RE_Direct_BlinnPhong( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
	reflectedLight.directSpecular += irradiance * BRDF_BlinnPhong( directLight.direction, geometryViewDir, geometryNormal, material.specularColor, material.specularShininess ) * material.specularStrength;
}
void RE_IndirectDiffuse_BlinnPhong( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_BlinnPhong
#define RE_IndirectDiffuse		RE_IndirectDiffuse_BlinnPhong`,Wf=`PhysicalMaterial material;
material.diffuseColor = diffuseColor.rgb * ( 1.0 - metalnessFactor );
vec3 dxy = max( abs( dFdx( nonPerturbedNormal ) ), abs( dFdy( nonPerturbedNormal ) ) );
float geometryRoughness = max( max( dxy.x, dxy.y ), dxy.z );
material.roughness = max( roughnessFactor, 0.0525 );material.roughness += geometryRoughness;
material.roughness = min( material.roughness, 1.0 );
#ifdef IOR
	material.ior = ior;
	#ifdef USE_SPECULAR
		float specularIntensityFactor = specularIntensity;
		vec3 specularColorFactor = specularColor;
		#ifdef USE_SPECULAR_COLORMAP
			specularColorFactor *= texture2D( specularColorMap, vSpecularColorMapUv ).rgb;
		#endif
		#ifdef USE_SPECULAR_INTENSITYMAP
			specularIntensityFactor *= texture2D( specularIntensityMap, vSpecularIntensityMapUv ).a;
		#endif
		material.specularF90 = mix( specularIntensityFactor, 1.0, metalnessFactor );
	#else
		float specularIntensityFactor = 1.0;
		vec3 specularColorFactor = vec3( 1.0 );
		material.specularF90 = 1.0;
	#endif
	material.specularColor = mix( min( pow2( ( material.ior - 1.0 ) / ( material.ior + 1.0 ) ) * specularColorFactor, vec3( 1.0 ) ) * specularIntensityFactor, diffuseColor.rgb, metalnessFactor );
#else
	material.specularColor = mix( vec3( 0.04 ), diffuseColor.rgb, metalnessFactor );
	material.specularF90 = 1.0;
#endif
#ifdef USE_CLEARCOAT
	material.clearcoat = clearcoat;
	material.clearcoatRoughness = clearcoatRoughness;
	material.clearcoatF0 = vec3( 0.04 );
	material.clearcoatF90 = 1.0;
	#ifdef USE_CLEARCOATMAP
		material.clearcoat *= texture2D( clearcoatMap, vClearcoatMapUv ).x;
	#endif
	#ifdef USE_CLEARCOAT_ROUGHNESSMAP
		material.clearcoatRoughness *= texture2D( clearcoatRoughnessMap, vClearcoatRoughnessMapUv ).y;
	#endif
	material.clearcoat = saturate( material.clearcoat );	material.clearcoatRoughness = max( material.clearcoatRoughness, 0.0525 );
	material.clearcoatRoughness += geometryRoughness;
	material.clearcoatRoughness = min( material.clearcoatRoughness, 1.0 );
#endif
#ifdef USE_DISPERSION
	material.dispersion = dispersion;
#endif
#ifdef USE_IRIDESCENCE
	material.iridescence = iridescence;
	material.iridescenceIOR = iridescenceIOR;
	#ifdef USE_IRIDESCENCEMAP
		material.iridescence *= texture2D( iridescenceMap, vIridescenceMapUv ).r;
	#endif
	#ifdef USE_IRIDESCENCE_THICKNESSMAP
		material.iridescenceThickness = (iridescenceThicknessMaximum - iridescenceThicknessMinimum) * texture2D( iridescenceThicknessMap, vIridescenceThicknessMapUv ).g + iridescenceThicknessMinimum;
	#else
		material.iridescenceThickness = iridescenceThicknessMaximum;
	#endif
#endif
#ifdef USE_SHEEN
	material.sheenColor = sheenColor;
	#ifdef USE_SHEEN_COLORMAP
		material.sheenColor *= texture2D( sheenColorMap, vSheenColorMapUv ).rgb;
	#endif
	material.sheenRoughness = clamp( sheenRoughness, 0.07, 1.0 );
	#ifdef USE_SHEEN_ROUGHNESSMAP
		material.sheenRoughness *= texture2D( sheenRoughnessMap, vSheenRoughnessMapUv ).a;
	#endif
#endif
#ifdef USE_ANISOTROPY
	#ifdef USE_ANISOTROPYMAP
		mat2 anisotropyMat = mat2( anisotropyVector.x, anisotropyVector.y, - anisotropyVector.y, anisotropyVector.x );
		vec3 anisotropyPolar = texture2D( anisotropyMap, vAnisotropyMapUv ).rgb;
		vec2 anisotropyV = anisotropyMat * normalize( 2.0 * anisotropyPolar.rg - vec2( 1.0 ) ) * anisotropyPolar.b;
	#else
		vec2 anisotropyV = anisotropyVector;
	#endif
	material.anisotropy = length( anisotropyV );
	if( material.anisotropy == 0.0 ) {
		anisotropyV = vec2( 1.0, 0.0 );
	} else {
		anisotropyV /= material.anisotropy;
		material.anisotropy = saturate( material.anisotropy );
	}
	material.alphaT = mix( pow2( material.roughness ), 1.0, pow2( material.anisotropy ) );
	material.anisotropyT = tbn[ 0 ] * anisotropyV.x + tbn[ 1 ] * anisotropyV.y;
	material.anisotropyB = tbn[ 1 ] * anisotropyV.x - tbn[ 0 ] * anisotropyV.y;
#endif`,Xf=`struct PhysicalMaterial {
	vec3 diffuseColor;
	float roughness;
	vec3 specularColor;
	float specularF90;
	float dispersion;
	#ifdef USE_CLEARCOAT
		float clearcoat;
		float clearcoatRoughness;
		vec3 clearcoatF0;
		float clearcoatF90;
	#endif
	#ifdef USE_IRIDESCENCE
		float iridescence;
		float iridescenceIOR;
		float iridescenceThickness;
		vec3 iridescenceFresnel;
		vec3 iridescenceF0;
	#endif
	#ifdef USE_SHEEN
		vec3 sheenColor;
		float sheenRoughness;
	#endif
	#ifdef IOR
		float ior;
	#endif
	#ifdef USE_TRANSMISSION
		float transmission;
		float transmissionAlpha;
		float thickness;
		float attenuationDistance;
		vec3 attenuationColor;
	#endif
	#ifdef USE_ANISOTROPY
		float anisotropy;
		float alphaT;
		vec3 anisotropyT;
		vec3 anisotropyB;
	#endif
};
vec3 clearcoatSpecularDirect = vec3( 0.0 );
vec3 clearcoatSpecularIndirect = vec3( 0.0 );
vec3 sheenSpecularDirect = vec3( 0.0 );
vec3 sheenSpecularIndirect = vec3(0.0 );
vec3 Schlick_to_F0( const in vec3 f, const in float f90, const in float dotVH ) {
    float x = clamp( 1.0 - dotVH, 0.0, 1.0 );
    float x2 = x * x;
    float x5 = clamp( x * x2 * x2, 0.0, 0.9999 );
    return ( f - vec3( f90 ) * x5 ) / ( 1.0 - x5 );
}
float V_GGX_SmithCorrelated( const in float alpha, const in float dotNL, const in float dotNV ) {
	float a2 = pow2( alpha );
	float gv = dotNL * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNV ) );
	float gl = dotNV * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNL ) );
	return 0.5 / max( gv + gl, EPSILON );
}
float D_GGX( const in float alpha, const in float dotNH ) {
	float a2 = pow2( alpha );
	float denom = pow2( dotNH ) * ( a2 - 1.0 ) + 1.0;
	return RECIPROCAL_PI * a2 / pow2( denom );
}
#ifdef USE_ANISOTROPY
	float V_GGX_SmithCorrelated_Anisotropic( const in float alphaT, const in float alphaB, const in float dotTV, const in float dotBV, const in float dotTL, const in float dotBL, const in float dotNV, const in float dotNL ) {
		float gv = dotNL * length( vec3( alphaT * dotTV, alphaB * dotBV, dotNV ) );
		float gl = dotNV * length( vec3( alphaT * dotTL, alphaB * dotBL, dotNL ) );
		float v = 0.5 / ( gv + gl );
		return saturate(v);
	}
	float D_GGX_Anisotropic( const in float alphaT, const in float alphaB, const in float dotNH, const in float dotTH, const in float dotBH ) {
		float a2 = alphaT * alphaB;
		highp vec3 v = vec3( alphaB * dotTH, alphaT * dotBH, a2 * dotNH );
		highp float v2 = dot( v, v );
		float w2 = a2 / v2;
		return RECIPROCAL_PI * a2 * pow2 ( w2 );
	}
#endif
#ifdef USE_CLEARCOAT
	vec3 BRDF_GGX_Clearcoat( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material) {
		vec3 f0 = material.clearcoatF0;
		float f90 = material.clearcoatF90;
		float roughness = material.clearcoatRoughness;
		float alpha = pow2( roughness );
		vec3 halfDir = normalize( lightDir + viewDir );
		float dotNL = saturate( dot( normal, lightDir ) );
		float dotNV = saturate( dot( normal, viewDir ) );
		float dotNH = saturate( dot( normal, halfDir ) );
		float dotVH = saturate( dot( viewDir, halfDir ) );
		vec3 F = F_Schlick( f0, f90, dotVH );
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
		return F * ( V * D );
	}
#endif
vec3 BRDF_GGX( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material ) {
	vec3 f0 = material.specularColor;
	float f90 = material.specularF90;
	float roughness = material.roughness;
	float alpha = pow2( roughness );
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( f0, f90, dotVH );
	#ifdef USE_IRIDESCENCE
		F = mix( F, material.iridescenceFresnel, material.iridescence );
	#endif
	#ifdef USE_ANISOTROPY
		float dotTL = dot( material.anisotropyT, lightDir );
		float dotTV = dot( material.anisotropyT, viewDir );
		float dotTH = dot( material.anisotropyT, halfDir );
		float dotBL = dot( material.anisotropyB, lightDir );
		float dotBV = dot( material.anisotropyB, viewDir );
		float dotBH = dot( material.anisotropyB, halfDir );
		float V = V_GGX_SmithCorrelated_Anisotropic( material.alphaT, alpha, dotTV, dotBV, dotTL, dotBL, dotNV, dotNL );
		float D = D_GGX_Anisotropic( material.alphaT, alpha, dotNH, dotTH, dotBH );
	#else
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
	#endif
	return F * ( V * D );
}
vec2 LTC_Uv( const in vec3 N, const in vec3 V, const in float roughness ) {
	const float LUT_SIZE = 64.0;
	const float LUT_SCALE = ( LUT_SIZE - 1.0 ) / LUT_SIZE;
	const float LUT_BIAS = 0.5 / LUT_SIZE;
	float dotNV = saturate( dot( N, V ) );
	vec2 uv = vec2( roughness, sqrt( 1.0 - dotNV ) );
	uv = uv * LUT_SCALE + LUT_BIAS;
	return uv;
}
float LTC_ClippedSphereFormFactor( const in vec3 f ) {
	float l = length( f );
	return max( ( l * l + f.z ) / ( l + 1.0 ), 0.0 );
}
vec3 LTC_EdgeVectorFormFactor( const in vec3 v1, const in vec3 v2 ) {
	float x = dot( v1, v2 );
	float y = abs( x );
	float a = 0.8543985 + ( 0.4965155 + 0.0145206 * y ) * y;
	float b = 3.4175940 + ( 4.1616724 + y ) * y;
	float v = a / b;
	float theta_sintheta = ( x > 0.0 ) ? v : 0.5 * inversesqrt( max( 1.0 - x * x, 1e-7 ) ) - v;
	return cross( v1, v2 ) * theta_sintheta;
}
vec3 LTC_Evaluate( const in vec3 N, const in vec3 V, const in vec3 P, const in mat3 mInv, const in vec3 rectCoords[ 4 ] ) {
	vec3 v1 = rectCoords[ 1 ] - rectCoords[ 0 ];
	vec3 v2 = rectCoords[ 3 ] - rectCoords[ 0 ];
	vec3 lightNormal = cross( v1, v2 );
	if( dot( lightNormal, P - rectCoords[ 0 ] ) < 0.0 ) return vec3( 0.0 );
	vec3 T1, T2;
	T1 = normalize( V - N * dot( V, N ) );
	T2 = - cross( N, T1 );
	mat3 mat = mInv * transposeMat3( mat3( T1, T2, N ) );
	vec3 coords[ 4 ];
	coords[ 0 ] = mat * ( rectCoords[ 0 ] - P );
	coords[ 1 ] = mat * ( rectCoords[ 1 ] - P );
	coords[ 2 ] = mat * ( rectCoords[ 2 ] - P );
	coords[ 3 ] = mat * ( rectCoords[ 3 ] - P );
	coords[ 0 ] = normalize( coords[ 0 ] );
	coords[ 1 ] = normalize( coords[ 1 ] );
	coords[ 2 ] = normalize( coords[ 2 ] );
	coords[ 3 ] = normalize( coords[ 3 ] );
	vec3 vectorFormFactor = vec3( 0.0 );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 0 ], coords[ 1 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 1 ], coords[ 2 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 2 ], coords[ 3 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 3 ], coords[ 0 ] );
	float result = LTC_ClippedSphereFormFactor( vectorFormFactor );
	return vec3( result );
}
#if defined( USE_SHEEN )
float D_Charlie( float roughness, float dotNH ) {
	float alpha = pow2( roughness );
	float invAlpha = 1.0 / alpha;
	float cos2h = dotNH * dotNH;
	float sin2h = max( 1.0 - cos2h, 0.0078125 );
	return ( 2.0 + invAlpha ) * pow( sin2h, invAlpha * 0.5 ) / ( 2.0 * PI );
}
float V_Neubelt( float dotNV, float dotNL ) {
	return saturate( 1.0 / ( 4.0 * ( dotNL + dotNV - dotNL * dotNV ) ) );
}
vec3 BRDF_Sheen( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, vec3 sheenColor, const in float sheenRoughness ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float D = D_Charlie( sheenRoughness, dotNH );
	float V = V_Neubelt( dotNV, dotNL );
	return sheenColor * ( D * V );
}
#endif
float IBLSheenBRDF( const in vec3 normal, const in vec3 viewDir, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	float r2 = roughness * roughness;
	float a = roughness < 0.25 ? -339.2 * r2 + 161.4 * roughness - 25.9 : -8.48 * r2 + 14.3 * roughness - 9.95;
	float b = roughness < 0.25 ? 44.0 * r2 - 23.7 * roughness + 3.26 : 1.97 * r2 - 3.27 * roughness + 0.72;
	float DG = exp( a * dotNV + b ) + ( roughness < 0.25 ? 0.0 : 0.1 * ( roughness - 0.25 ) );
	return saturate( DG * RECIPROCAL_PI );
}
vec2 DFGApprox( const in vec3 normal, const in vec3 viewDir, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	const vec4 c0 = vec4( - 1, - 0.0275, - 0.572, 0.022 );
	const vec4 c1 = vec4( 1, 0.0425, 1.04, - 0.04 );
	vec4 r = roughness * c0 + c1;
	float a004 = min( r.x * r.x, exp2( - 9.28 * dotNV ) ) * r.x + r.y;
	vec2 fab = vec2( - 1.04, 1.04 ) * a004 + r.zw;
	return fab;
}
vec3 EnvironmentBRDF( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float roughness ) {
	vec2 fab = DFGApprox( normal, viewDir, roughness );
	return specularColor * fab.x + specularF90 * fab.y;
}
#ifdef USE_IRIDESCENCE
void computeMultiscatteringIridescence( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float iridescence, const in vec3 iridescenceF0, const in float roughness, inout vec3 singleScatter, inout vec3 multiScatter ) {
#else
void computeMultiscattering( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float roughness, inout vec3 singleScatter, inout vec3 multiScatter ) {
#endif
	vec2 fab = DFGApprox( normal, viewDir, roughness );
	#ifdef USE_IRIDESCENCE
		vec3 Fr = mix( specularColor, iridescenceF0, iridescence );
	#else
		vec3 Fr = specularColor;
	#endif
	vec3 FssEss = Fr * fab.x + specularF90 * fab.y;
	float Ess = fab.x + fab.y;
	float Ems = 1.0 - Ess;
	vec3 Favg = Fr + ( 1.0 - Fr ) * 0.047619;	vec3 Fms = FssEss * Favg / ( 1.0 - Ems * Favg );
	singleScatter += FssEss;
	multiScatter += Fms * Ems;
}
#if NUM_RECT_AREA_LIGHTS > 0
	void RE_Direct_RectArea_Physical( const in RectAreaLight rectAreaLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
		vec3 normal = geometryNormal;
		vec3 viewDir = geometryViewDir;
		vec3 position = geometryPosition;
		vec3 lightPos = rectAreaLight.position;
		vec3 halfWidth = rectAreaLight.halfWidth;
		vec3 halfHeight = rectAreaLight.halfHeight;
		vec3 lightColor = rectAreaLight.color;
		float roughness = material.roughness;
		vec3 rectCoords[ 4 ];
		rectCoords[ 0 ] = lightPos + halfWidth - halfHeight;		rectCoords[ 1 ] = lightPos - halfWidth - halfHeight;
		rectCoords[ 2 ] = lightPos - halfWidth + halfHeight;
		rectCoords[ 3 ] = lightPos + halfWidth + halfHeight;
		vec2 uv = LTC_Uv( normal, viewDir, roughness );
		vec4 t1 = texture2D( ltc_1, uv );
		vec4 t2 = texture2D( ltc_2, uv );
		mat3 mInv = mat3(
			vec3( t1.x, 0, t1.y ),
			vec3(    0, 1,    0 ),
			vec3( t1.z, 0, t1.w )
		);
		vec3 fresnel = ( material.specularColor * t2.x + ( vec3( 1.0 ) - material.specularColor ) * t2.y );
		reflectedLight.directSpecular += lightColor * fresnel * LTC_Evaluate( normal, viewDir, position, mInv, rectCoords );
		reflectedLight.directDiffuse += lightColor * material.diffuseColor * LTC_Evaluate( normal, viewDir, position, mat3( 1.0 ), rectCoords );
	}
#endif
void RE_Direct_Physical( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	#ifdef USE_CLEARCOAT
		float dotNLcc = saturate( dot( geometryClearcoatNormal, directLight.direction ) );
		vec3 ccIrradiance = dotNLcc * directLight.color;
		clearcoatSpecularDirect += ccIrradiance * BRDF_GGX_Clearcoat( directLight.direction, geometryViewDir, geometryClearcoatNormal, material );
	#endif
	#ifdef USE_SHEEN
		sheenSpecularDirect += irradiance * BRDF_Sheen( directLight.direction, geometryViewDir, geometryNormal, material.sheenColor, material.sheenRoughness );
	#endif
	reflectedLight.directSpecular += irradiance * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material );
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Physical( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectSpecular_Physical( const in vec3 radiance, const in vec3 irradiance, const in vec3 clearcoatRadiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight) {
	#ifdef USE_CLEARCOAT
		clearcoatSpecularIndirect += clearcoatRadiance * EnvironmentBRDF( geometryClearcoatNormal, geometryViewDir, material.clearcoatF0, material.clearcoatF90, material.clearcoatRoughness );
	#endif
	#ifdef USE_SHEEN
		sheenSpecularIndirect += irradiance * material.sheenColor * IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness );
	#endif
	vec3 singleScattering = vec3( 0.0 );
	vec3 multiScattering = vec3( 0.0 );
	vec3 cosineWeightedIrradiance = irradiance * RECIPROCAL_PI;
	#ifdef USE_IRIDESCENCE
		computeMultiscatteringIridescence( geometryNormal, geometryViewDir, material.specularColor, material.specularF90, material.iridescence, material.iridescenceFresnel, material.roughness, singleScattering, multiScattering );
	#else
		computeMultiscattering( geometryNormal, geometryViewDir, material.specularColor, material.specularF90, material.roughness, singleScattering, multiScattering );
	#endif
	vec3 totalScattering = singleScattering + multiScattering;
	vec3 diffuse = material.diffuseColor * ( 1.0 - max( max( totalScattering.r, totalScattering.g ), totalScattering.b ) );
	reflectedLight.indirectSpecular += radiance * singleScattering;
	reflectedLight.indirectSpecular += multiScattering * cosineWeightedIrradiance;
	reflectedLight.indirectDiffuse += diffuse * cosineWeightedIrradiance;
}
#define RE_Direct				RE_Direct_Physical
#define RE_Direct_RectArea		RE_Direct_RectArea_Physical
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Physical
#define RE_IndirectSpecular		RE_IndirectSpecular_Physical
float computeSpecularOcclusion( const in float dotNV, const in float ambientOcclusion, const in float roughness ) {
	return saturate( pow( dotNV + ambientOcclusion, exp2( - 16.0 * roughness - 1.0 ) ) - 1.0 + ambientOcclusion );
}`,qf=`
vec3 geometryPosition = - vViewPosition;
vec3 geometryNormal = normal;
vec3 geometryViewDir = ( isOrthographic ) ? vec3( 0, 0, 1 ) : normalize( vViewPosition );
vec3 geometryClearcoatNormal = vec3( 0.0 );
#ifdef USE_CLEARCOAT
	geometryClearcoatNormal = clearcoatNormal;
#endif
#ifdef USE_IRIDESCENCE
	float dotNVi = saturate( dot( normal, geometryViewDir ) );
	if ( material.iridescenceThickness == 0.0 ) {
		material.iridescence = 0.0;
	} else {
		material.iridescence = saturate( material.iridescence );
	}
	if ( material.iridescence > 0.0 ) {
		material.iridescenceFresnel = evalIridescence( 1.0, material.iridescenceIOR, dotNVi, material.iridescenceThickness, material.specularColor );
		material.iridescenceF0 = Schlick_to_F0( material.iridescenceFresnel, 1.0, dotNVi );
	}
#endif
IncidentLight directLight;
#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )
	PointLight pointLight;
	#if defined( USE_SHADOWMAP ) && NUM_POINT_LIGHT_SHADOWS > 0
	PointLightShadow pointLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHTS; i ++ ) {
		pointLight = pointLights[ i ];
		getPointLightInfo( pointLight, geometryPosition, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_POINT_LIGHT_SHADOWS )
		pointLightShadow = pointLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getPointShadow( pointShadowMap[ i ], pointLightShadow.shadowMapSize, pointLightShadow.shadowIntensity, pointLightShadow.shadowBias, pointLightShadow.shadowRadius, vPointShadowCoord[ i ], pointLightShadow.shadowCameraNear, pointLightShadow.shadowCameraFar ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )
	SpotLight spotLight;
	vec4 spotColor;
	vec3 spotLightCoord;
	bool inSpotLightMap;
	#if defined( USE_SHADOWMAP ) && NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHTS; i ++ ) {
		spotLight = spotLights[ i ];
		getSpotLightInfo( spotLight, geometryPosition, directLight );
		#if ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#define SPOT_LIGHT_MAP_INDEX UNROLLED_LOOP_INDEX
		#elif ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		#define SPOT_LIGHT_MAP_INDEX NUM_SPOT_LIGHT_MAPS
		#else
		#define SPOT_LIGHT_MAP_INDEX ( UNROLLED_LOOP_INDEX - NUM_SPOT_LIGHT_SHADOWS + NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#endif
		#if ( SPOT_LIGHT_MAP_INDEX < NUM_SPOT_LIGHT_MAPS )
			spotLightCoord = vSpotLightCoord[ i ].xyz / vSpotLightCoord[ i ].w;
			inSpotLightMap = all( lessThan( abs( spotLightCoord * 2. - 1. ), vec3( 1.0 ) ) );
			spotColor = texture2D( spotLightMap[ SPOT_LIGHT_MAP_INDEX ], spotLightCoord.xy );
			directLight.color = inSpotLightMap ? directLight.color * spotColor.rgb : directLight.color;
		#endif
		#undef SPOT_LIGHT_MAP_INDEX
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		spotLightShadow = spotLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( spotShadowMap[ i ], spotLightShadow.shadowMapSize, spotLightShadow.shadowIntensity, spotLightShadow.shadowBias, spotLightShadow.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )
	DirectionalLight directionalLight;
	#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
		directionalLight = directionalLights[ i ];
		getDirectionalLightInfo( directionalLight, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
		directionalLightShadow = directionalLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowIntensity, directionalLightShadow.shadowBias, directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_RECT_AREA_LIGHTS > 0 ) && defined( RE_Direct_RectArea )
	RectAreaLight rectAreaLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_RECT_AREA_LIGHTS; i ++ ) {
		rectAreaLight = rectAreaLights[ i ];
		RE_Direct_RectArea( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if defined( RE_IndirectDiffuse )
	vec3 iblIrradiance = vec3( 0.0 );
	vec3 irradiance = getAmbientLightIrradiance( ambientLightColor );
	#if defined( USE_LIGHT_PROBES )
		irradiance += getLightProbeIrradiance( lightProbe, geometryNormal );
	#endif
	#if ( NUM_HEMI_LIGHTS > 0 )
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) {
			irradiance += getHemisphereLightIrradiance( hemisphereLights[ i ], geometryNormal );
		}
		#pragma unroll_loop_end
	#endif
#endif
#if defined( RE_IndirectSpecular )
	vec3 radiance = vec3( 0.0 );
	vec3 clearcoatRadiance = vec3( 0.0 );
#endif`,Yf=`#if defined( RE_IndirectDiffuse )
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
		irradiance += lightMapIrradiance;
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD ) && defined( ENVMAP_TYPE_CUBE_UV )
		iblIrradiance += getIBLIrradiance( geometryNormal );
	#endif
#endif
#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
	#ifdef USE_ANISOTROPY
		radiance += getIBLAnisotropyRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
	#else
		radiance += getIBLRadiance( geometryViewDir, geometryNormal, material.roughness );
	#endif
	#ifdef USE_CLEARCOAT
		clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness );
	#endif
#endif`,Zf=`#if defined( RE_IndirectDiffuse )
	RE_IndirectDiffuse( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif
#if defined( RE_IndirectSpecular )
	RE_IndirectSpecular( radiance, iblIrradiance, clearcoatRadiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif`,Jf=`#if defined( USE_LOGARITHMIC_DEPTH_BUFFER )
	gl_FragDepth = vIsPerspective == 0.0 ? gl_FragCoord.z : log2( vFragDepth ) * logDepthBufFC * 0.5;
#endif`,$f=`#if defined( USE_LOGARITHMIC_DEPTH_BUFFER )
	uniform float logDepthBufFC;
	varying float vFragDepth;
	varying float vIsPerspective;
#endif`,Kf=`#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
	varying float vFragDepth;
	varying float vIsPerspective;
#endif`,Qf=`#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
	vFragDepth = 1.0 + gl_Position.w;
	vIsPerspective = float( isPerspectiveMatrix( projectionMatrix ) );
#endif`,jf=`#ifdef USE_MAP
	vec4 sampledDiffuseColor = texture2D( map, vMapUv );
	#ifdef DECODE_VIDEO_TEXTURE
		sampledDiffuseColor = sRGBTransferEOTF( sampledDiffuseColor );
	#endif
	diffuseColor *= sampledDiffuseColor;
#endif`,td=`#ifdef USE_MAP
	uniform sampler2D map;
#endif`,ed=`#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
	#if defined( USE_POINTS_UV )
		vec2 uv = vUv;
	#else
		vec2 uv = ( uvTransform * vec3( gl_PointCoord.x, 1.0 - gl_PointCoord.y, 1 ) ).xy;
	#endif
#endif
#ifdef USE_MAP
	diffuseColor *= texture2D( map, uv );
#endif
#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, uv ).g;
#endif`,nd=`#if defined( USE_POINTS_UV )
	varying vec2 vUv;
#else
	#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
		uniform mat3 uvTransform;
	#endif
#endif
#ifdef USE_MAP
	uniform sampler2D map;
#endif
#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,id=`float metalnessFactor = metalness;
#ifdef USE_METALNESSMAP
	vec4 texelMetalness = texture2D( metalnessMap, vMetalnessMapUv );
	metalnessFactor *= texelMetalness.b;
#endif`,sd=`#ifdef USE_METALNESSMAP
	uniform sampler2D metalnessMap;
#endif`,rd=`#ifdef USE_INSTANCING_MORPH
	float morphTargetInfluences[ MORPHTARGETS_COUNT ];
	float morphTargetBaseInfluence = texelFetch( morphTexture, ivec2( 0, gl_InstanceID ), 0 ).r;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		morphTargetInfluences[i] =  texelFetch( morphTexture, ivec2( i + 1, gl_InstanceID ), 0 ).r;
	}
#endif`,od=`#if defined( USE_MORPHCOLORS )
	vColor *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		#if defined( USE_COLOR_ALPHA )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor += getMorph( gl_VertexID, i, 2 ) * morphTargetInfluences[ i ];
		#elif defined( USE_COLOR )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor += getMorph( gl_VertexID, i, 2 ).rgb * morphTargetInfluences[ i ];
		#endif
	}
#endif`,ad=`#ifdef USE_MORPHNORMALS
	objectNormal *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		if ( morphTargetInfluences[ i ] != 0.0 ) objectNormal += getMorph( gl_VertexID, i, 1 ).xyz * morphTargetInfluences[ i ];
	}
#endif`,cd=`#ifdef USE_MORPHTARGETS
	#ifndef USE_INSTANCING_MORPH
		uniform float morphTargetBaseInfluence;
		uniform float morphTargetInfluences[ MORPHTARGETS_COUNT ];
	#endif
	uniform sampler2DArray morphTargetsTexture;
	uniform ivec2 morphTargetsTextureSize;
	vec4 getMorph( const in int vertexIndex, const in int morphTargetIndex, const in int offset ) {
		int texelIndex = vertexIndex * MORPHTARGETS_TEXTURE_STRIDE + offset;
		int y = texelIndex / morphTargetsTextureSize.x;
		int x = texelIndex - y * morphTargetsTextureSize.x;
		ivec3 morphUV = ivec3( x, y, morphTargetIndex );
		return texelFetch( morphTargetsTexture, morphUV, 0 );
	}
#endif`,ld=`#ifdef USE_MORPHTARGETS
	transformed *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		if ( morphTargetInfluences[ i ] != 0.0 ) transformed += getMorph( gl_VertexID, i, 0 ).xyz * morphTargetInfluences[ i ];
	}
#endif`,hd=`float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;
#ifdef FLAT_SHADED
	vec3 fdx = dFdx( vViewPosition );
	vec3 fdy = dFdy( vViewPosition );
	vec3 normal = normalize( cross( fdx, fdy ) );
#else
	vec3 normal = normalize( vNormal );
	#ifdef DOUBLE_SIDED
		normal *= faceDirection;
	#endif
#endif
#if defined( USE_NORMALMAP_TANGENTSPACE ) || defined( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY )
	#ifdef USE_TANGENT
		mat3 tbn = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn = getTangentFrame( - vViewPosition, normal,
		#if defined( USE_NORMALMAP )
			vNormalMapUv
		#elif defined( USE_CLEARCOAT_NORMALMAP )
			vClearcoatNormalMapUv
		#else
			vUv
		#endif
		);
	#endif
	#if defined( DOUBLE_SIDED ) && ! defined( FLAT_SHADED )
		tbn[0] *= faceDirection;
		tbn[1] *= faceDirection;
	#endif
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	#ifdef USE_TANGENT
		mat3 tbn2 = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn2 = getTangentFrame( - vViewPosition, normal, vClearcoatNormalMapUv );
	#endif
	#if defined( DOUBLE_SIDED ) && ! defined( FLAT_SHADED )
		tbn2[0] *= faceDirection;
		tbn2[1] *= faceDirection;
	#endif
#endif
vec3 nonPerturbedNormal = normal;`,ud=`#ifdef USE_NORMALMAP_OBJECTSPACE
	normal = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	#ifdef FLIP_SIDED
		normal = - normal;
	#endif
	#ifdef DOUBLE_SIDED
		normal = normal * faceDirection;
	#endif
	normal = normalize( normalMatrix * normal );
#elif defined( USE_NORMALMAP_TANGENTSPACE )
	vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	mapN.xy *= normalScale;
	normal = normalize( tbn * mapN );
#elif defined( USE_BUMPMAP )
	normal = perturbNormalArb( - vViewPosition, normal, dHdxy_fwd(), faceDirection );
#endif`,fd=`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,dd=`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,pd=`#ifndef FLAT_SHADED
	vNormal = normalize( transformedNormal );
	#ifdef USE_TANGENT
		vTangent = normalize( transformedTangent );
		vBitangent = normalize( cross( vNormal, vTangent ) * tangent.w );
	#endif
#endif`,md=`#ifdef USE_NORMALMAP
	uniform sampler2D normalMap;
	uniform vec2 normalScale;
#endif
#ifdef USE_NORMALMAP_OBJECTSPACE
	uniform mat3 normalMatrix;
#endif
#if ! defined ( USE_TANGENT ) && ( defined ( USE_NORMALMAP_TANGENTSPACE ) || defined ( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY ) )
	mat3 getTangentFrame( vec3 eye_pos, vec3 surf_norm, vec2 uv ) {
		vec3 q0 = dFdx( eye_pos.xyz );
		vec3 q1 = dFdy( eye_pos.xyz );
		vec2 st0 = dFdx( uv.st );
		vec2 st1 = dFdy( uv.st );
		vec3 N = surf_norm;
		vec3 q1perp = cross( q1, N );
		vec3 q0perp = cross( N, q0 );
		vec3 T = q1perp * st0.x + q0perp * st1.x;
		vec3 B = q1perp * st0.y + q0perp * st1.y;
		float det = max( dot( T, T ), dot( B, B ) );
		float scale = ( det == 0.0 ) ? 0.0 : inversesqrt( det );
		return mat3( T * scale, B * scale, N );
	}
#endif`,gd=`#ifdef USE_CLEARCOAT
	vec3 clearcoatNormal = nonPerturbedNormal;
#endif`,_d=`#ifdef USE_CLEARCOAT_NORMALMAP
	vec3 clearcoatMapN = texture2D( clearcoatNormalMap, vClearcoatNormalMapUv ).xyz * 2.0 - 1.0;
	clearcoatMapN.xy *= clearcoatNormalScale;
	clearcoatNormal = normalize( tbn2 * clearcoatMapN );
#endif`,xd=`#ifdef USE_CLEARCOATMAP
	uniform sampler2D clearcoatMap;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform sampler2D clearcoatNormalMap;
	uniform vec2 clearcoatNormalScale;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform sampler2D clearcoatRoughnessMap;
#endif`,yd=`#ifdef USE_IRIDESCENCEMAP
	uniform sampler2D iridescenceMap;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform sampler2D iridescenceThicknessMap;
#endif`,vd=`#ifdef OPAQUE
diffuseColor.a = 1.0;
#endif
#ifdef USE_TRANSMISSION
diffuseColor.a *= material.transmissionAlpha;
#endif
gl_FragColor = vec4( outgoingLight, diffuseColor.a );`,Md=`vec3 packNormalToRGB( const in vec3 normal ) {
	return normalize( normal ) * 0.5 + 0.5;
}
vec3 unpackRGBToNormal( const in vec3 rgb ) {
	return 2.0 * rgb.xyz - 1.0;
}
const float PackUpscale = 256. / 255.;const float UnpackDownscale = 255. / 256.;const float ShiftRight8 = 1. / 256.;
const float Inv255 = 1. / 255.;
const vec4 PackFactors = vec4( 1.0, 256.0, 256.0 * 256.0, 256.0 * 256.0 * 256.0 );
const vec2 UnpackFactors2 = vec2( UnpackDownscale, 1.0 / PackFactors.g );
const vec3 UnpackFactors3 = vec3( UnpackDownscale / PackFactors.rg, 1.0 / PackFactors.b );
const vec4 UnpackFactors4 = vec4( UnpackDownscale / PackFactors.rgb, 1.0 / PackFactors.a );
vec4 packDepthToRGBA( const in float v ) {
	if( v <= 0.0 )
		return vec4( 0., 0., 0., 0. );
	if( v >= 1.0 )
		return vec4( 1., 1., 1., 1. );
	float vuf;
	float af = modf( v * PackFactors.a, vuf );
	float bf = modf( vuf * ShiftRight8, vuf );
	float gf = modf( vuf * ShiftRight8, vuf );
	return vec4( vuf * Inv255, gf * PackUpscale, bf * PackUpscale, af );
}
vec3 packDepthToRGB( const in float v ) {
	if( v <= 0.0 )
		return vec3( 0., 0., 0. );
	if( v >= 1.0 )
		return vec3( 1., 1., 1. );
	float vuf;
	float bf = modf( v * PackFactors.b, vuf );
	float gf = modf( vuf * ShiftRight8, vuf );
	return vec3( vuf * Inv255, gf * PackUpscale, bf );
}
vec2 packDepthToRG( const in float v ) {
	if( v <= 0.0 )
		return vec2( 0., 0. );
	if( v >= 1.0 )
		return vec2( 1., 1. );
	float vuf;
	float gf = modf( v * 256., vuf );
	return vec2( vuf * Inv255, gf );
}
float unpackRGBAToDepth( const in vec4 v ) {
	return dot( v, UnpackFactors4 );
}
float unpackRGBToDepth( const in vec3 v ) {
	return dot( v, UnpackFactors3 );
}
float unpackRGToDepth( const in vec2 v ) {
	return v.r * UnpackFactors2.r + v.g * UnpackFactors2.g;
}
vec4 pack2HalfToRGBA( const in vec2 v ) {
	vec4 r = vec4( v.x, fract( v.x * 255.0 ), v.y, fract( v.y * 255.0 ) );
	return vec4( r.x - r.y / 255.0, r.y, r.z - r.w / 255.0, r.w );
}
vec2 unpackRGBATo2Half( const in vec4 v ) {
	return vec2( v.x + ( v.y / 255.0 ), v.z + ( v.w / 255.0 ) );
}
float viewZToOrthographicDepth( const in float viewZ, const in float near, const in float far ) {
	return ( viewZ + near ) / ( near - far );
}
float orthographicDepthToViewZ( const in float depth, const in float near, const in float far ) {
	return depth * ( near - far ) - near;
}
float viewZToPerspectiveDepth( const in float viewZ, const in float near, const in float far ) {
	return ( ( near + viewZ ) * far ) / ( ( far - near ) * viewZ );
}
float perspectiveDepthToViewZ( const in float depth, const in float near, const in float far ) {
	return ( near * far ) / ( ( far - near ) * depth - far );
}`,Sd=`#ifdef PREMULTIPLIED_ALPHA
	gl_FragColor.rgb *= gl_FragColor.a;
#endif`,bd=`vec4 mvPosition = vec4( transformed, 1.0 );
#ifdef USE_BATCHING
	mvPosition = batchingMatrix * mvPosition;
#endif
#ifdef USE_INSTANCING
	mvPosition = instanceMatrix * mvPosition;
#endif
mvPosition = modelViewMatrix * mvPosition;
gl_Position = projectionMatrix * mvPosition;`,Td=`#ifdef DITHERING
	gl_FragColor.rgb = dithering( gl_FragColor.rgb );
#endif`,wd=`#ifdef DITHERING
	vec3 dithering( vec3 color ) {
		float grid_position = rand( gl_FragCoord.xy );
		vec3 dither_shift_RGB = vec3( 0.25 / 255.0, -0.25 / 255.0, 0.25 / 255.0 );
		dither_shift_RGB = mix( 2.0 * dither_shift_RGB, -2.0 * dither_shift_RGB, grid_position );
		return color + dither_shift_RGB;
	}
#endif`,Ed=`float roughnessFactor = roughness;
#ifdef USE_ROUGHNESSMAP
	vec4 texelRoughness = texture2D( roughnessMap, vRoughnessMapUv );
	roughnessFactor *= texelRoughness.g;
#endif`,Ad=`#ifdef USE_ROUGHNESSMAP
	uniform sampler2D roughnessMap;
#endif`,Cd=`#if NUM_SPOT_LIGHT_COORDS > 0
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#if NUM_SPOT_LIGHT_MAPS > 0
	uniform sampler2D spotLightMap[ NUM_SPOT_LIGHT_MAPS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
		uniform sampler2D directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		uniform sampler2D spotShadowMap[ NUM_SPOT_LIGHT_SHADOWS ];
		struct SpotLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		uniform sampler2D pointShadowMap[ NUM_POINT_LIGHT_SHADOWS ];
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
	float texture2DCompare( sampler2D depths, vec2 uv, float compare ) {
		float depth = unpackRGBAToDepth( texture2D( depths, uv ) );
		#ifdef USE_REVERSED_DEPTH_BUFFER
			return step( depth, compare );
		#else
			return step( compare, depth );
		#endif
	}
	vec2 texture2DDistribution( sampler2D shadow, vec2 uv ) {
		return unpackRGBATo2Half( texture2D( shadow, uv ) );
	}
	float VSMShadow( sampler2D shadow, vec2 uv, float compare ) {
		float occlusion = 1.0;
		vec2 distribution = texture2DDistribution( shadow, uv );
		#ifdef USE_REVERSED_DEPTH_BUFFER
			float hard_shadow = step( distribution.x, compare );
		#else
			float hard_shadow = step( compare, distribution.x );
		#endif
		if ( hard_shadow != 1.0 ) {
			float distance = compare - distribution.x;
			float variance = max( 0.00000, distribution.y * distribution.y );
			float softness_probability = variance / (variance + distance * distance );			softness_probability = clamp( ( softness_probability - 0.3 ) / ( 0.95 - 0.3 ), 0.0, 1.0 );			occlusion = clamp( max( hard_shadow, softness_probability ), 0.0, 1.0 );
		}
		return occlusion;
	}
	float getShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
		float shadow = 1.0;
		shadowCoord.xyz /= shadowCoord.w;
		shadowCoord.z += shadowBias;
		bool inFrustum = shadowCoord.x >= 0.0 && shadowCoord.x <= 1.0 && shadowCoord.y >= 0.0 && shadowCoord.y <= 1.0;
		bool frustumTest = inFrustum && shadowCoord.z <= 1.0;
		if ( frustumTest ) {
		#if defined( SHADOWMAP_TYPE_PCF )
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			float dx0 = - texelSize.x * shadowRadius;
			float dy0 = - texelSize.y * shadowRadius;
			float dx1 = + texelSize.x * shadowRadius;
			float dy1 = + texelSize.y * shadowRadius;
			float dx2 = dx0 / 2.0;
			float dy2 = dy0 / 2.0;
			float dx3 = dx1 / 2.0;
			float dy3 = dy1 / 2.0;
			shadow = (
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, dy0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, dy2 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy, shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx2, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx3, dy3 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx0, dy1 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( 0.0, dy1 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, shadowCoord.xy + vec2( dx1, dy1 ), shadowCoord.z )
			) * ( 1.0 / 17.0 );
		#elif defined( SHADOWMAP_TYPE_PCF_SOFT )
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			float dx = texelSize.x;
			float dy = texelSize.y;
			vec2 uv = shadowCoord.xy;
			vec2 f = fract( uv * shadowMapSize + 0.5 );
			uv -= f * texelSize;
			shadow = (
				texture2DCompare( shadowMap, uv, shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + vec2( dx, 0.0 ), shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + vec2( 0.0, dy ), shadowCoord.z ) +
				texture2DCompare( shadowMap, uv + texelSize, shadowCoord.z ) +
				mix( texture2DCompare( shadowMap, uv + vec2( -dx, 0.0 ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, 0.0 ), shadowCoord.z ),
					 f.x ) +
				mix( texture2DCompare( shadowMap, uv + vec2( -dx, dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, dy ), shadowCoord.z ),
					 f.x ) +
				mix( texture2DCompare( shadowMap, uv + vec2( 0.0, -dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( 0.0, 2.0 * dy ), shadowCoord.z ),
					 f.y ) +
				mix( texture2DCompare( shadowMap, uv + vec2( dx, -dy ), shadowCoord.z ),
					 texture2DCompare( shadowMap, uv + vec2( dx, 2.0 * dy ), shadowCoord.z ),
					 f.y ) +
				mix( mix( texture2DCompare( shadowMap, uv + vec2( -dx, -dy ), shadowCoord.z ),
						  texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, -dy ), shadowCoord.z ),
						  f.x ),
					 mix( texture2DCompare( shadowMap, uv + vec2( -dx, 2.0 * dy ), shadowCoord.z ),
						  texture2DCompare( shadowMap, uv + vec2( 2.0 * dx, 2.0 * dy ), shadowCoord.z ),
						  f.x ),
					 f.y )
			) * ( 1.0 / 9.0 );
		#elif defined( SHADOWMAP_TYPE_VSM )
			shadow = VSMShadow( shadowMap, shadowCoord.xy, shadowCoord.z );
		#else
			shadow = texture2DCompare( shadowMap, shadowCoord.xy, shadowCoord.z );
		#endif
		}
		return mix( 1.0, shadow, shadowIntensity );
	}
	vec2 cubeToUV( vec3 v, float texelSizeY ) {
		vec3 absV = abs( v );
		float scaleToCube = 1.0 / max( absV.x, max( absV.y, absV.z ) );
		absV *= scaleToCube;
		v *= scaleToCube * ( 1.0 - 2.0 * texelSizeY );
		vec2 planar = v.xy;
		float almostATexel = 1.5 * texelSizeY;
		float almostOne = 1.0 - almostATexel;
		if ( absV.z >= almostOne ) {
			if ( v.z > 0.0 )
				planar.x = 4.0 - v.x;
		} else if ( absV.x >= almostOne ) {
			float signX = sign( v.x );
			planar.x = v.z * signX + 2.0 * signX;
		} else if ( absV.y >= almostOne ) {
			float signY = sign( v.y );
			planar.x = v.x + 2.0 * signY + 2.0;
			planar.y = v.z * signY - 2.0;
		}
		return vec2( 0.125, 0.25 ) * planar + vec2( 0.375, 0.75 );
	}
	float getPointShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord, float shadowCameraNear, float shadowCameraFar ) {
		float shadow = 1.0;
		vec3 lightToPosition = shadowCoord.xyz;

		float lightToPositionLength = length( lightToPosition );
		if ( lightToPositionLength - shadowCameraFar <= 0.0 && lightToPositionLength - shadowCameraNear >= 0.0 ) {
			float dp = ( lightToPositionLength - shadowCameraNear ) / ( shadowCameraFar - shadowCameraNear );			dp += shadowBias;
			vec3 bd3D = normalize( lightToPosition );
			vec2 texelSize = vec2( 1.0 ) / ( shadowMapSize * vec2( 4.0, 2.0 ) );
			#if defined( SHADOWMAP_TYPE_PCF ) || defined( SHADOWMAP_TYPE_PCF_SOFT ) || defined( SHADOWMAP_TYPE_VSM )
				vec2 offset = vec2( - 1, 1 ) * shadowRadius * texelSize.y;
				shadow = (
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xyy, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yyy, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xyx, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yyx, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xxy, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yxy, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.xxx, texelSize.y ), dp ) +
					texture2DCompare( shadowMap, cubeToUV( bd3D + offset.yxx, texelSize.y ), dp )
				) * ( 1.0 / 9.0 );
			#else
				shadow = texture2DCompare( shadowMap, cubeToUV( bd3D, texelSize.y ), dp );
			#endif
		}
		return mix( 1.0, shadow, shadowIntensity );
	}
#endif`,Rd=`#if NUM_SPOT_LIGHT_COORDS > 0
	uniform mat4 spotLightMatrix[ NUM_SPOT_LIGHT_COORDS ];
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
		uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		struct SpotLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		uniform mat4 pointShadowMatrix[ NUM_POINT_LIGHT_SHADOWS ];
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
#endif`,Id=`#if ( defined( USE_SHADOWMAP ) && ( NUM_DIR_LIGHT_SHADOWS > 0 || NUM_POINT_LIGHT_SHADOWS > 0 ) ) || ( NUM_SPOT_LIGHT_COORDS > 0 )
	vec3 shadowWorldNormal = inverseTransformDirection( transformedNormal, viewMatrix );
	vec4 shadowWorldPosition;
#endif
#if defined( USE_SHADOWMAP )
	#if NUM_DIR_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * directionalLightShadows[ i ].shadowNormalBias, 0 );
			vDirectionalShadowCoord[ i ] = directionalShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * pointLightShadows[ i ].shadowNormalBias, 0 );
			vPointShadowCoord[ i ] = pointShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
#endif
#if NUM_SPOT_LIGHT_COORDS > 0
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_COORDS; i ++ ) {
		shadowWorldPosition = worldPosition;
		#if ( defined( USE_SHADOWMAP ) && UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
			shadowWorldPosition.xyz += shadowWorldNormal * spotLightShadows[ i ].shadowNormalBias;
		#endif
		vSpotLightCoord[ i ] = spotLightMatrix[ i ] * shadowWorldPosition;
	}
	#pragma unroll_loop_end
#endif`,Pd=`float getShadowMask() {
	float shadow = 1.0;
	#ifdef USE_SHADOWMAP
	#if NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
		directionalLight = directionalLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( directionalShadowMap[ i ], directionalLight.shadowMapSize, directionalLight.shadowIntensity, directionalLight.shadowBias, directionalLight.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_SHADOWS; i ++ ) {
		spotLight = spotLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( spotShadowMap[ i ], spotLight.shadowMapSize, spotLight.shadowIntensity, spotLight.shadowBias, spotLight.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
	PointLightShadow pointLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
		pointLight = pointLightShadows[ i ];
		shadow *= receiveShadow ? getPointShadow( pointShadowMap[ i ], pointLight.shadowMapSize, pointLight.shadowIntensity, pointLight.shadowBias, pointLight.shadowRadius, vPointShadowCoord[ i ], pointLight.shadowCameraNear, pointLight.shadowCameraFar ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#endif
	return shadow;
}`,Ld=`#ifdef USE_SKINNING
	mat4 boneMatX = getBoneMatrix( skinIndex.x );
	mat4 boneMatY = getBoneMatrix( skinIndex.y );
	mat4 boneMatZ = getBoneMatrix( skinIndex.z );
	mat4 boneMatW = getBoneMatrix( skinIndex.w );
#endif`,Dd=`#ifdef USE_SKINNING
	uniform mat4 bindMatrix;
	uniform mat4 bindMatrixInverse;
	uniform highp sampler2D boneTexture;
	mat4 getBoneMatrix( const in float i ) {
		int size = textureSize( boneTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( boneTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( boneTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( boneTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( boneTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
#endif`,Ud=`#ifdef USE_SKINNING
	vec4 skinVertex = bindMatrix * vec4( transformed, 1.0 );
	vec4 skinned = vec4( 0.0 );
	skinned += boneMatX * skinVertex * skinWeight.x;
	skinned += boneMatY * skinVertex * skinWeight.y;
	skinned += boneMatZ * skinVertex * skinWeight.z;
	skinned += boneMatW * skinVertex * skinWeight.w;
	transformed = ( bindMatrixInverse * skinned ).xyz;
#endif`,Nd=`#ifdef USE_SKINNING
	mat4 skinMatrix = mat4( 0.0 );
	skinMatrix += skinWeight.x * boneMatX;
	skinMatrix += skinWeight.y * boneMatY;
	skinMatrix += skinWeight.z * boneMatZ;
	skinMatrix += skinWeight.w * boneMatW;
	skinMatrix = bindMatrixInverse * skinMatrix * bindMatrix;
	objectNormal = vec4( skinMatrix * vec4( objectNormal, 0.0 ) ).xyz;
	#ifdef USE_TANGENT
		objectTangent = vec4( skinMatrix * vec4( objectTangent, 0.0 ) ).xyz;
	#endif
#endif`,Fd=`float specularStrength;
#ifdef USE_SPECULARMAP
	vec4 texelSpecular = texture2D( specularMap, vSpecularMapUv );
	specularStrength = texelSpecular.r;
#else
	specularStrength = 1.0;
#endif`,Od=`#ifdef USE_SPECULARMAP
	uniform sampler2D specularMap;
#endif`,Bd=`#if defined( TONE_MAPPING )
	gl_FragColor.rgb = toneMapping( gl_FragColor.rgb );
#endif`,zd=`#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
uniform float toneMappingExposure;
vec3 LinearToneMapping( vec3 color ) {
	return saturate( toneMappingExposure * color );
}
vec3 ReinhardToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	return saturate( color / ( vec3( 1.0 ) + color ) );
}
vec3 CineonToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	color = max( vec3( 0.0 ), color - 0.004 );
	return pow( ( color * ( 6.2 * color + 0.5 ) ) / ( color * ( 6.2 * color + 1.7 ) + 0.06 ), vec3( 2.2 ) );
}
vec3 RRTAndODTFit( vec3 v ) {
	vec3 a = v * ( v + 0.0245786 ) - 0.000090537;
	vec3 b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
	return a / b;
}
vec3 ACESFilmicToneMapping( vec3 color ) {
	const mat3 ACESInputMat = mat3(
		vec3( 0.59719, 0.07600, 0.02840 ),		vec3( 0.35458, 0.90834, 0.13383 ),
		vec3( 0.04823, 0.01566, 0.83777 )
	);
	const mat3 ACESOutputMat = mat3(
		vec3(  1.60475, -0.10208, -0.00327 ),		vec3( -0.53108,  1.10813, -0.07276 ),
		vec3( -0.07367, -0.00605,  1.07602 )
	);
	color *= toneMappingExposure / 0.6;
	color = ACESInputMat * color;
	color = RRTAndODTFit( color );
	color = ACESOutputMat * color;
	return saturate( color );
}
const mat3 LINEAR_REC2020_TO_LINEAR_SRGB = mat3(
	vec3( 1.6605, - 0.1246, - 0.0182 ),
	vec3( - 0.5876, 1.1329, - 0.1006 ),
	vec3( - 0.0728, - 0.0083, 1.1187 )
);
const mat3 LINEAR_SRGB_TO_LINEAR_REC2020 = mat3(
	vec3( 0.6274, 0.0691, 0.0164 ),
	vec3( 0.3293, 0.9195, 0.0880 ),
	vec3( 0.0433, 0.0113, 0.8956 )
);
vec3 agxDefaultContrastApprox( vec3 x ) {
	vec3 x2 = x * x;
	vec3 x4 = x2 * x2;
	return + 15.5 * x4 * x2
		- 40.14 * x4 * x
		+ 31.96 * x4
		- 6.868 * x2 * x
		+ 0.4298 * x2
		+ 0.1191 * x
		- 0.00232;
}
vec3 AgXToneMapping( vec3 color ) {
	const mat3 AgXInsetMatrix = mat3(
		vec3( 0.856627153315983, 0.137318972929847, 0.11189821299995 ),
		vec3( 0.0951212405381588, 0.761241990602591, 0.0767994186031903 ),
		vec3( 0.0482516061458583, 0.101439036467562, 0.811302368396859 )
	);
	const mat3 AgXOutsetMatrix = mat3(
		vec3( 1.1271005818144368, - 0.1413297634984383, - 0.14132976349843826 ),
		vec3( - 0.11060664309660323, 1.157823702216272, - 0.11060664309660294 ),
		vec3( - 0.016493938717834573, - 0.016493938717834257, 1.2519364065950405 )
	);
	const float AgxMinEv = - 12.47393;	const float AgxMaxEv = 4.026069;
	color *= toneMappingExposure;
	color = LINEAR_SRGB_TO_LINEAR_REC2020 * color;
	color = AgXInsetMatrix * color;
	color = max( color, 1e-10 );	color = log2( color );
	color = ( color - AgxMinEv ) / ( AgxMaxEv - AgxMinEv );
	color = clamp( color, 0.0, 1.0 );
	color = agxDefaultContrastApprox( color );
	color = AgXOutsetMatrix * color;
	color = pow( max( vec3( 0.0 ), color ), vec3( 2.2 ) );
	color = LINEAR_REC2020_TO_LINEAR_SRGB * color;
	color = clamp( color, 0.0, 1.0 );
	return color;
}
vec3 NeutralToneMapping( vec3 color ) {
	const float StartCompression = 0.8 - 0.04;
	const float Desaturation = 0.15;
	color *= toneMappingExposure;
	float x = min( color.r, min( color.g, color.b ) );
	float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
	color -= offset;
	float peak = max( color.r, max( color.g, color.b ) );
	if ( peak < StartCompression ) return color;
	float d = 1. - StartCompression;
	float newPeak = 1. - d * d / ( peak + d - StartCompression );
	color *= newPeak / peak;
	float g = 1. - 1. / ( Desaturation * ( peak - newPeak ) + 1. );
	return mix( color, vec3( newPeak ), g );
}
vec3 CustomToneMapping( vec3 color ) { return color; }`,kd=`#ifdef USE_TRANSMISSION
	material.transmission = transmission;
	material.transmissionAlpha = 1.0;
	material.thickness = thickness;
	material.attenuationDistance = attenuationDistance;
	material.attenuationColor = attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		material.transmission *= texture2D( transmissionMap, vTransmissionMapUv ).r;
	#endif
	#ifdef USE_THICKNESSMAP
		material.thickness *= texture2D( thicknessMap, vThicknessMapUv ).g;
	#endif
	vec3 pos = vWorldPosition;
	vec3 v = normalize( cameraPosition - pos );
	vec3 n = inverseTransformDirection( normal, viewMatrix );
	vec4 transmitted = getIBLVolumeRefraction(
		n, v, material.roughness, material.diffuseColor, material.specularColor, material.specularF90,
		pos, modelMatrix, viewMatrix, projectionMatrix, material.dispersion, material.ior, material.thickness,
		material.attenuationColor, material.attenuationDistance );
	material.transmissionAlpha = mix( material.transmissionAlpha, transmitted.a, material.transmission );
	totalDiffuse = mix( totalDiffuse, transmitted.rgb, material.transmission );
#endif`,Vd=`#ifdef USE_TRANSMISSION
	uniform float transmission;
	uniform float thickness;
	uniform float attenuationDistance;
	uniform vec3 attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		uniform sampler2D transmissionMap;
	#endif
	#ifdef USE_THICKNESSMAP
		uniform sampler2D thicknessMap;
	#endif
	uniform vec2 transmissionSamplerSize;
	uniform sampler2D transmissionSamplerMap;
	uniform mat4 modelMatrix;
	uniform mat4 projectionMatrix;
	varying vec3 vWorldPosition;
	float w0( float a ) {
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - a + 3.0 ) - 3.0 ) + 1.0 );
	}
	float w1( float a ) {
		return ( 1.0 / 6.0 ) * ( a *  a * ( 3.0 * a - 6.0 ) + 4.0 );
	}
	float w2( float a ){
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - 3.0 * a + 3.0 ) + 3.0 ) + 1.0 );
	}
	float w3( float a ) {
		return ( 1.0 / 6.0 ) * ( a * a * a );
	}
	float g0( float a ) {
		return w0( a ) + w1( a );
	}
	float g1( float a ) {
		return w2( a ) + w3( a );
	}
	float h0( float a ) {
		return - 1.0 + w1( a ) / ( w0( a ) + w1( a ) );
	}
	float h1( float a ) {
		return 1.0 + w3( a ) / ( w2( a ) + w3( a ) );
	}
	vec4 bicubic( sampler2D tex, vec2 uv, vec4 texelSize, float lod ) {
		uv = uv * texelSize.zw + 0.5;
		vec2 iuv = floor( uv );
		vec2 fuv = fract( uv );
		float g0x = g0( fuv.x );
		float g1x = g1( fuv.x );
		float h0x = h0( fuv.x );
		float h1x = h1( fuv.x );
		float h0y = h0( fuv.y );
		float h1y = h1( fuv.y );
		vec2 p0 = ( vec2( iuv.x + h0x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p1 = ( vec2( iuv.x + h1x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p2 = ( vec2( iuv.x + h0x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		vec2 p3 = ( vec2( iuv.x + h1x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		return g0( fuv.y ) * ( g0x * textureLod( tex, p0, lod ) + g1x * textureLod( tex, p1, lod ) ) +
			g1( fuv.y ) * ( g0x * textureLod( tex, p2, lod ) + g1x * textureLod( tex, p3, lod ) );
	}
	vec4 textureBicubic( sampler2D sampler, vec2 uv, float lod ) {
		vec2 fLodSize = vec2( textureSize( sampler, int( lod ) ) );
		vec2 cLodSize = vec2( textureSize( sampler, int( lod + 1.0 ) ) );
		vec2 fLodSizeInv = 1.0 / fLodSize;
		vec2 cLodSizeInv = 1.0 / cLodSize;
		vec4 fSample = bicubic( sampler, uv, vec4( fLodSizeInv, fLodSize ), floor( lod ) );
		vec4 cSample = bicubic( sampler, uv, vec4( cLodSizeInv, cLodSize ), ceil( lod ) );
		return mix( fSample, cSample, fract( lod ) );
	}
	vec3 getVolumeTransmissionRay( const in vec3 n, const in vec3 v, const in float thickness, const in float ior, const in mat4 modelMatrix ) {
		vec3 refractionVector = refract( - v, normalize( n ), 1.0 / ior );
		vec3 modelScale;
		modelScale.x = length( vec3( modelMatrix[ 0 ].xyz ) );
		modelScale.y = length( vec3( modelMatrix[ 1 ].xyz ) );
		modelScale.z = length( vec3( modelMatrix[ 2 ].xyz ) );
		return normalize( refractionVector ) * thickness * modelScale;
	}
	float applyIorToRoughness( const in float roughness, const in float ior ) {
		return roughness * clamp( ior * 2.0 - 2.0, 0.0, 1.0 );
	}
	vec4 getTransmissionSample( const in vec2 fragCoord, const in float roughness, const in float ior ) {
		float lod = log2( transmissionSamplerSize.x ) * applyIorToRoughness( roughness, ior );
		return textureBicubic( transmissionSamplerMap, fragCoord.xy, lod );
	}
	vec3 volumeAttenuation( const in float transmissionDistance, const in vec3 attenuationColor, const in float attenuationDistance ) {
		if ( isinf( attenuationDistance ) ) {
			return vec3( 1.0 );
		} else {
			vec3 attenuationCoefficient = -log( attenuationColor ) / attenuationDistance;
			vec3 transmittance = exp( - attenuationCoefficient * transmissionDistance );			return transmittance;
		}
	}
	vec4 getIBLVolumeRefraction( const in vec3 n, const in vec3 v, const in float roughness, const in vec3 diffuseColor,
		const in vec3 specularColor, const in float specularF90, const in vec3 position, const in mat4 modelMatrix,
		const in mat4 viewMatrix, const in mat4 projMatrix, const in float dispersion, const in float ior, const in float thickness,
		const in vec3 attenuationColor, const in float attenuationDistance ) {
		vec4 transmittedLight;
		vec3 transmittance;
		#ifdef USE_DISPERSION
			float halfSpread = ( ior - 1.0 ) * 0.025 * dispersion;
			vec3 iors = vec3( ior - halfSpread, ior, ior + halfSpread );
			for ( int i = 0; i < 3; i ++ ) {
				vec3 transmissionRay = getVolumeTransmissionRay( n, v, thickness, iors[ i ], modelMatrix );
				vec3 refractedRayExit = position + transmissionRay;
				vec4 ndcPos = projMatrix * viewMatrix * vec4( refractedRayExit, 1.0 );
				vec2 refractionCoords = ndcPos.xy / ndcPos.w;
				refractionCoords += 1.0;
				refractionCoords /= 2.0;
				vec4 transmissionSample = getTransmissionSample( refractionCoords, roughness, iors[ i ] );
				transmittedLight[ i ] = transmissionSample[ i ];
				transmittedLight.a += transmissionSample.a;
				transmittance[ i ] = diffuseColor[ i ] * volumeAttenuation( length( transmissionRay ), attenuationColor, attenuationDistance )[ i ];
			}
			transmittedLight.a /= 3.0;
		#else
			vec3 transmissionRay = getVolumeTransmissionRay( n, v, thickness, ior, modelMatrix );
			vec3 refractedRayExit = position + transmissionRay;
			vec4 ndcPos = projMatrix * viewMatrix * vec4( refractedRayExit, 1.0 );
			vec2 refractionCoords = ndcPos.xy / ndcPos.w;
			refractionCoords += 1.0;
			refractionCoords /= 2.0;
			transmittedLight = getTransmissionSample( refractionCoords, roughness, ior );
			transmittance = diffuseColor * volumeAttenuation( length( transmissionRay ), attenuationColor, attenuationDistance );
		#endif
		vec3 attenuatedColor = transmittance * transmittedLight.rgb;
		vec3 F = EnvironmentBRDF( n, v, specularColor, specularF90, roughness );
		float transmittanceFactor = ( transmittance.r + transmittance.g + transmittance.b ) / 3.0;
		return vec4( ( 1.0 - F ) * attenuatedColor, 1.0 - ( 1.0 - transmittedLight.a ) * transmittanceFactor );
	}
#endif`,Hd=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_SPECULARMAP
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,Gd=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	uniform mat3 mapTransform;
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	uniform mat3 alphaMapTransform;
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	uniform mat3 lightMapTransform;
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	uniform mat3 aoMapTransform;
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	uniform mat3 bumpMapTransform;
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	uniform mat3 normalMapTransform;
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_DISPLACEMENTMAP
	uniform mat3 displacementMapTransform;
	varying vec2 vDisplacementMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	uniform mat3 emissiveMapTransform;
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	uniform mat3 metalnessMapTransform;
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	uniform mat3 roughnessMapTransform;
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	uniform mat3 anisotropyMapTransform;
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	uniform mat3 clearcoatMapTransform;
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform mat3 clearcoatNormalMapTransform;
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform mat3 clearcoatRoughnessMapTransform;
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	uniform mat3 sheenColorMapTransform;
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	uniform mat3 sheenRoughnessMapTransform;
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	uniform mat3 iridescenceMapTransform;
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform mat3 iridescenceThicknessMapTransform;
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SPECULARMAP
	uniform mat3 specularMapTransform;
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	uniform mat3 specularColorMapTransform;
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	uniform mat3 specularIntensityMapTransform;
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,Wd=`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	vUv = vec3( uv, 1 ).xy;
#endif
#ifdef USE_MAP
	vMapUv = ( mapTransform * vec3( MAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ALPHAMAP
	vAlphaMapUv = ( alphaMapTransform * vec3( ALPHAMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_LIGHTMAP
	vLightMapUv = ( lightMapTransform * vec3( LIGHTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_AOMAP
	vAoMapUv = ( aoMapTransform * vec3( AOMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_BUMPMAP
	vBumpMapUv = ( bumpMapTransform * vec3( BUMPMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_NORMALMAP
	vNormalMapUv = ( normalMapTransform * vec3( NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_DISPLACEMENTMAP
	vDisplacementMapUv = ( displacementMapTransform * vec3( DISPLACEMENTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_EMISSIVEMAP
	vEmissiveMapUv = ( emissiveMapTransform * vec3( EMISSIVEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_METALNESSMAP
	vMetalnessMapUv = ( metalnessMapTransform * vec3( METALNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ROUGHNESSMAP
	vRoughnessMapUv = ( roughnessMapTransform * vec3( ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ANISOTROPYMAP
	vAnisotropyMapUv = ( anisotropyMapTransform * vec3( ANISOTROPYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOATMAP
	vClearcoatMapUv = ( clearcoatMapTransform * vec3( CLEARCOATMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	vClearcoatNormalMapUv = ( clearcoatNormalMapTransform * vec3( CLEARCOAT_NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	vClearcoatRoughnessMapUv = ( clearcoatRoughnessMapTransform * vec3( CLEARCOAT_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCEMAP
	vIridescenceMapUv = ( iridescenceMapTransform * vec3( IRIDESCENCEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	vIridescenceThicknessMapUv = ( iridescenceThicknessMapTransform * vec3( IRIDESCENCE_THICKNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_COLORMAP
	vSheenColorMapUv = ( sheenColorMapTransform * vec3( SHEEN_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	vSheenRoughnessMapUv = ( sheenRoughnessMapTransform * vec3( SHEEN_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULARMAP
	vSpecularMapUv = ( specularMapTransform * vec3( SPECULARMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_COLORMAP
	vSpecularColorMapUv = ( specularColorMapTransform * vec3( SPECULAR_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	vSpecularIntensityMapUv = ( specularIntensityMapTransform * vec3( SPECULAR_INTENSITYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_TRANSMISSIONMAP
	vTransmissionMapUv = ( transmissionMapTransform * vec3( TRANSMISSIONMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_THICKNESSMAP
	vThicknessMapUv = ( thicknessMapTransform * vec3( THICKNESSMAP_UV, 1 ) ).xy;
#endif`,Xd=`#if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || NUM_SPOT_LIGHT_COORDS > 0
	vec4 worldPosition = vec4( transformed, 1.0 );
	#ifdef USE_BATCHING
		worldPosition = batchingMatrix * worldPosition;
	#endif
	#ifdef USE_INSTANCING
		worldPosition = instanceMatrix * worldPosition;
	#endif
	worldPosition = modelMatrix * worldPosition;
#endif`,qd=`varying vec2 vUv;
uniform mat3 uvTransform;
void main() {
	vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	gl_Position = vec4( position.xy, 1.0, 1.0 );
}`,Yd=`uniform sampler2D t2D;
uniform float backgroundIntensity;
varying vec2 vUv;
void main() {
	vec4 texColor = texture2D( t2D, vUv );
	#ifdef DECODE_VIDEO_TEXTURE
		texColor = vec4( mix( pow( texColor.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), texColor.rgb * 0.0773993808, vec3( lessThanEqual( texColor.rgb, vec3( 0.04045 ) ) ) ), texColor.w );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,Zd=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,Jd=`#ifdef ENVMAP_TYPE_CUBE
	uniform samplerCube envMap;
#elif defined( ENVMAP_TYPE_CUBE_UV )
	uniform sampler2D envMap;
#endif
uniform float flipEnvMap;
uniform float backgroundBlurriness;
uniform float backgroundIntensity;
uniform mat3 backgroundRotation;
varying vec3 vWorldDirection;
#include <cube_uv_reflection_fragment>
void main() {
	#ifdef ENVMAP_TYPE_CUBE
		vec4 texColor = textureCube( envMap, backgroundRotation * vec3( flipEnvMap * vWorldDirection.x, vWorldDirection.yz ) );
	#elif defined( ENVMAP_TYPE_CUBE_UV )
		vec4 texColor = textureCubeUV( envMap, backgroundRotation * vWorldDirection, backgroundBlurriness );
	#else
		vec4 texColor = vec4( 0.0, 0.0, 0.0, 1.0 );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,$d=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,Kd=`uniform samplerCube tCube;
uniform float tFlip;
uniform float opacity;
varying vec3 vWorldDirection;
void main() {
	vec4 texColor = textureCube( tCube, vec3( tFlip * vWorldDirection.x, vWorldDirection.yz ) );
	gl_FragColor = texColor;
	gl_FragColor.a *= opacity;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,Qd=`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
varying vec2 vHighPrecisionZW;
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#include <morphinstance_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vHighPrecisionZW = gl_Position.zw;
}`,jd=`#if DEPTH_PACKING == 3200
	uniform float opacity;
#endif
#include <common>
#include <packing>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
varying vec2 vHighPrecisionZW;
void main() {
	vec4 diffuseColor = vec4( 1.0 );
	#include <clipping_planes_fragment>
	#if DEPTH_PACKING == 3200
		diffuseColor.a = opacity;
	#endif
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <logdepthbuf_fragment>
	#ifdef USE_REVERSED_DEPTH_BUFFER
		float fragCoordZ = vHighPrecisionZW[ 0 ] / vHighPrecisionZW[ 1 ];
	#else
		float fragCoordZ = 0.5 * vHighPrecisionZW[ 0 ] / vHighPrecisionZW[ 1 ] + 0.5;
	#endif
	#if DEPTH_PACKING == 3200
		gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );
	#elif DEPTH_PACKING == 3201
		gl_FragColor = packDepthToRGBA( fragCoordZ );
	#elif DEPTH_PACKING == 3202
		gl_FragColor = vec4( packDepthToRGB( fragCoordZ ), 1.0 );
	#elif DEPTH_PACKING == 3203
		gl_FragColor = vec4( packDepthToRG( fragCoordZ ), 0.0, 1.0 );
	#endif
}`,tp=`#define DISTANCE
varying vec3 vWorldPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#include <morphinstance_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <worldpos_vertex>
	#include <clipping_planes_vertex>
	vWorldPosition = worldPosition.xyz;
}`,ep=`#define DISTANCE
uniform vec3 referencePosition;
uniform float nearDistance;
uniform float farDistance;
varying vec3 vWorldPosition;
#include <common>
#include <packing>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <clipping_planes_pars_fragment>
void main () {
	vec4 diffuseColor = vec4( 1.0 );
	#include <clipping_planes_fragment>
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	float dist = length( vWorldPosition - referencePosition );
	dist = ( dist - nearDistance ) / ( farDistance - nearDistance );
	dist = saturate( dist );
	gl_FragColor = packDepthToRGBA( dist );
}`,np=`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
}`,ip=`uniform sampler2D tEquirect;
varying vec3 vWorldDirection;
#include <common>
void main() {
	vec3 direction = normalize( vWorldDirection );
	vec2 sampleUV = equirectUv( direction );
	gl_FragColor = texture2D( tEquirect, sampleUV );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,sp=`uniform float scale;
attribute float lineDistance;
varying float vLineDistance;
#include <common>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	vLineDistance = scale * lineDistance;
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,rp=`uniform vec3 diffuse;
uniform float opacity;
uniform float dashSize;
uniform float totalSize;
varying float vLineDistance;
#include <common>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	if ( mod( vLineDistance, totalSize ) > dashSize ) {
		discard;
	}
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,op=`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#if defined ( USE_ENVMAP ) || defined ( USE_SKINNING )
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinbase_vertex>
		#include <skinnormal_vertex>
		#include <defaultnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <fog_vertex>
}`,ap=`uniform vec3 diffuse;
uniform float opacity;
#ifndef FLAT_SHADED
	varying vec3 vNormal;
#endif
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		reflectedLight.indirectDiffuse += lightMapTexel.rgb * lightMapIntensity * RECIPROCAL_PI;
	#else
		reflectedLight.indirectDiffuse += vec3( 1.0 );
	#endif
	#include <aomap_fragment>
	reflectedLight.indirectDiffuse *= diffuseColor.rgb;
	vec3 outgoingLight = reflectedLight.indirectDiffuse;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,cp=`#define LAMBERT
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,lp=`#define LAMBERT
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_lambert_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_lambert_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,hp=`#define MATCAP
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <displacementmap_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
	vViewPosition = - mvPosition.xyz;
}`,up=`#define MATCAP
uniform vec3 diffuse;
uniform float opacity;
uniform sampler2D matcap;
varying vec3 vViewPosition;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	vec3 viewDir = normalize( vViewPosition );
	vec3 x = normalize( vec3( viewDir.z, 0.0, - viewDir.x ) );
	vec3 y = cross( viewDir, x );
	vec2 uv = vec2( dot( x, normal ), dot( y, normal ) ) * 0.495 + 0.5;
	#ifdef USE_MATCAP
		vec4 matcapColor = texture2D( matcap, uv );
	#else
		vec4 matcapColor = vec4( vec3( mix( 0.2, 0.8, uv.y ) ), 1.0 );
	#endif
	vec3 outgoingLight = diffuseColor.rgb * matcapColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,fp=`#define NORMAL
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	vViewPosition = - mvPosition.xyz;
#endif
}`,dp=`#define NORMAL
uniform float opacity;
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <packing>
#include <uv_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( 0.0, 0.0, 0.0, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	gl_FragColor = vec4( packNormalToRGB( normal ), diffuseColor.a );
	#ifdef OPAQUE
		gl_FragColor.a = 1.0;
	#endif
}`,pp=`#define PHONG
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,mp=`#define PHONG
uniform vec3 diffuse;
uniform vec3 emissive;
uniform vec3 specular;
uniform float shininess;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_phong_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_phong_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + reflectedLight.directSpecular + reflectedLight.indirectSpecular + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,gp=`#define STANDARD
varying vec3 vViewPosition;
#ifdef USE_TRANSMISSION
	varying vec3 vWorldPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
#ifdef USE_TRANSMISSION
	vWorldPosition = worldPosition.xyz;
#endif
}`,_p=`#define STANDARD
#ifdef PHYSICAL
	#define IOR
	#define USE_SPECULAR
#endif
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float roughness;
uniform float metalness;
uniform float opacity;
#ifdef IOR
	uniform float ior;
#endif
#ifdef USE_SPECULAR
	uniform float specularIntensity;
	uniform vec3 specularColor;
	#ifdef USE_SPECULAR_COLORMAP
		uniform sampler2D specularColorMap;
	#endif
	#ifdef USE_SPECULAR_INTENSITYMAP
		uniform sampler2D specularIntensityMap;
	#endif
#endif
#ifdef USE_CLEARCOAT
	uniform float clearcoat;
	uniform float clearcoatRoughness;
#endif
#ifdef USE_DISPERSION
	uniform float dispersion;
#endif
#ifdef USE_IRIDESCENCE
	uniform float iridescence;
	uniform float iridescenceIOR;
	uniform float iridescenceThicknessMinimum;
	uniform float iridescenceThicknessMaximum;
#endif
#ifdef USE_SHEEN
	uniform vec3 sheenColor;
	uniform float sheenRoughness;
	#ifdef USE_SHEEN_COLORMAP
		uniform sampler2D sheenColorMap;
	#endif
	#ifdef USE_SHEEN_ROUGHNESSMAP
		uniform sampler2D sheenRoughnessMap;
	#endif
#endif
#ifdef USE_ANISOTROPY
	uniform vec2 anisotropyVector;
	#ifdef USE_ANISOTROPYMAP
		uniform sampler2D anisotropyMap;
	#endif
#endif
varying vec3 vViewPosition;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <iridescence_fragment>
#include <cube_uv_reflection_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_physical_pars_fragment>
#include <fog_pars_fragment>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_physical_pars_fragment>
#include <transmission_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <clearcoat_pars_fragment>
#include <iridescence_pars_fragment>
#include <roughnessmap_pars_fragment>
#include <metalnessmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <roughnessmap_fragment>
	#include <metalnessmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <clearcoat_normal_fragment_begin>
	#include <clearcoat_normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_physical_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
	vec3 totalSpecular = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
	#include <transmission_fragment>
	vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
	#ifdef USE_SHEEN
		float sheenEnergyComp = 1.0 - 0.157 * max3( material.sheenColor );
		outgoingLight = outgoingLight * sheenEnergyComp + sheenSpecularDirect + sheenSpecularIndirect;
	#endif
	#ifdef USE_CLEARCOAT
		float dotNVcc = saturate( dot( geometryClearcoatNormal, geometryViewDir ) );
		vec3 Fcc = F_Schlick( material.clearcoatF0, material.clearcoatF90, dotNVcc );
		outgoingLight = outgoingLight * ( 1.0 - material.clearcoat * Fcc ) + ( clearcoatSpecularDirect + clearcoatSpecularIndirect ) * material.clearcoat;
	#endif
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,xp=`#define TOON
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,yp=`#define TOON
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <packing>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <gradientmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_toon_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_toon_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,vp=`uniform float size;
uniform float scale;
#include <common>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
#ifdef USE_POINTS_UV
	varying vec2 vUv;
	uniform mat3 uvTransform;
#endif
void main() {
	#ifdef USE_POINTS_UV
		vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	#endif
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	gl_PointSize = size;
	#ifdef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );
	#endif
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <fog_vertex>
}`,Mp=`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <color_pars_fragment>
#include <map_particle_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_particle_fragment>
	#include <color_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,Sp=`#include <common>
#include <batching_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <shadowmap_pars_vertex>
void main() {
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,bp=`uniform vec3 color;
uniform float opacity;
#include <common>
#include <packing>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <logdepthbuf_pars_fragment>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
void main() {
	#include <logdepthbuf_fragment>
	gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
}`,Tp=`uniform float rotation;
uniform vec2 center;
#include <common>
#include <uv_pars_vertex>
#include <fog_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	vec4 mvPosition = modelViewMatrix[ 3 ];
	vec2 scale = vec2( length( modelMatrix[ 0 ].xyz ), length( modelMatrix[ 1 ].xyz ) );
	#ifndef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) scale *= - mvPosition.z;
	#endif
	vec2 alignedPosition = ( position.xy - ( center - vec2( 0.5 ) ) ) * scale;
	vec2 rotatedPosition;
	rotatedPosition.x = cos( rotation ) * alignedPosition.x - sin( rotation ) * alignedPosition.y;
	rotatedPosition.y = sin( rotation ) * alignedPosition.x + cos( rotation ) * alignedPosition.y;
	mvPosition.xy += rotatedPosition;
	gl_Position = projectionMatrix * mvPosition;
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,wp=`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
}`,Yt={alphahash_fragment:q1,alphahash_pars_fragment:Y1,alphamap_fragment:Z1,alphamap_pars_fragment:J1,alphatest_fragment:$1,alphatest_pars_fragment:K1,aomap_fragment:Q1,aomap_pars_fragment:j1,batching_pars_vertex:tf,batching_vertex:ef,begin_vertex:nf,beginnormal_vertex:sf,bsdfs:rf,iridescence_fragment:of,bumpmap_pars_fragment:af,clipping_planes_fragment:cf,clipping_planes_pars_fragment:lf,clipping_planes_pars_vertex:hf,clipping_planes_vertex:uf,color_fragment:ff,color_pars_fragment:df,color_pars_vertex:pf,color_vertex:mf,common:gf,cube_uv_reflection_fragment:_f,defaultnormal_vertex:xf,displacementmap_pars_vertex:yf,displacementmap_vertex:vf,emissivemap_fragment:Mf,emissivemap_pars_fragment:Sf,colorspace_fragment:bf,colorspace_pars_fragment:Tf,envmap_fragment:wf,envmap_common_pars_fragment:Ef,envmap_pars_fragment:Af,envmap_pars_vertex:Cf,envmap_physical_pars_fragment:zf,envmap_vertex:Rf,fog_vertex:If,fog_pars_vertex:Pf,fog_fragment:Lf,fog_pars_fragment:Df,gradientmap_pars_fragment:Uf,lightmap_pars_fragment:Nf,lights_lambert_fragment:Ff,lights_lambert_pars_fragment:Of,lights_pars_begin:Bf,lights_toon_fragment:kf,lights_toon_pars_fragment:Vf,lights_phong_fragment:Hf,lights_phong_pars_fragment:Gf,lights_physical_fragment:Wf,lights_physical_pars_fragment:Xf,lights_fragment_begin:qf,lights_fragment_maps:Yf,lights_fragment_end:Zf,logdepthbuf_fragment:Jf,logdepthbuf_pars_fragment:$f,logdepthbuf_pars_vertex:Kf,logdepthbuf_vertex:Qf,map_fragment:jf,map_pars_fragment:td,map_particle_fragment:ed,map_particle_pars_fragment:nd,metalnessmap_fragment:id,metalnessmap_pars_fragment:sd,morphinstance_vertex:rd,morphcolor_vertex:od,morphnormal_vertex:ad,morphtarget_pars_vertex:cd,morphtarget_vertex:ld,normal_fragment_begin:hd,normal_fragment_maps:ud,normal_pars_fragment:fd,normal_pars_vertex:dd,normal_vertex:pd,normalmap_pars_fragment:md,clearcoat_normal_fragment_begin:gd,clearcoat_normal_fragment_maps:_d,clearcoat_pars_fragment:xd,iridescence_pars_fragment:yd,opaque_fragment:vd,packing:Md,premultiplied_alpha_fragment:Sd,project_vertex:bd,dithering_fragment:Td,dithering_pars_fragment:wd,roughnessmap_fragment:Ed,roughnessmap_pars_fragment:Ad,shadowmap_pars_fragment:Cd,shadowmap_pars_vertex:Rd,shadowmap_vertex:Id,shadowmask_pars_fragment:Pd,skinbase_vertex:Ld,skinning_pars_vertex:Dd,skinning_vertex:Ud,skinnormal_vertex:Nd,specularmap_fragment:Fd,specularmap_pars_fragment:Od,tonemapping_fragment:Bd,tonemapping_pars_fragment:zd,transmission_fragment:kd,transmission_pars_fragment:Vd,uv_pars_fragment:Hd,uv_pars_vertex:Gd,uv_vertex:Wd,worldpos_vertex:Xd,background_vert:qd,background_frag:Yd,backgroundCube_vert:Zd,backgroundCube_frag:Jd,cube_vert:$d,cube_frag:Kd,depth_vert:Qd,depth_frag:jd,distanceRGBA_vert:tp,distanceRGBA_frag:ep,equirect_vert:np,equirect_frag:ip,linedashed_vert:sp,linedashed_frag:rp,meshbasic_vert:op,meshbasic_frag:ap,meshlambert_vert:cp,meshlambert_frag:lp,meshmatcap_vert:hp,meshmatcap_frag:up,meshnormal_vert:fp,meshnormal_frag:dp,meshphong_vert:pp,meshphong_frag:mp,meshphysical_vert:gp,meshphysical_frag:_p,meshtoon_vert:xp,meshtoon_frag:yp,points_vert:vp,points_frag:Mp,shadow_vert:Sp,shadow_frag:bp,sprite_vert:Tp,sprite_frag:wp},_t={common:{diffuse:{value:new Gt(16777215)},opacity:{value:1},map:{value:null},mapTransform:{value:new Xt},alphaMap:{value:null},alphaMapTransform:{value:new Xt},alphaTest:{value:0}},specularmap:{specularMap:{value:null},specularMapTransform:{value:new Xt}},envmap:{envMap:{value:null},envMapRotation:{value:new Xt},flipEnvMap:{value:-1},reflectivity:{value:1},ior:{value:1.5},refractionRatio:{value:.98}},aomap:{aoMap:{value:null},aoMapIntensity:{value:1},aoMapTransform:{value:new Xt}},lightmap:{lightMap:{value:null},lightMapIntensity:{value:1},lightMapTransform:{value:new Xt}},bumpmap:{bumpMap:{value:null},bumpMapTransform:{value:new Xt},bumpScale:{value:1}},normalmap:{normalMap:{value:null},normalMapTransform:{value:new Xt},normalScale:{value:new it(1,1)}},displacementmap:{displacementMap:{value:null},displacementMapTransform:{value:new Xt},displacementScale:{value:1},displacementBias:{value:0}},emissivemap:{emissiveMap:{value:null},emissiveMapTransform:{value:new Xt}},metalnessmap:{metalnessMap:{value:null},metalnessMapTransform:{value:new Xt}},roughnessmap:{roughnessMap:{value:null},roughnessMapTransform:{value:new Xt}},gradientmap:{gradientMap:{value:null}},fog:{fogDensity:{value:25e-5},fogNear:{value:1},fogFar:{value:2e3},fogColor:{value:new Gt(16777215)}},lights:{ambientLightColor:{value:[]},lightProbe:{value:[]},directionalLights:{value:[],properties:{direction:{},color:{}}},directionalLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},directionalShadowMap:{value:[]},directionalShadowMatrix:{value:[]},spotLights:{value:[],properties:{color:{},position:{},direction:{},distance:{},coneCos:{},penumbraCos:{},decay:{}}},spotLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},spotLightMap:{value:[]},spotShadowMap:{value:[]},spotLightMatrix:{value:[]},pointLights:{value:[],properties:{color:{},position:{},decay:{},distance:{}}},pointLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{},shadowCameraNear:{},shadowCameraFar:{}}},pointShadowMap:{value:[]},pointShadowMatrix:{value:[]},hemisphereLights:{value:[],properties:{direction:{},skyColor:{},groundColor:{}}},rectAreaLights:{value:[],properties:{color:{},position:{},width:{},height:{}}},ltc_1:{value:null},ltc_2:{value:null}},points:{diffuse:{value:new Gt(16777215)},opacity:{value:1},size:{value:1},scale:{value:1},map:{value:null},alphaMap:{value:null},alphaMapTransform:{value:new Xt},alphaTest:{value:0},uvTransform:{value:new Xt}},sprite:{diffuse:{value:new Gt(16777215)},opacity:{value:1},center:{value:new it(.5,.5)},rotation:{value:0},map:{value:null},mapTransform:{value:new Xt},alphaMap:{value:null},alphaMapTransform:{value:new Xt},alphaTest:{value:0}}},Fn={basic:{uniforms:ke([_t.common,_t.specularmap,_t.envmap,_t.aomap,_t.lightmap,_t.fog]),vertexShader:Yt.meshbasic_vert,fragmentShader:Yt.meshbasic_frag},lambert:{uniforms:ke([_t.common,_t.specularmap,_t.envmap,_t.aomap,_t.lightmap,_t.emissivemap,_t.bumpmap,_t.normalmap,_t.displacementmap,_t.fog,_t.lights,{emissive:{value:new Gt(0)}}]),vertexShader:Yt.meshlambert_vert,fragmentShader:Yt.meshlambert_frag},phong:{uniforms:ke([_t.common,_t.specularmap,_t.envmap,_t.aomap,_t.lightmap,_t.emissivemap,_t.bumpmap,_t.normalmap,_t.displacementmap,_t.fog,_t.lights,{emissive:{value:new Gt(0)},specular:{value:new Gt(1118481)},shininess:{value:30}}]),vertexShader:Yt.meshphong_vert,fragmentShader:Yt.meshphong_frag},standard:{uniforms:ke([_t.common,_t.envmap,_t.aomap,_t.lightmap,_t.emissivemap,_t.bumpmap,_t.normalmap,_t.displacementmap,_t.roughnessmap,_t.metalnessmap,_t.fog,_t.lights,{emissive:{value:new Gt(0)},roughness:{value:1},metalness:{value:0},envMapIntensity:{value:1}}]),vertexShader:Yt.meshphysical_vert,fragmentShader:Yt.meshphysical_frag},toon:{uniforms:ke([_t.common,_t.aomap,_t.lightmap,_t.emissivemap,_t.bumpmap,_t.normalmap,_t.displacementmap,_t.gradientmap,_t.fog,_t.lights,{emissive:{value:new Gt(0)}}]),vertexShader:Yt.meshtoon_vert,fragmentShader:Yt.meshtoon_frag},matcap:{uniforms:ke([_t.common,_t.bumpmap,_t.normalmap,_t.displacementmap,_t.fog,{matcap:{value:null}}]),vertexShader:Yt.meshmatcap_vert,fragmentShader:Yt.meshmatcap_frag},points:{uniforms:ke([_t.points,_t.fog]),vertexShader:Yt.points_vert,fragmentShader:Yt.points_frag},dashed:{uniforms:ke([_t.common,_t.fog,{scale:{value:1},dashSize:{value:1},totalSize:{value:2}}]),vertexShader:Yt.linedashed_vert,fragmentShader:Yt.linedashed_frag},depth:{uniforms:ke([_t.common,_t.displacementmap]),vertexShader:Yt.depth_vert,fragmentShader:Yt.depth_frag},normal:{uniforms:ke([_t.common,_t.bumpmap,_t.normalmap,_t.displacementmap,{opacity:{value:1}}]),vertexShader:Yt.meshnormal_vert,fragmentShader:Yt.meshnormal_frag},sprite:{uniforms:ke([_t.sprite,_t.fog]),vertexShader:Yt.sprite_vert,fragmentShader:Yt.sprite_frag},background:{uniforms:{uvTransform:{value:new Xt},t2D:{value:null},backgroundIntensity:{value:1}},vertexShader:Yt.background_vert,fragmentShader:Yt.background_frag},backgroundCube:{uniforms:{envMap:{value:null},flipEnvMap:{value:-1},backgroundBlurriness:{value:0},backgroundIntensity:{value:1},backgroundRotation:{value:new Xt}},vertexShader:Yt.backgroundCube_vert,fragmentShader:Yt.backgroundCube_frag},cube:{uniforms:{tCube:{value:null},tFlip:{value:-1},opacity:{value:1}},vertexShader:Yt.cube_vert,fragmentShader:Yt.cube_frag},equirect:{uniforms:{tEquirect:{value:null}},vertexShader:Yt.equirect_vert,fragmentShader:Yt.equirect_frag},distanceRGBA:{uniforms:ke([_t.common,_t.displacementmap,{referencePosition:{value:new I},nearDistance:{value:1},farDistance:{value:1e3}}]),vertexShader:Yt.distanceRGBA_vert,fragmentShader:Yt.distanceRGBA_frag},shadow:{uniforms:ke([_t.lights,_t.fog,{color:{value:new Gt(0)},opacity:{value:1}}]),vertexShader:Yt.shadow_vert,fragmentShader:Yt.shadow_frag}};Fn.physical={uniforms:ke([Fn.standard.uniforms,{clearcoat:{value:0},clearcoatMap:{value:null},clearcoatMapTransform:{value:new Xt},clearcoatNormalMap:{value:null},clearcoatNormalMapTransform:{value:new Xt},clearcoatNormalScale:{value:new it(1,1)},clearcoatRoughness:{value:0},clearcoatRoughnessMap:{value:null},clearcoatRoughnessMapTransform:{value:new Xt},dispersion:{value:0},iridescence:{value:0},iridescenceMap:{value:null},iridescenceMapTransform:{value:new Xt},iridescenceIOR:{value:1.3},iridescenceThicknessMinimum:{value:100},iridescenceThicknessMaximum:{value:400},iridescenceThicknessMap:{value:null},iridescenceThicknessMapTransform:{value:new Xt},sheen:{value:0},sheenColor:{value:new Gt(0)},sheenColorMap:{value:null},sheenColorMapTransform:{value:new Xt},sheenRoughness:{value:1},sheenRoughnessMap:{value:null},sheenRoughnessMapTransform:{value:new Xt},transmission:{value:0},transmissionMap:{value:null},transmissionMapTransform:{value:new Xt},transmissionSamplerSize:{value:new it},transmissionSamplerMap:{value:null},thickness:{value:0},thicknessMap:{value:null},thicknessMapTransform:{value:new Xt},attenuationDistance:{value:0},attenuationColor:{value:new Gt(0)},specularColor:{value:new Gt(1,1,1)},specularColorMap:{value:null},specularColorMapTransform:{value:new Xt},specularIntensity:{value:1},specularIntensityMap:{value:null},specularIntensityMapTransform:{value:new Xt},anisotropyVector:{value:new it},anisotropyMap:{value:null},anisotropyMapTransform:{value:new Xt}}]),vertexShader:Yt.meshphysical_vert,fragmentShader:Yt.meshphysical_frag};var $a={r:0,b:0,g:0},qi=new Ue,Ep=new $t;function Ap(i,t,e,n,s,r,o){let a=new Gt(0),c=r===!0?0:1,l,h,u=null,f=0,d=null;function x(S){let g=S.isScene===!0?S.background:null;return g&&g.isTexture&&(g=(S.backgroundBlurriness>0?e:t).get(g)),g}function _(S){let g=!1,T=x(S);T===null?p(a,c):T&&T.isColor&&(p(T,1),g=!0);let E=i.xr.getEnvironmentBlendMode();E==="additive"?n.buffers.color.setClear(0,0,0,1,o):E==="alpha-blend"&&n.buffers.color.setClear(0,0,0,0,o),(i.autoClear||g)&&(n.buffers.depth.setTest(!0),n.buffers.depth.setMask(!0),n.buffers.color.setMask(!0),i.clear(i.autoClearColor,i.autoClearDepth,i.autoClearStencil))}function m(S,g){let T=x(g);T&&(T.isCubeTexture||T.mapping===Ur)?(h===void 0&&(h=new Qt(new hn(1,1,1),new Mn({name:"BackgroundCubeMaterial",uniforms:Xi(Fn.backgroundCube.uniforms),vertexShader:Fn.backgroundCube.vertexShader,fragmentShader:Fn.backgroundCube.fragmentShader,side:Ne,depthTest:!1,depthWrite:!1,fog:!1,allowOverride:!1})),h.geometry.deleteAttribute("normal"),h.geometry.deleteAttribute("uv"),h.onBeforeRender=function(E,C,L){this.matrixWorld.copyPosition(L.matrixWorld)},Object.defineProperty(h.material,"envMap",{get:function(){return this.uniforms.envMap.value}}),s.update(h)),qi.copy(g.backgroundRotation),qi.x*=-1,qi.y*=-1,qi.z*=-1,T.isCubeTexture&&T.isRenderTargetTexture===!1&&(qi.y*=-1,qi.z*=-1),h.material.uniforms.envMap.value=T,h.material.uniforms.flipEnvMap.value=T.isCubeTexture&&T.isRenderTargetTexture===!1?-1:1,h.material.uniforms.backgroundBlurriness.value=g.backgroundBlurriness,h.material.uniforms.backgroundIntensity.value=g.backgroundIntensity,h.material.uniforms.backgroundRotation.value.setFromMatrix4(Ep.makeRotationFromEuler(qi)),h.material.toneMapped=ee.getTransfer(T.colorSpace)!==oe,(u!==T||f!==T.version||d!==i.toneMapping)&&(h.material.needsUpdate=!0,u=T,f=T.version,d=i.toneMapping),h.layers.enableAll(),S.unshift(h,h.geometry,h.material,0,0,null)):T&&T.isTexture&&(l===void 0&&(l=new Qt(new un(2,2),new Mn({name:"BackgroundMaterial",uniforms:Xi(Fn.background.uniforms),vertexShader:Fn.background.vertexShader,fragmentShader:Fn.background.fragmentShader,side:$n,depthTest:!1,depthWrite:!1,fog:!1,allowOverride:!1})),l.geometry.deleteAttribute("normal"),Object.defineProperty(l.material,"map",{get:function(){return this.uniforms.t2D.value}}),s.update(l)),l.material.uniforms.t2D.value=T,l.material.uniforms.backgroundIntensity.value=g.backgroundIntensity,l.material.toneMapped=ee.getTransfer(T.colorSpace)!==oe,T.matrixAutoUpdate===!0&&T.updateMatrix(),l.material.uniforms.uvTransform.value.copy(T.matrix),(u!==T||f!==T.version||d!==i.toneMapping)&&(l.material.needsUpdate=!0,u=T,f=T.version,d=i.toneMapping),l.layers.enableAll(),S.unshift(l,l.geometry,l.material,0,0,null))}function p(S,g){S.getRGB($a,xc(i)),n.buffers.color.setClear($a.r,$a.g,$a.b,g,o)}function b(){h!==void 0&&(h.geometry.dispose(),h.material.dispose(),h=void 0),l!==void 0&&(l.geometry.dispose(),l.material.dispose(),l=void 0)}return{getClearColor:function(){return a},setClearColor:function(S,g=1){a.set(S),c=g,p(a,c)},getClearAlpha:function(){return c},setClearAlpha:function(S){c=S,p(a,c)},render:_,addToRenderList:m,dispose:b}}function Cp(i,t){let e=i.getParameter(i.MAX_VERTEX_ATTRIBS),n={},s=f(null),r=s,o=!1;function a(v,R,D,U,B){let V=!1,k=u(U,D,R);r!==k&&(r=k,l(r.object)),V=d(v,U,D,B),V&&x(v,U,D,B),B!==null&&t.update(B,i.ELEMENT_ARRAY_BUFFER),(V||o)&&(o=!1,g(v,R,D,U),B!==null&&i.bindBuffer(i.ELEMENT_ARRAY_BUFFER,t.get(B).buffer))}function c(){return i.createVertexArray()}function l(v){return i.bindVertexArray(v)}function h(v){return i.deleteVertexArray(v)}function u(v,R,D){let U=D.wireframe===!0,B=n[v.id];B===void 0&&(B={},n[v.id]=B);let V=B[R.id];V===void 0&&(V={},B[R.id]=V);let k=V[U];return k===void 0&&(k=f(c()),V[U]=k),k}function f(v){let R=[],D=[],U=[];for(let B=0;B<e;B++)R[B]=0,D[B]=0,U[B]=0;return{geometry:null,program:null,wireframe:!1,newAttributes:R,enabledAttributes:D,attributeDivisors:U,object:v,attributes:{},index:null}}function d(v,R,D,U){let B=r.attributes,V=R.attributes,k=0,$=D.getAttributes();for(let W in $)if($[W].location>=0){let gt=B[W],Mt=V[W];if(Mt===void 0&&(W==="instanceMatrix"&&v.instanceMatrix&&(Mt=v.instanceMatrix),W==="instanceColor"&&v.instanceColor&&(Mt=v.instanceColor)),gt===void 0||gt.attribute!==Mt||Mt&&gt.data!==Mt.data)return!0;k++}return r.attributesNum!==k||r.index!==U}function x(v,R,D,U){let B={},V=R.attributes,k=0,$=D.getAttributes();for(let W in $)if($[W].location>=0){let gt=V[W];gt===void 0&&(W==="instanceMatrix"&&v.instanceMatrix&&(gt=v.instanceMatrix),W==="instanceColor"&&v.instanceColor&&(gt=v.instanceColor));let Mt={};Mt.attribute=gt,gt&&gt.data&&(Mt.data=gt.data),B[W]=Mt,k++}r.attributes=B,r.attributesNum=k,r.index=U}function _(){let v=r.newAttributes;for(let R=0,D=v.length;R<D;R++)v[R]=0}function m(v){p(v,0)}function p(v,R){let D=r.newAttributes,U=r.enabledAttributes,B=r.attributeDivisors;D[v]=1,U[v]===0&&(i.enableVertexAttribArray(v),U[v]=1),B[v]!==R&&(i.vertexAttribDivisor(v,R),B[v]=R)}function b(){let v=r.newAttributes,R=r.enabledAttributes;for(let D=0,U=R.length;D<U;D++)R[D]!==v[D]&&(i.disableVertexAttribArray(D),R[D]=0)}function S(v,R,D,U,B,V,k){k===!0?i.vertexAttribIPointer(v,R,D,B,V):i.vertexAttribPointer(v,R,D,U,B,V)}function g(v,R,D,U){_();let B=U.attributes,V=D.getAttributes(),k=R.defaultAttributeValues;for(let $ in V){let W=V[$];if(W.location>=0){let ct=B[$];if(ct===void 0&&($==="instanceMatrix"&&v.instanceMatrix&&(ct=v.instanceMatrix),$==="instanceColor"&&v.instanceColor&&(ct=v.instanceColor)),ct!==void 0){let gt=ct.normalized,Mt=ct.itemSize,rt=t.get(ct);if(rt===void 0)continue;let ut=rt.buffer,Vt=rt.type,It=rt.bytesPerElement,q=Vt===i.INT||Vt===i.UNSIGNED_INT||ct.gpuType===pa;if(ct.isInterleavedBufferAttribute){let tt=ct.data,mt=tt.stride,Pt=ct.offset;if(tt.isInstancedInterleavedBuffer){for(let bt=0;bt<W.locationSize;bt++)p(W.location+bt,tt.meshPerAttribute);v.isInstancedMesh!==!0&&U._maxInstanceCount===void 0&&(U._maxInstanceCount=tt.meshPerAttribute*tt.count)}else for(let bt=0;bt<W.locationSize;bt++)m(W.location+bt);i.bindBuffer(i.ARRAY_BUFFER,ut);for(let bt=0;bt<W.locationSize;bt++)S(W.location+bt,Mt/W.locationSize,Vt,gt,mt*It,(Pt+Mt/W.locationSize*bt)*It,q)}else{if(ct.isInstancedBufferAttribute){for(let tt=0;tt<W.locationSize;tt++)p(W.location+tt,ct.meshPerAttribute);v.isInstancedMesh!==!0&&U._maxInstanceCount===void 0&&(U._maxInstanceCount=ct.meshPerAttribute*ct.count)}else for(let tt=0;tt<W.locationSize;tt++)m(W.location+tt);i.bindBuffer(i.ARRAY_BUFFER,ut);for(let tt=0;tt<W.locationSize;tt++)S(W.location+tt,Mt/W.locationSize,Vt,gt,Mt*It,Mt/W.locationSize*tt*It,q)}}else if(k!==void 0){let gt=k[$];if(gt!==void 0)switch(gt.length){case 2:i.vertexAttrib2fv(W.location,gt);break;case 3:i.vertexAttrib3fv(W.location,gt);break;case 4:i.vertexAttrib4fv(W.location,gt);break;default:i.vertexAttrib1fv(W.location,gt)}}}}b()}function T(){L();for(let v in n){let R=n[v];for(let D in R){let U=R[D];for(let B in U)h(U[B].object),delete U[B];delete R[D]}delete n[v]}}function E(v){if(n[v.id]===void 0)return;let R=n[v.id];for(let D in R){let U=R[D];for(let B in U)h(U[B].object),delete U[B];delete R[D]}delete n[v.id]}function C(v){for(let R in n){let D=n[R];if(D[v.id]===void 0)continue;let U=D[v.id];for(let B in U)h(U[B].object),delete U[B];delete D[v.id]}}function L(){y(),o=!0,r!==s&&(r=s,l(r.object))}function y(){s.geometry=null,s.program=null,s.wireframe=!1}return{setup:a,reset:L,resetDefaultState:y,dispose:T,releaseStatesOfGeometry:E,releaseStatesOfProgram:C,initAttributes:_,enableAttribute:m,disableUnusedAttributes:b}}function Rp(i,t,e){let n;function s(l){n=l}function r(l,h){i.drawArrays(n,l,h),e.update(h,n,1)}function o(l,h,u){u!==0&&(i.drawArraysInstanced(n,l,h,u),e.update(h,n,u))}function a(l,h,u){if(u===0)return;t.get("WEBGL_multi_draw").multiDrawArraysWEBGL(n,l,0,h,0,u);let d=0;for(let x=0;x<u;x++)d+=h[x];e.update(d,n,1)}function c(l,h,u,f){if(u===0)return;let d=t.get("WEBGL_multi_draw");if(d===null)for(let x=0;x<l.length;x++)o(l[x],h[x],f[x]);else{d.multiDrawArraysInstancedWEBGL(n,l,0,h,0,f,0,u);let x=0;for(let _=0;_<u;_++)x+=h[_]*f[_];e.update(x,n,1)}}this.setMode=s,this.render=r,this.renderInstances=o,this.renderMultiDraw=a,this.renderMultiDrawInstances=c}function Ip(i,t,e,n){let s;function r(){if(s!==void 0)return s;if(t.has("EXT_texture_filter_anisotropic")===!0){let C=t.get("EXT_texture_filter_anisotropic");s=i.getParameter(C.MAX_TEXTURE_MAX_ANISOTROPY_EXT)}else s=0;return s}function o(C){return!(C!==fn&&n.convert(C)!==i.getParameter(i.IMPLEMENTATION_COLOR_READ_FORMAT))}function a(C){let L=C===Is&&(t.has("EXT_color_buffer_half_float")||t.has("EXT_color_buffer_float"));return!(C!==bn&&n.convert(C)!==i.getParameter(i.IMPLEMENTATION_COLOR_READ_TYPE)&&C!==Tn&&!L)}function c(C){if(C==="highp"){if(i.getShaderPrecisionFormat(i.VERTEX_SHADER,i.HIGH_FLOAT).precision>0&&i.getShaderPrecisionFormat(i.FRAGMENT_SHADER,i.HIGH_FLOAT).precision>0)return"highp";C="mediump"}return C==="mediump"&&i.getShaderPrecisionFormat(i.VERTEX_SHADER,i.MEDIUM_FLOAT).precision>0&&i.getShaderPrecisionFormat(i.FRAGMENT_SHADER,i.MEDIUM_FLOAT).precision>0?"mediump":"lowp"}let l=e.precision!==void 0?e.precision:"highp",h=c(l);h!==l&&(console.warn("THREE.WebGLRenderer:",l,"not supported, using",h,"instead."),l=h);let u=e.logarithmicDepthBuffer===!0,f=e.reversedDepthBuffer===!0&&t.has("EXT_clip_control"),d=i.getParameter(i.MAX_TEXTURE_IMAGE_UNITS),x=i.getParameter(i.MAX_VERTEX_TEXTURE_IMAGE_UNITS),_=i.getParameter(i.MAX_TEXTURE_SIZE),m=i.getParameter(i.MAX_CUBE_MAP_TEXTURE_SIZE),p=i.getParameter(i.MAX_VERTEX_ATTRIBS),b=i.getParameter(i.MAX_VERTEX_UNIFORM_VECTORS),S=i.getParameter(i.MAX_VARYING_VECTORS),g=i.getParameter(i.MAX_FRAGMENT_UNIFORM_VECTORS),T=x>0,E=i.getParameter(i.MAX_SAMPLES);return{isWebGL2:!0,getMaxAnisotropy:r,getMaxPrecision:c,textureFormatReadable:o,textureTypeReadable:a,precision:l,logarithmicDepthBuffer:u,reversedDepthBuffer:f,maxTextures:d,maxVertexTextures:x,maxTextureSize:_,maxCubemapSize:m,maxAttributes:p,maxVertexUniforms:b,maxVaryings:S,maxFragmentUniforms:g,vertexTextures:T,maxSamples:E}}function Pp(i){let t=this,e=null,n=0,s=!1,r=!1,o=new Cn,a=new Xt,c={value:null,needsUpdate:!1};this.uniform=c,this.numPlanes=0,this.numIntersection=0,this.init=function(u,f){let d=u.length!==0||f||n!==0||s;return s=f,n=u.length,d},this.beginShadows=function(){r=!0,h(null)},this.endShadows=function(){r=!1},this.setGlobalState=function(u,f){e=h(u,f,0)},this.setState=function(u,f,d){let x=u.clippingPlanes,_=u.clipIntersection,m=u.clipShadows,p=i.get(u);if(!s||x===null||x.length===0||r&&!m)r?h(null):l();else{let b=r?0:n,S=b*4,g=p.clippingState||null;c.value=g,g=h(x,f,S,d);for(let T=0;T!==S;++T)g[T]=e[T];p.clippingState=g,this.numIntersection=_?this.numPlanes:0,this.numPlanes+=b}};function l(){c.value!==e&&(c.value=e,c.needsUpdate=n>0),t.numPlanes=n,t.numIntersection=0}function h(u,f,d,x){let _=u!==null?u.length:0,m=null;if(_!==0){if(m=c.value,x!==!0||m===null){let p=d+_*4,b=f.matrixWorldInverse;a.getNormalMatrix(b),(m===null||m.length<p)&&(m=new Float32Array(p));for(let S=0,g=d;S!==_;++S,g+=4)o.copy(u[S]).applyMatrix4(b,a),o.normal.toArray(m,g),m[g+3]=o.constant}c.value=m,c.needsUpdate=!0}return t.numPlanes=_,t.numIntersection=0,m}}function Lp(i){let t=new WeakMap;function e(o,a){return a===ua?o.mapping=Gi:a===fa&&(o.mapping=Wi),o}function n(o){if(o&&o.isTexture){let a=o.mapping;if(a===ua||a===fa)if(t.has(o)){let c=t.get(o).texture;return e(c,o.mapping)}else{let c=o.image;if(c&&c.height>0){let l=new Fo(c.height);return l.fromEquirectangularTexture(i,o),t.set(o,l),o.addEventListener("dispose",s),e(l.texture,o.mapping)}else return null}}return o}function s(o){let a=o.target;a.removeEventListener("dispose",s);let c=t.get(a);c!==void 0&&(t.delete(a),c.dispose())}function r(){t=new WeakMap}return{get:n,dispose:r}}var Us=4,Dh=[.125,.215,.35,.446,.526,.582],Ji=20,bc=new Pr,Uh=new Gt,Tc=null,wc=0,Ec=0,Ac=!1,Zi=(1+Math.sqrt(5))/2,Ds=1/Zi,Nh=[new I(-Zi,Ds,0),new I(Zi,Ds,0),new I(-Ds,0,Zi),new I(Ds,0,Zi),new I(0,Zi,-Ds),new I(0,Zi,Ds),new I(-1,1,-1),new I(1,1,-1),new I(-1,1,1),new I(1,1,1)],Dp=new I,Fs=class{constructor(t){this._renderer=t,this._pingPongRenderTarget=null,this._lodMax=0,this._cubeSize=0,this._lodPlanes=[],this._sizeLods=[],this._sigmas=[],this._blurMaterial=null,this._cubemapMaterial=null,this._equirectMaterial=null,this._compileMaterial(this._blurMaterial)}fromScene(t,e=0,n=.1,s=100,r={}){let{size:o=256,position:a=Dp}=r;Tc=this._renderer.getRenderTarget(),wc=this._renderer.getActiveCubeFace(),Ec=this._renderer.getActiveMipmapLevel(),Ac=this._renderer.xr.enabled,this._renderer.xr.enabled=!1,this._setSize(o);let c=this._allocateTargets();return c.depthBuffer=!0,this._sceneToCubeUV(t,n,s,c,a),e>0&&this._blur(c,0,0,e),this._applyPMREM(c),this._cleanup(c),c}fromEquirectangular(t,e=null){return this._fromTexture(t,e)}fromCubemap(t,e=null){return this._fromTexture(t,e)}compileCubemapShader(){this._cubemapMaterial===null&&(this._cubemapMaterial=Bh(),this._compileMaterial(this._cubemapMaterial))}compileEquirectangularShader(){this._equirectMaterial===null&&(this._equirectMaterial=Oh(),this._compileMaterial(this._equirectMaterial))}dispose(){this._dispose(),this._cubemapMaterial!==null&&this._cubemapMaterial.dispose(),this._equirectMaterial!==null&&this._equirectMaterial.dispose()}_setSize(t){this._lodMax=Math.floor(Math.log2(t)),this._cubeSize=Math.pow(2,this._lodMax)}_dispose(){this._blurMaterial!==null&&this._blurMaterial.dispose(),this._pingPongRenderTarget!==null&&this._pingPongRenderTarget.dispose();for(let t=0;t<this._lodPlanes.length;t++)this._lodPlanes[t].dispose()}_cleanup(t){this._renderer.setRenderTarget(Tc,wc,Ec),this._renderer.xr.enabled=Ac,t.scissorTest=!1,Ka(t,0,0,t.width,t.height)}_fromTexture(t,e){t.mapping===Gi||t.mapping===Wi?this._setSize(t.image.length===0?16:t.image[0].width||t.image[0].image.width):this._setSize(t.image.width/4),Tc=this._renderer.getRenderTarget(),wc=this._renderer.getActiveCubeFace(),Ec=this._renderer.getActiveMipmapLevel(),Ac=this._renderer.xr.enabled,this._renderer.xr.enabled=!1;let n=e||this._allocateTargets();return this._textureToCubeUV(t,n),this._applyPMREM(n),this._cleanup(n),n}_allocateTargets(){let t=3*Math.max(this._cubeSize,112),e=4*this._cubeSize,n={magFilter:yn,minFilter:yn,generateMipmaps:!1,type:Is,format:fn,colorSpace:Ui,depthBuffer:!1},s=Fh(t,e,n);if(this._pingPongRenderTarget===null||this._pingPongRenderTarget.width!==t||this._pingPongRenderTarget.height!==e){this._pingPongRenderTarget!==null&&this._dispose(),this._pingPongRenderTarget=Fh(t,e,n);let{_lodMax:r}=this;({sizeLods:this._sizeLods,lodPlanes:this._lodPlanes,sigmas:this._sigmas}=Up(r)),this._blurMaterial=Np(r,t,e)}return s}_compileMaterial(t){let e=new Qt(this._lodPlanes[0],t);this._renderer.compile(e,bc)}_sceneToCubeUV(t,e,n,s,r){let c=new Le(90,1,e,n),l=[1,-1,1,1,1,1],h=[1,1,1,-1,-1,-1],u=this._renderer,f=u.autoClear,d=u.toneMapping;u.getClearColor(Uh),u.toneMapping=ti,u.autoClear=!1,u.state.buffers.depth.getReversed()&&(u.setRenderTarget(s),u.clearDepth(),u.setRenderTarget(null));let _=new ln({name:"PMREM.Background",side:Ne,depthWrite:!1,depthTest:!1}),m=new Qt(new hn,_),p=!1,b=t.background;b?b.isColor&&(_.color.copy(b),t.background=null,p=!0):(_.color.copy(Uh),p=!0);for(let S=0;S<6;S++){let g=S%3;g===0?(c.up.set(0,l[S],0),c.position.set(r.x,r.y,r.z),c.lookAt(r.x+h[S],r.y,r.z)):g===1?(c.up.set(0,0,l[S]),c.position.set(r.x,r.y,r.z),c.lookAt(r.x,r.y+h[S],r.z)):(c.up.set(0,l[S],0),c.position.set(r.x,r.y,r.z),c.lookAt(r.x,r.y,r.z+h[S]));let T=this._cubeSize;Ka(s,g*T,S>2?T:0,T,T),u.setRenderTarget(s),p&&u.render(m,c),u.render(t,c)}m.geometry.dispose(),m.material.dispose(),u.toneMapping=d,u.autoClear=f,t.background=b}_textureToCubeUV(t,e){let n=this._renderer,s=t.mapping===Gi||t.mapping===Wi;s?(this._cubemapMaterial===null&&(this._cubemapMaterial=Bh()),this._cubemapMaterial.uniforms.flipEnvMap.value=t.isRenderTargetTexture===!1?-1:1):this._equirectMaterial===null&&(this._equirectMaterial=Oh());let r=s?this._cubemapMaterial:this._equirectMaterial,o=new Qt(this._lodPlanes[0],r),a=r.uniforms;a.envMap.value=t;let c=this._cubeSize;Ka(e,0,0,3*c,2*c),n.setRenderTarget(e),n.render(o,bc)}_applyPMREM(t){let e=this._renderer,n=e.autoClear;e.autoClear=!1;let s=this._lodPlanes.length;for(let r=1;r<s;r++){let o=Math.sqrt(this._sigmas[r]*this._sigmas[r]-this._sigmas[r-1]*this._sigmas[r-1]),a=Nh[(s-r-1)%Nh.length];this._blur(t,r-1,r,o,a)}e.autoClear=n}_blur(t,e,n,s,r){let o=this._pingPongRenderTarget;this._halfBlur(t,o,e,n,s,"latitudinal",r),this._halfBlur(o,t,n,n,s,"longitudinal",r)}_halfBlur(t,e,n,s,r,o,a){let c=this._renderer,l=this._blurMaterial;o!=="latitudinal"&&o!=="longitudinal"&&console.error("blur direction must be either latitudinal or longitudinal!");let h=3,u=new Qt(this._lodPlanes[s],l),f=l.uniforms,d=this._sizeLods[n]-1,x=isFinite(r)?Math.PI/(2*d):2*Math.PI/(2*Ji-1),_=r/x,m=isFinite(r)?1+Math.floor(h*_):Ji;m>Ji&&console.warn(`sigmaRadians, ${r}, is too large and will clip, as it requested ${m} samples when the maximum is set to ${Ji}`);let p=[],b=0;for(let C=0;C<Ji;++C){let L=C/_,y=Math.exp(-L*L/2);p.push(y),C===0?b+=y:C<m&&(b+=2*y)}for(let C=0;C<p.length;C++)p[C]=p[C]/b;f.envMap.value=t.texture,f.samples.value=m,f.weights.value=p,f.latitudinal.value=o==="latitudinal",a&&(f.poleAxis.value=a);let{_lodMax:S}=this;f.dTheta.value=x,f.mipInt.value=S-n;let g=this._sizeLods[s],T=3*g*(s>S-Us?s-S+Us:0),E=4*(this._cubeSize-g);Ka(e,T,E,3*g,2*g),c.setRenderTarget(e),c.render(u,bc)}};function Up(i){let t=[],e=[],n=[],s=i,r=i-Us+1+Dh.length;for(let o=0;o<r;o++){let a=Math.pow(2,s);e.push(a);let c=1/a;o>i-Us?c=Dh[o-i+Us-1]:o===0&&(c=0),n.push(c);let l=1/(a-2),h=-l,u=1+l,f=[h,h,u,h,u,u,h,h,u,u,h,u],d=6,x=6,_=3,m=2,p=1,b=new Float32Array(_*x*d),S=new Float32Array(m*x*d),g=new Float32Array(p*x*d);for(let E=0;E<d;E++){let C=E%3*2/3-1,L=E>2?0:-1,y=[C,L,0,C+2/3,L,0,C+2/3,L+1,0,C,L,0,C+2/3,L+1,0,C,L+1,0];b.set(y,_*x*E),S.set(f,m*x*E);let v=[E,E,E,E,E,E];g.set(v,p*x*E)}let T=new _e;T.setAttribute("position",new be(b,_)),T.setAttribute("uv",new be(S,m)),T.setAttribute("faceIndex",new be(g,p)),t.push(T),s>Us&&s--}return{lodPlanes:t,sizeLods:e,sigmas:n}}function Fh(i,t,e){let n=new Pn(i,t,e);return n.texture.mapping=Ur,n.texture.name="PMREM.cubeUv",n.scissorTest=!0,n}function Ka(i,t,e,n,s){i.viewport.set(t,e,n,s),i.scissor.set(t,e,n,s)}function Np(i,t,e){let n=new Float32Array(Ji),s=new I(0,1,0);return new Mn({name:"SphericalGaussianBlur",defines:{n:Ji,CUBEUV_TEXEL_WIDTH:1/t,CUBEUV_TEXEL_HEIGHT:1/e,CUBEUV_MAX_MIP:`${i}.0`},uniforms:{envMap:{value:null},samples:{value:1},weights:{value:n},latitudinal:{value:!1},dTheta:{value:0},mipInt:{value:0},poleAxis:{value:s}},vertexShader:Oc(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			varying vec3 vOutputDirection;

			uniform sampler2D envMap;
			uniform int samples;
			uniform float weights[ n ];
			uniform bool latitudinal;
			uniform float dTheta;
			uniform float mipInt;
			uniform vec3 poleAxis;

			#define ENVMAP_TYPE_CUBE_UV
			#include <cube_uv_reflection_fragment>

			vec3 getSample( float theta, vec3 axis ) {

				float cosTheta = cos( theta );
				// Rodrigues' axis-angle rotation
				vec3 sampleDirection = vOutputDirection * cosTheta
					+ cross( axis, vOutputDirection ) * sin( theta )
					+ axis * dot( axis, vOutputDirection ) * ( 1.0 - cosTheta );

				return bilinearCubeUV( envMap, sampleDirection, mipInt );

			}

			void main() {

				vec3 axis = latitudinal ? poleAxis : cross( poleAxis, vOutputDirection );

				if ( all( equal( axis, vec3( 0.0 ) ) ) ) {

					axis = vec3( vOutputDirection.z, 0.0, - vOutputDirection.x );

				}

				axis = normalize( axis );

				gl_FragColor = vec4( 0.0, 0.0, 0.0, 1.0 );
				gl_FragColor.rgb += weights[ 0 ] * getSample( 0.0, axis );

				for ( int i = 1; i < n; i++ ) {

					if ( i >= samples ) {

						break;

					}

					float theta = dTheta * float( i );
					gl_FragColor.rgb += weights[ i ] * getSample( -1.0 * theta, axis );
					gl_FragColor.rgb += weights[ i ] * getSample( theta, axis );

				}

			}
		`,blending:jn,depthTest:!1,depthWrite:!1})}function Oh(){return new Mn({name:"EquirectangularToCubeUV",uniforms:{envMap:{value:null}},vertexShader:Oc(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			varying vec3 vOutputDirection;

			uniform sampler2D envMap;

			#include <common>

			void main() {

				vec3 outputDirection = normalize( vOutputDirection );
				vec2 uv = equirectUv( outputDirection );

				gl_FragColor = vec4( texture2D ( envMap, uv ).rgb, 1.0 );

			}
		`,blending:jn,depthTest:!1,depthWrite:!1})}function Bh(){return new Mn({name:"CubemapToCubeUV",uniforms:{envMap:{value:null},flipEnvMap:{value:-1}},vertexShader:Oc(),fragmentShader:`

			precision mediump float;
			precision mediump int;

			uniform float flipEnvMap;

			varying vec3 vOutputDirection;

			uniform samplerCube envMap;

			void main() {

				gl_FragColor = textureCube( envMap, vec3( flipEnvMap * vOutputDirection.x, vOutputDirection.yz ) );

			}
		`,blending:jn,depthTest:!1,depthWrite:!1})}function Oc(){return`

		precision mediump float;
		precision mediump int;

		attribute float faceIndex;

		varying vec3 vOutputDirection;

		// RH coordinate system; PMREM face-indexing convention
		vec3 getDirection( vec2 uv, float face ) {

			uv = 2.0 * uv - 1.0;

			vec3 direction = vec3( uv, 1.0 );

			if ( face == 0.0 ) {

				direction = direction.zyx; // ( 1, v, u ) pos x

			} else if ( face == 1.0 ) {

				direction = direction.xzy;
				direction.xz *= -1.0; // ( -u, 1, -v ) pos y

			} else if ( face == 2.0 ) {

				direction.x *= -1.0; // ( -u, v, 1 ) pos z

			} else if ( face == 3.0 ) {

				direction = direction.zyx;
				direction.xz *= -1.0; // ( -1, v, -u ) neg x

			} else if ( face == 4.0 ) {

				direction = direction.xzy;
				direction.xy *= -1.0; // ( -u, -1, v ) neg y

			} else if ( face == 5.0 ) {

				direction.z *= -1.0; // ( u, v, -1 ) neg z

			}

			return direction;

		}

		void main() {

			vOutputDirection = getDirection( uv, faceIndex );
			gl_Position = vec4( position, 1.0 );

		}
	`}function Fp(i){let t=new WeakMap,e=null;function n(a){if(a&&a.isTexture){let c=a.mapping,l=c===ua||c===fa,h=c===Gi||c===Wi;if(l||h){let u=t.get(a),f=u!==void 0?u.texture.pmremVersion:0;if(a.isRenderTargetTexture&&a.pmremVersion!==f)return e===null&&(e=new Fs(i)),u=l?e.fromEquirectangular(a,u):e.fromCubemap(a,u),u.texture.pmremVersion=a.pmremVersion,t.set(a,u),u.texture;if(u!==void 0)return u.texture;{let d=a.image;return l&&d&&d.height>0||h&&d&&s(d)?(e===null&&(e=new Fs(i)),u=l?e.fromEquirectangular(a):e.fromCubemap(a),u.texture.pmremVersion=a.pmremVersion,t.set(a,u),a.addEventListener("dispose",r),u.texture):null}}}return a}function s(a){let c=0,l=6;for(let h=0;h<l;h++)a[h]!==void 0&&c++;return c===l}function r(a){let c=a.target;c.removeEventListener("dispose",r);let l=t.get(c);l!==void 0&&(t.delete(c),l.dispose())}function o(){t=new WeakMap,e!==null&&(e.dispose(),e=null)}return{get:n,dispose:o}}function Op(i){let t={};function e(n){if(t[n]!==void 0)return t[n];let s;switch(n){case"WEBGL_depth_texture":s=i.getExtension("WEBGL_depth_texture")||i.getExtension("MOZ_WEBGL_depth_texture")||i.getExtension("WEBKIT_WEBGL_depth_texture");break;case"EXT_texture_filter_anisotropic":s=i.getExtension("EXT_texture_filter_anisotropic")||i.getExtension("MOZ_EXT_texture_filter_anisotropic")||i.getExtension("WEBKIT_EXT_texture_filter_anisotropic");break;case"WEBGL_compressed_texture_s3tc":s=i.getExtension("WEBGL_compressed_texture_s3tc")||i.getExtension("MOZ_WEBGL_compressed_texture_s3tc")||i.getExtension("WEBKIT_WEBGL_compressed_texture_s3tc");break;case"WEBGL_compressed_texture_pvrtc":s=i.getExtension("WEBGL_compressed_texture_pvrtc")||i.getExtension("WEBKIT_WEBGL_compressed_texture_pvrtc");break;default:s=i.getExtension(n)}return t[n]=s,s}return{has:function(n){return e(n)!==null},init:function(){e("EXT_color_buffer_float"),e("WEBGL_clip_cull_distance"),e("OES_texture_float_linear"),e("EXT_color_buffer_half_float"),e("WEBGL_multisampled_render_to_texture"),e("WEBGL_render_shared_exponent")},get:function(n){let s=e(n);return s===null&&xs("THREE.WebGLRenderer: "+n+" extension not supported."),s}}}function Bp(i,t,e,n){let s={},r=new WeakMap;function o(u){let f=u.target;f.index!==null&&t.remove(f.index);for(let x in f.attributes)t.remove(f.attributes[x]);f.removeEventListener("dispose",o),delete s[f.id];let d=r.get(f);d&&(t.remove(d),r.delete(f)),n.releaseStatesOfGeometry(f),f.isInstancedBufferGeometry===!0&&delete f._maxInstanceCount,e.memory.geometries--}function a(u,f){return s[f.id]===!0||(f.addEventListener("dispose",o),s[f.id]=!0,e.memory.geometries++),f}function c(u){let f=u.attributes;for(let d in f)t.update(f[d],i.ARRAY_BUFFER)}function l(u){let f=[],d=u.index,x=u.attributes.position,_=0;if(d!==null){let b=d.array;_=d.version;for(let S=0,g=b.length;S<g;S+=3){let T=b[S+0],E=b[S+1],C=b[S+2];f.push(T,E,E,C,C,T)}}else if(x!==void 0){let b=x.array;_=x.version;for(let S=0,g=b.length/3-1;S<g;S+=3){let T=S+0,E=S+1,C=S+2;f.push(T,E,E,C,C,T)}}else return;let m=new(_c(f)?hr:lr)(f,1);m.version=_;let p=r.get(u);p&&t.remove(p),r.set(u,m)}function h(u){let f=r.get(u);if(f){let d=u.index;d!==null&&f.version<d.version&&l(u)}else l(u);return r.get(u)}return{get:a,update:c,getWireframeAttribute:h}}function zp(i,t,e){let n;function s(f){n=f}let r,o;function a(f){r=f.type,o=f.bytesPerElement}function c(f,d){i.drawElements(n,d,r,f*o),e.update(d,n,1)}function l(f,d,x){x!==0&&(i.drawElementsInstanced(n,d,r,f*o,x),e.update(d,n,x))}function h(f,d,x){if(x===0)return;t.get("WEBGL_multi_draw").multiDrawElementsWEBGL(n,d,0,r,f,0,x);let m=0;for(let p=0;p<x;p++)m+=d[p];e.update(m,n,1)}function u(f,d,x,_){if(x===0)return;let m=t.get("WEBGL_multi_draw");if(m===null)for(let p=0;p<f.length;p++)l(f[p]/o,d[p],_[p]);else{m.multiDrawElementsInstancedWEBGL(n,d,0,r,f,0,_,0,x);let p=0;for(let b=0;b<x;b++)p+=d[b]*_[b];e.update(p,n,1)}}this.setMode=s,this.setIndex=a,this.render=c,this.renderInstances=l,this.renderMultiDraw=h,this.renderMultiDrawInstances=u}function kp(i){let t={geometries:0,textures:0},e={frame:0,calls:0,triangles:0,points:0,lines:0};function n(r,o,a){switch(e.calls++,o){case i.TRIANGLES:e.triangles+=a*(r/3);break;case i.LINES:e.lines+=a*(r/2);break;case i.LINE_STRIP:e.lines+=a*(r-1);break;case i.LINE_LOOP:e.lines+=a*r;break;case i.POINTS:e.points+=a*r;break;default:console.error("THREE.WebGLInfo: Unknown draw mode:",o);break}}function s(){e.calls=0,e.triangles=0,e.points=0,e.lines=0}return{memory:t,render:e,programs:null,autoReset:!0,reset:s,update:n}}function Vp(i,t,e){let n=new WeakMap,s=new re;function r(o,a,c){let l=o.morphTargetInfluences,h=a.morphAttributes.position||a.morphAttributes.normal||a.morphAttributes.color,u=h!==void 0?h.length:0,f=n.get(a);if(f===void 0||f.count!==u){let y=function(){C.dispose(),n.delete(a),a.removeEventListener("dispose",y)};f!==void 0&&f.texture.dispose();let d=a.morphAttributes.position!==void 0,x=a.morphAttributes.normal!==void 0,_=a.morphAttributes.color!==void 0,m=a.morphAttributes.position||[],p=a.morphAttributes.normal||[],b=a.morphAttributes.color||[],S=0;d===!0&&(S=1),x===!0&&(S=2),_===!0&&(S=3);let g=a.attributes.position.count*S,T=1;g>t.maxTextureSize&&(T=Math.ceil(g/t.maxTextureSize),g=t.maxTextureSize);let E=new Float32Array(g*T*4*u),C=new ar(E,g,T,u);C.type=Tn,C.needsUpdate=!0;let L=S*4;for(let v=0;v<u;v++){let R=m[v],D=p[v],U=b[v],B=g*T*4*v;for(let V=0;V<R.count;V++){let k=V*L;d===!0&&(s.fromBufferAttribute(R,V),E[B+k+0]=s.x,E[B+k+1]=s.y,E[B+k+2]=s.z,E[B+k+3]=0),x===!0&&(s.fromBufferAttribute(D,V),E[B+k+4]=s.x,E[B+k+5]=s.y,E[B+k+6]=s.z,E[B+k+7]=0),_===!0&&(s.fromBufferAttribute(U,V),E[B+k+8]=s.x,E[B+k+9]=s.y,E[B+k+10]=s.z,E[B+k+11]=U.itemSize===4?s.w:1)}}f={count:u,texture:C,size:new it(g,T)},n.set(a,f),a.addEventListener("dispose",y)}if(o.isInstancedMesh===!0&&o.morphTexture!==null)c.getUniforms().setValue(i,"morphTexture",o.morphTexture,e);else{let d=0;for(let _=0;_<l.length;_++)d+=l[_];let x=a.morphTargetsRelative?1:1-d;c.getUniforms().setValue(i,"morphTargetBaseInfluence",x),c.getUniforms().setValue(i,"morphTargetInfluences",l)}c.getUniforms().setValue(i,"morphTargetsTexture",f.texture,e),c.getUniforms().setValue(i,"morphTargetsTextureSize",f.size)}return{update:r}}function Hp(i,t,e,n){let s=new WeakMap;function r(c){let l=n.render.frame,h=c.geometry,u=t.get(c,h);if(s.get(u)!==l&&(t.update(u),s.set(u,l)),c.isInstancedMesh&&(c.hasEventListener("dispose",a)===!1&&c.addEventListener("dispose",a),s.get(c)!==l&&(e.update(c.instanceMatrix,i.ARRAY_BUFFER),c.instanceColor!==null&&e.update(c.instanceColor,i.ARRAY_BUFFER),s.set(c,l))),c.isSkinnedMesh){let f=c.skeleton;s.get(f)!==l&&(f.update(),s.set(f,l))}return u}function o(){s=new WeakMap}function a(c){let l=c.target;l.removeEventListener("dispose",a),e.remove(l.instanceMatrix),l.instanceColor!==null&&e.remove(l.instanceColor)}return{update:r,dispose:o}}var iu=new De,zh=new mr(1,1),su=new ar,ru=new Uo,ou=new fr,kh=[],Vh=[],Hh=new Float32Array(16),Gh=new Float32Array(9),Wh=new Float32Array(4);function Os(i,t,e){let n=i[0];if(n<=0||n>0)return i;let s=t*e,r=kh[s];if(r===void 0&&(r=new Float32Array(s),kh[s]=r),t!==0){n.toArray(r,0);for(let o=1,a=0;o!==t;++o)a+=e,i[o].toArray(r,a)}return r}function Ee(i,t){if(i.length!==t.length)return!1;for(let e=0,n=i.length;e<n;e++)if(i[e]!==t[e])return!1;return!0}function Ae(i,t){for(let e=0,n=t.length;e<n;e++)i[e]=t[e]}function t0(i,t){let e=Vh[t];e===void 0&&(e=new Int32Array(t),Vh[t]=e);for(let n=0;n!==t;++n)e[n]=i.allocateTextureUnit();return e}function Gp(i,t){let e=this.cache;e[0]!==t&&(i.uniform1f(this.addr,t),e[0]=t)}function Wp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y)&&(i.uniform2f(this.addr,t.x,t.y),e[0]=t.x,e[1]=t.y);else{if(Ee(e,t))return;i.uniform2fv(this.addr,t),Ae(e,t)}}function Xp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z)&&(i.uniform3f(this.addr,t.x,t.y,t.z),e[0]=t.x,e[1]=t.y,e[2]=t.z);else if(t.r!==void 0)(e[0]!==t.r||e[1]!==t.g||e[2]!==t.b)&&(i.uniform3f(this.addr,t.r,t.g,t.b),e[0]=t.r,e[1]=t.g,e[2]=t.b);else{if(Ee(e,t))return;i.uniform3fv(this.addr,t),Ae(e,t)}}function qp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z||e[3]!==t.w)&&(i.uniform4f(this.addr,t.x,t.y,t.z,t.w),e[0]=t.x,e[1]=t.y,e[2]=t.z,e[3]=t.w);else{if(Ee(e,t))return;i.uniform4fv(this.addr,t),Ae(e,t)}}function Yp(i,t){let e=this.cache,n=t.elements;if(n===void 0){if(Ee(e,t))return;i.uniformMatrix2fv(this.addr,!1,t),Ae(e,t)}else{if(Ee(e,n))return;Wh.set(n),i.uniformMatrix2fv(this.addr,!1,Wh),Ae(e,n)}}function Zp(i,t){let e=this.cache,n=t.elements;if(n===void 0){if(Ee(e,t))return;i.uniformMatrix3fv(this.addr,!1,t),Ae(e,t)}else{if(Ee(e,n))return;Gh.set(n),i.uniformMatrix3fv(this.addr,!1,Gh),Ae(e,n)}}function Jp(i,t){let e=this.cache,n=t.elements;if(n===void 0){if(Ee(e,t))return;i.uniformMatrix4fv(this.addr,!1,t),Ae(e,t)}else{if(Ee(e,n))return;Hh.set(n),i.uniformMatrix4fv(this.addr,!1,Hh),Ae(e,n)}}function $p(i,t){let e=this.cache;e[0]!==t&&(i.uniform1i(this.addr,t),e[0]=t)}function Kp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y)&&(i.uniform2i(this.addr,t.x,t.y),e[0]=t.x,e[1]=t.y);else{if(Ee(e,t))return;i.uniform2iv(this.addr,t),Ae(e,t)}}function Qp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z)&&(i.uniform3i(this.addr,t.x,t.y,t.z),e[0]=t.x,e[1]=t.y,e[2]=t.z);else{if(Ee(e,t))return;i.uniform3iv(this.addr,t),Ae(e,t)}}function jp(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z||e[3]!==t.w)&&(i.uniform4i(this.addr,t.x,t.y,t.z,t.w),e[0]=t.x,e[1]=t.y,e[2]=t.z,e[3]=t.w);else{if(Ee(e,t))return;i.uniform4iv(this.addr,t),Ae(e,t)}}function t2(i,t){let e=this.cache;e[0]!==t&&(i.uniform1ui(this.addr,t),e[0]=t)}function e2(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y)&&(i.uniform2ui(this.addr,t.x,t.y),e[0]=t.x,e[1]=t.y);else{if(Ee(e,t))return;i.uniform2uiv(this.addr,t),Ae(e,t)}}function n2(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z)&&(i.uniform3ui(this.addr,t.x,t.y,t.z),e[0]=t.x,e[1]=t.y,e[2]=t.z);else{if(Ee(e,t))return;i.uniform3uiv(this.addr,t),Ae(e,t)}}function i2(i,t){let e=this.cache;if(t.x!==void 0)(e[0]!==t.x||e[1]!==t.y||e[2]!==t.z||e[3]!==t.w)&&(i.uniform4ui(this.addr,t.x,t.y,t.z,t.w),e[0]=t.x,e[1]=t.y,e[2]=t.z,e[3]=t.w);else{if(Ee(e,t))return;i.uniform4uiv(this.addr,t),Ae(e,t)}}function s2(i,t,e){let n=this.cache,s=e.allocateTextureUnit();n[0]!==s&&(i.uniform1i(this.addr,s),n[0]=s);let r;this.type===i.SAMPLER_2D_SHADOW?(zh.compareFunction=mc,r=zh):r=iu,e.setTexture2D(t||r,s)}function r2(i,t,e){let n=this.cache,s=e.allocateTextureUnit();n[0]!==s&&(i.uniform1i(this.addr,s),n[0]=s),e.setTexture3D(t||ru,s)}function o2(i,t,e){let n=this.cache,s=e.allocateTextureUnit();n[0]!==s&&(i.uniform1i(this.addr,s),n[0]=s),e.setTextureCube(t||ou,s)}function a2(i,t,e){let n=this.cache,s=e.allocateTextureUnit();n[0]!==s&&(i.uniform1i(this.addr,s),n[0]=s),e.setTexture2DArray(t||su,s)}function c2(i){switch(i){case 5126:return Gp;case 35664:return Wp;case 35665:return Xp;case 35666:return qp;case 35674:return Yp;case 35675:return Zp;case 35676:return Jp;case 5124:case 35670:return $p;case 35667:case 35671:return Kp;case 35668:case 35672:return Qp;case 35669:case 35673:return jp;case 5125:return t2;case 36294:return e2;case 36295:return n2;case 36296:return i2;case 35678:case 36198:case 36298:case 36306:case 35682:return s2;case 35679:case 36299:case 36307:return r2;case 35680:case 36300:case 36308:case 36293:return o2;case 36289:case 36303:case 36311:case 36292:return a2}}function l2(i,t){i.uniform1fv(this.addr,t)}function h2(i,t){let e=Os(t,this.size,2);i.uniform2fv(this.addr,e)}function u2(i,t){let e=Os(t,this.size,3);i.uniform3fv(this.addr,e)}function f2(i,t){let e=Os(t,this.size,4);i.uniform4fv(this.addr,e)}function d2(i,t){let e=Os(t,this.size,4);i.uniformMatrix2fv(this.addr,!1,e)}function p2(i,t){let e=Os(t,this.size,9);i.uniformMatrix3fv(this.addr,!1,e)}function m2(i,t){let e=Os(t,this.size,16);i.uniformMatrix4fv(this.addr,!1,e)}function g2(i,t){i.uniform1iv(this.addr,t)}function _2(i,t){i.uniform2iv(this.addr,t)}function x2(i,t){i.uniform3iv(this.addr,t)}function y2(i,t){i.uniform4iv(this.addr,t)}function v2(i,t){i.uniform1uiv(this.addr,t)}function M2(i,t){i.uniform2uiv(this.addr,t)}function S2(i,t){i.uniform3uiv(this.addr,t)}function b2(i,t){i.uniform4uiv(this.addr,t)}function T2(i,t,e){let n=this.cache,s=t.length,r=t0(e,s);Ee(n,r)||(i.uniform1iv(this.addr,r),Ae(n,r));for(let o=0;o!==s;++o)e.setTexture2D(t[o]||iu,r[o])}function w2(i,t,e){let n=this.cache,s=t.length,r=t0(e,s);Ee(n,r)||(i.uniform1iv(this.addr,r),Ae(n,r));for(let o=0;o!==s;++o)e.setTexture3D(t[o]||ru,r[o])}function E2(i,t,e){let n=this.cache,s=t.length,r=t0(e,s);Ee(n,r)||(i.uniform1iv(this.addr,r),Ae(n,r));for(let o=0;o!==s;++o)e.setTextureCube(t[o]||ou,r[o])}function A2(i,t,e){let n=this.cache,s=t.length,r=t0(e,s);Ee(n,r)||(i.uniform1iv(this.addr,r),Ae(n,r));for(let o=0;o!==s;++o)e.setTexture2DArray(t[o]||su,r[o])}function C2(i){switch(i){case 5126:return l2;case 35664:return h2;case 35665:return u2;case 35666:return f2;case 35674:return d2;case 35675:return p2;case 35676:return m2;case 5124:case 35670:return g2;case 35667:case 35671:return _2;case 35668:case 35672:return x2;case 35669:case 35673:return y2;case 5125:return v2;case 36294:return M2;case 36295:return S2;case 36296:return b2;case 35678:case 36198:case 36298:case 36306:case 35682:return T2;case 35679:case 36299:case 36307:return w2;case 35680:case 36300:case 36308:case 36293:return E2;case 36289:case 36303:case 36311:case 36292:return A2}}var Rc=class{constructor(t,e,n){this.id=t,this.addr=n,this.cache=[],this.type=e.type,this.setValue=c2(e.type)}},Ic=class{constructor(t,e,n){this.id=t,this.addr=n,this.cache=[],this.type=e.type,this.size=e.size,this.setValue=C2(e.type)}},Pc=class{constructor(t){this.id=t,this.seq=[],this.map={}}setValue(t,e,n){let s=this.seq;for(let r=0,o=s.length;r!==o;++r){let a=s[r];a.setValue(t,e[a.id],n)}}},Cc=/(\w+)(\])?(\[|\.)?/g;function Xh(i,t){i.seq.push(t),i.map[t.id]=t}function R2(i,t,e){let n=i.name,s=n.length;for(Cc.lastIndex=0;;){let r=Cc.exec(n),o=Cc.lastIndex,a=r[1],c=r[2]==="]",l=r[3];if(c&&(a=a|0),l===void 0||l==="["&&o+2===s){Xh(e,l===void 0?new Rc(a,i,t):new Ic(a,i,t));break}else{let u=e.map[a];u===void 0&&(u=new Pc(a),Xh(e,u)),e=u}}}var Ns=class{constructor(t,e){this.seq=[],this.map={};let n=t.getProgramParameter(e,t.ACTIVE_UNIFORMS);for(let s=0;s<n;++s){let r=t.getActiveUniform(e,s),o=t.getUniformLocation(e,r.name);R2(r,o,this)}}setValue(t,e,n,s){let r=this.map[e];r!==void 0&&r.setValue(t,n,s)}setOptional(t,e,n){let s=e[n];s!==void 0&&this.setValue(t,n,s)}static upload(t,e,n,s){for(let r=0,o=e.length;r!==o;++r){let a=e[r],c=n[a.id];c.needsUpdate!==!1&&a.setValue(t,c.value,s)}}static seqWithValue(t,e){let n=[];for(let s=0,r=t.length;s!==r;++s){let o=t[s];o.id in e&&n.push(o)}return n}};function qh(i,t,e){let n=i.createShader(t);return i.shaderSource(n,e),i.compileShader(n),n}var I2=37297,P2=0;function L2(i,t){let e=i.split(`
`),n=[],s=Math.max(t-6,0),r=Math.min(t+6,e.length);for(let o=s;o<r;o++){let a=o+1;n.push(`${a===t?">":" "} ${a}: ${e[o]}`)}return n.join(`
`)}var Yh=new Xt;function D2(i){ee._getMatrix(Yh,ee.workingColorSpace,i);let t=`mat3( ${Yh.elements.map(e=>e.toFixed(4))} )`;switch(ee.getTransfer(i)){case sr:return[t,"LinearTransferOETF"];case oe:return[t,"sRGBTransferOETF"];default:return console.warn("THREE.WebGLProgram: Unsupported color space: ",i),[t,"LinearTransferOETF"]}}function Zh(i,t,e){let n=i.getShaderParameter(t,i.COMPILE_STATUS),r=(i.getShaderInfoLog(t)||"").trim();if(n&&r==="")return"";let o=/ERROR: 0:(\d+)/.exec(r);if(o){let a=parseInt(o[1]);return e.toUpperCase()+`

`+r+`

`+L2(i.getShaderSource(t),a)}else return r}function U2(i,t){let e=D2(t);return[`vec4 ${i}( vec4 value ) {`,`	return ${e[1]}( vec4( value.rgb * ${e[0]}, value.a ) );`,"}"].join(`
`)}function N2(i,t){let e;switch(t){case rh:e="Linear";break;case oh:e="Reinhard";break;case ah:e="Cineon";break;case ch:e="ACESFilmic";break;case hh:e="AgX";break;case uh:e="Neutral";break;case lh:e="Custom";break;default:console.warn("THREE.WebGLProgram: Unsupported toneMapping:",t),e="Linear"}return"vec3 "+i+"( vec3 color ) { return "+e+"ToneMapping( color ); }"}var Qa=new I;function F2(){ee.getLuminanceCoefficients(Qa);let i=Qa.x.toFixed(4),t=Qa.y.toFixed(4),e=Qa.z.toFixed(4);return["float luminance( const in vec3 rgb ) {",`	const vec3 weights = vec3( ${i}, ${t}, ${e} );`,"	return dot( weights, rgb );","}"].join(`
`)}function O2(i){return[i.extensionClipCullDistance?"#extension GL_ANGLE_clip_cull_distance : require":"",i.extensionMultiDraw?"#extension GL_ANGLE_multi_draw : require":""].filter(kr).join(`
`)}function B2(i){let t=[];for(let e in i){let n=i[e];n!==!1&&t.push("#define "+e+" "+n)}return t.join(`
`)}function z2(i,t){let e={},n=i.getProgramParameter(t,i.ACTIVE_ATTRIBUTES);for(let s=0;s<n;s++){let r=i.getActiveAttrib(t,s),o=r.name,a=1;r.type===i.FLOAT_MAT2&&(a=2),r.type===i.FLOAT_MAT3&&(a=3),r.type===i.FLOAT_MAT4&&(a=4),e[o]={type:r.type,location:i.getAttribLocation(t,o),locationSize:a}}return e}function kr(i){return i!==""}function Jh(i,t){let e=t.numSpotLightShadows+t.numSpotLightMaps-t.numSpotLightShadowsWithMaps;return i.replace(/NUM_DIR_LIGHTS/g,t.numDirLights).replace(/NUM_SPOT_LIGHTS/g,t.numSpotLights).replace(/NUM_SPOT_LIGHT_MAPS/g,t.numSpotLightMaps).replace(/NUM_SPOT_LIGHT_COORDS/g,e).replace(/NUM_RECT_AREA_LIGHTS/g,t.numRectAreaLights).replace(/NUM_POINT_LIGHTS/g,t.numPointLights).replace(/NUM_HEMI_LIGHTS/g,t.numHemiLights).replace(/NUM_DIR_LIGHT_SHADOWS/g,t.numDirLightShadows).replace(/NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS/g,t.numSpotLightShadowsWithMaps).replace(/NUM_SPOT_LIGHT_SHADOWS/g,t.numSpotLightShadows).replace(/NUM_POINT_LIGHT_SHADOWS/g,t.numPointLightShadows)}function $h(i,t){return i.replace(/NUM_CLIPPING_PLANES/g,t.numClippingPlanes).replace(/UNION_CLIPPING_PLANES/g,t.numClippingPlanes-t.numClipIntersection)}var k2=/^[ \t]*#include +<([\w\d./]+)>/gm;function Lc(i){return i.replace(k2,H2)}var V2=new Map;function H2(i,t){let e=Yt[t];if(e===void 0){let n=V2.get(t);if(n!==void 0)e=Yt[n],console.warn('THREE.WebGLRenderer: Shader chunk "%s" has been deprecated. Use "%s" instead.',t,n);else throw new Error("Can not resolve #include <"+t+">")}return Lc(e)}var G2=/#pragma unroll_loop_start\s+for\s*\(\s*int\s+i\s*=\s*(\d+)\s*;\s*i\s*<\s*(\d+)\s*;\s*i\s*\+\+\s*\)\s*{([\s\S]+?)}\s+#pragma unroll_loop_end/g;function Kh(i){return i.replace(G2,W2)}function W2(i,t,e,n){let s="";for(let r=parseInt(t);r<parseInt(e);r++)s+=n.replace(/\[\s*i\s*\]/g,"[ "+r+" ]").replace(/UNROLLED_LOOP_INDEX/g,r);return s}function Qh(i){let t=`precision ${i.precision} float;
	precision ${i.precision} int;
	precision ${i.precision} sampler2D;
	precision ${i.precision} samplerCube;
	precision ${i.precision} sampler3D;
	precision ${i.precision} sampler2DArray;
	precision ${i.precision} sampler2DShadow;
	precision ${i.precision} samplerCubeShadow;
	precision ${i.precision} sampler2DArrayShadow;
	precision ${i.precision} isampler2D;
	precision ${i.precision} isampler3D;
	precision ${i.precision} isamplerCube;
	precision ${i.precision} isampler2DArray;
	precision ${i.precision} usampler2D;
	precision ${i.precision} usampler3D;
	precision ${i.precision} usamplerCube;
	precision ${i.precision} usampler2DArray;
	`;return i.precision==="highp"?t+=`
#define HIGH_PRECISION`:i.precision==="mediump"?t+=`
#define MEDIUM_PRECISION`:i.precision==="lowp"&&(t+=`
#define LOW_PRECISION`),t}function X2(i){let t="SHADOWMAP_TYPE_BASIC";return i.shadowMapType===sc?t="SHADOWMAP_TYPE_PCF":i.shadowMapType===na?t="SHADOWMAP_TYPE_PCF_SOFT":i.shadowMapType===Un&&(t="SHADOWMAP_TYPE_VSM"),t}function q2(i){let t="ENVMAP_TYPE_CUBE";if(i.envMap)switch(i.envMapMode){case Gi:case Wi:t="ENVMAP_TYPE_CUBE";break;case Ur:t="ENVMAP_TYPE_CUBE_UV";break}return t}function Y2(i){let t="ENVMAP_MODE_REFLECTION";if(i.envMap)switch(i.envMapMode){case Wi:t="ENVMAP_MODE_REFRACTION";break}return t}function Z2(i){let t="ENVMAP_BLENDING_NONE";if(i.envMap)switch(i.combine){case ha:t="ENVMAP_BLENDING_MULTIPLY";break;case ih:t="ENVMAP_BLENDING_MIX";break;case sh:t="ENVMAP_BLENDING_ADD";break}return t}function J2(i){let t=i.envMapCubeUVHeight;if(t===null)return null;let e=Math.log2(t)-2,n=1/t;return{texelWidth:1/(3*Math.max(Math.pow(2,e),112)),texelHeight:n,maxMip:e}}function $2(i,t,e,n){let s=i.getContext(),r=e.defines,o=e.vertexShader,a=e.fragmentShader,c=X2(e),l=q2(e),h=Y2(e),u=Z2(e),f=J2(e),d=O2(e),x=B2(r),_=s.createProgram(),m,p,b=e.glslVersion?"#version "+e.glslVersion+`
`:"";e.isRawShaderMaterial?(m=["#define SHADER_TYPE "+e.shaderType,"#define SHADER_NAME "+e.shaderName,x].filter(kr).join(`
`),m.length>0&&(m+=`
`),p=["#define SHADER_TYPE "+e.shaderType,"#define SHADER_NAME "+e.shaderName,x].filter(kr).join(`
`),p.length>0&&(p+=`
`)):(m=[Qh(e),"#define SHADER_TYPE "+e.shaderType,"#define SHADER_NAME "+e.shaderName,x,e.extensionClipCullDistance?"#define USE_CLIP_DISTANCE":"",e.batching?"#define USE_BATCHING":"",e.batchingColor?"#define USE_BATCHING_COLOR":"",e.instancing?"#define USE_INSTANCING":"",e.instancingColor?"#define USE_INSTANCING_COLOR":"",e.instancingMorph?"#define USE_INSTANCING_MORPH":"",e.useFog&&e.fog?"#define USE_FOG":"",e.useFog&&e.fogExp2?"#define FOG_EXP2":"",e.map?"#define USE_MAP":"",e.envMap?"#define USE_ENVMAP":"",e.envMap?"#define "+h:"",e.lightMap?"#define USE_LIGHTMAP":"",e.aoMap?"#define USE_AOMAP":"",e.bumpMap?"#define USE_BUMPMAP":"",e.normalMap?"#define USE_NORMALMAP":"",e.normalMapObjectSpace?"#define USE_NORMALMAP_OBJECTSPACE":"",e.normalMapTangentSpace?"#define USE_NORMALMAP_TANGENTSPACE":"",e.displacementMap?"#define USE_DISPLACEMENTMAP":"",e.emissiveMap?"#define USE_EMISSIVEMAP":"",e.anisotropy?"#define USE_ANISOTROPY":"",e.anisotropyMap?"#define USE_ANISOTROPYMAP":"",e.clearcoatMap?"#define USE_CLEARCOATMAP":"",e.clearcoatRoughnessMap?"#define USE_CLEARCOAT_ROUGHNESSMAP":"",e.clearcoatNormalMap?"#define USE_CLEARCOAT_NORMALMAP":"",e.iridescenceMap?"#define USE_IRIDESCENCEMAP":"",e.iridescenceThicknessMap?"#define USE_IRIDESCENCE_THICKNESSMAP":"",e.specularMap?"#define USE_SPECULARMAP":"",e.specularColorMap?"#define USE_SPECULAR_COLORMAP":"",e.specularIntensityMap?"#define USE_SPECULAR_INTENSITYMAP":"",e.roughnessMap?"#define USE_ROUGHNESSMAP":"",e.metalnessMap?"#define USE_METALNESSMAP":"",e.alphaMap?"#define USE_ALPHAMAP":"",e.alphaHash?"#define USE_ALPHAHASH":"",e.transmission?"#define USE_TRANSMISSION":"",e.transmissionMap?"#define USE_TRANSMISSIONMAP":"",e.thicknessMap?"#define USE_THICKNESSMAP":"",e.sheenColorMap?"#define USE_SHEEN_COLORMAP":"",e.sheenRoughnessMap?"#define USE_SHEEN_ROUGHNESSMAP":"",e.mapUv?"#define MAP_UV "+e.mapUv:"",e.alphaMapUv?"#define ALPHAMAP_UV "+e.alphaMapUv:"",e.lightMapUv?"#define LIGHTMAP_UV "+e.lightMapUv:"",e.aoMapUv?"#define AOMAP_UV "+e.aoMapUv:"",e.emissiveMapUv?"#define EMISSIVEMAP_UV "+e.emissiveMapUv:"",e.bumpMapUv?"#define BUMPMAP_UV "+e.bumpMapUv:"",e.normalMapUv?"#define NORMALMAP_UV "+e.normalMapUv:"",e.displacementMapUv?"#define DISPLACEMENTMAP_UV "+e.displacementMapUv:"",e.metalnessMapUv?"#define METALNESSMAP_UV "+e.metalnessMapUv:"",e.roughnessMapUv?"#define ROUGHNESSMAP_UV "+e.roughnessMapUv:"",e.anisotropyMapUv?"#define ANISOTROPYMAP_UV "+e.anisotropyMapUv:"",e.clearcoatMapUv?"#define CLEARCOATMAP_UV "+e.clearcoatMapUv:"",e.clearcoatNormalMapUv?"#define CLEARCOAT_NORMALMAP_UV "+e.clearcoatNormalMapUv:"",e.clearcoatRoughnessMapUv?"#define CLEARCOAT_ROUGHNESSMAP_UV "+e.clearcoatRoughnessMapUv:"",e.iridescenceMapUv?"#define IRIDESCENCEMAP_UV "+e.iridescenceMapUv:"",e.iridescenceThicknessMapUv?"#define IRIDESCENCE_THICKNESSMAP_UV "+e.iridescenceThicknessMapUv:"",e.sheenColorMapUv?"#define SHEEN_COLORMAP_UV "+e.sheenColorMapUv:"",e.sheenRoughnessMapUv?"#define SHEEN_ROUGHNESSMAP_UV "+e.sheenRoughnessMapUv:"",e.specularMapUv?"#define SPECULARMAP_UV "+e.specularMapUv:"",e.specularColorMapUv?"#define SPECULAR_COLORMAP_UV "+e.specularColorMapUv:"",e.specularIntensityMapUv?"#define SPECULAR_INTENSITYMAP_UV "+e.specularIntensityMapUv:"",e.transmissionMapUv?"#define TRANSMISSIONMAP_UV "+e.transmissionMapUv:"",e.thicknessMapUv?"#define THICKNESSMAP_UV "+e.thicknessMapUv:"",e.vertexTangents&&e.flatShading===!1?"#define USE_TANGENT":"",e.vertexColors?"#define USE_COLOR":"",e.vertexAlphas?"#define USE_COLOR_ALPHA":"",e.vertexUv1s?"#define USE_UV1":"",e.vertexUv2s?"#define USE_UV2":"",e.vertexUv3s?"#define USE_UV3":"",e.pointsUvs?"#define USE_POINTS_UV":"",e.flatShading?"#define FLAT_SHADED":"",e.skinning?"#define USE_SKINNING":"",e.morphTargets?"#define USE_MORPHTARGETS":"",e.morphNormals&&e.flatShading===!1?"#define USE_MORPHNORMALS":"",e.morphColors?"#define USE_MORPHCOLORS":"",e.morphTargetsCount>0?"#define MORPHTARGETS_TEXTURE_STRIDE "+e.morphTextureStride:"",e.morphTargetsCount>0?"#define MORPHTARGETS_COUNT "+e.morphTargetsCount:"",e.doubleSided?"#define DOUBLE_SIDED":"",e.flipSided?"#define FLIP_SIDED":"",e.shadowMapEnabled?"#define USE_SHADOWMAP":"",e.shadowMapEnabled?"#define "+c:"",e.sizeAttenuation?"#define USE_SIZEATTENUATION":"",e.numLightProbes>0?"#define USE_LIGHT_PROBES":"",e.logarithmicDepthBuffer?"#define USE_LOGARITHMIC_DEPTH_BUFFER":"",e.reversedDepthBuffer?"#define USE_REVERSED_DEPTH_BUFFER":"","uniform mat4 modelMatrix;","uniform mat4 modelViewMatrix;","uniform mat4 projectionMatrix;","uniform mat4 viewMatrix;","uniform mat3 normalMatrix;","uniform vec3 cameraPosition;","uniform bool isOrthographic;","#ifdef USE_INSTANCING","	attribute mat4 instanceMatrix;","#endif","#ifdef USE_INSTANCING_COLOR","	attribute vec3 instanceColor;","#endif","#ifdef USE_INSTANCING_MORPH","	uniform sampler2D morphTexture;","#endif","attribute vec3 position;","attribute vec3 normal;","attribute vec2 uv;","#ifdef USE_UV1","	attribute vec2 uv1;","#endif","#ifdef USE_UV2","	attribute vec2 uv2;","#endif","#ifdef USE_UV3","	attribute vec2 uv3;","#endif","#ifdef USE_TANGENT","	attribute vec4 tangent;","#endif","#if defined( USE_COLOR_ALPHA )","	attribute vec4 color;","#elif defined( USE_COLOR )","	attribute vec3 color;","#endif","#ifdef USE_SKINNING","	attribute vec4 skinIndex;","	attribute vec4 skinWeight;","#endif",`
`].filter(kr).join(`
`),p=[Qh(e),"#define SHADER_TYPE "+e.shaderType,"#define SHADER_NAME "+e.shaderName,x,e.useFog&&e.fog?"#define USE_FOG":"",e.useFog&&e.fogExp2?"#define FOG_EXP2":"",e.alphaToCoverage?"#define ALPHA_TO_COVERAGE":"",e.map?"#define USE_MAP":"",e.matcap?"#define USE_MATCAP":"",e.envMap?"#define USE_ENVMAP":"",e.envMap?"#define "+l:"",e.envMap?"#define "+h:"",e.envMap?"#define "+u:"",f?"#define CUBEUV_TEXEL_WIDTH "+f.texelWidth:"",f?"#define CUBEUV_TEXEL_HEIGHT "+f.texelHeight:"",f?"#define CUBEUV_MAX_MIP "+f.maxMip+".0":"",e.lightMap?"#define USE_LIGHTMAP":"",e.aoMap?"#define USE_AOMAP":"",e.bumpMap?"#define USE_BUMPMAP":"",e.normalMap?"#define USE_NORMALMAP":"",e.normalMapObjectSpace?"#define USE_NORMALMAP_OBJECTSPACE":"",e.normalMapTangentSpace?"#define USE_NORMALMAP_TANGENTSPACE":"",e.emissiveMap?"#define USE_EMISSIVEMAP":"",e.anisotropy?"#define USE_ANISOTROPY":"",e.anisotropyMap?"#define USE_ANISOTROPYMAP":"",e.clearcoat?"#define USE_CLEARCOAT":"",e.clearcoatMap?"#define USE_CLEARCOATMAP":"",e.clearcoatRoughnessMap?"#define USE_CLEARCOAT_ROUGHNESSMAP":"",e.clearcoatNormalMap?"#define USE_CLEARCOAT_NORMALMAP":"",e.dispersion?"#define USE_DISPERSION":"",e.iridescence?"#define USE_IRIDESCENCE":"",e.iridescenceMap?"#define USE_IRIDESCENCEMAP":"",e.iridescenceThicknessMap?"#define USE_IRIDESCENCE_THICKNESSMAP":"",e.specularMap?"#define USE_SPECULARMAP":"",e.specularColorMap?"#define USE_SPECULAR_COLORMAP":"",e.specularIntensityMap?"#define USE_SPECULAR_INTENSITYMAP":"",e.roughnessMap?"#define USE_ROUGHNESSMAP":"",e.metalnessMap?"#define USE_METALNESSMAP":"",e.alphaMap?"#define USE_ALPHAMAP":"",e.alphaTest?"#define USE_ALPHATEST":"",e.alphaHash?"#define USE_ALPHAHASH":"",e.sheen?"#define USE_SHEEN":"",e.sheenColorMap?"#define USE_SHEEN_COLORMAP":"",e.sheenRoughnessMap?"#define USE_SHEEN_ROUGHNESSMAP":"",e.transmission?"#define USE_TRANSMISSION":"",e.transmissionMap?"#define USE_TRANSMISSIONMAP":"",e.thicknessMap?"#define USE_THICKNESSMAP":"",e.vertexTangents&&e.flatShading===!1?"#define USE_TANGENT":"",e.vertexColors||e.instancingColor||e.batchingColor?"#define USE_COLOR":"",e.vertexAlphas?"#define USE_COLOR_ALPHA":"",e.vertexUv1s?"#define USE_UV1":"",e.vertexUv2s?"#define USE_UV2":"",e.vertexUv3s?"#define USE_UV3":"",e.pointsUvs?"#define USE_POINTS_UV":"",e.gradientMap?"#define USE_GRADIENTMAP":"",e.flatShading?"#define FLAT_SHADED":"",e.doubleSided?"#define DOUBLE_SIDED":"",e.flipSided?"#define FLIP_SIDED":"",e.shadowMapEnabled?"#define USE_SHADOWMAP":"",e.shadowMapEnabled?"#define "+c:"",e.premultipliedAlpha?"#define PREMULTIPLIED_ALPHA":"",e.numLightProbes>0?"#define USE_LIGHT_PROBES":"",e.decodeVideoTexture?"#define DECODE_VIDEO_TEXTURE":"",e.decodeVideoTextureEmissive?"#define DECODE_VIDEO_TEXTURE_EMISSIVE":"",e.logarithmicDepthBuffer?"#define USE_LOGARITHMIC_DEPTH_BUFFER":"",e.reversedDepthBuffer?"#define USE_REVERSED_DEPTH_BUFFER":"","uniform mat4 viewMatrix;","uniform vec3 cameraPosition;","uniform bool isOrthographic;",e.toneMapping!==ti?"#define TONE_MAPPING":"",e.toneMapping!==ti?Yt.tonemapping_pars_fragment:"",e.toneMapping!==ti?N2("toneMapping",e.toneMapping):"",e.dithering?"#define DITHERING":"",e.opaque?"#define OPAQUE":"",Yt.colorspace_pars_fragment,U2("linearToOutputTexel",e.outputColorSpace),F2(),e.useDepthPacking?"#define DEPTH_PACKING "+e.depthPacking:"",`
`].filter(kr).join(`
`)),o=Lc(o),o=Jh(o,e),o=$h(o,e),a=Lc(a),a=Jh(a,e),a=$h(a,e),o=Kh(o),a=Kh(a),e.isRawShaderMaterial!==!0&&(b=`#version 300 es
`,m=[d,"#define attribute in","#define varying out","#define texture2D texture"].join(`
`)+`
`+m,p=["#define varying in",e.glslVersion===gc?"":"layout(location = 0) out highp vec4 pc_fragColor;",e.glslVersion===gc?"":"#define gl_FragColor pc_fragColor","#define gl_FragDepthEXT gl_FragDepth","#define texture2D texture","#define textureCube texture","#define texture2DProj textureProj","#define texture2DLodEXT textureLod","#define texture2DProjLodEXT textureProjLod","#define textureCubeLodEXT textureLod","#define texture2DGradEXT textureGrad","#define texture2DProjGradEXT textureProjGrad","#define textureCubeGradEXT textureGrad"].join(`
`)+`
`+p);let S=b+m+o,g=b+p+a,T=qh(s,s.VERTEX_SHADER,S),E=qh(s,s.FRAGMENT_SHADER,g);s.attachShader(_,T),s.attachShader(_,E),e.index0AttributeName!==void 0?s.bindAttribLocation(_,0,e.index0AttributeName):e.morphTargets===!0&&s.bindAttribLocation(_,0,"position"),s.linkProgram(_);function C(R){if(i.debug.checkShaderErrors){let D=s.getProgramInfoLog(_)||"",U=s.getShaderInfoLog(T)||"",B=s.getShaderInfoLog(E)||"",V=D.trim(),k=U.trim(),$=B.trim(),W=!0,ct=!0;if(s.getProgramParameter(_,s.LINK_STATUS)===!1)if(W=!1,typeof i.debug.onShaderError=="function")i.debug.onShaderError(s,_,T,E);else{let gt=Zh(s,T,"vertex"),Mt=Zh(s,E,"fragment");console.error("THREE.WebGLProgram: Shader Error "+s.getError()+" - VALIDATE_STATUS "+s.getProgramParameter(_,s.VALIDATE_STATUS)+`

Material Name: `+R.name+`
Material Type: `+R.type+`

Program Info Log: `+V+`
`+gt+`
`+Mt)}else V!==""?console.warn("THREE.WebGLProgram: Program Info Log:",V):(k===""||$==="")&&(ct=!1);ct&&(R.diagnostics={runnable:W,programLog:V,vertexShader:{log:k,prefix:m},fragmentShader:{log:$,prefix:p}})}s.deleteShader(T),s.deleteShader(E),L=new Ns(s,_),y=z2(s,_)}let L;this.getUniforms=function(){return L===void 0&&C(this),L};let y;this.getAttributes=function(){return y===void 0&&C(this),y};let v=e.rendererExtensionParallelShaderCompile===!1;return this.isReady=function(){return v===!1&&(v=s.getProgramParameter(_,I2)),v},this.destroy=function(){n.releaseStatesOfProgram(this),s.deleteProgram(_),this.program=void 0},this.type=e.shaderType,this.name=e.shaderName,this.id=P2++,this.cacheKey=t,this.usedTimes=1,this.program=_,this.vertexShader=T,this.fragmentShader=E,this}var K2=0,Dc=class{constructor(){this.shaderCache=new Map,this.materialCache=new Map}update(t){let e=t.vertexShader,n=t.fragmentShader,s=this._getShaderStage(e),r=this._getShaderStage(n),o=this._getShaderCacheForMaterial(t);return o.has(s)===!1&&(o.add(s),s.usedTimes++),o.has(r)===!1&&(o.add(r),r.usedTimes++),this}remove(t){let e=this.materialCache.get(t);for(let n of e)n.usedTimes--,n.usedTimes===0&&this.shaderCache.delete(n.code);return this.materialCache.delete(t),this}getVertexShaderID(t){return this._getShaderStage(t.vertexShader).id}getFragmentShaderID(t){return this._getShaderStage(t.fragmentShader).id}dispose(){this.shaderCache.clear(),this.materialCache.clear()}_getShaderCacheForMaterial(t){let e=this.materialCache,n=e.get(t);return n===void 0&&(n=new Set,e.set(t,n)),n}_getShaderStage(t){let e=this.shaderCache,n=e.get(t);return n===void 0&&(n=new Uc(t),e.set(t,n)),n}},Uc=class{constructor(t){this.id=K2++,this.code=t,this.usedTimes=0}};function Q2(i,t,e,n,s,r,o){let a=new vs,c=new Dc,l=new Set,h=[],u=s.logarithmicDepthBuffer,f=s.vertexTextures,d=s.precision,x={MeshDepthMaterial:"depth",MeshDistanceMaterial:"distanceRGBA",MeshNormalMaterial:"normal",MeshBasicMaterial:"basic",MeshLambertMaterial:"lambert",MeshPhongMaterial:"phong",MeshToonMaterial:"toon",MeshStandardMaterial:"physical",MeshPhysicalMaterial:"physical",MeshMatcapMaterial:"matcap",LineBasicMaterial:"basic",LineDashedMaterial:"dashed",PointsMaterial:"points",ShadowMaterial:"shadow",SpriteMaterial:"sprite"};function _(y){return l.add(y),y===0?"uv":`uv${y}`}function m(y,v,R,D,U){let B=D.fog,V=U.geometry,k=y.isMeshStandardMaterial?D.environment:null,$=(y.isMeshStandardMaterial?e:t).get(y.envMap||k),W=$&&$.mapping===Ur?$.image.height:null,ct=x[y.type];y.precision!==null&&(d=s.getMaxPrecision(y.precision),d!==y.precision&&console.warn("THREE.WebGLProgram.getParameters:",y.precision,"not supported, using",d,"instead."));let gt=V.morphAttributes.position||V.morphAttributes.normal||V.morphAttributes.color,Mt=gt!==void 0?gt.length:0,rt=0;V.morphAttributes.position!==void 0&&(rt=1),V.morphAttributes.normal!==void 0&&(rt=2),V.morphAttributes.color!==void 0&&(rt=3);let ut,Vt,It,q;if(ct){let se=Fn[ct];ut=se.vertexShader,Vt=se.fragmentShader}else ut=y.vertexShader,Vt=y.fragmentShader,c.update(y),It=c.getVertexShaderID(y),q=c.getFragmentShaderID(y);let tt=i.getRenderTarget(),mt=i.state.buffers.depth.getReversed(),Pt=U.isInstancedMesh===!0,bt=U.isBatchedMesh===!0,Wt=!!y.map,ie=!!y.matcap,P=!!$,et=!!y.aoMap,K=!!y.lightMap,J=!!y.bumpMap,Z=!!y.normalMap,dt=!!y.displacementMap,st=!!y.emissiveMap,Q=!!y.metalnessMap,Dt=!!y.roughnessMap,kt=y.anisotropy>0,A=y.clearcoat>0,M=y.dispersion>0,z=y.iridescence>0,X=y.sheen>0,nt=y.transmission>0,Y=kt&&!!y.anisotropyMap,Rt=A&&!!y.clearcoatMap,ft=A&&!!y.clearcoatNormalMap,Et=A&&!!y.clearcoatRoughnessMap,At=z&&!!y.iridescenceMap,ot=z&&!!y.iridescenceThicknessMap,vt=X&&!!y.sheenColorMap,Ot=X&&!!y.sheenRoughnessMap,Lt=!!y.specularMap,xt=!!y.specularColorMap,qt=!!y.specularIntensityMap,N=nt&&!!y.transmissionMap,ht=nt&&!!y.thicknessMap,pt=!!y.gradientMap,Tt=!!y.alphaMap,at=y.alphaTest>0,j=!!y.alphaHash,Ct=!!y.extensions,Ht=ti;y.toneMapped&&(tt===null||tt.isXRRenderTarget===!0)&&(Ht=i.toneMapping);let he={shaderID:ct,shaderType:y.type,shaderName:y.name,vertexShader:ut,fragmentShader:Vt,defines:y.defines,customVertexShaderID:It,customFragmentShaderID:q,isRawShaderMaterial:y.isRawShaderMaterial===!0,glslVersion:y.glslVersion,precision:d,batching:bt,batchingColor:bt&&U._colorsTexture!==null,instancing:Pt,instancingColor:Pt&&U.instanceColor!==null,instancingMorph:Pt&&U.morphTexture!==null,supportsVertexTextures:f,outputColorSpace:tt===null?i.outputColorSpace:tt.isXRRenderTarget===!0?tt.texture.colorSpace:Ui,alphaToCoverage:!!y.alphaToCoverage,map:Wt,matcap:ie,envMap:P,envMapMode:P&&$.mapping,envMapCubeUVHeight:W,aoMap:et,lightMap:K,bumpMap:J,normalMap:Z,displacementMap:f&&dt,emissiveMap:st,normalMapObjectSpace:Z&&y.normalMapType===mh,normalMapTangentSpace:Z&&y.normalMapType===Ja,metalnessMap:Q,roughnessMap:Dt,anisotropy:kt,anisotropyMap:Y,clearcoat:A,clearcoatMap:Rt,clearcoatNormalMap:ft,clearcoatRoughnessMap:Et,dispersion:M,iridescence:z,iridescenceMap:At,iridescenceThicknessMap:ot,sheen:X,sheenColorMap:vt,sheenRoughnessMap:Ot,specularMap:Lt,specularColorMap:xt,specularIntensityMap:qt,transmission:nt,transmissionMap:N,thicknessMap:ht,gradientMap:pt,opaque:y.transparent===!1&&y.blending===Li&&y.alphaToCoverage===!1,alphaMap:Tt,alphaTest:at,alphaHash:j,combine:y.combine,mapUv:Wt&&_(y.map.channel),aoMapUv:et&&_(y.aoMap.channel),lightMapUv:K&&_(y.lightMap.channel),bumpMapUv:J&&_(y.bumpMap.channel),normalMapUv:Z&&_(y.normalMap.channel),displacementMapUv:dt&&_(y.displacementMap.channel),emissiveMapUv:st&&_(y.emissiveMap.channel),metalnessMapUv:Q&&_(y.metalnessMap.channel),roughnessMapUv:Dt&&_(y.roughnessMap.channel),anisotropyMapUv:Y&&_(y.anisotropyMap.channel),clearcoatMapUv:Rt&&_(y.clearcoatMap.channel),clearcoatNormalMapUv:ft&&_(y.clearcoatNormalMap.channel),clearcoatRoughnessMapUv:Et&&_(y.clearcoatRoughnessMap.channel),iridescenceMapUv:At&&_(y.iridescenceMap.channel),iridescenceThicknessMapUv:ot&&_(y.iridescenceThicknessMap.channel),sheenColorMapUv:vt&&_(y.sheenColorMap.channel),sheenRoughnessMapUv:Ot&&_(y.sheenRoughnessMap.channel),specularMapUv:Lt&&_(y.specularMap.channel),specularColorMapUv:xt&&_(y.specularColorMap.channel),specularIntensityMapUv:qt&&_(y.specularIntensityMap.channel),transmissionMapUv:N&&_(y.transmissionMap.channel),thicknessMapUv:ht&&_(y.thicknessMap.channel),alphaMapUv:Tt&&_(y.alphaMap.channel),vertexTangents:!!V.attributes.tangent&&(Z||kt),vertexColors:y.vertexColors,vertexAlphas:y.vertexColors===!0&&!!V.attributes.color&&V.attributes.color.itemSize===4,pointsUvs:U.isPoints===!0&&!!V.attributes.uv&&(Wt||Tt),fog:!!B,useFog:y.fog===!0,fogExp2:!!B&&B.isFogExp2,flatShading:y.flatShading===!0&&y.wireframe===!1,sizeAttenuation:y.sizeAttenuation===!0,logarithmicDepthBuffer:u,reversedDepthBuffer:mt,skinning:U.isSkinnedMesh===!0,morphTargets:V.morphAttributes.position!==void 0,morphNormals:V.morphAttributes.normal!==void 0,morphColors:V.morphAttributes.color!==void 0,morphTargetsCount:Mt,morphTextureStride:rt,numDirLights:v.directional.length,numPointLights:v.point.length,numSpotLights:v.spot.length,numSpotLightMaps:v.spotLightMap.length,numRectAreaLights:v.rectArea.length,numHemiLights:v.hemi.length,numDirLightShadows:v.directionalShadowMap.length,numPointLightShadows:v.pointShadowMap.length,numSpotLightShadows:v.spotShadowMap.length,numSpotLightShadowsWithMaps:v.numSpotLightShadowsWithMaps,numLightProbes:v.numLightProbes,numClippingPlanes:o.numPlanes,numClipIntersection:o.numIntersection,dithering:y.dithering,shadowMapEnabled:i.shadowMap.enabled&&R.length>0,shadowMapType:i.shadowMap.type,toneMapping:Ht,decodeVideoTexture:Wt&&y.map.isVideoTexture===!0&&ee.getTransfer(y.map.colorSpace)===oe,decodeVideoTextureEmissive:st&&y.emissiveMap.isVideoTexture===!0&&ee.getTransfer(y.emissiveMap.colorSpace)===oe,premultipliedAlpha:y.premultipliedAlpha,doubleSided:y.side===Nn,flipSided:y.side===Ne,useDepthPacking:y.depthPacking>=0,depthPacking:y.depthPacking||0,index0AttributeName:y.index0AttributeName,extensionClipCullDistance:Ct&&y.extensions.clipCullDistance===!0&&n.has("WEBGL_clip_cull_distance"),extensionMultiDraw:(Ct&&y.extensions.multiDraw===!0||bt)&&n.has("WEBGL_multi_draw"),rendererExtensionParallelShaderCompile:n.has("KHR_parallel_shader_compile"),customProgramCacheKey:y.customProgramCacheKey()};return he.vertexUv1s=l.has(1),he.vertexUv2s=l.has(2),he.vertexUv3s=l.has(3),l.clear(),he}function p(y){let v=[];if(y.shaderID?v.push(y.shaderID):(v.push(y.customVertexShaderID),v.push(y.customFragmentShaderID)),y.defines!==void 0)for(let R in y.defines)v.push(R),v.push(y.defines[R]);return y.isRawShaderMaterial===!1&&(b(v,y),S(v,y),v.push(i.outputColorSpace)),v.push(y.customProgramCacheKey),v.join()}function b(y,v){y.push(v.precision),y.push(v.outputColorSpace),y.push(v.envMapMode),y.push(v.envMapCubeUVHeight),y.push(v.mapUv),y.push(v.alphaMapUv),y.push(v.lightMapUv),y.push(v.aoMapUv),y.push(v.bumpMapUv),y.push(v.normalMapUv),y.push(v.displacementMapUv),y.push(v.emissiveMapUv),y.push(v.metalnessMapUv),y.push(v.roughnessMapUv),y.push(v.anisotropyMapUv),y.push(v.clearcoatMapUv),y.push(v.clearcoatNormalMapUv),y.push(v.clearcoatRoughnessMapUv),y.push(v.iridescenceMapUv),y.push(v.iridescenceThicknessMapUv),y.push(v.sheenColorMapUv),y.push(v.sheenRoughnessMapUv),y.push(v.specularMapUv),y.push(v.specularColorMapUv),y.push(v.specularIntensityMapUv),y.push(v.transmissionMapUv),y.push(v.thicknessMapUv),y.push(v.combine),y.push(v.fogExp2),y.push(v.sizeAttenuation),y.push(v.morphTargetsCount),y.push(v.morphAttributeCount),y.push(v.numDirLights),y.push(v.numPointLights),y.push(v.numSpotLights),y.push(v.numSpotLightMaps),y.push(v.numHemiLights),y.push(v.numRectAreaLights),y.push(v.numDirLightShadows),y.push(v.numPointLightShadows),y.push(v.numSpotLightShadows),y.push(v.numSpotLightShadowsWithMaps),y.push(v.numLightProbes),y.push(v.shadowMapType),y.push(v.toneMapping),y.push(v.numClippingPlanes),y.push(v.numClipIntersection),y.push(v.depthPacking)}function S(y,v){a.disableAll(),v.supportsVertexTextures&&a.enable(0),v.instancing&&a.enable(1),v.instancingColor&&a.enable(2),v.instancingMorph&&a.enable(3),v.matcap&&a.enable(4),v.envMap&&a.enable(5),v.normalMapObjectSpace&&a.enable(6),v.normalMapTangentSpace&&a.enable(7),v.clearcoat&&a.enable(8),v.iridescence&&a.enable(9),v.alphaTest&&a.enable(10),v.vertexColors&&a.enable(11),v.vertexAlphas&&a.enable(12),v.vertexUv1s&&a.enable(13),v.vertexUv2s&&a.enable(14),v.vertexUv3s&&a.enable(15),v.vertexTangents&&a.enable(16),v.anisotropy&&a.enable(17),v.alphaHash&&a.enable(18),v.batching&&a.enable(19),v.dispersion&&a.enable(20),v.batchingColor&&a.enable(21),v.gradientMap&&a.enable(22),y.push(a.mask),a.disableAll(),v.fog&&a.enable(0),v.useFog&&a.enable(1),v.flatShading&&a.enable(2),v.logarithmicDepthBuffer&&a.enable(3),v.reversedDepthBuffer&&a.enable(4),v.skinning&&a.enable(5),v.morphTargets&&a.enable(6),v.morphNormals&&a.enable(7),v.morphColors&&a.enable(8),v.premultipliedAlpha&&a.enable(9),v.shadowMapEnabled&&a.enable(10),v.doubleSided&&a.enable(11),v.flipSided&&a.enable(12),v.useDepthPacking&&a.enable(13),v.dithering&&a.enable(14),v.transmission&&a.enable(15),v.sheen&&a.enable(16),v.opaque&&a.enable(17),v.pointsUvs&&a.enable(18),v.decodeVideoTexture&&a.enable(19),v.decodeVideoTextureEmissive&&a.enable(20),v.alphaToCoverage&&a.enable(21),y.push(a.mask)}function g(y){let v=x[y.type],R;if(v){let D=Fn[v];R=Eh.clone(D.uniforms)}else R=y.uniforms;return R}function T(y,v){let R;for(let D=0,U=h.length;D<U;D++){let B=h[D];if(B.cacheKey===v){R=B,++R.usedTimes;break}}return R===void 0&&(R=new $2(i,v,y,r),h.push(R)),R}function E(y){if(--y.usedTimes===0){let v=h.indexOf(y);h[v]=h[h.length-1],h.pop(),y.destroy()}}function C(y){c.remove(y)}function L(){c.dispose()}return{getParameters:m,getProgramCacheKey:p,getUniforms:g,acquireProgram:T,releaseProgram:E,releaseShaderCache:C,programs:h,dispose:L}}function j2(){let i=new WeakMap;function t(o){return i.has(o)}function e(o){let a=i.get(o);return a===void 0&&(a={},i.set(o,a)),a}function n(o){i.delete(o)}function s(o,a,c){i.get(o)[a]=c}function r(){i=new WeakMap}return{has:t,get:e,remove:n,update:s,dispose:r}}function t3(i,t){return i.groupOrder!==t.groupOrder?i.groupOrder-t.groupOrder:i.renderOrder!==t.renderOrder?i.renderOrder-t.renderOrder:i.material.id!==t.material.id?i.material.id-t.material.id:i.z!==t.z?i.z-t.z:i.id-t.id}function jh(i,t){return i.groupOrder!==t.groupOrder?i.groupOrder-t.groupOrder:i.renderOrder!==t.renderOrder?i.renderOrder-t.renderOrder:i.z!==t.z?t.z-i.z:i.id-t.id}function tu(){let i=[],t=0,e=[],n=[],s=[];function r(){t=0,e.length=0,n.length=0,s.length=0}function o(u,f,d,x,_,m){let p=i[t];return p===void 0?(p={id:u.id,object:u,geometry:f,material:d,groupOrder:x,renderOrder:u.renderOrder,z:_,group:m},i[t]=p):(p.id=u.id,p.object=u,p.geometry=f,p.material=d,p.groupOrder=x,p.renderOrder=u.renderOrder,p.z=_,p.group=m),t++,p}function a(u,f,d,x,_,m){let p=o(u,f,d,x,_,m);d.transmission>0?n.push(p):d.transparent===!0?s.push(p):e.push(p)}function c(u,f,d,x,_,m){let p=o(u,f,d,x,_,m);d.transmission>0?n.unshift(p):d.transparent===!0?s.unshift(p):e.unshift(p)}function l(u,f){e.length>1&&e.sort(u||t3),n.length>1&&n.sort(f||jh),s.length>1&&s.sort(f||jh)}function h(){for(let u=t,f=i.length;u<f;u++){let d=i[u];if(d.id===null)break;d.id=null,d.object=null,d.geometry=null,d.material=null,d.group=null}}return{opaque:e,transmissive:n,transparent:s,init:r,push:a,unshift:c,finish:h,sort:l}}function e3(){let i=new WeakMap;function t(n,s){let r=i.get(n),o;return r===void 0?(o=new tu,i.set(n,[o])):s>=r.length?(o=new tu,r.push(o)):o=r[s],o}function e(){i=new WeakMap}return{get:t,dispose:e}}function n3(){let i={};return{get:function(t){if(i[t.id]!==void 0)return i[t.id];let e;switch(t.type){case"DirectionalLight":e={direction:new I,color:new Gt};break;case"SpotLight":e={position:new I,direction:new I,color:new Gt,distance:0,coneCos:0,penumbraCos:0,decay:0};break;case"PointLight":e={position:new I,color:new Gt,distance:0,decay:0};break;case"HemisphereLight":e={direction:new I,skyColor:new Gt,groundColor:new Gt};break;case"RectAreaLight":e={color:new Gt,position:new I,halfWidth:new I,halfHeight:new I};break}return i[t.id]=e,e}}}function i3(){let i={};return{get:function(t){if(i[t.id]!==void 0)return i[t.id];let e;switch(t.type){case"DirectionalLight":e={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new it};break;case"SpotLight":e={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new it};break;case"PointLight":e={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new it,shadowCameraNear:1,shadowCameraFar:1e3};break}return i[t.id]=e,e}}}var s3=0;function r3(i,t){return(t.castShadow?2:0)-(i.castShadow?2:0)+(t.map?1:0)-(i.map?1:0)}function o3(i){let t=new n3,e=i3(),n={version:0,hash:{directionalLength:-1,pointLength:-1,spotLength:-1,rectAreaLength:-1,hemiLength:-1,numDirectionalShadows:-1,numPointShadows:-1,numSpotShadows:-1,numSpotMaps:-1,numLightProbes:-1},ambient:[0,0,0],probe:[],directional:[],directionalShadow:[],directionalShadowMap:[],directionalShadowMatrix:[],spot:[],spotLightMap:[],spotShadow:[],spotShadowMap:[],spotLightMatrix:[],rectArea:[],rectAreaLTC1:null,rectAreaLTC2:null,point:[],pointShadow:[],pointShadowMap:[],pointShadowMatrix:[],hemi:[],numSpotLightShadowsWithMaps:0,numLightProbes:0};for(let l=0;l<9;l++)n.probe.push(new I);let s=new I,r=new $t,o=new $t;function a(l){let h=0,u=0,f=0;for(let y=0;y<9;y++)n.probe[y].set(0,0,0);let d=0,x=0,_=0,m=0,p=0,b=0,S=0,g=0,T=0,E=0,C=0;l.sort(r3);for(let y=0,v=l.length;y<v;y++){let R=l[y],D=R.color,U=R.intensity,B=R.distance,V=R.shadow&&R.shadow.map?R.shadow.map.texture:null;if(R.isAmbientLight)h+=D.r*U,u+=D.g*U,f+=D.b*U;else if(R.isLightProbe){for(let k=0;k<9;k++)n.probe[k].addScaledVector(R.sh.coefficients[k],U);C++}else if(R.isDirectionalLight){let k=t.get(R);if(k.color.copy(R.color).multiplyScalar(R.intensity),R.castShadow){let $=R.shadow,W=e.get(R);W.shadowIntensity=$.intensity,W.shadowBias=$.bias,W.shadowNormalBias=$.normalBias,W.shadowRadius=$.radius,W.shadowMapSize=$.mapSize,n.directionalShadow[d]=W,n.directionalShadowMap[d]=V,n.directionalShadowMatrix[d]=R.shadow.matrix,b++}n.directional[d]=k,d++}else if(R.isSpotLight){let k=t.get(R);k.position.setFromMatrixPosition(R.matrixWorld),k.color.copy(D).multiplyScalar(U),k.distance=B,k.coneCos=Math.cos(R.angle),k.penumbraCos=Math.cos(R.angle*(1-R.penumbra)),k.decay=R.decay,n.spot[_]=k;let $=R.shadow;if(R.map&&(n.spotLightMap[T]=R.map,T++,$.updateMatrices(R),R.castShadow&&E++),n.spotLightMatrix[_]=$.matrix,R.castShadow){let W=e.get(R);W.shadowIntensity=$.intensity,W.shadowBias=$.bias,W.shadowNormalBias=$.normalBias,W.shadowRadius=$.radius,W.shadowMapSize=$.mapSize,n.spotShadow[_]=W,n.spotShadowMap[_]=V,g++}_++}else if(R.isRectAreaLight){let k=t.get(R);k.color.copy(D).multiplyScalar(U),k.halfWidth.set(R.width*.5,0,0),k.halfHeight.set(0,R.height*.5,0),n.rectArea[m]=k,m++}else if(R.isPointLight){let k=t.get(R);if(k.color.copy(R.color).multiplyScalar(R.intensity),k.distance=R.distance,k.decay=R.decay,R.castShadow){let $=R.shadow,W=e.get(R);W.shadowIntensity=$.intensity,W.shadowBias=$.bias,W.shadowNormalBias=$.normalBias,W.shadowRadius=$.radius,W.shadowMapSize=$.mapSize,W.shadowCameraNear=$.camera.near,W.shadowCameraFar=$.camera.far,n.pointShadow[x]=W,n.pointShadowMap[x]=V,n.pointShadowMatrix[x]=R.shadow.matrix,S++}n.point[x]=k,x++}else if(R.isHemisphereLight){let k=t.get(R);k.skyColor.copy(R.color).multiplyScalar(U),k.groundColor.copy(R.groundColor).multiplyScalar(U),n.hemi[p]=k,p++}}m>0&&(i.has("OES_texture_float_linear")===!0?(n.rectAreaLTC1=_t.LTC_FLOAT_1,n.rectAreaLTC2=_t.LTC_FLOAT_2):(n.rectAreaLTC1=_t.LTC_HALF_1,n.rectAreaLTC2=_t.LTC_HALF_2)),n.ambient[0]=h,n.ambient[1]=u,n.ambient[2]=f;let L=n.hash;(L.directionalLength!==d||L.pointLength!==x||L.spotLength!==_||L.rectAreaLength!==m||L.hemiLength!==p||L.numDirectionalShadows!==b||L.numPointShadows!==S||L.numSpotShadows!==g||L.numSpotMaps!==T||L.numLightProbes!==C)&&(n.directional.length=d,n.spot.length=_,n.rectArea.length=m,n.point.length=x,n.hemi.length=p,n.directionalShadow.length=b,n.directionalShadowMap.length=b,n.pointShadow.length=S,n.pointShadowMap.length=S,n.spotShadow.length=g,n.spotShadowMap.length=g,n.directionalShadowMatrix.length=b,n.pointShadowMatrix.length=S,n.spotLightMatrix.length=g+T-E,n.spotLightMap.length=T,n.numSpotLightShadowsWithMaps=E,n.numLightProbes=C,L.directionalLength=d,L.pointLength=x,L.spotLength=_,L.rectAreaLength=m,L.hemiLength=p,L.numDirectionalShadows=b,L.numPointShadows=S,L.numSpotShadows=g,L.numSpotMaps=T,L.numLightProbes=C,n.version=s3++)}function c(l,h){let u=0,f=0,d=0,x=0,_=0,m=h.matrixWorldInverse;for(let p=0,b=l.length;p<b;p++){let S=l[p];if(S.isDirectionalLight){let g=n.directional[u];g.direction.setFromMatrixPosition(S.matrixWorld),s.setFromMatrixPosition(S.target.matrixWorld),g.direction.sub(s),g.direction.transformDirection(m),u++}else if(S.isSpotLight){let g=n.spot[d];g.position.setFromMatrixPosition(S.matrixWorld),g.position.applyMatrix4(m),g.direction.setFromMatrixPosition(S.matrixWorld),s.setFromMatrixPosition(S.target.matrixWorld),g.direction.sub(s),g.direction.transformDirection(m),d++}else if(S.isRectAreaLight){let g=n.rectArea[x];g.position.setFromMatrixPosition(S.matrixWorld),g.position.applyMatrix4(m),o.identity(),r.copy(S.matrixWorld),r.premultiply(m),o.extractRotation(r),g.halfWidth.set(S.width*.5,0,0),g.halfHeight.set(0,S.height*.5,0),g.halfWidth.applyMatrix4(o),g.halfHeight.applyMatrix4(o),x++}else if(S.isPointLight){let g=n.point[f];g.position.setFromMatrixPosition(S.matrixWorld),g.position.applyMatrix4(m),f++}else if(S.isHemisphereLight){let g=n.hemi[_];g.direction.setFromMatrixPosition(S.matrixWorld),g.direction.transformDirection(m),_++}}}return{setup:a,setupView:c,state:n}}function eu(i){let t=new o3(i),e=[],n=[];function s(h){l.camera=h,e.length=0,n.length=0}function r(h){e.push(h)}function o(h){n.push(h)}function a(){t.setup(e)}function c(h){t.setupView(e,h)}let l={lightsArray:e,shadowsArray:n,camera:null,lights:t,transmissionRenderTarget:{}};return{init:s,state:l,setupLights:a,setupLightsView:c,pushLight:r,pushShadow:o}}function a3(i){let t=new WeakMap;function e(s,r=0){let o=t.get(s),a;return o===void 0?(a=new eu(i),t.set(s,[a])):r>=o.length?(a=new eu(i),o.push(a)):a=o[r],a}function n(){t=new WeakMap}return{get:e,dispose:n}}var c3=`void main() {
	gl_Position = vec4( position, 1.0 );
}`,l3=`uniform sampler2D shadow_pass;
uniform vec2 resolution;
uniform float radius;
#include <packing>
void main() {
	const float samples = float( VSM_SAMPLES );
	float mean = 0.0;
	float squared_mean = 0.0;
	float uvStride = samples <= 1.0 ? 0.0 : 2.0 / ( samples - 1.0 );
	float uvStart = samples <= 1.0 ? 0.0 : - 1.0;
	for ( float i = 0.0; i < samples; i ++ ) {
		float uvOffset = uvStart + i * uvStride;
		#ifdef HORIZONTAL_PASS
			vec2 distribution = unpackRGBATo2Half( texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( uvOffset, 0.0 ) * radius ) / resolution ) );
			mean += distribution.x;
			squared_mean += distribution.y * distribution.y + distribution.x * distribution.x;
		#else
			float depth = unpackRGBAToDepth( texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( 0.0, uvOffset ) * radius ) / resolution ) );
			mean += depth;
			squared_mean += depth * depth;
		#endif
	}
	mean = mean / samples;
	squared_mean = squared_mean / samples;
	float std_dev = sqrt( squared_mean - mean * mean );
	gl_FragColor = pack2HalfToRGBA( vec2( mean, std_dev ) );
}`;function h3(i,t,e){let n=new ws,s=new it,r=new it,o=new re,a=new Go({depthPacking:ph}),c=new Wo,l={},h=e.maxTextureSize,u={[$n]:Ne,[Ne]:$n,[Nn]:Nn},f=new Mn({defines:{VSM_SAMPLES:8},uniforms:{shadow_pass:{value:null},resolution:{value:new it},radius:{value:4}},vertexShader:c3,fragmentShader:l3}),d=f.clone();d.defines.HORIZONTAL_PASS=1;let x=new _e;x.setAttribute("position",new be(new Float32Array([-1,-1,.5,3,-1,.5,-1,3,.5]),3));let _=new Qt(x,f),m=this;this.enabled=!1,this.autoUpdate=!0,this.needsUpdate=!1,this.type=sc;let p=this.type;this.render=function(E,C,L){if(m.enabled===!1||m.autoUpdate===!1&&m.needsUpdate===!1||E.length===0)return;let y=i.getRenderTarget(),v=i.getActiveCubeFace(),R=i.getActiveMipmapLevel(),D=i.state;D.setBlending(jn),D.buffers.depth.getReversed()===!0?D.buffers.color.setClear(0,0,0,0):D.buffers.color.setClear(1,1,1,1),D.buffers.depth.setTest(!0),D.setScissorTest(!1);let U=p!==Un&&this.type===Un,B=p===Un&&this.type!==Un;for(let V=0,k=E.length;V<k;V++){let $=E[V],W=$.shadow;if(W===void 0){console.warn("THREE.WebGLShadowMap:",$,"has no shadow.");continue}if(W.autoUpdate===!1&&W.needsUpdate===!1)continue;s.copy(W.mapSize);let ct=W.getFrameExtents();if(s.multiply(ct),r.copy(W.mapSize),(s.x>h||s.y>h)&&(s.x>h&&(r.x=Math.floor(h/ct.x),s.x=r.x*ct.x,W.mapSize.x=r.x),s.y>h&&(r.y=Math.floor(h/ct.y),s.y=r.y*ct.y,W.mapSize.y=r.y)),W.map===null||U===!0||B===!0){let Mt=this.type!==Un?{minFilter:qe,magFilter:qe}:{};W.map!==null&&W.map.dispose(),W.map=new Pn(s.x,s.y,Mt),W.map.texture.name=$.name+".shadowMap",W.camera.updateProjectionMatrix()}i.setRenderTarget(W.map),i.clear();let gt=W.getViewportCount();for(let Mt=0;Mt<gt;Mt++){let rt=W.getViewport(Mt);o.set(r.x*rt.x,r.y*rt.y,r.x*rt.z,r.y*rt.w),D.viewport(o),W.updateMatrices($,Mt),n=W.getFrustum(),g(C,L,W.camera,$,this.type)}W.isPointLightShadow!==!0&&this.type===Un&&b(W,L),W.needsUpdate=!1}p=this.type,m.needsUpdate=!1,i.setRenderTarget(y,v,R)};function b(E,C){let L=t.update(_);f.defines.VSM_SAMPLES!==E.blurSamples&&(f.defines.VSM_SAMPLES=E.blurSamples,d.defines.VSM_SAMPLES=E.blurSamples,f.needsUpdate=!0,d.needsUpdate=!0),E.mapPass===null&&(E.mapPass=new Pn(s.x,s.y)),f.uniforms.shadow_pass.value=E.map.texture,f.uniforms.resolution.value=E.mapSize,f.uniforms.radius.value=E.radius,i.setRenderTarget(E.mapPass),i.clear(),i.renderBufferDirect(C,null,L,f,_,null),d.uniforms.shadow_pass.value=E.mapPass.texture,d.uniforms.resolution.value=E.mapSize,d.uniforms.radius.value=E.radius,i.setRenderTarget(E.map),i.clear(),i.renderBufferDirect(C,null,L,d,_,null)}function S(E,C,L,y){let v=null,R=L.isPointLight===!0?E.customDistanceMaterial:E.customDepthMaterial;if(R!==void 0)v=R;else if(v=L.isPointLight===!0?c:a,i.localClippingEnabled&&C.clipShadows===!0&&Array.isArray(C.clippingPlanes)&&C.clippingPlanes.length!==0||C.displacementMap&&C.displacementScale!==0||C.alphaMap&&C.alphaTest>0||C.map&&C.alphaTest>0||C.alphaToCoverage===!0){let D=v.uuid,U=C.uuid,B=l[D];B===void 0&&(B={},l[D]=B);let V=B[U];V===void 0&&(V=v.clone(),B[U]=V,C.addEventListener("dispose",T)),v=V}if(v.visible=C.visible,v.wireframe=C.wireframe,y===Un?v.side=C.shadowSide!==null?C.shadowSide:C.side:v.side=C.shadowSide!==null?C.shadowSide:u[C.side],v.alphaMap=C.alphaMap,v.alphaTest=C.alphaToCoverage===!0?.5:C.alphaTest,v.map=C.map,v.clipShadows=C.clipShadows,v.clippingPlanes=C.clippingPlanes,v.clipIntersection=C.clipIntersection,v.displacementMap=C.displacementMap,v.displacementScale=C.displacementScale,v.displacementBias=C.displacementBias,v.wireframeLinewidth=C.wireframeLinewidth,v.linewidth=C.linewidth,L.isPointLight===!0&&v.isMeshDistanceMaterial===!0){let D=i.properties.get(v);D.light=L}return v}function g(E,C,L,y,v){if(E.visible===!1)return;if(E.layers.test(C.layers)&&(E.isMesh||E.isLine||E.isPoints)&&(E.castShadow||E.receiveShadow&&v===Un)&&(!E.frustumCulled||n.intersectsObject(E))){E.modelViewMatrix.multiplyMatrices(L.matrixWorldInverse,E.matrixWorld);let U=t.update(E),B=E.material;if(Array.isArray(B)){let V=U.groups;for(let k=0,$=V.length;k<$;k++){let W=V[k],ct=B[W.materialIndex];if(ct&&ct.visible){let gt=S(E,ct,y,v);E.onBeforeShadow(i,E,C,L,U,gt,W),i.renderBufferDirect(L,null,U,gt,E,W),E.onAfterShadow(i,E,C,L,U,gt,W)}}}else if(B.visible){let V=S(E,B,y,v);E.onBeforeShadow(i,E,C,L,U,V,null),i.renderBufferDirect(L,null,U,V,E,null),E.onAfterShadow(i,E,C,L,U,V,null)}}let D=E.children;for(let U=0,B=D.length;U<B;U++)g(D[U],C,L,y,v)}function T(E){E.target.removeEventListener("dispose",T);for(let L in l){let y=l[L],v=E.target.uuid;v in y&&(y[v].dispose(),delete y[v])}}}var u3={[ia]:sa,[ra]:ca,[oa]:la,[Di]:aa,[sa]:ia,[ca]:ra,[la]:oa,[aa]:Di};function f3(i,t){function e(){let N=!1,ht=new re,pt=null,Tt=new re(0,0,0,0);return{setMask:function(at){pt!==at&&!N&&(i.colorMask(at,at,at,at),pt=at)},setLocked:function(at){N=at},setClear:function(at,j,Ct,Ht,he){he===!0&&(at*=Ht,j*=Ht,Ct*=Ht),ht.set(at,j,Ct,Ht),Tt.equals(ht)===!1&&(i.clearColor(at,j,Ct,Ht),Tt.copy(ht))},reset:function(){N=!1,pt=null,Tt.set(-1,0,0,0)}}}function n(){let N=!1,ht=!1,pt=null,Tt=null,at=null;return{setReversed:function(j){if(ht!==j){let Ct=t.get("EXT_clip_control");j?Ct.clipControlEXT(Ct.LOWER_LEFT_EXT,Ct.ZERO_TO_ONE_EXT):Ct.clipControlEXT(Ct.LOWER_LEFT_EXT,Ct.NEGATIVE_ONE_TO_ONE_EXT),ht=j;let Ht=at;at=null,this.setClear(Ht)}},getReversed:function(){return ht},setTest:function(j){j?tt(i.DEPTH_TEST):mt(i.DEPTH_TEST)},setMask:function(j){pt!==j&&!N&&(i.depthMask(j),pt=j)},setFunc:function(j){if(ht&&(j=u3[j]),Tt!==j){switch(j){case ia:i.depthFunc(i.NEVER);break;case sa:i.depthFunc(i.ALWAYS);break;case ra:i.depthFunc(i.LESS);break;case Di:i.depthFunc(i.LEQUAL);break;case oa:i.depthFunc(i.EQUAL);break;case aa:i.depthFunc(i.GEQUAL);break;case ca:i.depthFunc(i.GREATER);break;case la:i.depthFunc(i.NOTEQUAL);break;default:i.depthFunc(i.LEQUAL)}Tt=j}},setLocked:function(j){N=j},setClear:function(j){at!==j&&(ht&&(j=1-j),i.clearDepth(j),at=j)},reset:function(){N=!1,pt=null,Tt=null,at=null,ht=!1}}}function s(){let N=!1,ht=null,pt=null,Tt=null,at=null,j=null,Ct=null,Ht=null,he=null;return{setTest:function(se){N||(se?tt(i.STENCIL_TEST):mt(i.STENCIL_TEST))},setMask:function(se){ht!==se&&!N&&(i.stencilMask(se),ht=se)},setFunc:function(se,Vn,An){(pt!==se||Tt!==Vn||at!==An)&&(i.stencilFunc(se,Vn,An),pt=se,Tt=Vn,at=An)},setOp:function(se,Vn,An){(j!==se||Ct!==Vn||Ht!==An)&&(i.stencilOp(se,Vn,An),j=se,Ct=Vn,Ht=An)},setLocked:function(se){N=se},setClear:function(se){he!==se&&(i.clearStencil(se),he=se)},reset:function(){N=!1,ht=null,pt=null,Tt=null,at=null,j=null,Ct=null,Ht=null,he=null}}}let r=new e,o=new n,a=new s,c=new WeakMap,l=new WeakMap,h={},u={},f=new WeakMap,d=[],x=null,_=!1,m=null,p=null,b=null,S=null,g=null,T=null,E=null,C=new Gt(0,0,0),L=0,y=!1,v=null,R=null,D=null,U=null,B=null,V=i.getParameter(i.MAX_COMBINED_TEXTURE_IMAGE_UNITS),k=!1,$=0,W=i.getParameter(i.VERSION);W.indexOf("WebGL")!==-1?($=parseFloat(/^WebGL (\d)/.exec(W)[1]),k=$>=1):W.indexOf("OpenGL ES")!==-1&&($=parseFloat(/^OpenGL ES (\d)/.exec(W)[1]),k=$>=2);let ct=null,gt={},Mt=i.getParameter(i.SCISSOR_BOX),rt=i.getParameter(i.VIEWPORT),ut=new re().fromArray(Mt),Vt=new re().fromArray(rt);function It(N,ht,pt,Tt){let at=new Uint8Array(4),j=i.createTexture();i.bindTexture(N,j),i.texParameteri(N,i.TEXTURE_MIN_FILTER,i.NEAREST),i.texParameteri(N,i.TEXTURE_MAG_FILTER,i.NEAREST);for(let Ct=0;Ct<pt;Ct++)N===i.TEXTURE_3D||N===i.TEXTURE_2D_ARRAY?i.texImage3D(ht,0,i.RGBA,1,1,Tt,0,i.RGBA,i.UNSIGNED_BYTE,at):i.texImage2D(ht+Ct,0,i.RGBA,1,1,0,i.RGBA,i.UNSIGNED_BYTE,at);return j}let q={};q[i.TEXTURE_2D]=It(i.TEXTURE_2D,i.TEXTURE_2D,1),q[i.TEXTURE_CUBE_MAP]=It(i.TEXTURE_CUBE_MAP,i.TEXTURE_CUBE_MAP_POSITIVE_X,6),q[i.TEXTURE_2D_ARRAY]=It(i.TEXTURE_2D_ARRAY,i.TEXTURE_2D_ARRAY,1,1),q[i.TEXTURE_3D]=It(i.TEXTURE_3D,i.TEXTURE_3D,1,1),r.setClear(0,0,0,1),o.setClear(1),a.setClear(0),tt(i.DEPTH_TEST),o.setFunc(Di),J(!1),Z(ic),tt(i.CULL_FACE),et(jn);function tt(N){h[N]!==!0&&(i.enable(N),h[N]=!0)}function mt(N){h[N]!==!1&&(i.disable(N),h[N]=!1)}function Pt(N,ht){return u[N]!==ht?(i.bindFramebuffer(N,ht),u[N]=ht,N===i.DRAW_FRAMEBUFFER&&(u[i.FRAMEBUFFER]=ht),N===i.FRAMEBUFFER&&(u[i.DRAW_FRAMEBUFFER]=ht),!0):!1}function bt(N,ht){let pt=d,Tt=!1;if(N){pt=f.get(ht),pt===void 0&&(pt=[],f.set(ht,pt));let at=N.textures;if(pt.length!==at.length||pt[0]!==i.COLOR_ATTACHMENT0){for(let j=0,Ct=at.length;j<Ct;j++)pt[j]=i.COLOR_ATTACHMENT0+j;pt.length=at.length,Tt=!0}}else pt[0]!==i.BACK&&(pt[0]=i.BACK,Tt=!0);Tt&&i.drawBuffers(pt)}function Wt(N){return x!==N?(i.useProgram(N),x=N,!0):!1}let ie={[hi]:i.FUNC_ADD,[kl]:i.FUNC_SUBTRACT,[Vl]:i.FUNC_REVERSE_SUBTRACT};ie[Hl]=i.MIN,ie[Gl]=i.MAX;let P={[Wl]:i.ZERO,[Xl]:i.ONE,[ql]:i.SRC_COLOR,[wo]:i.SRC_ALPHA,[Ql]:i.SRC_ALPHA_SATURATE,[$l]:i.DST_COLOR,[Zl]:i.DST_ALPHA,[Yl]:i.ONE_MINUS_SRC_COLOR,[Eo]:i.ONE_MINUS_SRC_ALPHA,[Kl]:i.ONE_MINUS_DST_COLOR,[Jl]:i.ONE_MINUS_DST_ALPHA,[jl]:i.CONSTANT_COLOR,[th]:i.ONE_MINUS_CONSTANT_COLOR,[eh]:i.CONSTANT_ALPHA,[nh]:i.ONE_MINUS_CONSTANT_ALPHA};function et(N,ht,pt,Tt,at,j,Ct,Ht,he,se){if(N===jn){_===!0&&(mt(i.BLEND),_=!1);return}if(_===!1&&(tt(i.BLEND),_=!0),N!==zl){if(N!==m||se!==y){if((p!==hi||g!==hi)&&(i.blendEquation(i.FUNC_ADD),p=hi,g=hi),se)switch(N){case Li:i.blendFuncSeparate(i.ONE,i.ONE_MINUS_SRC_ALPHA,i.ONE,i.ONE_MINUS_SRC_ALPHA);break;case Dr:i.blendFunc(i.ONE,i.ONE);break;case rc:i.blendFuncSeparate(i.ZERO,i.ONE_MINUS_SRC_COLOR,i.ZERO,i.ONE);break;case oc:i.blendFuncSeparate(i.DST_COLOR,i.ONE_MINUS_SRC_ALPHA,i.ZERO,i.ONE);break;default:console.error("THREE.WebGLState: Invalid blending: ",N);break}else switch(N){case Li:i.blendFuncSeparate(i.SRC_ALPHA,i.ONE_MINUS_SRC_ALPHA,i.ONE,i.ONE_MINUS_SRC_ALPHA);break;case Dr:i.blendFuncSeparate(i.SRC_ALPHA,i.ONE,i.ONE,i.ONE);break;case rc:console.error("THREE.WebGLState: SubtractiveBlending requires material.premultipliedAlpha = true");break;case oc:console.error("THREE.WebGLState: MultiplyBlending requires material.premultipliedAlpha = true");break;default:console.error("THREE.WebGLState: Invalid blending: ",N);break}b=null,S=null,T=null,E=null,C.set(0,0,0),L=0,m=N,y=se}return}at=at||ht,j=j||pt,Ct=Ct||Tt,(ht!==p||at!==g)&&(i.blendEquationSeparate(ie[ht],ie[at]),p=ht,g=at),(pt!==b||Tt!==S||j!==T||Ct!==E)&&(i.blendFuncSeparate(P[pt],P[Tt],P[j],P[Ct]),b=pt,S=Tt,T=j,E=Ct),(Ht.equals(C)===!1||he!==L)&&(i.blendColor(Ht.r,Ht.g,Ht.b,he),C.copy(Ht),L=he),m=N,y=!1}function K(N,ht){N.side===Nn?mt(i.CULL_FACE):tt(i.CULL_FACE);let pt=N.side===Ne;ht&&(pt=!pt),J(pt),N.blending===Li&&N.transparent===!1?et(jn):et(N.blending,N.blendEquation,N.blendSrc,N.blendDst,N.blendEquationAlpha,N.blendSrcAlpha,N.blendDstAlpha,N.blendColor,N.blendAlpha,N.premultipliedAlpha),o.setFunc(N.depthFunc),o.setTest(N.depthTest),o.setMask(N.depthWrite),r.setMask(N.colorWrite);let Tt=N.stencilWrite;a.setTest(Tt),Tt&&(a.setMask(N.stencilWriteMask),a.setFunc(N.stencilFunc,N.stencilRef,N.stencilFuncMask),a.setOp(N.stencilFail,N.stencilZFail,N.stencilZPass)),st(N.polygonOffset,N.polygonOffsetFactor,N.polygonOffsetUnits),N.alphaToCoverage===!0?tt(i.SAMPLE_ALPHA_TO_COVERAGE):mt(i.SAMPLE_ALPHA_TO_COVERAGE)}function J(N){v!==N&&(N?i.frontFace(i.CW):i.frontFace(i.CCW),v=N)}function Z(N){N!==Ol?(tt(i.CULL_FACE),N!==R&&(N===ic?i.cullFace(i.BACK):N===Bl?i.cullFace(i.FRONT):i.cullFace(i.FRONT_AND_BACK))):mt(i.CULL_FACE),R=N}function dt(N){N!==D&&(k&&i.lineWidth(N),D=N)}function st(N,ht,pt){N?(tt(i.POLYGON_OFFSET_FILL),(U!==ht||B!==pt)&&(i.polygonOffset(ht,pt),U=ht,B=pt)):mt(i.POLYGON_OFFSET_FILL)}function Q(N){N?tt(i.SCISSOR_TEST):mt(i.SCISSOR_TEST)}function Dt(N){N===void 0&&(N=i.TEXTURE0+V-1),ct!==N&&(i.activeTexture(N),ct=N)}function kt(N,ht,pt){pt===void 0&&(ct===null?pt=i.TEXTURE0+V-1:pt=ct);let Tt=gt[pt];Tt===void 0&&(Tt={type:void 0,texture:void 0},gt[pt]=Tt),(Tt.type!==N||Tt.texture!==ht)&&(ct!==pt&&(i.activeTexture(pt),ct=pt),i.bindTexture(N,ht||q[N]),Tt.type=N,Tt.texture=ht)}function A(){let N=gt[ct];N!==void 0&&N.type!==void 0&&(i.bindTexture(N.type,null),N.type=void 0,N.texture=void 0)}function M(){try{i.compressedTexImage2D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function z(){try{i.compressedTexImage3D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function X(){try{i.texSubImage2D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function nt(){try{i.texSubImage3D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function Y(){try{i.compressedTexSubImage2D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function Rt(){try{i.compressedTexSubImage3D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function ft(){try{i.texStorage2D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function Et(){try{i.texStorage3D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function At(){try{i.texImage2D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function ot(){try{i.texImage3D(...arguments)}catch(N){console.error("THREE.WebGLState:",N)}}function vt(N){ut.equals(N)===!1&&(i.scissor(N.x,N.y,N.z,N.w),ut.copy(N))}function Ot(N){Vt.equals(N)===!1&&(i.viewport(N.x,N.y,N.z,N.w),Vt.copy(N))}function Lt(N,ht){let pt=l.get(ht);pt===void 0&&(pt=new WeakMap,l.set(ht,pt));let Tt=pt.get(N);Tt===void 0&&(Tt=i.getUniformBlockIndex(ht,N.name),pt.set(N,Tt))}function xt(N,ht){let Tt=l.get(ht).get(N);c.get(ht)!==Tt&&(i.uniformBlockBinding(ht,Tt,N.__bindingPointIndex),c.set(ht,Tt))}function qt(){i.disable(i.BLEND),i.disable(i.CULL_FACE),i.disable(i.DEPTH_TEST),i.disable(i.POLYGON_OFFSET_FILL),i.disable(i.SCISSOR_TEST),i.disable(i.STENCIL_TEST),i.disable(i.SAMPLE_ALPHA_TO_COVERAGE),i.blendEquation(i.FUNC_ADD),i.blendFunc(i.ONE,i.ZERO),i.blendFuncSeparate(i.ONE,i.ZERO,i.ONE,i.ZERO),i.blendColor(0,0,0,0),i.colorMask(!0,!0,!0,!0),i.clearColor(0,0,0,0),i.depthMask(!0),i.depthFunc(i.LESS),o.setReversed(!1),i.clearDepth(1),i.stencilMask(4294967295),i.stencilFunc(i.ALWAYS,0,4294967295),i.stencilOp(i.KEEP,i.KEEP,i.KEEP),i.clearStencil(0),i.cullFace(i.BACK),i.frontFace(i.CCW),i.polygonOffset(0,0),i.activeTexture(i.TEXTURE0),i.bindFramebuffer(i.FRAMEBUFFER,null),i.bindFramebuffer(i.DRAW_FRAMEBUFFER,null),i.bindFramebuffer(i.READ_FRAMEBUFFER,null),i.useProgram(null),i.lineWidth(1),i.scissor(0,0,i.canvas.width,i.canvas.height),i.viewport(0,0,i.canvas.width,i.canvas.height),h={},ct=null,gt={},u={},f=new WeakMap,d=[],x=null,_=!1,m=null,p=null,b=null,S=null,g=null,T=null,E=null,C=new Gt(0,0,0),L=0,y=!1,v=null,R=null,D=null,U=null,B=null,ut.set(0,0,i.canvas.width,i.canvas.height),Vt.set(0,0,i.canvas.width,i.canvas.height),r.reset(),o.reset(),a.reset()}return{buffers:{color:r,depth:o,stencil:a},enable:tt,disable:mt,bindFramebuffer:Pt,drawBuffers:bt,useProgram:Wt,setBlending:et,setMaterial:K,setFlipSided:J,setCullFace:Z,setLineWidth:dt,setPolygonOffset:st,setScissorTest:Q,activeTexture:Dt,bindTexture:kt,unbindTexture:A,compressedTexImage2D:M,compressedTexImage3D:z,texImage2D:At,texImage3D:ot,updateUBOMapping:Lt,uniformBlockBinding:xt,texStorage2D:ft,texStorage3D:Et,texSubImage2D:X,texSubImage3D:nt,compressedTexSubImage2D:Y,compressedTexSubImage3D:Rt,scissor:vt,viewport:Ot,reset:qt}}function d3(i,t,e,n,s,r,o){let a=t.has("WEBGL_multisampled_render_to_texture")?t.get("WEBGL_multisampled_render_to_texture"):null,c=typeof navigator>"u"?!1:/OculusBrowser/g.test(navigator.userAgent),l=new it,h=new WeakMap,u,f=new WeakMap,d=!1;try{d=typeof OffscreenCanvas<"u"&&new OffscreenCanvas(1,1).getContext("2d")!==null}catch{}function x(A,M){return d?new OffscreenCanvas(A,M):or("canvas")}function _(A,M,z){let X=1,nt=kt(A);if((nt.width>z||nt.height>z)&&(X=z/Math.max(nt.width,nt.height)),X<1)if(typeof HTMLImageElement<"u"&&A instanceof HTMLImageElement||typeof HTMLCanvasElement<"u"&&A instanceof HTMLCanvasElement||typeof ImageBitmap<"u"&&A instanceof ImageBitmap||typeof VideoFrame<"u"&&A instanceof VideoFrame){let Y=Math.floor(X*nt.width),Rt=Math.floor(X*nt.height);u===void 0&&(u=x(Y,Rt));let ft=M?x(Y,Rt):u;return ft.width=Y,ft.height=Rt,ft.getContext("2d").drawImage(A,0,0,Y,Rt),console.warn("THREE.WebGLRenderer: Texture has been resized from ("+nt.width+"x"+nt.height+") to ("+Y+"x"+Rt+")."),ft}else return"data"in A&&console.warn("THREE.WebGLRenderer: Image in DataTexture is too big ("+nt.width+"x"+nt.height+")."),A;return A}function m(A){return A.generateMipmaps}function p(A){i.generateMipmap(A)}function b(A){return A.isWebGLCubeRenderTarget?i.TEXTURE_CUBE_MAP:A.isWebGL3DRenderTarget?i.TEXTURE_3D:A.isWebGLArrayRenderTarget||A.isCompressedArrayTexture?i.TEXTURE_2D_ARRAY:i.TEXTURE_2D}function S(A,M,z,X,nt=!1){if(A!==null){if(i[A]!==void 0)return i[A];console.warn("THREE.WebGLRenderer: Attempt to use non-existing WebGL internal format '"+A+"'")}let Y=M;if(M===i.RED&&(z===i.FLOAT&&(Y=i.R32F),z===i.HALF_FLOAT&&(Y=i.R16F),z===i.UNSIGNED_BYTE&&(Y=i.R8)),M===i.RED_INTEGER&&(z===i.UNSIGNED_BYTE&&(Y=i.R8UI),z===i.UNSIGNED_SHORT&&(Y=i.R16UI),z===i.UNSIGNED_INT&&(Y=i.R32UI),z===i.BYTE&&(Y=i.R8I),z===i.SHORT&&(Y=i.R16I),z===i.INT&&(Y=i.R32I)),M===i.RG&&(z===i.FLOAT&&(Y=i.RG32F),z===i.HALF_FLOAT&&(Y=i.RG16F),z===i.UNSIGNED_BYTE&&(Y=i.RG8)),M===i.RG_INTEGER&&(z===i.UNSIGNED_BYTE&&(Y=i.RG8UI),z===i.UNSIGNED_SHORT&&(Y=i.RG16UI),z===i.UNSIGNED_INT&&(Y=i.RG32UI),z===i.BYTE&&(Y=i.RG8I),z===i.SHORT&&(Y=i.RG16I),z===i.INT&&(Y=i.RG32I)),M===i.RGB_INTEGER&&(z===i.UNSIGNED_BYTE&&(Y=i.RGB8UI),z===i.UNSIGNED_SHORT&&(Y=i.RGB16UI),z===i.UNSIGNED_INT&&(Y=i.RGB32UI),z===i.BYTE&&(Y=i.RGB8I),z===i.SHORT&&(Y=i.RGB16I),z===i.INT&&(Y=i.RGB32I)),M===i.RGBA_INTEGER&&(z===i.UNSIGNED_BYTE&&(Y=i.RGBA8UI),z===i.UNSIGNED_SHORT&&(Y=i.RGBA16UI),z===i.UNSIGNED_INT&&(Y=i.RGBA32UI),z===i.BYTE&&(Y=i.RGBA8I),z===i.SHORT&&(Y=i.RGBA16I),z===i.INT&&(Y=i.RGBA32I)),M===i.RGB&&(z===i.UNSIGNED_INT_5_9_9_9_REV&&(Y=i.RGB9_E5),z===i.UNSIGNED_INT_10F_11F_11F_REV&&(Y=i.R11F_G11F_B10F)),M===i.RGBA){let Rt=nt?sr:ee.getTransfer(X);z===i.FLOAT&&(Y=i.RGBA32F),z===i.HALF_FLOAT&&(Y=i.RGBA16F),z===i.UNSIGNED_BYTE&&(Y=Rt===oe?i.SRGB8_ALPHA8:i.RGBA8),z===i.UNSIGNED_SHORT_4_4_4_4&&(Y=i.RGBA4),z===i.UNSIGNED_SHORT_5_5_5_1&&(Y=i.RGB5_A1)}return(Y===i.R16F||Y===i.R32F||Y===i.RG16F||Y===i.RG32F||Y===i.RGBA16F||Y===i.RGBA32F)&&t.get("EXT_color_buffer_float"),Y}function g(A,M){let z;return A?M===null||M===yi||M===Ps?z=i.DEPTH24_STENCIL8:M===Tn?z=i.DEPTH32F_STENCIL8:M===Rs&&(z=i.DEPTH24_STENCIL8,console.warn("DepthTexture: 16 bit depth attachment is not supported with stencil. Using 24-bit attachment.")):M===null||M===yi||M===Ps?z=i.DEPTH_COMPONENT24:M===Tn?z=i.DEPTH_COMPONENT32F:M===Rs&&(z=i.DEPTH_COMPONENT16),z}function T(A,M){return m(A)===!0||A.isFramebufferTexture&&A.minFilter!==qe&&A.minFilter!==yn?Math.log2(Math.max(M.width,M.height))+1:A.mipmaps!==void 0&&A.mipmaps.length>0?A.mipmaps.length:A.isCompressedTexture&&Array.isArray(A.image)?M.mipmaps.length:1}function E(A){let M=A.target;M.removeEventListener("dispose",E),L(M),M.isVideoTexture&&h.delete(M)}function C(A){let M=A.target;M.removeEventListener("dispose",C),v(M)}function L(A){let M=n.get(A);if(M.__webglInit===void 0)return;let z=A.source,X=f.get(z);if(X){let nt=X[M.__cacheKey];nt.usedTimes--,nt.usedTimes===0&&y(A),Object.keys(X).length===0&&f.delete(z)}n.remove(A)}function y(A){let M=n.get(A);i.deleteTexture(M.__webglTexture);let z=A.source,X=f.get(z);delete X[M.__cacheKey],o.memory.textures--}function v(A){let M=n.get(A);if(A.depthTexture&&(A.depthTexture.dispose(),n.remove(A.depthTexture)),A.isWebGLCubeRenderTarget)for(let X=0;X<6;X++){if(Array.isArray(M.__webglFramebuffer[X]))for(let nt=0;nt<M.__webglFramebuffer[X].length;nt++)i.deleteFramebuffer(M.__webglFramebuffer[X][nt]);else i.deleteFramebuffer(M.__webglFramebuffer[X]);M.__webglDepthbuffer&&i.deleteRenderbuffer(M.__webglDepthbuffer[X])}else{if(Array.isArray(M.__webglFramebuffer))for(let X=0;X<M.__webglFramebuffer.length;X++)i.deleteFramebuffer(M.__webglFramebuffer[X]);else i.deleteFramebuffer(M.__webglFramebuffer);if(M.__webglDepthbuffer&&i.deleteRenderbuffer(M.__webglDepthbuffer),M.__webglMultisampledFramebuffer&&i.deleteFramebuffer(M.__webglMultisampledFramebuffer),M.__webglColorRenderbuffer)for(let X=0;X<M.__webglColorRenderbuffer.length;X++)M.__webglColorRenderbuffer[X]&&i.deleteRenderbuffer(M.__webglColorRenderbuffer[X]);M.__webglDepthRenderbuffer&&i.deleteRenderbuffer(M.__webglDepthRenderbuffer)}let z=A.textures;for(let X=0,nt=z.length;X<nt;X++){let Y=n.get(z[X]);Y.__webglTexture&&(i.deleteTexture(Y.__webglTexture),o.memory.textures--),n.remove(z[X])}n.remove(A)}let R=0;function D(){R=0}function U(){let A=R;return A>=s.maxTextures&&console.warn("THREE.WebGLTextures: Trying to use "+A+" texture units while this GPU supports only "+s.maxTextures),R+=1,A}function B(A){let M=[];return M.push(A.wrapS),M.push(A.wrapT),M.push(A.wrapR||0),M.push(A.magFilter),M.push(A.minFilter),M.push(A.anisotropy),M.push(A.internalFormat),M.push(A.format),M.push(A.type),M.push(A.generateMipmaps),M.push(A.premultiplyAlpha),M.push(A.flipY),M.push(A.unpackAlignment),M.push(A.colorSpace),M.join()}function V(A,M){let z=n.get(A);if(A.isVideoTexture&&Q(A),A.isRenderTargetTexture===!1&&A.isExternalTexture!==!0&&A.version>0&&z.__version!==A.version){let X=A.image;if(X===null)console.warn("THREE.WebGLRenderer: Texture marked for update but no image data found.");else if(X.complete===!1)console.warn("THREE.WebGLRenderer: Texture marked for update but image is incomplete");else{q(z,A,M);return}}else A.isExternalTexture&&(z.__webglTexture=A.sourceTexture?A.sourceTexture:null);e.bindTexture(i.TEXTURE_2D,z.__webglTexture,i.TEXTURE0+M)}function k(A,M){let z=n.get(A);if(A.isRenderTargetTexture===!1&&A.version>0&&z.__version!==A.version){q(z,A,M);return}e.bindTexture(i.TEXTURE_2D_ARRAY,z.__webglTexture,i.TEXTURE0+M)}function $(A,M){let z=n.get(A);if(A.isRenderTargetTexture===!1&&A.version>0&&z.__version!==A.version){q(z,A,M);return}e.bindTexture(i.TEXTURE_3D,z.__webglTexture,i.TEXTURE0+M)}function W(A,M){let z=n.get(A);if(A.version>0&&z.__version!==A.version){tt(z,A,M);return}e.bindTexture(i.TEXTURE_CUBE_MAP,z.__webglTexture,i.TEXTURE0+M)}let ct={[Ao]:i.REPEAT,[li]:i.CLAMP_TO_EDGE,[Co]:i.MIRRORED_REPEAT},gt={[qe]:i.NEAREST,[fh]:i.NEAREST_MIPMAP_NEAREST,[Nr]:i.NEAREST_MIPMAP_LINEAR,[yn]:i.LINEAR,[da]:i.LINEAR_MIPMAP_NEAREST,[xi]:i.LINEAR_MIPMAP_LINEAR},Mt={[gh]:i.NEVER,[Sh]:i.ALWAYS,[_h]:i.LESS,[mc]:i.LEQUAL,[xh]:i.EQUAL,[Mh]:i.GEQUAL,[yh]:i.GREATER,[vh]:i.NOTEQUAL};function rt(A,M){if(M.type===Tn&&t.has("OES_texture_float_linear")===!1&&(M.magFilter===yn||M.magFilter===da||M.magFilter===Nr||M.magFilter===xi||M.minFilter===yn||M.minFilter===da||M.minFilter===Nr||M.minFilter===xi)&&console.warn("THREE.WebGLRenderer: Unable to use linear filtering with floating point textures. OES_texture_float_linear not supported on this device."),i.texParameteri(A,i.TEXTURE_WRAP_S,ct[M.wrapS]),i.texParameteri(A,i.TEXTURE_WRAP_T,ct[M.wrapT]),(A===i.TEXTURE_3D||A===i.TEXTURE_2D_ARRAY)&&i.texParameteri(A,i.TEXTURE_WRAP_R,ct[M.wrapR]),i.texParameteri(A,i.TEXTURE_MAG_FILTER,gt[M.magFilter]),i.texParameteri(A,i.TEXTURE_MIN_FILTER,gt[M.minFilter]),M.compareFunction&&(i.texParameteri(A,i.TEXTURE_COMPARE_MODE,i.COMPARE_REF_TO_TEXTURE),i.texParameteri(A,i.TEXTURE_COMPARE_FUNC,Mt[M.compareFunction])),t.has("EXT_texture_filter_anisotropic")===!0){if(M.magFilter===qe||M.minFilter!==Nr&&M.minFilter!==xi||M.type===Tn&&t.has("OES_texture_float_linear")===!1)return;if(M.anisotropy>1||n.get(M).__currentAnisotropy){let z=t.get("EXT_texture_filter_anisotropic");i.texParameterf(A,z.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(M.anisotropy,s.getMaxAnisotropy())),n.get(M).__currentAnisotropy=M.anisotropy}}}function ut(A,M){let z=!1;A.__webglInit===void 0&&(A.__webglInit=!0,M.addEventListener("dispose",E));let X=M.source,nt=f.get(X);nt===void 0&&(nt={},f.set(X,nt));let Y=B(M);if(Y!==A.__cacheKey){nt[Y]===void 0&&(nt[Y]={texture:i.createTexture(),usedTimes:0},o.memory.textures++,z=!0),nt[Y].usedTimes++;let Rt=nt[A.__cacheKey];Rt!==void 0&&(nt[A.__cacheKey].usedTimes--,Rt.usedTimes===0&&y(M)),A.__cacheKey=Y,A.__webglTexture=nt[Y].texture}return z}function Vt(A,M,z){return Math.floor(Math.floor(A/z)/M)}function It(A,M,z,X){let Y=A.updateRanges;if(Y.length===0)e.texSubImage2D(i.TEXTURE_2D,0,0,0,M.width,M.height,z,X,M.data);else{Y.sort((ot,vt)=>ot.start-vt.start);let Rt=0;for(let ot=1;ot<Y.length;ot++){let vt=Y[Rt],Ot=Y[ot],Lt=vt.start+vt.count,xt=Vt(Ot.start,M.width,4),qt=Vt(vt.start,M.width,4);Ot.start<=Lt+1&&xt===qt&&Vt(Ot.start+Ot.count-1,M.width,4)===xt?vt.count=Math.max(vt.count,Ot.start+Ot.count-vt.start):(++Rt,Y[Rt]=Ot)}Y.length=Rt+1;let ft=i.getParameter(i.UNPACK_ROW_LENGTH),Et=i.getParameter(i.UNPACK_SKIP_PIXELS),At=i.getParameter(i.UNPACK_SKIP_ROWS);i.pixelStorei(i.UNPACK_ROW_LENGTH,M.width);for(let ot=0,vt=Y.length;ot<vt;ot++){let Ot=Y[ot],Lt=Math.floor(Ot.start/4),xt=Math.ceil(Ot.count/4),qt=Lt%M.width,N=Math.floor(Lt/M.width),ht=xt,pt=1;i.pixelStorei(i.UNPACK_SKIP_PIXELS,qt),i.pixelStorei(i.UNPACK_SKIP_ROWS,N),e.texSubImage2D(i.TEXTURE_2D,0,qt,N,ht,pt,z,X,M.data)}A.clearUpdateRanges(),i.pixelStorei(i.UNPACK_ROW_LENGTH,ft),i.pixelStorei(i.UNPACK_SKIP_PIXELS,Et),i.pixelStorei(i.UNPACK_SKIP_ROWS,At)}}function q(A,M,z){let X=i.TEXTURE_2D;(M.isDataArrayTexture||M.isCompressedArrayTexture)&&(X=i.TEXTURE_2D_ARRAY),M.isData3DTexture&&(X=i.TEXTURE_3D);let nt=ut(A,M),Y=M.source;e.bindTexture(X,A.__webglTexture,i.TEXTURE0+z);let Rt=n.get(Y);if(Y.version!==Rt.__version||nt===!0){e.activeTexture(i.TEXTURE0+z);let ft=ee.getPrimaries(ee.workingColorSpace),Et=M.colorSpace===ei?null:ee.getPrimaries(M.colorSpace),At=M.colorSpace===ei||ft===Et?i.NONE:i.BROWSER_DEFAULT_WEBGL;i.pixelStorei(i.UNPACK_FLIP_Y_WEBGL,M.flipY),i.pixelStorei(i.UNPACK_PREMULTIPLY_ALPHA_WEBGL,M.premultiplyAlpha),i.pixelStorei(i.UNPACK_ALIGNMENT,M.unpackAlignment),i.pixelStorei(i.UNPACK_COLORSPACE_CONVERSION_WEBGL,At);let ot=_(M.image,!1,s.maxTextureSize);ot=Dt(M,ot);let vt=r.convert(M.format,M.colorSpace),Ot=r.convert(M.type),Lt=S(M.internalFormat,vt,Ot,M.colorSpace,M.isVideoTexture);rt(X,M);let xt,qt=M.mipmaps,N=M.isVideoTexture!==!0,ht=Rt.__version===void 0||nt===!0,pt=Y.dataReady,Tt=T(M,ot);if(M.isDepthTexture)Lt=g(M.format===Ls,M.type),ht&&(N?e.texStorage2D(i.TEXTURE_2D,1,Lt,ot.width,ot.height):e.texImage2D(i.TEXTURE_2D,0,Lt,ot.width,ot.height,0,vt,Ot,null));else if(M.isDataTexture)if(qt.length>0){N&&ht&&e.texStorage2D(i.TEXTURE_2D,Tt,Lt,qt[0].width,qt[0].height);for(let at=0,j=qt.length;at<j;at++)xt=qt[at],N?pt&&e.texSubImage2D(i.TEXTURE_2D,at,0,0,xt.width,xt.height,vt,Ot,xt.data):e.texImage2D(i.TEXTURE_2D,at,Lt,xt.width,xt.height,0,vt,Ot,xt.data);M.generateMipmaps=!1}else N?(ht&&e.texStorage2D(i.TEXTURE_2D,Tt,Lt,ot.width,ot.height),pt&&It(M,ot,vt,Ot)):e.texImage2D(i.TEXTURE_2D,0,Lt,ot.width,ot.height,0,vt,Ot,ot.data);else if(M.isCompressedTexture)if(M.isCompressedArrayTexture){N&&ht&&e.texStorage3D(i.TEXTURE_2D_ARRAY,Tt,Lt,qt[0].width,qt[0].height,ot.depth);for(let at=0,j=qt.length;at<j;at++)if(xt=qt[at],M.format!==fn)if(vt!==null)if(N){if(pt)if(M.layerUpdates.size>0){let Ct=Sc(xt.width,xt.height,M.format,M.type);for(let Ht of M.layerUpdates){let he=xt.data.subarray(Ht*Ct/xt.data.BYTES_PER_ELEMENT,(Ht+1)*Ct/xt.data.BYTES_PER_ELEMENT);e.compressedTexSubImage3D(i.TEXTURE_2D_ARRAY,at,0,0,Ht,xt.width,xt.height,1,vt,he)}M.clearLayerUpdates()}else e.compressedTexSubImage3D(i.TEXTURE_2D_ARRAY,at,0,0,0,xt.width,xt.height,ot.depth,vt,xt.data)}else e.compressedTexImage3D(i.TEXTURE_2D_ARRAY,at,Lt,xt.width,xt.height,ot.depth,0,xt.data,0,0);else console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()");else N?pt&&e.texSubImage3D(i.TEXTURE_2D_ARRAY,at,0,0,0,xt.width,xt.height,ot.depth,vt,Ot,xt.data):e.texImage3D(i.TEXTURE_2D_ARRAY,at,Lt,xt.width,xt.height,ot.depth,0,vt,Ot,xt.data)}else{N&&ht&&e.texStorage2D(i.TEXTURE_2D,Tt,Lt,qt[0].width,qt[0].height);for(let at=0,j=qt.length;at<j;at++)xt=qt[at],M.format!==fn?vt!==null?N?pt&&e.compressedTexSubImage2D(i.TEXTURE_2D,at,0,0,xt.width,xt.height,vt,xt.data):e.compressedTexImage2D(i.TEXTURE_2D,at,Lt,xt.width,xt.height,0,xt.data):console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()"):N?pt&&e.texSubImage2D(i.TEXTURE_2D,at,0,0,xt.width,xt.height,vt,Ot,xt.data):e.texImage2D(i.TEXTURE_2D,at,Lt,xt.width,xt.height,0,vt,Ot,xt.data)}else if(M.isDataArrayTexture)if(N){if(ht&&e.texStorage3D(i.TEXTURE_2D_ARRAY,Tt,Lt,ot.width,ot.height,ot.depth),pt)if(M.layerUpdates.size>0){let at=Sc(ot.width,ot.height,M.format,M.type);for(let j of M.layerUpdates){let Ct=ot.data.subarray(j*at/ot.data.BYTES_PER_ELEMENT,(j+1)*at/ot.data.BYTES_PER_ELEMENT);e.texSubImage3D(i.TEXTURE_2D_ARRAY,0,0,0,j,ot.width,ot.height,1,vt,Ot,Ct)}M.clearLayerUpdates()}else e.texSubImage3D(i.TEXTURE_2D_ARRAY,0,0,0,0,ot.width,ot.height,ot.depth,vt,Ot,ot.data)}else e.texImage3D(i.TEXTURE_2D_ARRAY,0,Lt,ot.width,ot.height,ot.depth,0,vt,Ot,ot.data);else if(M.isData3DTexture)N?(ht&&e.texStorage3D(i.TEXTURE_3D,Tt,Lt,ot.width,ot.height,ot.depth),pt&&e.texSubImage3D(i.TEXTURE_3D,0,0,0,0,ot.width,ot.height,ot.depth,vt,Ot,ot.data)):e.texImage3D(i.TEXTURE_3D,0,Lt,ot.width,ot.height,ot.depth,0,vt,Ot,ot.data);else if(M.isFramebufferTexture){if(ht)if(N)e.texStorage2D(i.TEXTURE_2D,Tt,Lt,ot.width,ot.height);else{let at=ot.width,j=ot.height;for(let Ct=0;Ct<Tt;Ct++)e.texImage2D(i.TEXTURE_2D,Ct,Lt,at,j,0,vt,Ot,null),at>>=1,j>>=1}}else if(qt.length>0){if(N&&ht){let at=kt(qt[0]);e.texStorage2D(i.TEXTURE_2D,Tt,Lt,at.width,at.height)}for(let at=0,j=qt.length;at<j;at++)xt=qt[at],N?pt&&e.texSubImage2D(i.TEXTURE_2D,at,0,0,vt,Ot,xt):e.texImage2D(i.TEXTURE_2D,at,Lt,vt,Ot,xt);M.generateMipmaps=!1}else if(N){if(ht){let at=kt(ot);e.texStorage2D(i.TEXTURE_2D,Tt,Lt,at.width,at.height)}pt&&e.texSubImage2D(i.TEXTURE_2D,0,0,0,vt,Ot,ot)}else e.texImage2D(i.TEXTURE_2D,0,Lt,vt,Ot,ot);m(M)&&p(X),Rt.__version=Y.version,M.onUpdate&&M.onUpdate(M)}A.__version=M.version}function tt(A,M,z){if(M.image.length!==6)return;let X=ut(A,M),nt=M.source;e.bindTexture(i.TEXTURE_CUBE_MAP,A.__webglTexture,i.TEXTURE0+z);let Y=n.get(nt);if(nt.version!==Y.__version||X===!0){e.activeTexture(i.TEXTURE0+z);let Rt=ee.getPrimaries(ee.workingColorSpace),ft=M.colorSpace===ei?null:ee.getPrimaries(M.colorSpace),Et=M.colorSpace===ei||Rt===ft?i.NONE:i.BROWSER_DEFAULT_WEBGL;i.pixelStorei(i.UNPACK_FLIP_Y_WEBGL,M.flipY),i.pixelStorei(i.UNPACK_PREMULTIPLY_ALPHA_WEBGL,M.premultiplyAlpha),i.pixelStorei(i.UNPACK_ALIGNMENT,M.unpackAlignment),i.pixelStorei(i.UNPACK_COLORSPACE_CONVERSION_WEBGL,Et);let At=M.isCompressedTexture||M.image[0].isCompressedTexture,ot=M.image[0]&&M.image[0].isDataTexture,vt=[];for(let j=0;j<6;j++)!At&&!ot?vt[j]=_(M.image[j],!0,s.maxCubemapSize):vt[j]=ot?M.image[j].image:M.image[j],vt[j]=Dt(M,vt[j]);let Ot=vt[0],Lt=r.convert(M.format,M.colorSpace),xt=r.convert(M.type),qt=S(M.internalFormat,Lt,xt,M.colorSpace),N=M.isVideoTexture!==!0,ht=Y.__version===void 0||X===!0,pt=nt.dataReady,Tt=T(M,Ot);rt(i.TEXTURE_CUBE_MAP,M);let at;if(At){N&&ht&&e.texStorage2D(i.TEXTURE_CUBE_MAP,Tt,qt,Ot.width,Ot.height);for(let j=0;j<6;j++){at=vt[j].mipmaps;for(let Ct=0;Ct<at.length;Ct++){let Ht=at[Ct];M.format!==fn?Lt!==null?N?pt&&e.compressedTexSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct,0,0,Ht.width,Ht.height,Lt,Ht.data):e.compressedTexImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct,qt,Ht.width,Ht.height,0,Ht.data):console.warn("THREE.WebGLRenderer: Attempt to load unsupported compressed texture format in .setTextureCube()"):N?pt&&e.texSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct,0,0,Ht.width,Ht.height,Lt,xt,Ht.data):e.texImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct,qt,Ht.width,Ht.height,0,Lt,xt,Ht.data)}}}else{if(at=M.mipmaps,N&&ht){at.length>0&&Tt++;let j=kt(vt[0]);e.texStorage2D(i.TEXTURE_CUBE_MAP,Tt,qt,j.width,j.height)}for(let j=0;j<6;j++)if(ot){N?pt&&e.texSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,0,0,0,vt[j].width,vt[j].height,Lt,xt,vt[j].data):e.texImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,0,qt,vt[j].width,vt[j].height,0,Lt,xt,vt[j].data);for(let Ct=0;Ct<at.length;Ct++){let he=at[Ct].image[j].image;N?pt&&e.texSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct+1,0,0,he.width,he.height,Lt,xt,he.data):e.texImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct+1,qt,he.width,he.height,0,Lt,xt,he.data)}}else{N?pt&&e.texSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,0,0,0,Lt,xt,vt[j]):e.texImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,0,qt,Lt,xt,vt[j]);for(let Ct=0;Ct<at.length;Ct++){let Ht=at[Ct];N?pt&&e.texSubImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct+1,0,0,Lt,xt,Ht.image[j]):e.texImage2D(i.TEXTURE_CUBE_MAP_POSITIVE_X+j,Ct+1,qt,Lt,xt,Ht.image[j])}}}m(M)&&p(i.TEXTURE_CUBE_MAP),Y.__version=nt.version,M.onUpdate&&M.onUpdate(M)}A.__version=M.version}function mt(A,M,z,X,nt,Y){let Rt=r.convert(z.format,z.colorSpace),ft=r.convert(z.type),Et=S(z.internalFormat,Rt,ft,z.colorSpace),At=n.get(M),ot=n.get(z);if(ot.__renderTarget=M,!At.__hasExternalTextures){let vt=Math.max(1,M.width>>Y),Ot=Math.max(1,M.height>>Y);nt===i.TEXTURE_3D||nt===i.TEXTURE_2D_ARRAY?e.texImage3D(nt,Y,Et,vt,Ot,M.depth,0,Rt,ft,null):e.texImage2D(nt,Y,Et,vt,Ot,0,Rt,ft,null)}e.bindFramebuffer(i.FRAMEBUFFER,A),st(M)?a.framebufferTexture2DMultisampleEXT(i.FRAMEBUFFER,X,nt,ot.__webglTexture,0,dt(M)):(nt===i.TEXTURE_2D||nt>=i.TEXTURE_CUBE_MAP_POSITIVE_X&&nt<=i.TEXTURE_CUBE_MAP_NEGATIVE_Z)&&i.framebufferTexture2D(i.FRAMEBUFFER,X,nt,ot.__webglTexture,Y),e.bindFramebuffer(i.FRAMEBUFFER,null)}function Pt(A,M,z){if(i.bindRenderbuffer(i.RENDERBUFFER,A),M.depthBuffer){let X=M.depthTexture,nt=X&&X.isDepthTexture?X.type:null,Y=g(M.stencilBuffer,nt),Rt=M.stencilBuffer?i.DEPTH_STENCIL_ATTACHMENT:i.DEPTH_ATTACHMENT,ft=dt(M);st(M)?a.renderbufferStorageMultisampleEXT(i.RENDERBUFFER,ft,Y,M.width,M.height):z?i.renderbufferStorageMultisample(i.RENDERBUFFER,ft,Y,M.width,M.height):i.renderbufferStorage(i.RENDERBUFFER,Y,M.width,M.height),i.framebufferRenderbuffer(i.FRAMEBUFFER,Rt,i.RENDERBUFFER,A)}else{let X=M.textures;for(let nt=0;nt<X.length;nt++){let Y=X[nt],Rt=r.convert(Y.format,Y.colorSpace),ft=r.convert(Y.type),Et=S(Y.internalFormat,Rt,ft,Y.colorSpace),At=dt(M);z&&st(M)===!1?i.renderbufferStorageMultisample(i.RENDERBUFFER,At,Et,M.width,M.height):st(M)?a.renderbufferStorageMultisampleEXT(i.RENDERBUFFER,At,Et,M.width,M.height):i.renderbufferStorage(i.RENDERBUFFER,Et,M.width,M.height)}}i.bindRenderbuffer(i.RENDERBUFFER,null)}function bt(A,M){if(M&&M.isWebGLCubeRenderTarget)throw new Error("Depth Texture with cube render targets is not supported");if(e.bindFramebuffer(i.FRAMEBUFFER,A),!(M.depthTexture&&M.depthTexture.isDepthTexture))throw new Error("renderTarget.depthTexture must be an instance of THREE.DepthTexture");let X=n.get(M.depthTexture);X.__renderTarget=M,(!X.__webglTexture||M.depthTexture.image.width!==M.width||M.depthTexture.image.height!==M.height)&&(M.depthTexture.image.width=M.width,M.depthTexture.image.height=M.height,M.depthTexture.needsUpdate=!0),V(M.depthTexture,0);let nt=X.__webglTexture,Y=dt(M);if(M.depthTexture.format===_s)st(M)?a.framebufferTexture2DMultisampleEXT(i.FRAMEBUFFER,i.DEPTH_ATTACHMENT,i.TEXTURE_2D,nt,0,Y):i.framebufferTexture2D(i.FRAMEBUFFER,i.DEPTH_ATTACHMENT,i.TEXTURE_2D,nt,0);else if(M.depthTexture.format===Ls)st(M)?a.framebufferTexture2DMultisampleEXT(i.FRAMEBUFFER,i.DEPTH_STENCIL_ATTACHMENT,i.TEXTURE_2D,nt,0,Y):i.framebufferTexture2D(i.FRAMEBUFFER,i.DEPTH_STENCIL_ATTACHMENT,i.TEXTURE_2D,nt,0);else throw new Error("Unknown depthTexture format")}function Wt(A){let M=n.get(A),z=A.isWebGLCubeRenderTarget===!0;if(M.__boundDepthTexture!==A.depthTexture){let X=A.depthTexture;if(M.__depthDisposeCallback&&M.__depthDisposeCallback(),X){let nt=()=>{delete M.__boundDepthTexture,delete M.__depthDisposeCallback,X.removeEventListener("dispose",nt)};X.addEventListener("dispose",nt),M.__depthDisposeCallback=nt}M.__boundDepthTexture=X}if(A.depthTexture&&!M.__autoAllocateDepthBuffer){if(z)throw new Error("target.depthTexture not supported in Cube render targets");let X=A.texture.mipmaps;X&&X.length>0?bt(M.__webglFramebuffer[0],A):bt(M.__webglFramebuffer,A)}else if(z){M.__webglDepthbuffer=[];for(let X=0;X<6;X++)if(e.bindFramebuffer(i.FRAMEBUFFER,M.__webglFramebuffer[X]),M.__webglDepthbuffer[X]===void 0)M.__webglDepthbuffer[X]=i.createRenderbuffer(),Pt(M.__webglDepthbuffer[X],A,!1);else{let nt=A.stencilBuffer?i.DEPTH_STENCIL_ATTACHMENT:i.DEPTH_ATTACHMENT,Y=M.__webglDepthbuffer[X];i.bindRenderbuffer(i.RENDERBUFFER,Y),i.framebufferRenderbuffer(i.FRAMEBUFFER,nt,i.RENDERBUFFER,Y)}}else{let X=A.texture.mipmaps;if(X&&X.length>0?e.bindFramebuffer(i.FRAMEBUFFER,M.__webglFramebuffer[0]):e.bindFramebuffer(i.FRAMEBUFFER,M.__webglFramebuffer),M.__webglDepthbuffer===void 0)M.__webglDepthbuffer=i.createRenderbuffer(),Pt(M.__webglDepthbuffer,A,!1);else{let nt=A.stencilBuffer?i.DEPTH_STENCIL_ATTACHMENT:i.DEPTH_ATTACHMENT,Y=M.__webglDepthbuffer;i.bindRenderbuffer(i.RENDERBUFFER,Y),i.framebufferRenderbuffer(i.FRAMEBUFFER,nt,i.RENDERBUFFER,Y)}}e.bindFramebuffer(i.FRAMEBUFFER,null)}function ie(A,M,z){let X=n.get(A);M!==void 0&&mt(X.__webglFramebuffer,A,A.texture,i.COLOR_ATTACHMENT0,i.TEXTURE_2D,0),z!==void 0&&Wt(A)}function P(A){let M=A.texture,z=n.get(A),X=n.get(M);A.addEventListener("dispose",C);let nt=A.textures,Y=A.isWebGLCubeRenderTarget===!0,Rt=nt.length>1;if(Rt||(X.__webglTexture===void 0&&(X.__webglTexture=i.createTexture()),X.__version=M.version,o.memory.textures++),Y){z.__webglFramebuffer=[];for(let ft=0;ft<6;ft++)if(M.mipmaps&&M.mipmaps.length>0){z.__webglFramebuffer[ft]=[];for(let Et=0;Et<M.mipmaps.length;Et++)z.__webglFramebuffer[ft][Et]=i.createFramebuffer()}else z.__webglFramebuffer[ft]=i.createFramebuffer()}else{if(M.mipmaps&&M.mipmaps.length>0){z.__webglFramebuffer=[];for(let ft=0;ft<M.mipmaps.length;ft++)z.__webglFramebuffer[ft]=i.createFramebuffer()}else z.__webglFramebuffer=i.createFramebuffer();if(Rt)for(let ft=0,Et=nt.length;ft<Et;ft++){let At=n.get(nt[ft]);At.__webglTexture===void 0&&(At.__webglTexture=i.createTexture(),o.memory.textures++)}if(A.samples>0&&st(A)===!1){z.__webglMultisampledFramebuffer=i.createFramebuffer(),z.__webglColorRenderbuffer=[],e.bindFramebuffer(i.FRAMEBUFFER,z.__webglMultisampledFramebuffer);for(let ft=0;ft<nt.length;ft++){let Et=nt[ft];z.__webglColorRenderbuffer[ft]=i.createRenderbuffer(),i.bindRenderbuffer(i.RENDERBUFFER,z.__webglColorRenderbuffer[ft]);let At=r.convert(Et.format,Et.colorSpace),ot=r.convert(Et.type),vt=S(Et.internalFormat,At,ot,Et.colorSpace,A.isXRRenderTarget===!0),Ot=dt(A);i.renderbufferStorageMultisample(i.RENDERBUFFER,Ot,vt,A.width,A.height),i.framebufferRenderbuffer(i.FRAMEBUFFER,i.COLOR_ATTACHMENT0+ft,i.RENDERBUFFER,z.__webglColorRenderbuffer[ft])}i.bindRenderbuffer(i.RENDERBUFFER,null),A.depthBuffer&&(z.__webglDepthRenderbuffer=i.createRenderbuffer(),Pt(z.__webglDepthRenderbuffer,A,!0)),e.bindFramebuffer(i.FRAMEBUFFER,null)}}if(Y){e.bindTexture(i.TEXTURE_CUBE_MAP,X.__webglTexture),rt(i.TEXTURE_CUBE_MAP,M);for(let ft=0;ft<6;ft++)if(M.mipmaps&&M.mipmaps.length>0)for(let Et=0;Et<M.mipmaps.length;Et++)mt(z.__webglFramebuffer[ft][Et],A,M,i.COLOR_ATTACHMENT0,i.TEXTURE_CUBE_MAP_POSITIVE_X+ft,Et);else mt(z.__webglFramebuffer[ft],A,M,i.COLOR_ATTACHMENT0,i.TEXTURE_CUBE_MAP_POSITIVE_X+ft,0);m(M)&&p(i.TEXTURE_CUBE_MAP),e.unbindTexture()}else if(Rt){for(let ft=0,Et=nt.length;ft<Et;ft++){let At=nt[ft],ot=n.get(At),vt=i.TEXTURE_2D;(A.isWebGL3DRenderTarget||A.isWebGLArrayRenderTarget)&&(vt=A.isWebGL3DRenderTarget?i.TEXTURE_3D:i.TEXTURE_2D_ARRAY),e.bindTexture(vt,ot.__webglTexture),rt(vt,At),mt(z.__webglFramebuffer,A,At,i.COLOR_ATTACHMENT0+ft,vt,0),m(At)&&p(vt)}e.unbindTexture()}else{let ft=i.TEXTURE_2D;if((A.isWebGL3DRenderTarget||A.isWebGLArrayRenderTarget)&&(ft=A.isWebGL3DRenderTarget?i.TEXTURE_3D:i.TEXTURE_2D_ARRAY),e.bindTexture(ft,X.__webglTexture),rt(ft,M),M.mipmaps&&M.mipmaps.length>0)for(let Et=0;Et<M.mipmaps.length;Et++)mt(z.__webglFramebuffer[Et],A,M,i.COLOR_ATTACHMENT0,ft,Et);else mt(z.__webglFramebuffer,A,M,i.COLOR_ATTACHMENT0,ft,0);m(M)&&p(ft),e.unbindTexture()}A.depthBuffer&&Wt(A)}function et(A){let M=A.textures;for(let z=0,X=M.length;z<X;z++){let nt=M[z];if(m(nt)){let Y=b(A),Rt=n.get(nt).__webglTexture;e.bindTexture(Y,Rt),p(Y),e.unbindTexture()}}}let K=[],J=[];function Z(A){if(A.samples>0){if(st(A)===!1){let M=A.textures,z=A.width,X=A.height,nt=i.COLOR_BUFFER_BIT,Y=A.stencilBuffer?i.DEPTH_STENCIL_ATTACHMENT:i.DEPTH_ATTACHMENT,Rt=n.get(A),ft=M.length>1;if(ft)for(let At=0;At<M.length;At++)e.bindFramebuffer(i.FRAMEBUFFER,Rt.__webglMultisampledFramebuffer),i.framebufferRenderbuffer(i.FRAMEBUFFER,i.COLOR_ATTACHMENT0+At,i.RENDERBUFFER,null),e.bindFramebuffer(i.FRAMEBUFFER,Rt.__webglFramebuffer),i.framebufferTexture2D(i.DRAW_FRAMEBUFFER,i.COLOR_ATTACHMENT0+At,i.TEXTURE_2D,null,0);e.bindFramebuffer(i.READ_FRAMEBUFFER,Rt.__webglMultisampledFramebuffer);let Et=A.texture.mipmaps;Et&&Et.length>0?e.bindFramebuffer(i.DRAW_FRAMEBUFFER,Rt.__webglFramebuffer[0]):e.bindFramebuffer(i.DRAW_FRAMEBUFFER,Rt.__webglFramebuffer);for(let At=0;At<M.length;At++){if(A.resolveDepthBuffer&&(A.depthBuffer&&(nt|=i.DEPTH_BUFFER_BIT),A.stencilBuffer&&A.resolveStencilBuffer&&(nt|=i.STENCIL_BUFFER_BIT)),ft){i.framebufferRenderbuffer(i.READ_FRAMEBUFFER,i.COLOR_ATTACHMENT0,i.RENDERBUFFER,Rt.__webglColorRenderbuffer[At]);let ot=n.get(M[At]).__webglTexture;i.framebufferTexture2D(i.DRAW_FRAMEBUFFER,i.COLOR_ATTACHMENT0,i.TEXTURE_2D,ot,0)}i.blitFramebuffer(0,0,z,X,0,0,z,X,nt,i.NEAREST),c===!0&&(K.length=0,J.length=0,K.push(i.COLOR_ATTACHMENT0+At),A.depthBuffer&&A.resolveDepthBuffer===!1&&(K.push(Y),J.push(Y),i.invalidateFramebuffer(i.DRAW_FRAMEBUFFER,J)),i.invalidateFramebuffer(i.READ_FRAMEBUFFER,K))}if(e.bindFramebuffer(i.READ_FRAMEBUFFER,null),e.bindFramebuffer(i.DRAW_FRAMEBUFFER,null),ft)for(let At=0;At<M.length;At++){e.bindFramebuffer(i.FRAMEBUFFER,Rt.__webglMultisampledFramebuffer),i.framebufferRenderbuffer(i.FRAMEBUFFER,i.COLOR_ATTACHMENT0+At,i.RENDERBUFFER,Rt.__webglColorRenderbuffer[At]);let ot=n.get(M[At]).__webglTexture;e.bindFramebuffer(i.FRAMEBUFFER,Rt.__webglFramebuffer),i.framebufferTexture2D(i.DRAW_FRAMEBUFFER,i.COLOR_ATTACHMENT0+At,i.TEXTURE_2D,ot,0)}e.bindFramebuffer(i.DRAW_FRAMEBUFFER,Rt.__webglMultisampledFramebuffer)}else if(A.depthBuffer&&A.resolveDepthBuffer===!1&&c){let M=A.stencilBuffer?i.DEPTH_STENCIL_ATTACHMENT:i.DEPTH_ATTACHMENT;i.invalidateFramebuffer(i.DRAW_FRAMEBUFFER,[M])}}}function dt(A){return Math.min(s.maxSamples,A.samples)}function st(A){let M=n.get(A);return A.samples>0&&t.has("WEBGL_multisampled_render_to_texture")===!0&&M.__useRenderToTexture!==!1}function Q(A){let M=o.render.frame;h.get(A)!==M&&(h.set(A,M),A.update())}function Dt(A,M){let z=A.colorSpace,X=A.format,nt=A.type;return A.isCompressedTexture===!0||A.isVideoTexture===!0||z!==Ui&&z!==ei&&(ee.getTransfer(z)===oe?(X!==fn||nt!==bn)&&console.warn("THREE.WebGLTextures: sRGB encoded textures have to use RGBAFormat and UnsignedByteType."):console.error("THREE.WebGLTextures: Unsupported texture color space:",z)),M}function kt(A){return typeof HTMLImageElement<"u"&&A instanceof HTMLImageElement?(l.width=A.naturalWidth||A.width,l.height=A.naturalHeight||A.height):typeof VideoFrame<"u"&&A instanceof VideoFrame?(l.width=A.displayWidth,l.height=A.displayHeight):(l.width=A.width,l.height=A.height),l}this.allocateTextureUnit=U,this.resetTextureUnits=D,this.setTexture2D=V,this.setTexture2DArray=k,this.setTexture3D=$,this.setTextureCube=W,this.rebindTextures=ie,this.setupRenderTarget=P,this.updateRenderTargetMipmap=et,this.updateMultisampleRenderTarget=Z,this.setupDepthRenderbuffer=Wt,this.setupFrameBufferTexture=mt,this.useMultisampledRTT=st}function p3(i,t){function e(n,s=ei){let r,o=ee.getTransfer(s);if(n===bn)return i.UNSIGNED_BYTE;if(n===ma)return i.UNSIGNED_SHORT_4_4_4_4;if(n===ga)return i.UNSIGNED_SHORT_5_5_5_1;if(n===hc)return i.UNSIGNED_INT_5_9_9_9_REV;if(n===uc)return i.UNSIGNED_INT_10F_11F_11F_REV;if(n===cc)return i.BYTE;if(n===lc)return i.SHORT;if(n===Rs)return i.UNSIGNED_SHORT;if(n===pa)return i.INT;if(n===yi)return i.UNSIGNED_INT;if(n===Tn)return i.FLOAT;if(n===Is)return i.HALF_FLOAT;if(n===fc)return i.ALPHA;if(n===dc)return i.RGB;if(n===fn)return i.RGBA;if(n===_s)return i.DEPTH_COMPONENT;if(n===Ls)return i.DEPTH_STENCIL;if(n===_a)return i.RED;if(n===xa)return i.RED_INTEGER;if(n===pc)return i.RG;if(n===ya)return i.RG_INTEGER;if(n===va)return i.RGBA_INTEGER;if(n===Fr||n===Or||n===Br||n===zr)if(o===oe)if(r=t.get("WEBGL_compressed_texture_s3tc_srgb"),r!==null){if(n===Fr)return r.COMPRESSED_SRGB_S3TC_DXT1_EXT;if(n===Or)return r.COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT;if(n===Br)return r.COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT;if(n===zr)return r.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT}else return null;else if(r=t.get("WEBGL_compressed_texture_s3tc"),r!==null){if(n===Fr)return r.COMPRESSED_RGB_S3TC_DXT1_EXT;if(n===Or)return r.COMPRESSED_RGBA_S3TC_DXT1_EXT;if(n===Br)return r.COMPRESSED_RGBA_S3TC_DXT3_EXT;if(n===zr)return r.COMPRESSED_RGBA_S3TC_DXT5_EXT}else return null;if(n===Ma||n===Sa||n===ba||n===Ta)if(r=t.get("WEBGL_compressed_texture_pvrtc"),r!==null){if(n===Ma)return r.COMPRESSED_RGB_PVRTC_4BPPV1_IMG;if(n===Sa)return r.COMPRESSED_RGB_PVRTC_2BPPV1_IMG;if(n===ba)return r.COMPRESSED_RGBA_PVRTC_4BPPV1_IMG;if(n===Ta)return r.COMPRESSED_RGBA_PVRTC_2BPPV1_IMG}else return null;if(n===wa||n===Ea||n===Aa)if(r=t.get("WEBGL_compressed_texture_etc"),r!==null){if(n===wa||n===Ea)return o===oe?r.COMPRESSED_SRGB8_ETC2:r.COMPRESSED_RGB8_ETC2;if(n===Aa)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:r.COMPRESSED_RGBA8_ETC2_EAC}else return null;if(n===Ca||n===Ra||n===Ia||n===Pa||n===La||n===Da||n===Ua||n===Na||n===Fa||n===Oa||n===Ba||n===za||n===ka||n===Va)if(r=t.get("WEBGL_compressed_texture_astc"),r!==null){if(n===Ca)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR:r.COMPRESSED_RGBA_ASTC_4x4_KHR;if(n===Ra)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR:r.COMPRESSED_RGBA_ASTC_5x4_KHR;if(n===Ia)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR:r.COMPRESSED_RGBA_ASTC_5x5_KHR;if(n===Pa)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR:r.COMPRESSED_RGBA_ASTC_6x5_KHR;if(n===La)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR:r.COMPRESSED_RGBA_ASTC_6x6_KHR;if(n===Da)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR:r.COMPRESSED_RGBA_ASTC_8x5_KHR;if(n===Ua)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR:r.COMPRESSED_RGBA_ASTC_8x6_KHR;if(n===Na)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR:r.COMPRESSED_RGBA_ASTC_8x8_KHR;if(n===Fa)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR:r.COMPRESSED_RGBA_ASTC_10x5_KHR;if(n===Oa)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR:r.COMPRESSED_RGBA_ASTC_10x6_KHR;if(n===Ba)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR:r.COMPRESSED_RGBA_ASTC_10x8_KHR;if(n===za)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR:r.COMPRESSED_RGBA_ASTC_10x10_KHR;if(n===ka)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR:r.COMPRESSED_RGBA_ASTC_12x10_KHR;if(n===Va)return o===oe?r.COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR:r.COMPRESSED_RGBA_ASTC_12x12_KHR}else return null;if(n===Ha||n===Ga||n===Wa)if(r=t.get("EXT_texture_compression_bptc"),r!==null){if(n===Ha)return o===oe?r.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT:r.COMPRESSED_RGBA_BPTC_UNORM_EXT;if(n===Ga)return r.COMPRESSED_RGB_BPTC_SIGNED_FLOAT_EXT;if(n===Wa)return r.COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT_EXT}else return null;if(n===Xa||n===qa||n===Ya||n===Za)if(r=t.get("EXT_texture_compression_rgtc"),r!==null){if(n===Xa)return r.COMPRESSED_RED_RGTC1_EXT;if(n===qa)return r.COMPRESSED_SIGNED_RED_RGTC1_EXT;if(n===Ya)return r.COMPRESSED_RED_GREEN_RGTC2_EXT;if(n===Za)return r.COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT}else return null;return n===Ps?i.UNSIGNED_INT_24_8:i[n]!==void 0?i[n]:null}return{convert:e}}var m3=`
void main() {

	gl_Position = vec4( position, 1.0 );

}`,g3=`
uniform sampler2DArray depthColor;
uniform float depthWidth;
uniform float depthHeight;

void main() {

	vec2 coord = vec2( gl_FragCoord.x / depthWidth, gl_FragCoord.y / depthHeight );

	if ( coord.x >= 1.0 ) {

		gl_FragDepth = texture( depthColor, vec3( coord.x - 1.0, coord.y, 1 ) ).r;

	} else {

		gl_FragDepth = texture( depthColor, vec3( coord.x, coord.y, 0 ) ).r;

	}

}`,Nc=class{constructor(){this.texture=null,this.mesh=null,this.depthNear=0,this.depthFar=0}init(t,e){if(this.texture===null){let n=new gr(t.texture);(t.depthNear!==e.depthNear||t.depthFar!==e.depthFar)&&(this.depthNear=t.depthNear,this.depthFar=t.depthFar),this.texture=n}}getMesh(t){if(this.texture!==null&&this.mesh===null){let e=t.cameras[0].viewport,n=new Mn({vertexShader:m3,fragmentShader:g3,uniforms:{depthColor:{value:this.texture},depthWidth:{value:e.z},depthHeight:{value:e.w}}});this.mesh=new Qt(new un(20,20),n)}return this.mesh}reset(){this.texture=null,this.mesh=null}getDepthTexture(){return this.texture}},Fc=class extends Kn{constructor(t,e){super();let n=this,s=null,r=1,o=null,a="local-floor",c=1,l=null,h=null,u=null,f=null,d=null,x=null,_=typeof XRWebGLBinding<"u",m=new Nc,p={},b=e.getContextAttributes(),S=null,g=null,T=[],E=[],C=new it,L=null,y=new Le;y.viewport=new re;let v=new Le;v.viewport=new re;let R=[y,v],D=new ea,U=null,B=null;this.cameraAutoUpdate=!0,this.enabled=!1,this.isPresenting=!1,this.getController=function(q){let tt=T[q];return tt===void 0&&(tt=new Ms,T[q]=tt),tt.getTargetRaySpace()},this.getControllerGrip=function(q){let tt=T[q];return tt===void 0&&(tt=new Ms,T[q]=tt),tt.getGripSpace()},this.getHand=function(q){let tt=T[q];return tt===void 0&&(tt=new Ms,T[q]=tt),tt.getHandSpace()};function V(q){let tt=E.indexOf(q.inputSource);if(tt===-1)return;let mt=T[tt];mt!==void 0&&(mt.update(q.inputSource,q.frame,l||o),mt.dispatchEvent({type:q.type,data:q.inputSource}))}function k(){s.removeEventListener("select",V),s.removeEventListener("selectstart",V),s.removeEventListener("selectend",V),s.removeEventListener("squeeze",V),s.removeEventListener("squeezestart",V),s.removeEventListener("squeezeend",V),s.removeEventListener("end",k),s.removeEventListener("inputsourceschange",$);for(let q=0;q<T.length;q++){let tt=E[q];tt!==null&&(E[q]=null,T[q].disconnect(tt))}U=null,B=null,m.reset();for(let q in p)delete p[q];t.setRenderTarget(S),d=null,f=null,u=null,s=null,g=null,It.stop(),n.isPresenting=!1,t.setPixelRatio(L),t.setSize(C.width,C.height,!1),n.dispatchEvent({type:"sessionend"})}this.setFramebufferScaleFactor=function(q){r=q,n.isPresenting===!0&&console.warn("THREE.WebXRManager: Cannot change framebuffer scale while presenting.")},this.setReferenceSpaceType=function(q){a=q,n.isPresenting===!0&&console.warn("THREE.WebXRManager: Cannot change reference space type while presenting.")},this.getReferenceSpace=function(){return l||o},this.setReferenceSpace=function(q){l=q},this.getBaseLayer=function(){return f!==null?f:d},this.getBinding=function(){return u===null&&_&&(u=new XRWebGLBinding(s,e)),u},this.getFrame=function(){return x},this.getSession=function(){return s},this.setSession=async function(q){if(s=q,s!==null){if(S=t.getRenderTarget(),s.addEventListener("select",V),s.addEventListener("selectstart",V),s.addEventListener("selectend",V),s.addEventListener("squeeze",V),s.addEventListener("squeezestart",V),s.addEventListener("squeezeend",V),s.addEventListener("end",k),s.addEventListener("inputsourceschange",$),b.xrCompatible!==!0&&await e.makeXRCompatible(),L=t.getPixelRatio(),t.getSize(C),_&&"createProjectionLayer"in XRWebGLBinding.prototype){let mt=null,Pt=null,bt=null;b.depth&&(bt=b.stencil?e.DEPTH24_STENCIL8:e.DEPTH_COMPONENT24,mt=b.stencil?Ls:_s,Pt=b.stencil?Ps:yi);let Wt={colorFormat:e.RGBA8,depthFormat:bt,scaleFactor:r};u=this.getBinding(),f=u.createProjectionLayer(Wt),s.updateRenderState({layers:[f]}),t.setPixelRatio(1),t.setSize(f.textureWidth,f.textureHeight,!1),g=new Pn(f.textureWidth,f.textureHeight,{format:fn,type:bn,depthTexture:new mr(f.textureWidth,f.textureHeight,Pt,void 0,void 0,void 0,void 0,void 0,void 0,mt),stencilBuffer:b.stencil,colorSpace:t.outputColorSpace,samples:b.antialias?4:0,resolveDepthBuffer:f.ignoreDepthValues===!1,resolveStencilBuffer:f.ignoreDepthValues===!1})}else{let mt={antialias:b.antialias,alpha:!0,depth:b.depth,stencil:b.stencil,framebufferScaleFactor:r};d=new XRWebGLLayer(s,e,mt),s.updateRenderState({baseLayer:d}),t.setPixelRatio(1),t.setSize(d.framebufferWidth,d.framebufferHeight,!1),g=new Pn(d.framebufferWidth,d.framebufferHeight,{format:fn,type:bn,colorSpace:t.outputColorSpace,stencilBuffer:b.stencil,resolveDepthBuffer:d.ignoreDepthValues===!1,resolveStencilBuffer:d.ignoreDepthValues===!1})}g.isXRRenderTarget=!0,this.setFoveation(c),l=null,o=await s.requestReferenceSpace(a),It.setContext(s),It.start(),n.isPresenting=!0,n.dispatchEvent({type:"sessionstart"})}},this.getEnvironmentBlendMode=function(){if(s!==null)return s.environmentBlendMode},this.getDepthTexture=function(){return m.getDepthTexture()};function $(q){for(let tt=0;tt<q.removed.length;tt++){let mt=q.removed[tt],Pt=E.indexOf(mt);Pt>=0&&(E[Pt]=null,T[Pt].disconnect(mt))}for(let tt=0;tt<q.added.length;tt++){let mt=q.added[tt],Pt=E.indexOf(mt);if(Pt===-1){for(let Wt=0;Wt<T.length;Wt++)if(Wt>=E.length){E.push(mt),Pt=Wt;break}else if(E[Wt]===null){E[Wt]=mt,Pt=Wt;break}if(Pt===-1)break}let bt=T[Pt];bt&&bt.connect(mt)}}let W=new I,ct=new I;function gt(q,tt,mt){W.setFromMatrixPosition(tt.matrixWorld),ct.setFromMatrixPosition(mt.matrixWorld);let Pt=W.distanceTo(ct),bt=tt.projectionMatrix.elements,Wt=mt.projectionMatrix.elements,ie=bt[14]/(bt[10]-1),P=bt[14]/(bt[10]+1),et=(bt[9]+1)/bt[5],K=(bt[9]-1)/bt[5],J=(bt[8]-1)/bt[0],Z=(Wt[8]+1)/Wt[0],dt=ie*J,st=ie*Z,Q=Pt/(-J+Z),Dt=Q*-J;if(tt.matrixWorld.decompose(q.position,q.quaternion,q.scale),q.translateX(Dt),q.translateZ(Q),q.matrixWorld.compose(q.position,q.quaternion,q.scale),q.matrixWorldInverse.copy(q.matrixWorld).invert(),bt[10]===-1)q.projectionMatrix.copy(tt.projectionMatrix),q.projectionMatrixInverse.copy(tt.projectionMatrixInverse);else{let kt=ie+Q,A=P+Q,M=dt-Dt,z=st+(Pt-Dt),X=et*P/A*kt,nt=K*P/A*kt;q.projectionMatrix.makePerspective(M,z,X,nt,kt,A),q.projectionMatrixInverse.copy(q.projectionMatrix).invert()}}function Mt(q,tt){tt===null?q.matrixWorld.copy(q.matrix):q.matrixWorld.multiplyMatrices(tt.matrixWorld,q.matrix),q.matrixWorldInverse.copy(q.matrixWorld).invert()}this.updateCamera=function(q){if(s===null)return;let tt=q.near,mt=q.far;m.texture!==null&&(m.depthNear>0&&(tt=m.depthNear),m.depthFar>0&&(mt=m.depthFar)),D.near=v.near=y.near=tt,D.far=v.far=y.far=mt,(U!==D.near||B!==D.far)&&(s.updateRenderState({depthNear:D.near,depthFar:D.far}),U=D.near,B=D.far),D.layers.mask=q.layers.mask|6,y.layers.mask=D.layers.mask&3,v.layers.mask=D.layers.mask&5;let Pt=q.parent,bt=D.cameras;Mt(D,Pt);for(let Wt=0;Wt<bt.length;Wt++)Mt(bt[Wt],Pt);bt.length===2?gt(D,y,v):D.projectionMatrix.copy(y.projectionMatrix),rt(q,D,Pt)};function rt(q,tt,mt){mt===null?q.matrix.copy(tt.matrixWorld):(q.matrix.copy(mt.matrixWorld),q.matrix.invert(),q.matrix.multiply(tt.matrixWorld)),q.matrix.decompose(q.position,q.quaternion,q.scale),q.updateMatrixWorld(!0),q.projectionMatrix.copy(tt.projectionMatrix),q.projectionMatrixInverse.copy(tt.projectionMatrixInverse),q.isPerspectiveCamera&&(q.fov=Po*2*Math.atan(1/q.projectionMatrix.elements[5]),q.zoom=1)}this.getCamera=function(){return D},this.getFoveation=function(){if(!(f===null&&d===null))return c},this.setFoveation=function(q){c=q,f!==null&&(f.fixedFoveation=q),d!==null&&d.fixedFoveation!==void 0&&(d.fixedFoveation=q)},this.hasDepthSensing=function(){return m.texture!==null},this.getDepthSensingMesh=function(){return m.getMesh(D)},this.getCameraTexture=function(q){return p[q]};let ut=null;function Vt(q,tt){if(h=tt.getViewerPose(l||o),x=tt,h!==null){let mt=h.views;d!==null&&(t.setRenderTargetFramebuffer(g,d.framebuffer),t.setRenderTarget(g));let Pt=!1;mt.length!==D.cameras.length&&(D.cameras.length=0,Pt=!0);for(let P=0;P<mt.length;P++){let et=mt[P],K=null;if(d!==null)K=d.getViewport(et);else{let Z=u.getViewSubImage(f,et);K=Z.viewport,P===0&&(t.setRenderTargetTextures(g,Z.colorTexture,Z.depthStencilTexture),t.setRenderTarget(g))}let J=R[P];J===void 0&&(J=new Le,J.layers.enable(P),J.viewport=new re,R[P]=J),J.matrix.fromArray(et.transform.matrix),J.matrix.decompose(J.position,J.quaternion,J.scale),J.projectionMatrix.fromArray(et.projectionMatrix),J.projectionMatrixInverse.copy(J.projectionMatrix).invert(),J.viewport.set(K.x,K.y,K.width,K.height),P===0&&(D.matrix.copy(J.matrix),D.matrix.decompose(D.position,D.quaternion,D.scale)),Pt===!0&&D.cameras.push(J)}let bt=s.enabledFeatures;if(bt&&bt.includes("depth-sensing")&&s.depthUsage=="gpu-optimized"&&_){u=n.getBinding();let P=u.getDepthInformation(mt[0]);P&&P.isValid&&P.texture&&m.init(P,s.renderState)}if(bt&&bt.includes("camera-access")&&_){t.state.unbindTexture(),u=n.getBinding();for(let P=0;P<mt.length;P++){let et=mt[P].camera;if(et){let K=p[et];K||(K=new gr,p[et]=K);let J=u.getCameraImage(et);K.sourceTexture=J}}}}for(let mt=0;mt<T.length;mt++){let Pt=E[mt],bt=T[mt];Pt!==null&&bt!==void 0&&bt.update(Pt,tt,l||o)}ut&&ut(q,tt),tt.detectedPlanes&&n.dispatchEvent({type:"planesdetected",data:tt}),x=null}let It=new nu;It.setAnimationLoop(Vt),this.setAnimationLoop=function(q){ut=q},this.dispose=function(){}}},Yi=new Ue,_3=new $t;function x3(i,t){function e(m,p){m.matrixAutoUpdate===!0&&m.updateMatrix(),p.value.copy(m.matrix)}function n(m,p){p.color.getRGB(m.fogColor.value,xc(i)),p.isFog?(m.fogNear.value=p.near,m.fogFar.value=p.far):p.isFogExp2&&(m.fogDensity.value=p.density)}function s(m,p,b,S,g){p.isMeshBasicMaterial||p.isMeshLambertMaterial?r(m,p):p.isMeshToonMaterial?(r(m,p),u(m,p)):p.isMeshPhongMaterial?(r(m,p),h(m,p)):p.isMeshStandardMaterial?(r(m,p),f(m,p),p.isMeshPhysicalMaterial&&d(m,p,g)):p.isMeshMatcapMaterial?(r(m,p),x(m,p)):p.isMeshDepthMaterial?r(m,p):p.isMeshDistanceMaterial?(r(m,p),_(m,p)):p.isMeshNormalMaterial?r(m,p):p.isLineBasicMaterial?(o(m,p),p.isLineDashedMaterial&&a(m,p)):p.isPointsMaterial?c(m,p,b,S):p.isSpriteMaterial?l(m,p):p.isShadowMaterial?(m.color.value.copy(p.color),m.opacity.value=p.opacity):p.isShaderMaterial&&(p.uniformsNeedUpdate=!1)}function r(m,p){m.opacity.value=p.opacity,p.color&&m.diffuse.value.copy(p.color),p.emissive&&m.emissive.value.copy(p.emissive).multiplyScalar(p.emissiveIntensity),p.map&&(m.map.value=p.map,e(p.map,m.mapTransform)),p.alphaMap&&(m.alphaMap.value=p.alphaMap,e(p.alphaMap,m.alphaMapTransform)),p.bumpMap&&(m.bumpMap.value=p.bumpMap,e(p.bumpMap,m.bumpMapTransform),m.bumpScale.value=p.bumpScale,p.side===Ne&&(m.bumpScale.value*=-1)),p.normalMap&&(m.normalMap.value=p.normalMap,e(p.normalMap,m.normalMapTransform),m.normalScale.value.copy(p.normalScale),p.side===Ne&&m.normalScale.value.negate()),p.displacementMap&&(m.displacementMap.value=p.displacementMap,e(p.displacementMap,m.displacementMapTransform),m.displacementScale.value=p.displacementScale,m.displacementBias.value=p.displacementBias),p.emissiveMap&&(m.emissiveMap.value=p.emissiveMap,e(p.emissiveMap,m.emissiveMapTransform)),p.specularMap&&(m.specularMap.value=p.specularMap,e(p.specularMap,m.specularMapTransform)),p.alphaTest>0&&(m.alphaTest.value=p.alphaTest);let b=t.get(p),S=b.envMap,g=b.envMapRotation;S&&(m.envMap.value=S,Yi.copy(g),Yi.x*=-1,Yi.y*=-1,Yi.z*=-1,S.isCubeTexture&&S.isRenderTargetTexture===!1&&(Yi.y*=-1,Yi.z*=-1),m.envMapRotation.value.setFromMatrix4(_3.makeRotationFromEuler(Yi)),m.flipEnvMap.value=S.isCubeTexture&&S.isRenderTargetTexture===!1?-1:1,m.reflectivity.value=p.reflectivity,m.ior.value=p.ior,m.refractionRatio.value=p.refractionRatio),p.lightMap&&(m.lightMap.value=p.lightMap,m.lightMapIntensity.value=p.lightMapIntensity,e(p.lightMap,m.lightMapTransform)),p.aoMap&&(m.aoMap.value=p.aoMap,m.aoMapIntensity.value=p.aoMapIntensity,e(p.aoMap,m.aoMapTransform))}function o(m,p){m.diffuse.value.copy(p.color),m.opacity.value=p.opacity,p.map&&(m.map.value=p.map,e(p.map,m.mapTransform))}function a(m,p){m.dashSize.value=p.dashSize,m.totalSize.value=p.dashSize+p.gapSize,m.scale.value=p.scale}function c(m,p,b,S){m.diffuse.value.copy(p.color),m.opacity.value=p.opacity,m.size.value=p.size*b,m.scale.value=S*.5,p.map&&(m.map.value=p.map,e(p.map,m.uvTransform)),p.alphaMap&&(m.alphaMap.value=p.alphaMap,e(p.alphaMap,m.alphaMapTransform)),p.alphaTest>0&&(m.alphaTest.value=p.alphaTest)}function l(m,p){m.diffuse.value.copy(p.color),m.opacity.value=p.opacity,m.rotation.value=p.rotation,p.map&&(m.map.value=p.map,e(p.map,m.mapTransform)),p.alphaMap&&(m.alphaMap.value=p.alphaMap,e(p.alphaMap,m.alphaMapTransform)),p.alphaTest>0&&(m.alphaTest.value=p.alphaTest)}function h(m,p){m.specular.value.copy(p.specular),m.shininess.value=Math.max(p.shininess,1e-4)}function u(m,p){p.gradientMap&&(m.gradientMap.value=p.gradientMap)}function f(m,p){m.metalness.value=p.metalness,p.metalnessMap&&(m.metalnessMap.value=p.metalnessMap,e(p.metalnessMap,m.metalnessMapTransform)),m.roughness.value=p.roughness,p.roughnessMap&&(m.roughnessMap.value=p.roughnessMap,e(p.roughnessMap,m.roughnessMapTransform)),p.envMap&&(m.envMapIntensity.value=p.envMapIntensity)}function d(m,p,b){m.ior.value=p.ior,p.sheen>0&&(m.sheenColor.value.copy(p.sheenColor).multiplyScalar(p.sheen),m.sheenRoughness.value=p.sheenRoughness,p.sheenColorMap&&(m.sheenColorMap.value=p.sheenColorMap,e(p.sheenColorMap,m.sheenColorMapTransform)),p.sheenRoughnessMap&&(m.sheenRoughnessMap.value=p.sheenRoughnessMap,e(p.sheenRoughnessMap,m.sheenRoughnessMapTransform))),p.clearcoat>0&&(m.clearcoat.value=p.clearcoat,m.clearcoatRoughness.value=p.clearcoatRoughness,p.clearcoatMap&&(m.clearcoatMap.value=p.clearcoatMap,e(p.clearcoatMap,m.clearcoatMapTransform)),p.clearcoatRoughnessMap&&(m.clearcoatRoughnessMap.value=p.clearcoatRoughnessMap,e(p.clearcoatRoughnessMap,m.clearcoatRoughnessMapTransform)),p.clearcoatNormalMap&&(m.clearcoatNormalMap.value=p.clearcoatNormalMap,e(p.clearcoatNormalMap,m.clearcoatNormalMapTransform),m.clearcoatNormalScale.value.copy(p.clearcoatNormalScale),p.side===Ne&&m.clearcoatNormalScale.value.negate())),p.dispersion>0&&(m.dispersion.value=p.dispersion),p.iridescence>0&&(m.iridescence.value=p.iridescence,m.iridescenceIOR.value=p.iridescenceIOR,m.iridescenceThicknessMinimum.value=p.iridescenceThicknessRange[0],m.iridescenceThicknessMaximum.value=p.iridescenceThicknessRange[1],p.iridescenceMap&&(m.iridescenceMap.value=p.iridescenceMap,e(p.iridescenceMap,m.iridescenceMapTransform)),p.iridescenceThicknessMap&&(m.iridescenceThicknessMap.value=p.iridescenceThicknessMap,e(p.iridescenceThicknessMap,m.iridescenceThicknessMapTransform))),p.transmission>0&&(m.transmission.value=p.transmission,m.transmissionSamplerMap.value=b.texture,m.transmissionSamplerSize.value.set(b.width,b.height),p.transmissionMap&&(m.transmissionMap.value=p.transmissionMap,e(p.transmissionMap,m.transmissionMapTransform)),m.thickness.value=p.thickness,p.thicknessMap&&(m.thicknessMap.value=p.thicknessMap,e(p.thicknessMap,m.thicknessMapTransform)),m.attenuationDistance.value=p.attenuationDistance,m.attenuationColor.value.copy(p.attenuationColor)),p.anisotropy>0&&(m.anisotropyVector.value.set(p.anisotropy*Math.cos(p.anisotropyRotation),p.anisotropy*Math.sin(p.anisotropyRotation)),p.anisotropyMap&&(m.anisotropyMap.value=p.anisotropyMap,e(p.anisotropyMap,m.anisotropyMapTransform))),m.specularIntensity.value=p.specularIntensity,m.specularColor.value.copy(p.specularColor),p.specularColorMap&&(m.specularColorMap.value=p.specularColorMap,e(p.specularColorMap,m.specularColorMapTransform)),p.specularIntensityMap&&(m.specularIntensityMap.value=p.specularIntensityMap,e(p.specularIntensityMap,m.specularIntensityMapTransform))}function x(m,p){p.matcap&&(m.matcap.value=p.matcap)}function _(m,p){let b=t.get(p).light;m.referencePosition.value.setFromMatrixPosition(b.matrixWorld),m.nearDistance.value=b.shadow.camera.near,m.farDistance.value=b.shadow.camera.far}return{refreshFogUniforms:n,refreshMaterialUniforms:s}}function y3(i,t,e,n){let s={},r={},o=[],a=i.getParameter(i.MAX_UNIFORM_BUFFER_BINDINGS);function c(b,S){let g=S.program;n.uniformBlockBinding(b,g)}function l(b,S){let g=s[b.id];g===void 0&&(x(b),g=h(b),s[b.id]=g,b.addEventListener("dispose",m));let T=S.program;n.updateUBOMapping(b,T);let E=t.render.frame;r[b.id]!==E&&(f(b),r[b.id]=E)}function h(b){let S=u();b.__bindingPointIndex=S;let g=i.createBuffer(),T=b.__size,E=b.usage;return i.bindBuffer(i.UNIFORM_BUFFER,g),i.bufferData(i.UNIFORM_BUFFER,T,E),i.bindBuffer(i.UNIFORM_BUFFER,null),i.bindBufferBase(i.UNIFORM_BUFFER,S,g),g}function u(){for(let b=0;b<a;b++)if(o.indexOf(b)===-1)return o.push(b),b;return console.error("THREE.WebGLRenderer: Maximum number of simultaneously usable uniforms groups reached."),0}function f(b){let S=s[b.id],g=b.uniforms,T=b.__cache;i.bindBuffer(i.UNIFORM_BUFFER,S);for(let E=0,C=g.length;E<C;E++){let L=Array.isArray(g[E])?g[E]:[g[E]];for(let y=0,v=L.length;y<v;y++){let R=L[y];if(d(R,E,y,T)===!0){let D=R.__offset,U=Array.isArray(R.value)?R.value:[R.value],B=0;for(let V=0;V<U.length;V++){let k=U[V],$=_(k);typeof k=="number"||typeof k=="boolean"?(R.__data[0]=k,i.bufferSubData(i.UNIFORM_BUFFER,D+B,R.__data)):k.isMatrix3?(R.__data[0]=k.elements[0],R.__data[1]=k.elements[1],R.__data[2]=k.elements[2],R.__data[3]=0,R.__data[4]=k.elements[3],R.__data[5]=k.elements[4],R.__data[6]=k.elements[5],R.__data[7]=0,R.__data[8]=k.elements[6],R.__data[9]=k.elements[7],R.__data[10]=k.elements[8],R.__data[11]=0):(k.toArray(R.__data,B),B+=$.storage/Float32Array.BYTES_PER_ELEMENT)}i.bufferSubData(i.UNIFORM_BUFFER,D,R.__data)}}}i.bindBuffer(i.UNIFORM_BUFFER,null)}function d(b,S,g,T){let E=b.value,C=S+"_"+g;if(T[C]===void 0)return typeof E=="number"||typeof E=="boolean"?T[C]=E:T[C]=E.clone(),!0;{let L=T[C];if(typeof E=="number"||typeof E=="boolean"){if(L!==E)return T[C]=E,!0}else if(L.equals(E)===!1)return L.copy(E),!0}return!1}function x(b){let S=b.uniforms,g=0,T=16;for(let C=0,L=S.length;C<L;C++){let y=Array.isArray(S[C])?S[C]:[S[C]];for(let v=0,R=y.length;v<R;v++){let D=y[v],U=Array.isArray(D.value)?D.value:[D.value];for(let B=0,V=U.length;B<V;B++){let k=U[B],$=_(k),W=g%T,ct=W%$.boundary,gt=W+ct;g+=ct,gt!==0&&T-gt<$.storage&&(g+=T-gt),D.__data=new Float32Array($.storage/Float32Array.BYTES_PER_ELEMENT),D.__offset=g,g+=$.storage}}}let E=g%T;return E>0&&(g+=T-E),b.__size=g,b.__cache={},this}function _(b){let S={boundary:0,storage:0};return typeof b=="number"||typeof b=="boolean"?(S.boundary=4,S.storage=4):b.isVector2?(S.boundary=8,S.storage=8):b.isVector3||b.isColor?(S.boundary=16,S.storage=12):b.isVector4?(S.boundary=16,S.storage=16):b.isMatrix3?(S.boundary=48,S.storage=48):b.isMatrix4?(S.boundary=64,S.storage=64):b.isTexture?console.warn("THREE.WebGLRenderer: Texture samplers can not be part of an uniforms group."):console.warn("THREE.WebGLRenderer: Unsupported uniform value type.",b),S}function m(b){let S=b.target;S.removeEventListener("dispose",m);let g=o.indexOf(S.__bindingPointIndex);o.splice(g,1),i.deleteBuffer(s[S.id]),delete s[S.id],delete r[S.id]}function p(){for(let b in s)i.deleteBuffer(s[b]);o=[],s={},r={}}return{bind:c,update:l,dispose:p}}var ja=class{constructor(t={}){let{canvas:e=bh(),context:n=null,depth:s=!0,stencil:r=!1,alpha:o=!1,antialias:a=!1,premultipliedAlpha:c=!0,preserveDrawingBuffer:l=!1,powerPreference:h="default",failIfMajorPerformanceCaveat:u=!1,reversedDepthBuffer:f=!1}=t;this.isWebGLRenderer=!0;let d;if(n!==null){if(typeof WebGLRenderingContext<"u"&&n instanceof WebGLRenderingContext)throw new Error("THREE.WebGLRenderer: WebGL 1 is not supported since r163.");d=n.getContextAttributes().alpha}else d=o;let x=new Uint32Array(4),_=new Int32Array(4),m=null,p=null,b=[],S=[];this.domElement=e,this.debug={checkShaderErrors:!0,onShaderError:null},this.autoClear=!0,this.autoClearColor=!0,this.autoClearDepth=!0,this.autoClearStencil=!0,this.sortObjects=!0,this.clippingPlanes=[],this.localClippingEnabled=!1,this.toneMapping=ti,this.toneMappingExposure=1,this.transmissionResolutionScale=1;let g=this,T=!1;this._outputColorSpace=ve;let E=0,C=0,L=null,y=-1,v=null,R=new re,D=new re,U=null,B=new Gt(0),V=0,k=e.width,$=e.height,W=1,ct=null,gt=null,Mt=new re(0,0,k,$),rt=new re(0,0,k,$),ut=!1,Vt=new ws,It=!1,q=!1,tt=new $t,mt=new I,Pt=new re,bt={background:null,fog:null,environment:null,overrideMaterial:null,isScene:!0},Wt=!1;function ie(){return L===null?W:1}let P=n;function et(w,F){return e.getContext(w,F)}try{let w={alpha:!0,depth:s,stencil:r,antialias:a,premultipliedAlpha:c,preserveDrawingBuffer:l,powerPreference:h,failIfMajorPerformanceCaveat:u};if("setAttribute"in e&&e.setAttribute("data-engine",`three.js r${"180"}`),e.addEventListener("webglcontextlost",pt,!1),e.addEventListener("webglcontextrestored",Tt,!1),e.addEventListener("webglcontextcreationerror",at,!1),P===null){let F="webgl2";if(P=et(F,w),P===null)throw et(F)?new Error("Error creating WebGL context with your selected attributes."):new Error("Error creating WebGL context.")}}catch(w){throw console.error("THREE.WebGLRenderer: "+w.message),w}let K,J,Z,dt,st,Q,Dt,kt,A,M,z,X,nt,Y,Rt,ft,Et,At,ot,vt,Ot,Lt,xt,qt;function N(){K=new Op(P),K.init(),Lt=new p3(P,K),J=new Ip(P,K,t,Lt),Z=new f3(P,K),J.reversedDepthBuffer&&f&&Z.buffers.depth.setReversed(!0),dt=new kp(P),st=new j2,Q=new d3(P,K,Z,st,J,Lt,dt),Dt=new Lp(g),kt=new Fp(g),A=new X1(P),xt=new Cp(P,A),M=new Bp(P,A,dt,xt),z=new Hp(P,M,A,dt),ot=new Vp(P,J,Q),ft=new Pp(st),X=new Q2(g,Dt,kt,K,J,xt,ft),nt=new x3(g,st),Y=new e3,Rt=new a3(K),At=new Ap(g,Dt,kt,Z,z,d,c),Et=new h3(g,z,J),qt=new y3(P,dt,J,Z),vt=new Rp(P,K,dt),Ot=new zp(P,K,dt),dt.programs=X.programs,g.capabilities=J,g.extensions=K,g.properties=st,g.renderLists=Y,g.shadowMap=Et,g.state=Z,g.info=dt}N();let ht=new Fc(g,P);this.xr=ht,this.getContext=function(){return P},this.getContextAttributes=function(){return P.getContextAttributes()},this.forceContextLoss=function(){let w=K.get("WEBGL_lose_context");w&&w.loseContext()},this.forceContextRestore=function(){let w=K.get("WEBGL_lose_context");w&&w.restoreContext()},this.getPixelRatio=function(){return W},this.setPixelRatio=function(w){w!==void 0&&(W=w,this.setSize(k,$,!1))},this.getSize=function(w){return w.set(k,$)},this.setSize=function(w,F,H=!0){if(ht.isPresenting){console.warn("THREE.WebGLRenderer: Can't change size while VR device is presenting.");return}k=w,$=F,e.width=Math.floor(w*W),e.height=Math.floor(F*W),H===!0&&(e.style.width=w+"px",e.style.height=F+"px"),this.setViewport(0,0,w,F)},this.getDrawingBufferSize=function(w){return w.set(k*W,$*W).floor()},this.setDrawingBufferSize=function(w,F,H){k=w,$=F,W=H,e.width=Math.floor(w*H),e.height=Math.floor(F*H),this.setViewport(0,0,w,F)},this.getCurrentViewport=function(w){return w.copy(R)},this.getViewport=function(w){return w.copy(Mt)},this.setViewport=function(w,F,H,G){w.isVector4?Mt.set(w.x,w.y,w.z,w.w):Mt.set(w,F,H,G),Z.viewport(R.copy(Mt).multiplyScalar(W).round())},this.getScissor=function(w){return w.copy(rt)},this.setScissor=function(w,F,H,G){w.isVector4?rt.set(w.x,w.y,w.z,w.w):rt.set(w,F,H,G),Z.scissor(D.copy(rt).multiplyScalar(W).round())},this.getScissorTest=function(){return ut},this.setScissorTest=function(w){Z.setScissorTest(ut=w)},this.setOpaqueSort=function(w){ct=w},this.setTransparentSort=function(w){gt=w},this.getClearColor=function(w){return w.copy(At.getClearColor())},this.setClearColor=function(){At.setClearColor(...arguments)},this.getClearAlpha=function(){return At.getClearAlpha()},this.setClearAlpha=function(){At.setClearAlpha(...arguments)},this.clear=function(w=!0,F=!0,H=!0){let G=0;if(w){let O=!1;if(L!==null){let lt=L.texture.format;O=lt===va||lt===ya||lt===xa}if(O){let lt=L.texture.type,yt=lt===bn||lt===yi||lt===Rs||lt===Ps||lt===ma||lt===ga,wt=At.getClearColor(),St=At.getClearAlpha(),Ft=wt.r,Bt=wt.g,Ut=wt.b;yt?(x[0]=Ft,x[1]=Bt,x[2]=Ut,x[3]=St,P.clearBufferuiv(P.COLOR,0,x)):(_[0]=Ft,_[1]=Bt,_[2]=Ut,_[3]=St,P.clearBufferiv(P.COLOR,0,_))}else G|=P.COLOR_BUFFER_BIT}F&&(G|=P.DEPTH_BUFFER_BIT),H&&(G|=P.STENCIL_BUFFER_BIT,this.state.buffers.stencil.setMask(4294967295)),P.clear(G)},this.clearColor=function(){this.clear(!0,!1,!1)},this.clearDepth=function(){this.clear(!1,!0,!1)},this.clearStencil=function(){this.clear(!1,!1,!0)},this.dispose=function(){e.removeEventListener("webglcontextlost",pt,!1),e.removeEventListener("webglcontextrestored",Tt,!1),e.removeEventListener("webglcontextcreationerror",at,!1),At.dispose(),Y.dispose(),Rt.dispose(),st.dispose(),Dt.dispose(),kt.dispose(),z.dispose(),xt.dispose(),qt.dispose(),X.dispose(),ht.dispose(),ht.removeEventListener("sessionstart",An),ht.removeEventListener("sessionend",el),wi.stop()};function pt(w){w.preventDefault(),console.log("THREE.WebGLRenderer: Context Lost."),T=!0}function Tt(){console.log("THREE.WebGLRenderer: Context Restored."),T=!1;let w=dt.autoReset,F=Et.enabled,H=Et.autoUpdate,G=Et.needsUpdate,O=Et.type;N(),dt.autoReset=w,Et.enabled=F,Et.autoUpdate=H,Et.needsUpdate=G,Et.type=O}function at(w){console.error("THREE.WebGLRenderer: A WebGL context could not be created. Reason: ",w.statusMessage)}function j(w){let F=w.target;F.removeEventListener("dispose",j),Ct(F)}function Ct(w){Ht(w),st.remove(w)}function Ht(w){let F=st.get(w).programs;F!==void 0&&(F.forEach(function(H){X.releaseProgram(H)}),w.isShaderMaterial&&X.releaseShaderCache(w))}this.renderBufferDirect=function(w,F,H,G,O,lt){F===null&&(F=bt);let yt=O.isMesh&&O.matrixWorld.determinant()<0,wt=Ru(w,F,H,G,O);Z.setMaterial(G,yt);let St=H.index,Ft=1;if(G.wireframe===!0){if(St=M.getWireframeAttribute(H),St===void 0)return;Ft=2}let Bt=H.drawRange,Ut=H.attributes.position,Kt=Bt.start*Ft,ae=(Bt.start+Bt.count)*Ft;lt!==null&&(Kt=Math.max(Kt,lt.start*Ft),ae=Math.min(ae,(lt.start+lt.count)*Ft)),St!==null?(Kt=Math.max(Kt,0),ae=Math.min(ae,St.count)):Ut!=null&&(Kt=Math.max(Kt,0),ae=Math.min(ae,Ut.count));let xe=ae-Kt;if(xe<0||xe===1/0)return;xt.setup(O,G,wt,H,St);let ue,le=vt;if(St!==null&&(ue=A.get(St),le=Ot,le.setIndex(ue)),O.isMesh)G.wireframe===!0?(Z.setLineWidth(G.wireframeLinewidth*ie()),le.setMode(P.LINES)):le.setMode(P.TRIANGLES);else if(O.isLine){let Nt=G.linewidth;Nt===void 0&&(Nt=1),Z.setLineWidth(Nt*ie()),O.isLineSegments?le.setMode(P.LINES):O.isLineLoop?le.setMode(P.LINE_LOOP):le.setMode(P.LINE_STRIP)}else O.isPoints?le.setMode(P.POINTS):O.isSprite&&le.setMode(P.TRIANGLES);if(O.isBatchedMesh)if(O._multiDrawInstances!==null)xs("THREE.WebGLRenderer: renderMultiDrawInstances has been deprecated and will be removed in r184. Append to renderMultiDraw arguments and use indirection."),le.renderMultiDrawInstances(O._multiDrawStarts,O._multiDrawCounts,O._multiDrawCount,O._multiDrawInstances);else if(K.get("WEBGL_multi_draw"))le.renderMultiDraw(O._multiDrawStarts,O._multiDrawCounts,O._multiDrawCount);else{let Nt=O._multiDrawStarts,pe=O._multiDrawCounts,ne=O._multiDrawCount,$e=St?A.get(St).bytesPerElement:1,Qi=st.get(G).currentProgram.getUniforms();for(let Ke=0;Ke<ne;Ke++)Qi.setValue(P,"_gl_DrawID",Ke),le.render(Nt[Ke]/$e,pe[Ke])}else if(O.isInstancedMesh)le.renderInstances(Kt,xe,O.count);else if(H.isInstancedBufferGeometry){let Nt=H._maxInstanceCount!==void 0?H._maxInstanceCount:1/0,pe=Math.min(H.instanceCount,Nt);le.renderInstances(Kt,xe,pe)}else le.render(Kt,xe)};function he(w,F,H){w.transparent===!0&&w.side===Nn&&w.forceSinglePass===!1?(w.side=Ne,w.needsUpdate=!0,Kr(w,F,H),w.side=$n,w.needsUpdate=!0,Kr(w,F,H),w.side=Nn):Kr(w,F,H)}this.compile=function(w,F,H=null){H===null&&(H=w),p=Rt.get(H),p.init(F),S.push(p),H.traverseVisible(function(O){O.isLight&&O.layers.test(F.layers)&&(p.pushLight(O),O.castShadow&&p.pushShadow(O))}),w!==H&&w.traverseVisible(function(O){O.isLight&&O.layers.test(F.layers)&&(p.pushLight(O),O.castShadow&&p.pushShadow(O))}),p.setupLights();let G=new Set;return w.traverse(function(O){if(!(O.isMesh||O.isPoints||O.isLine||O.isSprite))return;let lt=O.material;if(lt)if(Array.isArray(lt))for(let yt=0;yt<lt.length;yt++){let wt=lt[yt];he(wt,H,O),G.add(wt)}else he(lt,H,O),G.add(lt)}),p=S.pop(),G},this.compileAsync=function(w,F,H=null){let G=this.compile(w,F,H);return new Promise(O=>{function lt(){if(G.forEach(function(yt){st.get(yt).currentProgram.isReady()&&G.delete(yt)}),G.size===0){O(w);return}setTimeout(lt,10)}K.get("KHR_parallel_shader_compile")!==null?lt():setTimeout(lt,10)})};let se=null;function Vn(w){se&&se(w)}function An(){wi.stop()}function el(){wi.start()}let wi=new nu;wi.setAnimationLoop(Vn),typeof self<"u"&&wi.setContext(self),this.setAnimationLoop=function(w){se=w,ht.setAnimationLoop(w),w===null?wi.stop():wi.start()},ht.addEventListener("sessionstart",An),ht.addEventListener("sessionend",el),this.render=function(w,F){if(F!==void 0&&F.isCamera!==!0){console.error("THREE.WebGLRenderer.render: camera is not an instance of THREE.Camera.");return}if(T===!0)return;if(w.matrixWorldAutoUpdate===!0&&w.updateMatrixWorld(),F.parent===null&&F.matrixWorldAutoUpdate===!0&&F.updateMatrixWorld(),ht.enabled===!0&&ht.isPresenting===!0&&(ht.cameraAutoUpdate===!0&&ht.updateCamera(F),F=ht.getCamera()),w.isScene===!0&&w.onBeforeRender(g,w,F,L),p=Rt.get(w,S.length),p.init(F),S.push(p),tt.multiplyMatrices(F.projectionMatrix,F.matrixWorldInverse),Vt.setFromProjectionMatrix(tt,xn,F.reversedDepth),q=this.localClippingEnabled,It=ft.init(this.clippingPlanes,q),m=Y.get(w,b.length),m.init(),b.push(m),ht.enabled===!0&&ht.isPresenting===!0){let lt=g.xr.getDepthSensingMesh();lt!==null&&m0(lt,F,-1/0,g.sortObjects)}m0(w,F,0,g.sortObjects),m.finish(),g.sortObjects===!0&&m.sort(ct,gt),Wt=ht.enabled===!1||ht.isPresenting===!1||ht.hasDepthSensing()===!1,Wt&&At.addToRenderList(m,w),this.info.render.frame++,It===!0&&ft.beginShadows();let H=p.state.shadowsArray;Et.render(H,w,F),It===!0&&ft.endShadows(),this.info.autoReset===!0&&this.info.reset();let G=m.opaque,O=m.transmissive;if(p.setupLights(),F.isArrayCamera){let lt=F.cameras;if(O.length>0)for(let yt=0,wt=lt.length;yt<wt;yt++){let St=lt[yt];il(G,O,w,St)}Wt&&At.render(w);for(let yt=0,wt=lt.length;yt<wt;yt++){let St=lt[yt];nl(m,w,St,St.viewport)}}else O.length>0&&il(G,O,w,F),Wt&&At.render(w),nl(m,w,F);L!==null&&C===0&&(Q.updateMultisampleRenderTarget(L),Q.updateRenderTargetMipmap(L)),w.isScene===!0&&w.onAfterRender(g,w,F),xt.resetDefaultState(),y=-1,v=null,S.pop(),S.length>0?(p=S[S.length-1],It===!0&&ft.setGlobalState(g.clippingPlanes,p.state.camera)):p=null,b.pop(),b.length>0?m=b[b.length-1]:m=null};function m0(w,F,H,G){if(w.visible===!1)return;if(w.layers.test(F.layers)){if(w.isGroup)H=w.renderOrder;else if(w.isLOD)w.autoUpdate===!0&&w.update(F);else if(w.isLight)p.pushLight(w),w.castShadow&&p.pushShadow(w);else if(w.isSprite){if(!w.frustumCulled||Vt.intersectsSprite(w)){G&&Pt.setFromMatrixPosition(w.matrixWorld).applyMatrix4(tt);let yt=z.update(w),wt=w.material;wt.visible&&m.push(w,yt,wt,H,Pt.z,null)}}else if((w.isMesh||w.isLine||w.isPoints)&&(!w.frustumCulled||Vt.intersectsObject(w))){let yt=z.update(w),wt=w.material;if(G&&(w.boundingSphere!==void 0?(w.boundingSphere===null&&w.computeBoundingSphere(),Pt.copy(w.boundingSphere.center)):(yt.boundingSphere===null&&yt.computeBoundingSphere(),Pt.copy(yt.boundingSphere.center)),Pt.applyMatrix4(w.matrixWorld).applyMatrix4(tt)),Array.isArray(wt)){let St=yt.groups;for(let Ft=0,Bt=St.length;Ft<Bt;Ft++){let Ut=St[Ft],Kt=wt[Ut.materialIndex];Kt&&Kt.visible&&m.push(w,yt,Kt,H,Pt.z,Ut)}}else wt.visible&&m.push(w,yt,wt,H,Pt.z,null)}}let lt=w.children;for(let yt=0,wt=lt.length;yt<wt;yt++)m0(lt[yt],F,H,G)}function nl(w,F,H,G){let O=w.opaque,lt=w.transmissive,yt=w.transparent;p.setupLightsView(H),It===!0&&ft.setGlobalState(g.clippingPlanes,H),G&&Z.viewport(R.copy(G)),O.length>0&&$r(O,F,H),lt.length>0&&$r(lt,F,H),yt.length>0&&$r(yt,F,H),Z.buffers.depth.setTest(!0),Z.buffers.depth.setMask(!0),Z.buffers.color.setMask(!0),Z.setPolygonOffset(!1)}function il(w,F,H,G){if((H.isScene===!0?H.overrideMaterial:null)!==null)return;p.state.transmissionRenderTarget[G.id]===void 0&&(p.state.transmissionRenderTarget[G.id]=new Pn(1,1,{generateMipmaps:!0,type:K.has("EXT_color_buffer_half_float")||K.has("EXT_color_buffer_float")?Is:bn,minFilter:xi,samples:4,stencilBuffer:r,resolveDepthBuffer:!1,resolveStencilBuffer:!1,colorSpace:ee.workingColorSpace}));let lt=p.state.transmissionRenderTarget[G.id],yt=G.viewport||R;lt.setSize(yt.z*g.transmissionResolutionScale,yt.w*g.transmissionResolutionScale);let wt=g.getRenderTarget(),St=g.getActiveCubeFace(),Ft=g.getActiveMipmapLevel();g.setRenderTarget(lt),g.getClearColor(B),V=g.getClearAlpha(),V<1&&g.setClearColor(16777215,.5),g.clear(),Wt&&At.render(H);let Bt=g.toneMapping;g.toneMapping=ti;let Ut=G.viewport;if(G.viewport!==void 0&&(G.viewport=void 0),p.setupLightsView(G),It===!0&&ft.setGlobalState(g.clippingPlanes,G),$r(w,H,G),Q.updateMultisampleRenderTarget(lt),Q.updateRenderTargetMipmap(lt),K.has("WEBGL_multisampled_render_to_texture")===!1){let Kt=!1;for(let ae=0,xe=F.length;ae<xe;ae++){let ue=F[ae],le=ue.object,Nt=ue.geometry,pe=ue.material,ne=ue.group;if(pe.side===Nn&&le.layers.test(G.layers)){let $e=pe.side;pe.side=Ne,pe.needsUpdate=!0,sl(le,H,G,Nt,pe,ne),pe.side=$e,pe.needsUpdate=!0,Kt=!0}}Kt===!0&&(Q.updateMultisampleRenderTarget(lt),Q.updateRenderTargetMipmap(lt))}g.setRenderTarget(wt,St,Ft),g.setClearColor(B,V),Ut!==void 0&&(G.viewport=Ut),g.toneMapping=Bt}function $r(w,F,H){let G=F.isScene===!0?F.overrideMaterial:null;for(let O=0,lt=w.length;O<lt;O++){let yt=w[O],wt=yt.object,St=yt.geometry,Ft=yt.group,Bt=yt.material;Bt.allowOverride===!0&&G!==null&&(Bt=G),wt.layers.test(H.layers)&&sl(wt,F,H,St,Bt,Ft)}}function sl(w,F,H,G,O,lt){w.onBeforeRender(g,F,H,G,O,lt),w.modelViewMatrix.multiplyMatrices(H.matrixWorldInverse,w.matrixWorld),w.normalMatrix.getNormalMatrix(w.modelViewMatrix),O.onBeforeRender(g,F,H,G,w,lt),O.transparent===!0&&O.side===Nn&&O.forceSinglePass===!1?(O.side=Ne,O.needsUpdate=!0,g.renderBufferDirect(H,F,G,O,w,lt),O.side=$n,O.needsUpdate=!0,g.renderBufferDirect(H,F,G,O,w,lt),O.side=Nn):g.renderBufferDirect(H,F,G,O,w,lt),w.onAfterRender(g,F,H,G,O,lt)}function Kr(w,F,H){F.isScene!==!0&&(F=bt);let G=st.get(w),O=p.state.lights,lt=p.state.shadowsArray,yt=O.state.version,wt=X.getParameters(w,O.state,lt,F,H),St=X.getProgramCacheKey(wt),Ft=G.programs;G.environment=w.isMeshStandardMaterial?F.environment:null,G.fog=F.fog,G.envMap=(w.isMeshStandardMaterial?kt:Dt).get(w.envMap||G.environment),G.envMapRotation=G.environment!==null&&w.envMap===null?F.environmentRotation:w.envMapRotation,Ft===void 0&&(w.addEventListener("dispose",j),Ft=new Map,G.programs=Ft);let Bt=Ft.get(St);if(Bt!==void 0){if(G.currentProgram===Bt&&G.lightsStateVersion===yt)return ol(w,wt),Bt}else wt.uniforms=X.getUniforms(w),w.onBeforeCompile(wt,g),Bt=X.acquireProgram(wt,St),Ft.set(St,Bt),G.uniforms=wt.uniforms;let Ut=G.uniforms;return(!w.isShaderMaterial&&!w.isRawShaderMaterial||w.clipping===!0)&&(Ut.clippingPlanes=ft.uniform),ol(w,wt),G.needsLights=Pu(w),G.lightsStateVersion=yt,G.needsLights&&(Ut.ambientLightColor.value=O.state.ambient,Ut.lightProbe.value=O.state.probe,Ut.directionalLights.value=O.state.directional,Ut.directionalLightShadows.value=O.state.directionalShadow,Ut.spotLights.value=O.state.spot,Ut.spotLightShadows.value=O.state.spotShadow,Ut.rectAreaLights.value=O.state.rectArea,Ut.ltc_1.value=O.state.rectAreaLTC1,Ut.ltc_2.value=O.state.rectAreaLTC2,Ut.pointLights.value=O.state.point,Ut.pointLightShadows.value=O.state.pointShadow,Ut.hemisphereLights.value=O.state.hemi,Ut.directionalShadowMap.value=O.state.directionalShadowMap,Ut.directionalShadowMatrix.value=O.state.directionalShadowMatrix,Ut.spotShadowMap.value=O.state.spotShadowMap,Ut.spotLightMatrix.value=O.state.spotLightMatrix,Ut.spotLightMap.value=O.state.spotLightMap,Ut.pointShadowMap.value=O.state.pointShadowMap,Ut.pointShadowMatrix.value=O.state.pointShadowMatrix),G.currentProgram=Bt,G.uniformsList=null,Bt}function rl(w){if(w.uniformsList===null){let F=w.currentProgram.getUniforms();w.uniformsList=Ns.seqWithValue(F.seq,w.uniforms)}return w.uniformsList}function ol(w,F){let H=st.get(w);H.outputColorSpace=F.outputColorSpace,H.batching=F.batching,H.batchingColor=F.batchingColor,H.instancing=F.instancing,H.instancingColor=F.instancingColor,H.instancingMorph=F.instancingMorph,H.skinning=F.skinning,H.morphTargets=F.morphTargets,H.morphNormals=F.morphNormals,H.morphColors=F.morphColors,H.morphTargetsCount=F.morphTargetsCount,H.numClippingPlanes=F.numClippingPlanes,H.numIntersection=F.numClipIntersection,H.vertexAlphas=F.vertexAlphas,H.vertexTangents=F.vertexTangents,H.toneMapping=F.toneMapping}function Ru(w,F,H,G,O){F.isScene!==!0&&(F=bt),Q.resetTextureUnits();let lt=F.fog,yt=G.isMeshStandardMaterial?F.environment:null,wt=L===null?g.outputColorSpace:L.isXRRenderTarget===!0?L.texture.colorSpace:Ui,St=(G.isMeshStandardMaterial?kt:Dt).get(G.envMap||yt),Ft=G.vertexColors===!0&&!!H.attributes.color&&H.attributes.color.itemSize===4,Bt=!!H.attributes.tangent&&(!!G.normalMap||G.anisotropy>0),Ut=!!H.morphAttributes.position,Kt=!!H.morphAttributes.normal,ae=!!H.morphAttributes.color,xe=ti;G.toneMapped&&(L===null||L.isXRRenderTarget===!0)&&(xe=g.toneMapping);let ue=H.morphAttributes.position||H.morphAttributes.normal||H.morphAttributes.color,le=ue!==void 0?ue.length:0,Nt=st.get(G),pe=p.state.lights;if(It===!0&&(q===!0||w!==v)){let Ve=w===v&&G.id===y;ft.setState(G,w,Ve)}let ne=!1;G.version===Nt.__version?(Nt.needsLights&&Nt.lightsStateVersion!==pe.state.version||Nt.outputColorSpace!==wt||O.isBatchedMesh&&Nt.batching===!1||!O.isBatchedMesh&&Nt.batching===!0||O.isBatchedMesh&&Nt.batchingColor===!0&&O.colorTexture===null||O.isBatchedMesh&&Nt.batchingColor===!1&&O.colorTexture!==null||O.isInstancedMesh&&Nt.instancing===!1||!O.isInstancedMesh&&Nt.instancing===!0||O.isSkinnedMesh&&Nt.skinning===!1||!O.isSkinnedMesh&&Nt.skinning===!0||O.isInstancedMesh&&Nt.instancingColor===!0&&O.instanceColor===null||O.isInstancedMesh&&Nt.instancingColor===!1&&O.instanceColor!==null||O.isInstancedMesh&&Nt.instancingMorph===!0&&O.morphTexture===null||O.isInstancedMesh&&Nt.instancingMorph===!1&&O.morphTexture!==null||Nt.envMap!==St||G.fog===!0&&Nt.fog!==lt||Nt.numClippingPlanes!==void 0&&(Nt.numClippingPlanes!==ft.numPlanes||Nt.numIntersection!==ft.numIntersection)||Nt.vertexAlphas!==Ft||Nt.vertexTangents!==Bt||Nt.morphTargets!==Ut||Nt.morphNormals!==Kt||Nt.morphColors!==ae||Nt.toneMapping!==xe||Nt.morphTargetsCount!==le)&&(ne=!0):(ne=!0,Nt.__version=G.version);let $e=Nt.currentProgram;ne===!0&&($e=Kr(G,F,O));let Qi=!1,Ke=!1,Gs=!1,me=$e.getUniforms(),rn=Nt.uniforms;if(Z.useProgram($e.program)&&(Qi=!0,Ke=!0,Gs=!0),G.id!==y&&(y=G.id,Ke=!0),Qi||v!==w){Z.buffers.depth.getReversed()&&w.reversedDepth!==!0&&(w._reversedDepth=!0,w.updateProjectionMatrix()),me.setValue(P,"projectionMatrix",w.projectionMatrix),me.setValue(P,"viewMatrix",w.matrixWorldInverse);let Xe=me.map.cameraPosition;Xe!==void 0&&Xe.setValue(P,mt.setFromMatrixPosition(w.matrixWorld)),J.logarithmicDepthBuffer&&me.setValue(P,"logDepthBufFC",2/(Math.log(w.far+1)/Math.LN2)),(G.isMeshPhongMaterial||G.isMeshToonMaterial||G.isMeshLambertMaterial||G.isMeshBasicMaterial||G.isMeshStandardMaterial||G.isShaderMaterial)&&me.setValue(P,"isOrthographic",w.isOrthographicCamera===!0),v!==w&&(v=w,Ke=!0,Gs=!0)}if(O.isSkinnedMesh){me.setOptional(P,O,"bindMatrix"),me.setOptional(P,O,"bindMatrixInverse");let Ve=O.skeleton;Ve&&(Ve.boneTexture===null&&Ve.computeBoneTexture(),me.setValue(P,"boneTexture",Ve.boneTexture,Q))}O.isBatchedMesh&&(me.setOptional(P,O,"batchingTexture"),me.setValue(P,"batchingTexture",O._matricesTexture,Q),me.setOptional(P,O,"batchingIdTexture"),me.setValue(P,"batchingIdTexture",O._indirectTexture,Q),me.setOptional(P,O,"batchingColorTexture"),O._colorsTexture!==null&&me.setValue(P,"batchingColorTexture",O._colorsTexture,Q));let on=H.morphAttributes;if((on.position!==void 0||on.normal!==void 0||on.color!==void 0)&&ot.update(O,H,$e),(Ke||Nt.receiveShadow!==O.receiveShadow)&&(Nt.receiveShadow=O.receiveShadow,me.setValue(P,"receiveShadow",O.receiveShadow)),G.isMeshGouraudMaterial&&G.envMap!==null&&(rn.envMap.value=St,rn.flipEnvMap.value=St.isCubeTexture&&St.isRenderTargetTexture===!1?-1:1),G.isMeshStandardMaterial&&G.envMap===null&&F.environment!==null&&(rn.envMapIntensity.value=F.environmentIntensity),Ke&&(me.setValue(P,"toneMappingExposure",g.toneMappingExposure),Nt.needsLights&&Iu(rn,Gs),lt&&G.fog===!0&&nt.refreshFogUniforms(rn,lt),nt.refreshMaterialUniforms(rn,G,W,$,p.state.transmissionRenderTarget[w.id]),Ns.upload(P,rl(Nt),rn,Q)),G.isShaderMaterial&&G.uniformsNeedUpdate===!0&&(Ns.upload(P,rl(Nt),rn,Q),G.uniformsNeedUpdate=!1),G.isSpriteMaterial&&me.setValue(P,"center",O.center),me.setValue(P,"modelViewMatrix",O.modelViewMatrix),me.setValue(P,"normalMatrix",O.normalMatrix),me.setValue(P,"modelMatrix",O.matrixWorld),G.isShaderMaterial||G.isRawShaderMaterial){let Ve=G.uniformsGroups;for(let Xe=0,g0=Ve.length;Xe<g0;Xe++){let Ei=Ve[Xe];qt.update(Ei,$e),qt.bind(Ei,$e)}}return $e}function Iu(w,F){w.ambientLightColor.needsUpdate=F,w.lightProbe.needsUpdate=F,w.directionalLights.needsUpdate=F,w.directionalLightShadows.needsUpdate=F,w.pointLights.needsUpdate=F,w.pointLightShadows.needsUpdate=F,w.spotLights.needsUpdate=F,w.spotLightShadows.needsUpdate=F,w.rectAreaLights.needsUpdate=F,w.hemisphereLights.needsUpdate=F}function Pu(w){return w.isMeshLambertMaterial||w.isMeshToonMaterial||w.isMeshPhongMaterial||w.isMeshStandardMaterial||w.isShadowMaterial||w.isShaderMaterial&&w.lights===!0}this.getActiveCubeFace=function(){return E},this.getActiveMipmapLevel=function(){return C},this.getRenderTarget=function(){return L},this.setRenderTargetTextures=function(w,F,H){let G=st.get(w);G.__autoAllocateDepthBuffer=w.resolveDepthBuffer===!1,G.__autoAllocateDepthBuffer===!1&&(G.__useRenderToTexture=!1),st.get(w.texture).__webglTexture=F,st.get(w.depthTexture).__webglTexture=G.__autoAllocateDepthBuffer?void 0:H,G.__hasExternalTextures=!0},this.setRenderTargetFramebuffer=function(w,F){let H=st.get(w);H.__webglFramebuffer=F,H.__useDefaultFramebuffer=F===void 0};let Lu=P.createFramebuffer();this.setRenderTarget=function(w,F=0,H=0){L=w,E=F,C=H;let G=!0,O=null,lt=!1,yt=!1;if(w){let St=st.get(w);if(St.__useDefaultFramebuffer!==void 0)Z.bindFramebuffer(P.FRAMEBUFFER,null),G=!1;else if(St.__webglFramebuffer===void 0)Q.setupRenderTarget(w);else if(St.__hasExternalTextures)Q.rebindTextures(w,st.get(w.texture).__webglTexture,st.get(w.depthTexture).__webglTexture);else if(w.depthBuffer){let Ut=w.depthTexture;if(St.__boundDepthTexture!==Ut){if(Ut!==null&&st.has(Ut)&&(w.width!==Ut.image.width||w.height!==Ut.image.height))throw new Error("WebGLRenderTarget: Attached DepthTexture is initialized to the incorrect size.");Q.setupDepthRenderbuffer(w)}}let Ft=w.texture;(Ft.isData3DTexture||Ft.isDataArrayTexture||Ft.isCompressedArrayTexture)&&(yt=!0);let Bt=st.get(w).__webglFramebuffer;w.isWebGLCubeRenderTarget?(Array.isArray(Bt[F])?O=Bt[F][H]:O=Bt[F],lt=!0):w.samples>0&&Q.useMultisampledRTT(w)===!1?O=st.get(w).__webglMultisampledFramebuffer:Array.isArray(Bt)?O=Bt[H]:O=Bt,R.copy(w.viewport),D.copy(w.scissor),U=w.scissorTest}else R.copy(Mt).multiplyScalar(W).floor(),D.copy(rt).multiplyScalar(W).floor(),U=ut;if(H!==0&&(O=Lu),Z.bindFramebuffer(P.FRAMEBUFFER,O)&&G&&Z.drawBuffers(w,O),Z.viewport(R),Z.scissor(D),Z.setScissorTest(U),lt){let St=st.get(w.texture);P.framebufferTexture2D(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_CUBE_MAP_POSITIVE_X+F,St.__webglTexture,H)}else if(yt){let St=F;for(let Ft=0;Ft<w.textures.length;Ft++){let Bt=st.get(w.textures[Ft]);P.framebufferTextureLayer(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0+Ft,Bt.__webglTexture,H,St)}}else if(w!==null&&H!==0){let St=st.get(w.texture);P.framebufferTexture2D(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,St.__webglTexture,H)}y=-1},this.readRenderTargetPixels=function(w,F,H,G,O,lt,yt,wt=0){if(!(w&&w.isWebGLRenderTarget)){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not THREE.WebGLRenderTarget.");return}let St=st.get(w).__webglFramebuffer;if(w.isWebGLCubeRenderTarget&&yt!==void 0&&(St=St[yt]),St){Z.bindFramebuffer(P.FRAMEBUFFER,St);try{let Ft=w.textures[wt],Bt=Ft.format,Ut=Ft.type;if(!J.textureFormatReadable(Bt)){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not in RGBA or implementation defined format.");return}if(!J.textureTypeReadable(Ut)){console.error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not in UnsignedByteType or implementation defined type.");return}F>=0&&F<=w.width-G&&H>=0&&H<=w.height-O&&(w.textures.length>1&&P.readBuffer(P.COLOR_ATTACHMENT0+wt),P.readPixels(F,H,G,O,Lt.convert(Bt),Lt.convert(Ut),lt))}finally{let Ft=L!==null?st.get(L).__webglFramebuffer:null;Z.bindFramebuffer(P.FRAMEBUFFER,Ft)}}},this.readRenderTargetPixelsAsync=async function(w,F,H,G,O,lt,yt,wt=0){if(!(w&&w.isWebGLRenderTarget))throw new Error("THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not THREE.WebGLRenderTarget.");let St=st.get(w).__webglFramebuffer;if(w.isWebGLCubeRenderTarget&&yt!==void 0&&(St=St[yt]),St)if(F>=0&&F<=w.width-G&&H>=0&&H<=w.height-O){Z.bindFramebuffer(P.FRAMEBUFFER,St);let Ft=w.textures[wt],Bt=Ft.format,Ut=Ft.type;if(!J.textureFormatReadable(Bt))throw new Error("THREE.WebGLRenderer.readRenderTargetPixelsAsync: renderTarget is not in RGBA or implementation defined format.");if(!J.textureTypeReadable(Ut))throw new Error("THREE.WebGLRenderer.readRenderTargetPixelsAsync: renderTarget is not in UnsignedByteType or implementation defined type.");let Kt=P.createBuffer();P.bindBuffer(P.PIXEL_PACK_BUFFER,Kt),P.bufferData(P.PIXEL_PACK_BUFFER,lt.byteLength,P.STREAM_READ),w.textures.length>1&&P.readBuffer(P.COLOR_ATTACHMENT0+wt),P.readPixels(F,H,G,O,Lt.convert(Bt),Lt.convert(Ut),0);let ae=L!==null?st.get(L).__webglFramebuffer:null;Z.bindFramebuffer(P.FRAMEBUFFER,ae);let xe=P.fenceSync(P.SYNC_GPU_COMMANDS_COMPLETE,0);return P.flush(),await Th(P,xe,4),P.bindBuffer(P.PIXEL_PACK_BUFFER,Kt),P.getBufferSubData(P.PIXEL_PACK_BUFFER,0,lt),P.deleteBuffer(Kt),P.deleteSync(xe),lt}else throw new Error("THREE.WebGLRenderer.readRenderTargetPixelsAsync: requested read bounds are out of range.")},this.copyFramebufferToTexture=function(w,F=null,H=0){let G=Math.pow(2,-H),O=Math.floor(w.image.width*G),lt=Math.floor(w.image.height*G),yt=F!==null?F.x:0,wt=F!==null?F.y:0;Q.setTexture2D(w,0),P.copyTexSubImage2D(P.TEXTURE_2D,H,0,0,yt,wt,O,lt),Z.unbindTexture()};let Du=P.createFramebuffer(),Uu=P.createFramebuffer();this.copyTextureToTexture=function(w,F,H=null,G=null,O=0,lt=null){lt===null&&(O!==0?(xs("WebGLRenderer: copyTextureToTexture function signature has changed to support src and dst mipmap levels."),lt=O,O=0):lt=0);let yt,wt,St,Ft,Bt,Ut,Kt,ae,xe,ue=w.isCompressedTexture?w.mipmaps[lt]:w.image;if(H!==null)yt=H.max.x-H.min.x,wt=H.max.y-H.min.y,St=H.isBox3?H.max.z-H.min.z:1,Ft=H.min.x,Bt=H.min.y,Ut=H.isBox3?H.min.z:0;else{let on=Math.pow(2,-O);yt=Math.floor(ue.width*on),wt=Math.floor(ue.height*on),w.isDataArrayTexture?St=ue.depth:w.isData3DTexture?St=Math.floor(ue.depth*on):St=1,Ft=0,Bt=0,Ut=0}G!==null?(Kt=G.x,ae=G.y,xe=G.z):(Kt=0,ae=0,xe=0);let le=Lt.convert(F.format),Nt=Lt.convert(F.type),pe;F.isData3DTexture?(Q.setTexture3D(F,0),pe=P.TEXTURE_3D):F.isDataArrayTexture||F.isCompressedArrayTexture?(Q.setTexture2DArray(F,0),pe=P.TEXTURE_2D_ARRAY):(Q.setTexture2D(F,0),pe=P.TEXTURE_2D),P.pixelStorei(P.UNPACK_FLIP_Y_WEBGL,F.flipY),P.pixelStorei(P.UNPACK_PREMULTIPLY_ALPHA_WEBGL,F.premultiplyAlpha),P.pixelStorei(P.UNPACK_ALIGNMENT,F.unpackAlignment);let ne=P.getParameter(P.UNPACK_ROW_LENGTH),$e=P.getParameter(P.UNPACK_IMAGE_HEIGHT),Qi=P.getParameter(P.UNPACK_SKIP_PIXELS),Ke=P.getParameter(P.UNPACK_SKIP_ROWS),Gs=P.getParameter(P.UNPACK_SKIP_IMAGES);P.pixelStorei(P.UNPACK_ROW_LENGTH,ue.width),P.pixelStorei(P.UNPACK_IMAGE_HEIGHT,ue.height),P.pixelStorei(P.UNPACK_SKIP_PIXELS,Ft),P.pixelStorei(P.UNPACK_SKIP_ROWS,Bt),P.pixelStorei(P.UNPACK_SKIP_IMAGES,Ut);let me=w.isDataArrayTexture||w.isData3DTexture,rn=F.isDataArrayTexture||F.isData3DTexture;if(w.isDepthTexture){let on=st.get(w),Ve=st.get(F),Xe=st.get(on.__renderTarget),g0=st.get(Ve.__renderTarget);Z.bindFramebuffer(P.READ_FRAMEBUFFER,Xe.__webglFramebuffer),Z.bindFramebuffer(P.DRAW_FRAMEBUFFER,g0.__webglFramebuffer);for(let Ei=0;Ei<St;Ei++)me&&(P.framebufferTextureLayer(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,st.get(w).__webglTexture,O,Ut+Ei),P.framebufferTextureLayer(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,st.get(F).__webglTexture,lt,xe+Ei)),P.blitFramebuffer(Ft,Bt,yt,wt,Kt,ae,yt,wt,P.DEPTH_BUFFER_BIT,P.NEAREST);Z.bindFramebuffer(P.READ_FRAMEBUFFER,null),Z.bindFramebuffer(P.DRAW_FRAMEBUFFER,null)}else if(O!==0||w.isRenderTargetTexture||st.has(w)){let on=st.get(w),Ve=st.get(F);Z.bindFramebuffer(P.READ_FRAMEBUFFER,Du),Z.bindFramebuffer(P.DRAW_FRAMEBUFFER,Uu);for(let Xe=0;Xe<St;Xe++)me?P.framebufferTextureLayer(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,on.__webglTexture,O,Ut+Xe):P.framebufferTexture2D(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,on.__webglTexture,O),rn?P.framebufferTextureLayer(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,Ve.__webglTexture,lt,xe+Xe):P.framebufferTexture2D(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,Ve.__webglTexture,lt),O!==0?P.blitFramebuffer(Ft,Bt,yt,wt,Kt,ae,yt,wt,P.COLOR_BUFFER_BIT,P.NEAREST):rn?P.copyTexSubImage3D(pe,lt,Kt,ae,xe+Xe,Ft,Bt,yt,wt):P.copyTexSubImage2D(pe,lt,Kt,ae,Ft,Bt,yt,wt);Z.bindFramebuffer(P.READ_FRAMEBUFFER,null),Z.bindFramebuffer(P.DRAW_FRAMEBUFFER,null)}else rn?w.isDataTexture||w.isData3DTexture?P.texSubImage3D(pe,lt,Kt,ae,xe,yt,wt,St,le,Nt,ue.data):F.isCompressedArrayTexture?P.compressedTexSubImage3D(pe,lt,Kt,ae,xe,yt,wt,St,le,ue.data):P.texSubImage3D(pe,lt,Kt,ae,xe,yt,wt,St,le,Nt,ue):w.isDataTexture?P.texSubImage2D(P.TEXTURE_2D,lt,Kt,ae,yt,wt,le,Nt,ue.data):w.isCompressedTexture?P.compressedTexSubImage2D(P.TEXTURE_2D,lt,Kt,ae,ue.width,ue.height,le,ue.data):P.texSubImage2D(P.TEXTURE_2D,lt,Kt,ae,yt,wt,le,Nt,ue);P.pixelStorei(P.UNPACK_ROW_LENGTH,ne),P.pixelStorei(P.UNPACK_IMAGE_HEIGHT,$e),P.pixelStorei(P.UNPACK_SKIP_PIXELS,Qi),P.pixelStorei(P.UNPACK_SKIP_ROWS,Ke),P.pixelStorei(P.UNPACK_SKIP_IMAGES,Gs),lt===0&&F.generateMipmaps&&P.generateMipmap(pe),Z.unbindTexture()},this.initRenderTarget=function(w){st.get(w).__webglFramebuffer===void 0&&Q.setupRenderTarget(w)},this.initTexture=function(w){w.isCubeTexture?Q.setTextureCube(w,0):w.isData3DTexture?Q.setTexture3D(w,0):w.isDataArrayTexture||w.isCompressedArrayTexture?Q.setTexture2DArray(w,0):Q.setTexture2D(w,0),Z.unbindTexture()},this.resetState=function(){E=0,C=0,L=null,Z.reset(),xt.reset()},typeof __THREE_DEVTOOLS__<"u"&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent("observe",{detail:this}))}get coordinateSystem(){return xn}get outputColorSpace(){return this._outputColorSpace}set outputColorSpace(t){this._outputColorSpace=t;let e=this.getContext();e.drawingBufferColorSpace=ee._getDrawingBufferColorSpace(t),e.unpackColorSpace=ee._getUnpackColorSpace()}};function Bc(i){let t=document.createElement("canvas");t.width=t.height=1024;let e=t.getContext("2d");e.scale(2,2),e.lineJoin="round",e.lineCap="round";let n=i?"#56200e":"#5c2311",s=(a,c=0)=>{let l=new Path2D(a);c?(e.lineWidth=c,e.stroke(l)):e.fill(l)},r=(a,c,l,h,u=0)=>{e.beginPath(),e.ellipse(a,c,l,h,u,0,Math.PI*2),e.fill()};e.fillStyle=e.strokeStyle=n,s("M135 393 C94 369 95 299 136 263 C174 229 214 244 244 201 C235 168 260 127 300 119 C336 110 363 124 377 143 C395 166 404 161 404 179 C404 204 375 229 329 225 C353 257 360 311 343 342 Q339 356 351 366 C388 364 405 383 390 397 Q377 404 334 403 Q316 403 305 383 Q296 362 294 347 C280 365 255 371 247 374 Q288 373 288 397 Q286 405 264 405 L176 405 Q148 405 135 393Z"),r(95,330,43,42),s("M295 144 C255 124 234 53 277 15 C305 -6 333 91 326 139Z"),s("M267 166 C198 165 119 91 136 49 C150 13 244 64 286 144Z"),r(400,174,10,9),e.globalCompositeOperation="destination-out",s("M303 104 Q271 73 286 39 Q304 76 303 104"),s("M247 129 Q184 110 156 63 Q213 80 247 129Z"),r(342,164,12,12),s("M399 195 Q381 205 373 191",6),s("M260 352 C276 304 235 264 186 275 C241 246 297 300 265 353 Q258 367 260 352Z"),s("M310 285 Q303 308 310 357 C295 333 294 298 310 285Z"),s("M109 303 Q94 330 107 354 Q85 335 109 303Z");for(let a=0;a<5;a++){let c=a*2*Math.PI/5;r(192+Math.sin(c)*25,336-Math.cos(c)*25,9.8,15,c)}if(r(192,336,6.8,6.8),e.globalCompositeOperation="source-over",s("M78 461 C42 464 41 422 81 420 C147 417 192 461 282 460 C351 460 396 425 434 425 C474 425 472 464 435 464 Q413 464 415 451",12),s("M115 459 C187 454 215 503 344 476 C237 517 177 469 115 459"),!i){e.globalCompositeOperation="destination-over";let a=e.createRadialGradient(256,244,10,256,256,340);a.addColorStop(0,"#fff6d5"),a.addColorStop(1,"#f7c76d"),e.fillStyle=a,e.fillRect(0,0,512,512)}let o=new Sn(t);return o.colorSpace=ve,o.anisotropy=4,o.name=i?"Rabbit · shadow":"Rabbit · slide",o}var e0="#c41d20";var Mi="#880d18",dn="#44241b",jt="#f6bf54",nn="#fff7db",Bs=Math.PI*2;function n0(i){let t=document.createElement("canvas"),e=512,n={pane:976,banner:1536,screen:448,packet:1024,food:341}[i]||512;t.width=e,t.height=n;let s=t.getContext("2d"),r=(_,m,p,b,S)=>{s.fillStyle=S,s.fillRect(_,m,p,b)},o=(_,m,p,b,S,g)=>{s.strokeStyle=S,s.lineWidth=g,s.strokeRect(_,m,p,b)},a=(_,m,p,b,S=0)=>{s.beginPath(),s.arc(_,m,p,0,Bs),S?(s.strokeStyle=b,s.lineWidth=S,s.stroke()):(s.fillStyle=b,s.fill())},c=(_,m,p,b=1)=>{let S=new Path2D(_);m&&(s.fillStyle=m,s.fill(S)),p&&(s.strokeStyle=p,s.lineWidth=b,s.stroke(S))},l=(_,m,p,b,S,g="",T=2)=>{s.font="bold "+b+'px "Kaiti SC","STKaiti","KaiTi","PingFang SC","Noto Serif CJK SC","Noto Sans CJK SC",serif',s.textAlign="center",s.textBaseline="middle",g&&(s.strokeStyle=g,s.lineWidth=T,s.strokeText(_,m,p)),s.fillStyle=S,s.fillText(_,m,p)},h=(_,m,p,b,S,g=0)=>{s.save(),s.translate(_,m),s.rotate(g),s.scale(p,b),S(),s.restore()},u=(_,m)=>{let p=s.createRadialGradient(e*.5,n*.48,10,e*.5,n*.5,n*.64);p.addColorStop(0,_),p.addColorStop(1,m),r(0,0,e,n,p)},f=(_,m)=>{c("M0 143V0H456V143H404V119H376V94H291V69H165V94H80V119H52V143Z",_,m,3),o(9,9,438,21,m,3);for(let p of[1,-1])h(p===1?0:456,0,p,1,()=>{c("M10 130V42H69V80H36V60H52M68 107H22V90H80V42H122V60H95V84H154V42H218V58H170",null,m,4),c("M194 42H228V67",null,m,4)})},d=(_,m,p,b)=>h(_,m,p,b,()=>{c("M-30 0H110Q133 0 133 13T110 26H77Q54 26 54 39T77 52H215Q246 52 246 67T215 82H183Q167 82 167 94T183 106H259Q285 106 285 119T259 132H103Q77 132 77 120T103 108H124Q139 108 139 95T124 82H5Q-18 82-18 69T5 56H25Q40 56 40 42T25 28H-30Z","#fffaf0","#e4bd72",3.4)});if(i==="deer"||i==="mouse"||i==="shadow"||i==="silhouette"){let _=i==="shadow"||i==="silhouette";_||u("#fff6d5","#f7c76d");let m=_?"#622409":"#52200d";s.lineCap="round",s.lineJoin="round";let p=(b,S=15)=>c(b,null,m,S);if(i==="mouse"||i==="silhouette")a(172,142,66,m),a(315,133,60,m),a(172,142,43,jt),a(315,133,41,jt),c("M201 275Q96 221 196 157Q301 96 347 186L414 236Q372 286 303 271Q402 403 261 399Q152 395 201 275Z",m),a(315,203,15,nn),a(399,230,18,m),p("M224 382Q120 402 95 325C58 195 170 262 119 297"),p("M272 315L350 308L369 339",23),a(344,315,26,jt),p("M346 290L346 340M322 316H369",8);else{c("M88 205Q120 158 175 166Q215 172 252 239C304 264 357 180 416 209L468 174Q467 231 427 248Q390 346 260 313L212 294L180 396L154 381L155 297L126 320L76 312L76 294L115 290L162 242Q101 258 65 233Z",m),p("M399 249Q416 310 452 316L485 360L461 355M368 285Q339 326 400 377L373 378",24),p("M159 180Q151 107 91 78M135 119L74 128M193 166Q199 112 255 95L269 50M220 112L206 67M254 94L316 92",17),c("M177 178Q228 124 278 164Q245 204 177 178Z",m),a(139,204,12,nn),a(142,202,6,m);for(let[b,S]of[[282,271],[323,258],[358,242],[312,289],[372,269]])a(b,S,9,nn);p("M195 253Q222 249 240 226",8)}p("M40 427Q120 382 210 428T402 425Q459 416 441 399T399 410",13);for(let[b,S]of[[63,362],[395,103],[260,356]])a(b,S,26,m,9),a(b,S,8,m)}else if(i==="pane"){u("#fff3c9","#fbfcf2");for(let m=0;m<4;m++){let p=["#b8dfe0","#ffdeb5","#f5b8a4","#e4cfd5"][m];s.globalAlpha=.28,h(256,355+m*96,1,1,()=>r(-320,-30,640,72,p),-.12),s.globalAlpha=1}let _=s.createRadialGradient(246,490,10,246,490,332);_.addColorStop(0,"rgba(255,253,232,.94)"),_.addColorStop(.68,"rgba(255,246,212,.54)"),_.addColorStop(1,"rgba(255,244,215,0)"),r(0,0,e,n,_);for(let m of[1,-1])h(0,m===1?0:n,1,m,()=>{d(-12,164,1.2,1.1),d(527,247,-.95,.89),d(20,370,.47,.48),h(28,26,1,1,()=>f("#bb2524","#f6c568")),r(0,0,512,18,"#fff7da"),o(14,15,484,946,"#c69952",3)});r(0,0,11,n,nn),r(501,0,11,n,nn)}else if(i==="banner"){u("#e4271c","#aa1519"),o(16,16,e-32,n-32,jt,5),o(28,28,e-56,n-56,"#f88e39",3);for(let _=0;_<4;_++)h(_%2?470:42,_>1?n-42:42,_%2?-1:1,_>1?-1:1,()=>{c("M0 125V27H56V51H26V0H128",null,jt,6),a(12,12,7,jt)});for(let[_,m]of["蛇舞新春樂","運來福氣高"].entries())Array.from(m).forEach((p,b)=>h(151+_*207,258+_*133+218*b,1,1.13,()=>{l(p,0,0,192,"#ffce67","#994019",5),l(p,0,0,192,"#ffd372")},b%2?.025:-.032));l("✦",354,182,102,jt),l("✦",151,1352,102,jt)}else if(i==="coin"){u("#faca54","#bf7828");for(let[_,m]of[[248,"#9d601d"],[235,"#ffe994"],[223,"#b97019"],[213,jt],[184,"#77451d"],[178,"#ce8734"]])a(256,256,_,m);for(let _=0;_<32;_++)h(256,256,1,1,()=>{c("M-17-209H17V-197H5V-201H-7V-191H17",null,"#9c5617",5)},_*Bs/32);for(let _=0;_<8;_++)h(256,256,1,1,()=>{c("M0-43C-55-90-59-143 0-171Q61-142 0-69Q-36-91-28-124Q-6-161 11-122Q14-106-10-106",null,"#8d2617",18),c("M0-43C-55-90-59-143 0-171Q61-142 0-69Q-36-91-28-124Q-6-161 11-122Q14-106-10-106",null,"#ffdf7b",8)},_*Bs/8);h(256,256,1,1,()=>{r(-51,-51,102,102,Mi),o(-49,-49,98,98,jt,10),o(-34,-34,68,68,jt,5)},Bs/8)}else if(i==="screen"){u("#fff9da","#fffdf1");for(let m of[-1,1]){d(256+255*m,54,-.53*m,.48),d(256+265*m,319,-.64*m,.61);for(let p of[0,1])l("✦",256+(155-55*p)*m,151-p*81,48-p*12,jt)}let _=(m,p,b,S)=>h(m,p,b,1,()=>{c("M-17-6Q-97-43-140-15Q-106-18-88 6Q-62 23-34 26L-84 120Q-43 146 34 123L18 32Q42 49 89 18L72-21Q33 0 9-18Z",S,dn,7),c("M-17 0L11 28L-52 130M-101 10L-87-19M67-12L83 23M-76 109Q-41 122 26 109",null,jt,8),c("M-24-83Q-11-115 23-100L37-63L50-49L38-45L28-20L0-19L-15-5L-25-29L-43-49Z","#f4bf52",dn,6),c("M-60-20Q-90-84-56-109Q-25-139 19-112Q57-111 48-80L15-88Q2-85-3-59L-20-47Q-32-27-60-20Z",dn),b===1?(a(-20,-129,32,dn),a(-9,-130,12,jt),c("M-46-99Q-83-70-44-11T-88 55",null,Mi,13)):(c("M-52-112L5-136L46-109L26-96L-35-90Z",S,dn,5),a(-6,-119,8,jt)),a(22,-60,5,dn),c("M23-36H32",null,Mi,4),a(91,1,12,jt);for(let g=0;g<3;g++)a(-6+g*7,37+g*20,6,jt)},-.27*b);_(162,238,1,e0),_(358,226,-1,"#3775a5"),o(9,9,e-18,n-18,"#e6bd86",5)}else if(i==="food"){u("#8f4329","#4c1f16"),o(14,14,484,313,jt,6),o(24,24,464,293,"#ecad5c",3);for(let _ of[-1,1]){let m=256+153*_;h(m,167,1,1,()=>{c("M-55-112H55L72-18L52 112H-52L-72-18Z",e0,jt,5),l(_===-1?"餃":"子",0,0,102,nn)})}for(let _ of[217,256,295])c("M"+_+" 126q-24-21 0-40t0-43",null,nn,9);for(let _ of[-1,0,1])h(256+43*_,168+8*_*_,.82,.86,()=>{c("M-46 18Q0-65 46 18Q0 46-46 18Z",nn,dn,5),c("M-26 8L-34 0M-10-2L-14-14M10-2L14-14M26 8L34 0",null,jt,5)},_*.4);c("M150 188H362Q340 266 295 266V286H217V266Q172 266 150 188Z","#3997bd",nn,7),c("M161 214Q256 232 351 214",null,nn,12),a(256,223,21,jt)}else if(i==="packet"){u("#e42b1d","#ad131c"),o(18,18,e-36,n-36,jt,7);for(let _ of[0,1])h(28,42+_*942,1,_?-1:1,()=>f(Mi,jt));h(256,404,1,1,()=>{a(0,0,190,jt),a(0,0,172,"#86151a");for(let _ of[-1,1])a(103*_,-62,83,dn),a(103*_,-62,72,nn),a(103*_,-62,57,"#2c8582"),a(103*_,-62,39,dn),a(90*_,-77,15,nn),h(0,0,_,1,()=>c("M0-145Q48-209 134-154L186-166L170-119Q136-120 88-134L23-94Z",e0,jt,8)),a(102*_,59,53,jt),a(102*_,59,31,e0);c("M-121 71Q0 94 121 71Q94 155 0 146T-121 71Z",nn,dn,7),c("M-59 12Q0-35 59 12L31 48H-31Z","#34978e",dn,8),a(0,-114,37,jt),a(0,-114,22,dn)}),l("吉",256,748,214,jt,Mi,8)}else u("#ea331c","#aa1118"),o(13,13,e-26,n-26,jt,7),o(31,31,e-62,n-62,"#ff9054",4),i==="fortune"?(a(256,256,206,jt,16),a(256,256,194,Mi,6),h(256,256,1,1,()=>l("福",0,5,328,jt,Mi,7),Bs/8)):h(256,256,1,1,()=>{l("春",0,0,298,jt,Mi,6);for(let _ of[-1,1])l("✦",192*_,0,69,jt),l("✦",0,200*_,62,jt)},Bs/8);let x=new Sn(t);return x.name="80116-"+i,x.colorSpace=ve,x}function au(i){let t=Math.PI/2,e=[-1,1],n=[0,t,2*t,-t],s=n.map(g=>g+t/2),r={ry:t,rz:t},o={ry:-t,rz:-t},a={rx:t},c={ry:t},l=g=>(T,E,C,L,y,v,R={})=>{let D=Math.cos(g),U=Math.sin(g);i(E,D*C+U*y,L,D*y-U*C,{step:T,size:v,...R,ry:g+(R.ry||0)})},h=l(0),u=(g,T)=>g.forEach((E,C)=>T(l(E),C,E));h(1,379521,0,2.6,0,[6,.4,2],c);for(let g of e)h(1,302324,0,3,1.5*g,[2,.4,1]);h(2,428221,0,3,0,[16,.4,2]);for(let g of e)h(2,379521,0,3,g*5,[6,.4,2],c);u(n,g=>g(3,6097511,0,2.6,7,[4,.4,2])),u(n,g=>{for(let T of e)g(4,242021,T*2,3,7,[2,.4,2],{ry:T>0?0:-t})});for(let g of e)h(5,4537937,0,2.6,4*g,[2,.4,2]);h(6,6392867,0,3.4,0,[12,.4,2],c),u(n,g=>{g(6,6020073,0,3.4,7.5,[4,.4,1]),g(6,6416696,2.45,3.4,6.2,[3.25,.4,1],{ry:t/4})}),u(n,g=>{g(7,6458679,0,4.8,7.5,[4,2.4,1]),g(7,302021,0,6.2,7,[4,.4,2]),g(7,6072668,0,6.6,7.5,[4,.4,1])});for(let g of e)h(8,4143832,0,4.8,g*1.5,[2,2.4,1]),h(8,6106280,0,4.8,g*4,[2,2.4,2]);h(9,6004996,0,6.2,0,[12,.4,2],c),u([0,2*t],g=>{for(let T of e)g(10,6337079,T*2.5,3.83,6.5,[1,.46,1]),g(10,4651524,T*2.5,4.05,5.5,[1,.9,1],c),g(10,6232135,T*2.5,5.06,6.5,[1,2,1]),g(10,371021,T*2.5,5,7.2,[4,.4,1],r)}),u(s,g=>{g(11,371028,0,2.6,8.18-1,[4,.4,1]),g(11,302221,0,3,8.18-.5,[2,.4,2]),g(12,6020074,0,2.6,8.18,[6,.4,1]);for(let E of e)g(13,6173961,2*E,3,8.18-.5,[2,.4,2],{ry:E<0?-t:0});g(14,4622062,0,3.4,8.18-1,[2,.4,1]);for(let E of e)g(14,6209691,E*2.5,3.4,8.18,[1,.4,1]);g(15,6458679,0,4.4,8.18,[4,2.4,1]);for(let E of e)g(16,407021,E*2.5,4.2,8.18,[1,1.2,1]),g(16,614121,E*2.5,5,8.18,[1,.4,1]),g(16,6209691,E*2.5,5.4,8.18,[1,.4,1]);g(17,302221,0,5.8,8.18-.5,[2,.4,2]);for(let E of e)g(17,6173961,E*2,5.8,8.18-.5,[2,.4,2],{ry:E<0?-t:0});for(let E of e)g(18,6219088,E*2.54,4.3,8.18+.81,[1.6,.6,1.5],{rx:t,rz:E===1?0:2*t});g(18,6365966,0,6.2,8.18,[6,.4,1])}),u([t,-t],g=>{for(let T of e)g(20,4183133,T*2.5,3.8,6.5,[1,.4,1]),g(20,6232135,T*2.5,5,6.5,[1,2,1]),g(20,371021,T*2.5,5,7.2,[4,.4,1],r)});for(let g of e)h(21,302221,2*g,6.2,-5,[2,.4,2]),h(21,302323,2*g,6.2,5.5,[2,.4,1]),h(21,6020074,5.5*g,6.2,0,[6,.4,1],c);h(22,4211385,0,7,0,[4,1.2,2]);for(let g of e)h(22,4211421,0,7,g*2.5,[3,1.2,2],{ry:g*t});h(23,4517986,0,7.8,0,[4,.4,4]),u([0,t,-t],g=>g(23,6027627,0,6.6,6,[8,.4,2])),h(24,4515351,0,8.2,0,[4,.4,4]),h(24,6027627,0,8.6,2,[8,.4,2],c),h(25,6314091,0,9.4,-1,[2,1.2,2]);for(let g of e)h(25,6350399,g*.5,9,2.5,[5,.4,1],c);for(let g of e)h(26,6287530,g*1.5,8.8,.5,[1,.8,1],{ry:g>0?2*t:0});h(27,6092588,0,9,5.5,[2,.4,1]),h(27,6207933,0,9.4,4.5,[2,.4,1]);for(let g of e)h(27,6211966,g*.5,9.4,2.5,[3,.4,1],c);h(28,4114322,0,10.6,-1,[2,1.2,2],c),h(28,6429472,0,10.4,2.5,[3,1.6,2],{ry:-t});for(let g of e)h(29,6211966,g*.5,11.4,2.5,[3,.4,1],c);h(30,302201,0,11.8,2,[2,.4,2]);for(let g of[11.4,11.8])h(30,4107761,0,g,-1.5,[2,.4,1]);h(31,6031821,0,13.2,0,[.58,3.2,.58]),h(31,6338428,0,11.7,0,[1.8,.6,.8],c),h(31,6314487,0,11.35,.48,[.7,.55,.7]),h(31,6132408,0,12.2,0,[4,.4,2],c),h(31,6102138,0,12.6,0,[2,.4,2]),h(32,6516511,0,10.4,5.7,[2,2.4,.2]),h(32,6516510,2.5,10.4,2,[2,2.4,.2],{ry:t});function f(g,T,E=!1){g(T,E?6526568:6438775,0,10.4,6.5,[E?4.3:4,7.2,1]),g(T,6516508,0,10.4,6.5+.35,[3.55,6.65,.12])}function d(g,T,E=!1){if(!E)for(let C of e)g(T,4183133,C*1.5,14.2,6.5,[1,.4,1]);g(T,6168619,0,14.2,6.56,[E?4:2,.4,1.12]);for(let C of e)g(T,6347308,C,13.98,7.35,[2,.4,1],{rx:t,rz:C<0?2*t:0});if(E){for(let C of e)g(75,302421,C*1.5,14.6,6.5,[1,.4,1]);g(76,4585493,0,13.98,7.75,[2,.4,1],a)}g(E?76:T,6207933,0,13.98,E?8.12:7.75,[2,.4,1],a)}function x(g,T,E,C=!1){let L=E*2.5;g(T,6092035,L,7.4,6.5,[1,1.2,1]);for(let v of[9,11])g(T+(C&&v>10?1:0),6232135,L,v,6.5,[1,2,1]);C&&(g(T+1,6069887,L,12.2,6.5,[1,.4,1]),g(T+2,6069887,L,12.6,6.5,[1,.4,1]));let y=T+(C?3:0);g(y,371021,L,9,7.2,[4,.4,1],r),g(y,6365716,L,11.5,7.8,[3,.8,1],o),C?g(T+4,6328107,L,13,6.5,[1,.4,1],{ry:E*t}):T===35?g(T,4255413,L,12.6,6.5,[1,1.2,1]):g(T,6097498,L,12.6,6,[2,1.2,1],{ry:-t}),g(T+(C?4:0),4558886,L,13.8,6.5,[1,1.2,1]),g(T+(C?5:0),6209691,L,13.8,7.2,[1,.4,1],a),g(T+(C?5:0),6209691,L,10.5,8.4,[1,.4,1],a),C&&g(T+5,6311437,L+E*.6,13,6.5,[.8,.2,.8],{rz:E*t})}function _(g,T,E,C){f(g,T,!0),h(T,6278445,5*E,14.2,5*C,[4,.4,4],{ry:C>0?E>0?0:-t:E>0?t:2*t}),g(T,6164071,0,6.6,6.91,[2,.4,2])}f(h,34),d(h,34);for(let g of e)x(h,35,g);for(let g of e)_(l(g*t/2),36,g,1);h(37,416221,0,14.6,6.5,[8,.4,1]);for(let g of e)x(l(g*t),38,-g);u([t,-t],g=>{f(g,39),d(g,39)});let m=l(Math.PI);m(40,4502089,0,6.6,5.5,[4,.4,1]);for(let g of e)m(40,6092588,g,6.6,6.5,[2,.4,1]),m(40,6164071,g*3,6.6,6,[2,.4,2],{ry:g>0?t:0});m(41,6365966,0,7,5.5,[6,.4,1]);for(let g of e)x(l(g*t),42,g);for(let g of e)_(l(g*3*t/2),43,g,-1);x(m,44,-1,!0),x(m,51,1,!0),u([t,-t],g=>g(58,416221,0,14.6,6.5,[8,.4,1]));for(let g of e)m(58,6092565,g,14.6,5.5,[2,.4,1]);u(n,g=>g(58,6384910,5,14.6,5,[2,.4,2])),h(59,4211640,0,14.2,0,[4,1.2,4]);for(let g of e)for(let T of e)h(59,6279875,g,14.2,T*2,[2,.6,.6],c);h(59,389521,0,14.2,-2.5,[12,1.2,1]),h(59,389523,0,14.2,2.5,[12,1.2,1]);for(let g of e)h(59,6365966,g*1.5,15,0,[6,.4,1],c),h(59,6003033,0,15,g*2,[2,.4,2]);h(59,6001806,0,14.15,3.15,[2,1.6,.3]),h(59,6207933,0,14,3.5,[2,.4,1],a);for(let g of e)h(60,6335578,3*g,15,0,[6,.4,2],c);for(let g of e)for(let T of e)h(60,4490599,4.5*g,15,3*T,[2,.4,1],c),h(60,4490599,3.5*g,15,4*T,[2,.4,1],c),h(60,4490599,2.5*g,15,4*T,[2,.4,1],c);u(n,g=>g(60,6388241,5,15,5,[2,.4,2]));function p(g,T){for(let E of e)g(T,6172437,E*3.25,13.35,T===78?8.34:7.94,[3.8,1.4,.4],{ry:E===1?0:Math.PI})}u([0,t,-t],g=>p(g,61));for(let g of e)h(62,6435928,g*1.5,1.8,0,[3,1.2,2],{ry:g>0?2*t:0,rx:2*t});h(63,6252373,0,.86,0,[2,.68,2],{rx:2*t}),h(63,4516843,0,.26,0,[2,.52,2],{rx:2*t}),u(n,g=>{for(let T of e){let E=2.5*T;g(64,6037995,E,5,7.6,[10,.4,1],r),g(64,371021,E,2,8,[4,.4,1],r),g(65,371021,E,2,8.4,[4,.4,1],r),g(66,243121,E,8,8,[4,.4,1],r),g(66,6184782,E,4.5,8.4,[1,1.2,1],o),g(66,6278441,E,5.5,8.2,[1,.8,1],o);for(let C of[.5,2.5])g(67,4541376,E,C,9.2,[1,1.2,1],r);g(67,6030266,E,1.5,9.2,[1,1.2,1],r),g(68,302321,E,2,10,[2,.4,1],r),g(68,6184782,E,3.5,9.4,[1,1.6,1],o),g(69,6209691,E,.5,10,[1,.4,1],r),g(69,6365716,E,1.5,10.6,[3,.8,1],o);for(let C of e)g(70,6219088,E+C*.8,1.18,9.2,[1.6,.6,1.5],{rz:-t,ry:C<0?Math.PI:0})}}),h(72,6219819,0,15.4,-2,[2,.4,2]),f(m,73),d(m,74,!0);for(let g of e)m(77,6105976,g,15,6,[2,.4,2]);p(m,78);for(let g of[15.8,18,20.2])h(80,4109810,0,g,0,[.4,2,.4]);for(let g of[17,19])h(80,4513174,0,g,0,[.76,2,.76]);for(let g of[14.6,21.4])h(80,6286381,0,g,0,[.76,2.8,.76]);let b=(g,T)=>{h(g,300321,0,T+.6,2,[2,1.2,2]),h(g,302226,0,T+1.4,2,[2,.4,2])},S=(g,T)=>{h(g,302321,0,T+.2,1.5,[2,.4,1]),h(g,6001806,0,T+.2,2.5,[2,.4,1])};b(81,15.6),S(82,15.2),S(83,17.2),b(84,17.6),S(85,19.2),b(86,19.6),S(87,21.2),b(88,21.6),h(89,302321,0,23.4,1.5,[2,.4,1]),h(89,6335578,0,19.6,3.2,[6,.4,2],{...r,shape:"banner"}),h(90,302226,0,23.8,2,[2,.4,2]);for(let g of e)h(90,6209691,g*.5,23.1,3.2,[1,.4,1],a);h(92,6132408,0,24.2,1,[4,.4,2],c),h(92,6102138,0,24.6,0,[2,.4,2]),h(92,6207933,0,24.6,1.5,[2,.4,1]),h(92,6236571,0,24.6,2.5,[2,.4,1]),h(94,6219819,0,23.4,2.5,[2,.4,1]);for(let g of e)h(94,6209691,g*.5,16.1,3.2,[1,.4,1],a);for(let g of[25.4,26.6])h(95,614321,0,g,0,[2,1.2,2]);h(96,6107194,0,27.8,0,[2,1.2,2]),h(97,6195325,0,28.6,0,[2,.4,2]),h(97,4585146,0,29,0,[2,.4,2]),h(98,370626,0,25.5,0,[.45,6,.45])}var Vr=new I;function pn(i,t,e,n,s,r){let o=2*Math.PI*s/4,a=Math.max(r-2*s,0),c=Math.PI/4;Vr.copy(t),Vr[n]=0,Vr.normalize();let l=.5*o/(o+a),h=1-Vr.angleTo(i)/c;return Math.sign(Vr[e])===1?h*l:a/(o+a)+l+l*(1-h)}var zs=class i extends hn{constructor(t=1,e=1,n=1,s=2,r=.1){let o=s*2+1;if(r=Math.min(t/2,e/2,n/2,r),super(1,1,1,o,o,o),this.type="RoundedBoxGeometry",this.parameters={width:t,height:e,depth:n,segments:s,radius:r},o===1)return;let a=this.toNonIndexed();this.index=null,this.attributes.position=a.attributes.position,this.attributes.normal=a.attributes.normal,this.attributes.uv=a.attributes.uv;let c=new I,l=new I,h=new I(t,e,n).divideScalar(2).subScalar(r),u=this.attributes.position.array,f=this.attributes.normal.array,d=this.attributes.uv.array,x=u.length/6,_=new I,m=.5/o;for(let p=0,b=0;p<u.length;p+=3,b+=2)switch(c.fromArray(u,p),l.copy(c),l.x-=Math.sign(l.x)*m,l.y-=Math.sign(l.y)*m,l.z-=Math.sign(l.z)*m,l.normalize(),u[p+0]=h.x*Math.sign(c.x)+l.x*r,u[p+1]=h.y*Math.sign(c.y)+l.y*r,u[p+2]=h.z*Math.sign(c.z)+l.z*r,f[p+0]=l.x,f[p+1]=l.y,f[p+2]=l.z,Math.floor(p/x)){case 0:_.set(1,0,0),d[b+0]=pn(_,l,"z","y",r,n),d[b+1]=1-pn(_,l,"y","z",r,e);break;case 1:_.set(-1,0,0),d[b+0]=1-pn(_,l,"z","y",r,n),d[b+1]=1-pn(_,l,"y","z",r,e);break;case 2:_.set(0,1,0),d[b+0]=1-pn(_,l,"x","z",r,t),d[b+1]=pn(_,l,"z","x",r,n);break;case 3:_.set(0,-1,0),d[b+0]=1-pn(_,l,"x","z",r,t),d[b+1]=1-pn(_,l,"z","x",r,n);break;case 4:_.set(0,0,1),d[b+0]=1-pn(_,l,"x","y",r,t),d[b+1]=1-pn(_,l,"y","x",r,e);break;case 5:_.set(0,0,-1),d[b+0]=pn(_,l,"x","y",r,t),d[b+1]=1-pn(_,l,"y","x",r,e);break}}static fromJSON(t){return new i(t.width,t.height,t.depth,t.segments,t.radius)}};var v3=[[4541496,6529812,6153335,6516506],[6486104,6529721,6312495,6299658],[4162916,6452834,6465547,4653226],[6262262,6529721,4651443,6409763],[6121893,6448303,6328341,6420572]],Je=Math.PI,Vs=Math.cos,zn=Math.sin,Ge=[-1,1],M3=new I(0,1,0),Hc=16764679,On=1513504,Fe=2168613,Si=16775660,kn=14032422,Wr=39316,Ye=16104262,Xr=11232049,Hr=10868526,zc=6987556,S3=14019702,Gc=12178159,ks=4347508,b3=15155586,Wc=11696205,kc=new Map;function wn(i,t,e,n=0,s=0,r=0){kc.has(e)||kc.set(e,new ze({color:e,roughness:e===On?.27:.36,metalness:e===Ye?.3:.02}));let o=new Qt(t,kc.get(e));return o.position.set(n,s,r),i.add(o),o}function Gr(i,t,e,n,s,r,o,a,c=0){return wn(i,c?new zs(r,o,a,1,c):new hn(r,o,a),t,e,n,s)}function Ze(i,t,e,n,s,r,o,a,c=12){let l=wn(i,new ki(1,c,Math.ceil(c*.65)),t,e,n,s);return l.scale.set(r,o,a),l}function s0(i,t,e,n,s,r,o,a=18){return wn(i,new Ln(r,r,o,a),t,e,n,s)}function qr(i,t,e,n,s,r=s){let o=new I(...e),a=new I(...n),c=new I().lerpVectors(o,a,.5);wn(i,new Ln(r,s,o.distanceTo(a),12),t,c.x,c.y,c.z).quaternion.setFromUnitVectors(M3,a.sub(o).normalize())}function r0(i,t,e,n=28,s=0,r=Je*2){return wn(i,new zi(e.map(([o,a])=>new it(o,a)),n,s,r),t)}function ni(i,t,e,n,s=!1){let r=new fi(e.map(c=>new I(...c))),o=(e.length-1)*3,a=new Vi(r,o,n,6,!1);if(s){let c=a.attributes.position;for(let l=0;l<=o;l++){let h=l/o,u=r.getPointAt(h),f=.032+.97*zn(Je*h)**.39;for(let d=l*7;d<l*7+7;d++){let x=new I().fromBufferAttribute(c,d).lerp(u,1-f);c.setXYZ(d,x.x,x.y,x.z)}}a.computeVertexNormals()}return wn(i,a,t)}function Bn(i,t,e,n=.504){let s=new Dn(e.map(r=>new it(...r)));return wn(i,new Er(s),t,0,0,n)}function Ce(i,t,e,n,s,r,o=r){let a=wn(i,new Qn(1,14),t,e,n,s);return a.scale.set(r,o,1),a}function Pe(i,t,e,n,s,r=.51){let o=n[0]-e[0],a=n[1]-e[1],c=s*.5/Math.hypot(o,a);Bn(i,t,[[e[0]-a*c,e[1]+o*c],[n[0]-a*c,n[1]+o*c],[n[0]+a*c,n[1]-o*c],[e[0]+a*c,e[1]-o*c]],r)}function T3(i,t){let e=new Me,n=[8591670,Wc,1584727,Wc,8490655][i],s=t>1.2;Gr(e,n,0,t-.125,0,1.974,.25,.976,.04);for(let r of Ge){let o=r*.503;s0(e,n,o,t+.224,0,.302,.455,8),s?(s0(e,n,o,1.16,0,.488,.94,24).rotation.z=Je/2,Gr(e,n,o,.747,-.086,.94,.996,.8,.04)):Gr(e,n,o,.581,-.085,.953,.587,.8,.03),Gr(e,n,o,.191,.088,.949,.382,1.154,.04);let a=new Gt(n).multiplyScalar(.32).getHex();for(let c of s?[.31,1.16]:[.36])s0(e,a,o,c,-.49,.245,.008,18).rotation.x=Je/2,wn(e,new di(.25,.021,5,18),n,o,c,-.49)}return e}function w3(i,t){if(t){Bn(i,Xr,[[-.73,1.46],[.64,1.46],[.34,1.16],[-.36,1.16]]),Pe(i,Wr,[-.35,1.36],[.28,1.36],.09,.515);for(let e of Ge){Bn(i,Ye,[[.24,1.39],[.6,1.45],[.74,1.23],[.54,.9],[.4,.8],[.45,1.04]].map(([n,s])=>[e*n,s]),.51);for(let n=0;n<3;n++)Ce(i,kn,e*(.56-n*.035),1.26-n*.105,.517,.048);Bn(i,Fe,[[.35,.58],[.83,.58],[.78,.21],[.56,.14],[.36,.22]].map(([n,s])=>[e*n,s]),.506),Bn(i,Wr,[[.38,.55],[.797,.55],[.75,.24],[.56,.17],[.39,.25]].map(([n,s])=>[e*n,s]),.512),Ce(i,Ye,e*.58,.51,.517,.065)}Pe(i,Fe,[0,.04],[0,1.35],.052);for(let e of[.27,.69,1.11]){Pe(i,Ye,[-.154,e],[.154,e],.05,.518);for(let n of Ge)Ce(i,Ye,n*.144,e,.52,.06)}}else{Bn(i,Wc,[[-.885,.05],[.885,.05],[.78,.43],[-.78,.43]]),Pe(i,Ye,[-.79,.44],[.79,.44],.064);for(let e of Ge){Bn(i,Si,[[0,1.26],[.5,1.47],[.71,1.26],[.5,1.26],[.35,1.16]].map(([n,s])=>[e*n,s]),.506),Pe(i,Fe,[e*.025,1.4],[e*.19,.48],.098,.509),Pe(i,Ye,[e*.025,1.4],[e*.19,.48],.049,.514);for(let n=0;n<7;n++){let s=n*Je*2/7,r=e*(.48+.145*Vs(s)),o=.813+.152*zn(s);Ce(i,Fe,r,o,.51,.118),Ce(i,Ye,r,o,.515,.087),Ce(i,Xr,r,o,.519,.05)}Ce(i,kn,.48*e,.813,.522,.09),Ce(i,Ye,.48*e,.813,.525,.048),Pe(i,Ye,[0,1.23],[e*.14,1.37],.043,.526)}Ce(i,Xr,0,1.24,.524,.095),Ce(i,Ye,0,1.24,.527,.061)}}function E3(i,t){if(t){Bn(i,Si,[[-.235,.03],[.235,.03],[.182,1.28],[0,1.18],[-.182,1.28]]);for(let e of[.4,.26,.123,.046])Ce(i,e===.4||e===.123?b3:Fe,0,.727,.524-.03*e,e,.875*e);Ce(i,Si,0,.727,.528,.042);for(let e of Ge){Bn(i,Gc,[[.25,.023],[.64,.027],[.54,1.23],[.17,1.37]].map(([n,s])=>[n*e,s]),.529),Pe(i,ks,[.18*e,1.37],[.25*e,.03],.031,.533),Pe(i,ks,[.18*e,1.37],[.62*e,1.08],.032,.534),Pe(i,ks,[.42*e,.92],[.72*e,.92],.03,.534);for(let n=0;n<4;n++)Ce(i,ks,e*(.302+.012*n),1.04-.269*n,.537,.045),Ce(i,Si,e*(.302+.012*n),1.04-.269*n,.54,.024)}}else{Bn(i,ks,[[-.414,.04],[.414,.04],[.39,1.39],[-.39,1.39]]);for(let e of Ge)Pe(i,Ye,[e*.43,1.34],[e*.53,.04],.228,.513),Pe(i,Fe,[e*.29,1.34],[e*.395,.03],.038,.516),Pe(i,kn,[0,.704],[e*.309,.918],.135,.519),Pe(i,Gc,[0,.534],[e*.273,.733],.062,.518),Ce(i,kn,e*.275,1.257,.523,.185,.109),Ce(i,Fe,e*.275,1.257,.526,.068);Pe(i,kn,[-.838,.14],[.838,.14],.197,.511),Pe(i,Fe,[-.14,.14],[.14,.14],.211,.514)}}var cu=i=>i>0?[1.43,.75,1.35]:[-1.43,.04,.6];function A3(i,t,e){let n=e>0,s=[1.093*e,1.117,0],r=n?[1.346,.738,.518]:[-1.346,.575,-.03],o=n?[1.426,.75,.978]:[-1.423,.213,.336],[a,c,l]=cu(e);Ze(i,t,...s,.319,.341,.329),qr(i,t,s,r,.314,.3),Ze(i,t,...r,.301,.301,.301),qr(i,t,r,o,.297,.282),qr(i,Hc,o,n?[a,c,l-.248]:[a,c+.25,l-.087],.149);let h=new Dn,u=.694;h.absarc(0,0,.329,u,2*Je-u,!1),h.absarc(0,0,.207,2*Je-u,u,!0),h.closePath();let f=new Bi(h,{depth:.281,bevelEnabled:!0,bevelThickness:.017,bevelSize:.014,bevelSegments:1,curveSegments:11});f.translate(0,0,-.1405).rotateZ(.5*Je*(n?1:-1)),n&&f.rotateX(.5*Je),wn(i,f,Hc,a,c,l)}function C3(i){let t=new Me,e=[kn,Wr,Gc,Wr,Si][i],n=Gr(t,e,0,.75,0,1.976,1.5,.99,.063).geometry,s=n.attributes.position;for(let a=0;a<s.count;a++)s.setX(a,s.getX(a)*(1-.151*(s.getY(a)+.75)));n.computeVertexNormals(),s0(t,e,0,1.721,0,.302,.448);for(let a of Ge)A3(t,i===4?On:e,a);i===2||i===4?E3(t,i===2):w3(t,i===0);let r=new Me;r.rotation.y=Je,t.add(r);let o=i===4?kn:i===2?ks:Ye;Pe(r,o,[-.81,.26],[.81,.26],i===4?.17:.065);for(let a of Ge)Pe(r,o,[a*.61,1.26],[a*.72,.23],.034);if(e===Wr||e===kn){for(let a=0;a<8;a++)Ce(r,Ye,.168*zn(a*Je/4),.918+.168*Vs(a*Je/4),.506,.078);Ce(r,Xr,0,.918,.513,.117)}return t}var Ie=(i,t,e=.631)=>[zn(i/.625)*e,t,Vs(i/.625)*e];function Vc(i,t,e,n,s,r=s,o=.633){Ce(i,t,...Ie(e,n,o),s,r).rotation.y=e/.625}function i0(i,t,e,n,s,r){let o=[],a=[],c=[];for(let h=0;h<=16;h++){let u=h/8-1;o.push(...Ie(e*u,s(u*u),r),...Ie(e*u,n(u*u),r)),c.push(h/16,0,h/16,1);let f=2*h;h&&a.push(f-2,f,f-1,f-1,f,f+1)}let l=new _e;l.setAttribute("position",new Zt(o,3)),l.setAttribute("uv",new Zt(c,2)),l.setIndex(a),l.computeVertexNormals(),wn(i,l,t)}function R3(i){let t=new Me;r0(t,Hc,[[0,-.745],[.423,-.745],[.447,-.721],[.447,-.637],[.531,-.621],[.589,-.584],[.619,-.519],[.625,-.47],[.625,.47],[.609,.529],[.565,.58],[.498,.606],[.306,.606],[.306,.774],[.285,.794],[.207,.794],[.207,.654],[0,.654]],36);let e=i===2,n=i===1||i===4;for(let o of Ge){let a=.274*o;if(e&&o<0?ni(t,Fe,[Ie(-.358,.018),Ie(-.282,.064),Ie(-.199,.018)],.024):(Vc(t,Fe,a,.044,.086,.095),Vc(t,Si,a-.023,.079,.033,.032,.642)),e){let c=[];for(let l=0;l<=12;l++){let h=l*Je/6;c.push(Ie(a+.215*Vs(h),.056+.163*zn(h),.651))}ni(t,Fe,c,.02),ni(t,Fe,[Ie(.09*o,.174,.648),Ie(.46*o,.215,.648),Ie(.88*o,.194,.648)],.031)}if(i===1||i===3)for(let c=0;c<2;c++)ni(t,Fe,[Ie(a+o*.046,.094),Ie(a+o*(.109+.024*c),.157-.034*c)],.013);if(ni(t,Fe,[Ie(a-o*.134,.235),Ie(a,.289),Ie(a+o*.125,.261)],.033,!0),i===4)for(let[c,l]of[[.41,-.099],[.5,-.06],[.53,-.134]])Vc(t,Xr,o*c,l,.022)}e&&ni(t,Fe,[Ie(-.08,.09,.656),Ie(0,.128,.656),Ie(.08,.09,.656)],.024);let s=n?.299:e?.257:.318;i===3&&i0(t,10298678,.353,o=>-.152+.067*o,o=>-.399+.302*o,.633),i0(t,Fe,s,o=>-.177+.083*o,o=>-.365+.257*o,.638);let r=e||i===4;return i0(t,Si,s*.82,o=>-.21+.056*o,o=>(r?-.256:-.322)+(r?.093:.16)*o,.645),r&&i0(t,kn,s*.48,o=>-.287-.01*o,o=>-.339+.041*o,.646),t}function I3(){let i=new Me,t=.873;r0(i,Hr,[[.646,.629],[.646,-.692],[.68,-.716],[.763,-.716],[.811,-.676],[.818,.615],[.766,.725],[.646,.629]],32,t,2*Je-2*t);for(let e of Ge){let n=[.575*e,.516];qr(i,Hr,[n[0],-.616,n[1]],[n[0],.523,n[1]],.099)}r0(i,Hr,[[.481,-.725],[.772,-.725],[.846,-.668],[.885,-.56],[.861,-.459],[.76,-.429],[.63,-.437]],26,-1.09,2.18);for(let e of[-.67,.346,.49])r0(i,S3,[[.689,e],[.852,e],[.887,e+.044],[.877,e+.121],[.716,e+.136]],16,-.58,1.16);Ze(i,Hr,0,.827,.043,.89,.694,.855,24),Ze(i,Hr,0,.732,.595,.739,.444,.632,22);for(let e of Ge)Ze(i,zc,e*.526,.939,.743,.167,.177,.151),Ze(i,Fe,e*.536,.949,.769,.132,.149,.146),Ze(i,Si,e*.505,1.016,.892,.047,.045,.031),Ze(i,zc,e*.145,.83,1.205,.037,.03,.019,8),ni(i,zc,[[e*.812,.691,.363],[e*.686,.659,.664],[e*.449,.57,1.047],[0,.532,1.181]],.018),ni(i,kn,[[0,.552,1.158],[0,.521,1.265],[e*.055,.462,1.309]],.026);return i}function P3(i){let t=new Me,e=(n,s)=>ni(t,On,n,s,!0);Ze(t,On,0,.503,-.052,.757,.493,.767,22),Ze(t,On,0,.195,-.412,.716,.611,.418,18);for(let n of Ge)Ze(t,On,n*.62,.275,-.093,.153,.407,.484),e([[n*.47,.815,-.101],[n*.683,.51,.167],[n*.646,.21,.281],[n*.655,.04,.234]],.112);if(i===1){for(let n of Ge){qr(t,On,[n*.403,.778,-.262],[n*.643,1.139,-.344],.173,.229),Ze(t,On,n*.612,1.069,-.331,.254,.286,.265);for(let s=-1;s<=1;s++){let r=.602*n+.105*s;e([[r,.914,-.213],[r,1.109,-.089],[r,1.336,-.29],[r,1.217,-.53]],.077)}e([[n*.508,.704,.275],[n*.659,.356,.352],[n*.758,.038,.393],[n*.899,.011,.427]],.119),e([[n*.587,.48,-.32],[n*.578,-.022,-.489],[n*.756,-.193,-.438]],.151)}for(let n=-3;n<=3;n++){let s=n*.156;e([[s*.52,.938,.064],[s,.732,.467],[s,.489,.647-.47*s*s],[s-.072,.266+.038*(n%2),.625-.45*s*s]],.152)}}else if(i===3){Ze(t,On,0,.967,-.372,.362,.349,.332,18),Ze(t,On,0,-.338,-.699,.706,.736,.26,18);for(let n=-3;n<=3;n++){let s=n*.18;e([[s*.63,.768,-.412],[s,.19,-.761],[s*1.03,-.387,-.842],[s*.904,-1.078,-.707]],.17)}for(let n of Ge){for(let s=0;s<3;s++)e([[.052*n,.877+s*.047,.24-s*.153],[n*.499,.61+s*.091,.454-s*.193],[n*.652,.363+s*.051,.256-s*.156],[n*.64,-.274,-.434-s*.065]],.153);e([[0,.693,.51],[n*.175,.566,.663],[n*.48,.329,.511],[n*.595,.117,.404]],.135)}}else if(i===2)for(let n=0;n<5;n++)e([[-.692,.165+.067*n,.202-n*.093],[-.445,.366+.114*n,.525-n*.104],[.149,.471+.107*n,.622-n*.104],[.583,.539+.059*n,.361-n*.112],[.67,.276,-.212-n*.064]],.132);else{for(let n of Ge)for(let s=0;s<5;s++){let r=.502-s*.208;e([[-.076,.713+.17*zn(s*.75),r],[n*.347,.67+.142*zn(s*.9),r+.096],[n*.613,.428+.09*zn(s*.78),r+.04],[n*.653,.138+.012*s,r-.046]],.174)}e([[-.13,.714,.389],[.04,.617,.623],[.334,.434,.614],[.436,.286,.571]],.143)}return t}function lu(i,t,e,n,s,r=0){let o=t===1||t===4?1.1:1.9,a=(h,u,f)=>[e+h*Vs(r)+f*zn(r),n+u,s+f*Vs(r)-h*zn(r)],c=[T3(t,o),C3(t),R3(t),t===0?I3():P3(t)],l=[0,o,o+2.245,o+2.245];return c.forEach((h,u)=>{let f=new cn().setFromObject(h,!0),d=f.getCenter(new I),x=f.getSize(new I).toArray();for(let _ of h.children)_.position.sub(d);h.updateMatrixWorld(!0),i(v3[t][u],...a(d.x,l[u]+d.y,d.z),{ry:r,custom:h,size:x})}),h=>{let[u,f,d]=cu(h);return a(u,o+f,d)}}var te=Math.PI/2,bi=[-1,1];function hu(i){let t=0,e=(a,c,l,h,u)=>i(a,c,l,h,{...u,wing:t}),n=(a,c,l,h,u,f,d,x,_=0,m=0,p=0)=>e(a,c,l,h,{size:[u,f,d],shape:x,ry:_,rx:m,rz:p});n(6106692,0,15.8,-5,6,.4,6),n(6192205,0,16.2,-7.5,8,.4,1),n(6192205,0,15.4,-7.5,8,.4,1),n(6307616,0,16.2,-6,4,.4,2,"pave");for(let a of bi){n(6526570,a*5,15.8,-5,4,.4,4,"triangle",a===1?te:Math.PI),n(4502089,a*5,15.8,-2.5,4,.4,1),n(302001,a*3,15.4,-3,4,.4,2),n(6028736,a*2,15.4,-1.5,2,.4,1),n(6003033,a*6,15.4,-3,2,.4,2),n(6307616,a*3.5,16.2,-4,4,.4,2,"pave");for(let c=0;c<4;c++)n(6055172,a*[2.5,5.5,4.5,1.5][c],16.2,[-5.5,-3.5,-5.5,-2.5][c],1,.4,1,"tile");for(let c=0;c<3;c++)n(6134378,a*[.5,.5,2.5][c],16.2,[-4,-2,-6.5][c],c===2?2:1,.4,c===2?1:2,"pave"),n(4183133,a*(4.5+c*.75),16.2,-6.5+c,1,.4,1,"round");n(6444576,a*5.5,16.2,-6.5,2,.4,2,"corner",a===1?0:te)}for(let a of bi){t=a,n(6037887,a*5.5,15.8,.5,5,.4,6),n(4502089,a*2.5,15.8,.5,1,.4,4),n(6526570,a*5.5,15.8,5.5,4,.4,4,"triangle",a===1?0:-te),n(a===1?6442566:4667595,a*(a===1?1:2.75),15.8,5.5,a===1?5:1.5,.4,4,"plate",0),n(6416696,a*7.5,16.2,-1.5,1,.4,4,"hinge"),n(6020073,a*7.5,16.2,2.5,1,.4,4),n(6444576,a*6.5,16.2,5.5,2,.4,2,"corner",a===1?-te:Math.PI),n(6307616,a*6,16.2,0,2,.4,4,"pave"),n(6307616,a*4,16.2,4,4,.4,2,"pave");for(let c=0;c<3;c++)n(4183133,a*(6.55-c),16.2,4+c,1,.4,1,"round");for(let c=0;c<5;c++)n(6055172,a*[4.5,2.5,5.5,4.5,3.5,2.5,1.5][c],16.2,[-1.5,1.5,2.5,5.5,2.5,5.5,4.5][c],1,.4,1,"tile");for(let c=0;c<5;c++)n(6134378,a*[3.5,4.5,2.5,3.5,3.5][c],16.2,[-1,0,-.5,1,6][c],1,.4,2,"pave");n(6003033,a*7,15.4,-1.5,2,.4,2),n(6020073,a*7.5,15.4,1.5,1,.4,4),n(6028736,a*7.5,15.4,4.5,1,.4,2);for(let c=0;c<2;c++)n(4278422,a*4,15.4,c*2-1,2,.4,2,"disk");a===1?(n(6073040,.5,16.2,6.5,1,.4,1),n(6020073,1,16.2,7.5,6,.4,1),n(6020073,1,15.4,7.5,6,.4,1)):(n(6066097,-4.5,16.2,2,1,.4,2,"jumper"),n(6028736,-3,16.2,7.5,2,.4,1),n(6028736,-3,15.4,7.5,2,.4,1),n(6065504,-2.5,16.2,6.5,1,.4,1,"tile"))}for(let a=0;a<8;a++){t=a===0||a===1||a===2?1:a>=6?-1:0;let c=a*te/2,l=(h,u,f,d,x,_,m,p,b=0,S=0,g=0)=>n(h,Math.cos(c)*u+Math.sin(c)*d,f,Math.cos(c)*d-Math.sin(c)*u,x,_,m,p,c+b,S,g);if(l(a%2?6526568:6438775,0,20,a%2?7.36:7.5,a%2?4.56:4,7.2,1,"window"),l(6516508,0,20,a%2?7.65:7.78,a%2?4.08:3.47,6.72,.12,"pane"),!(a%2)){for(let h of bi){a===0&&(t=h);let u=h*2.5;l(300521,u,17,7.5,1,1.2,1);for(let f=0;f<3;f++)l(6187620,u,18.6+2*f,7.5,1,2,1,"side");l(4539062,u,20.6,8.2,6,.4,1,"plate",te,0,te),l(6278441,u,23.1,8.75,1,.75,1,"cap",te,0,te),l(6029946,u,18.38,8.67,2,.83,1,"slope",te,0,te),a===0?(l(306921,u,21.6,8.62,2,.4,1,"tile",te,0,te),l(307021,u,19.22,8.62,1,.4,1,"tile",te,0,te),l(6348058,u,20.06,8.66,1,.5,1,"clip",te,0,te),l(6132730,u,20.06,9.12,2,.55,.9,"handle",te,0,te)):l(243121,u,20.6,8.62,4,.4,1,"tile",te,0,te)}if(a===4){l(6192205,0,23.8,7.5,8,.4,1);for(let h of bi)l(6444576,h*4.9,23.8,6.8,2,.4,2,"corner",h===1?-te:Math.PI),l(6217194,h*4.9,24.2,6.8,2,.4,2,"corner",h===1?-te:Math.PI),l(362321,h*2.5,24.2,7.5,3,.4,1),l(6223427,h*.5,24.2,7.5,1,.4,1,"round"),l(6132566,h*2.5,24.6,7.5,3,.4,1,"tile")}else a===0?(t=1,l(6020074,1,23.8,7.5,6,.4,1),l(4113858,1,24.2,7.5,6,.4,1,"tile"),t=-1,l(6028736,-3,23.8,7.5,2,.4,1),l(306921,-3,24.2,7.5,2,.4,1,"tile")):(l(6416696,-t*2,23.8,7.5,4,.4,1,"hinge"),l(6020073,t*2,23.8,7.5,4,.4,1),l(4113858,-t,24.2,7.5,6,.4,1,"tile"),l(306921,t*3,24.2,7.5,2,.4,1,"tile"),l(6444576,-t*4.8,23.8,6.4,2,.4,2,"corner"),l(6217194,-t*4.8,24.2,6.4,2,.4,2,"corner"))}}t=0;let s=(a,c,l)=>(h,u,f,d,x,_,m,p,b=0,S=0,g=0)=>n(h,a+u*Math.cos(l)+d*Math.sin(l),16.4+f,c+d*Math.cos(l)-u*Math.sin(l),x,_,m,p,l+b,S,g),r=s(0,-5.4,.2);r(6153594,0,1,0,4,1.2,1,"side");for(let a=0;a<4;a++)r(6209691,a-1.5,1,.72,.78,.4,.78,"stud",0,te),r(6338242,a%2*2-1,a<2?.2:1.8,0,2,.4,1,"plate");r(4595889,0,3.8,0,4,3.6,1,"window"),r(6514142,0,3.8,.1,3.55,3.1,.1,"screen");for(let a of bi)r(6092594,a,5.8,0,2,.4,1,"jumper"),r(6089698,a*1.5,6.3,0,2,.8,1,"side"),r(6029946,a*1.5,7,0,2,.65,1,"slope",a===1?Math.PI:0),r(6173961,a*1.5,6,.77,2,.4,2,"cut",0,te);r(4211152,0,6.9,0,3,.4,1),r(6401027,0,6.4,0,1,1.2,1,"side"),r(307021,0,7.28,0,1,.4,1,"tile"),r(6209691,0,6.3,.85,.7,.4,.7,"stud",0,te),t=1,r=s(4.6,1,-1.32);for(let a of bi)r(6212040,a,.2,0,1,.4,2,"rounded"),r(6157554,a*.75,1,.76,.6,.6,1.35,"rod",a*.54),r(6520665,a*1.03,1,1.3,.8,.4,.8,"stud",a*.54,te),r(306821,a*1.2,1.85,1.5,2,.4,2,a===1?"fortune":"blessing",a*.35,te,.785);r(302126,0,.6,0,3,.4,2),r(6251410,0,1,.5,3,.4,1),r(6325717,0,1.4,-.5,1,1.2,1,"side"),r(6348058,1,1,-.5,1,.4,1,"clip"),r(6212040,0,1.4,.45,2,.4,1,"rounded"),r(6214343,-1,3.5,-.25,.27,5.3,.27,"post"),r(6335932,0,2.3,.45,.7,1.45,.7,"statue"),r(6262138,-1,5.75,.94,1,.4,1,"clip"),r(6516514,-1,4.94,.94,1.13,1.25,1.13,"round"),r(6274711,-1,3.7,.94,.72,1.42,.72,"tassel"),r(6321194,1,2,-.35,.52,1.5,.52,"round"),r(6269973,1,3,-.35,2,.4,1,"fork");for(let a=-1;a<=1;a++)r(6209691,1+a*.82,3.65-.42*Math.abs(a),-.35,.8,.4,.8,"stud",0,0,-a*.96),r([6301335,6335932,6301330][a+1],1+a*1.5,4.59-.98*Math.abs(a),-.35,.72,1.6,.72,"statue",0,0,-a*.96);t=-1,r=s(-4.7,1.93,1.28),r(6132768,0,.6,0,3,.4,1),r(302326,0,1,0,1,.4,2),r(6226436,.5,1.5,.92,2,1.6,.4,"bracket"),r(6341553,-1,1.5,.92,1,1.6,.4,"bracket"),r(300526,-1,1.8,.43,1,1.2,1),r(4211044,-1,1.8,-.57,1,1.2,1,"side"),r(6329581,-1,1.8,-1.32,.84,.36,.84,"disk",0,-te),r(241226,-1,2.6,0,1,.4,2,"grille");for(let a of bi)r(6212040,a,.2,0,1,.4,2,"rounded"),r(4211632,a,1,0,1,.4,2),r(6248496,.5,1.8,a*.5,2,1.2,1,"bin"),r(6341968,a*2,1.7,-.62,.66,1.44,.66,"round"),r(6428805,a*2,3.7,-.62,.34,3.5,.34,"round"),r(6341968,a*2,5.55,-.62,.66,1.1,.66,"round"),r(6384234,a*2,6.35,0,1,1.2,1,"side"),r(6055065,a*2,6.95,0,1,.6,2,"slope",te),r(6209691,a*2,6.35,.72,.84,.4,.84,"stud",0,te),r(6157554,a*2,6,-.72,.6,.6,1.4,"rod");r(6311441,0,1.7,1.32,3,.4,2,"food",0,te),r(6384913,0,6.15,0,5,.4,1),r(6311441,0,6.55,0,3,.4,2,"food",0,.47),r(6219655,0,5.81,0,1,.4,2,"rounded"),t=0;let o=[[0,2.6,15.2,2.36,.16],[1,2.28,16.4,5.55,-1.44],[2,-3,16.4,-4.22,.16],[3,-4.95,16.4,-.74,1.72],[4,-3.25,16.4,5.32,1.47]];for(let[a,c,l,h,u]of o){t=[0,1,0,-1,-1][a];let f=lu(e,a,c,l,h,u),d=(x,_,m,p,b,S,g=1,T=0,E=0,C=0)=>{let[L,y,v]=f(g);n(x,L+T*Math.cos(u),y+_,v-T*Math.sin(u),m,p,b,S,u,E,C)};if(a===0&&d(6489198,.7,1.1,2.45,.4,"scissors"),a===1&&d(6430676,.2,2,.4,1,"packet",1,0,te,te),a===2&&(d(6451002,.03,.3,1.54,.3,"round"),d(6168646,.77,.93,.4,.93,"stud"),d(6335910,1.68,.8,1.56,.8,"statue")),a>2&&d(6361361,.42,.4,1.9,.4,"sticks"),a===3){d(6210272,.27,2,.4,1,"rounded",-1);for(let x of bi)d(6508751,.69,1,.64,.87,"dumpling",-1,x*.5)}a===4&&d(6474222,.11,1.75,.58,1.75,"bowl",-1,0,1)}}var de=Math.PI/2;function uu(i){let t=(s,r)=>{let o=Math.cos(s),a=Math.sin(s);r((c,l,h,u,f,d,x,_,m=0,p=0,b=0)=>i(c,l*o+u*a,h+24.8,u*o-l*a,{ry:s+m,rx:p,rz:b,shape:_,size:[f,d,x],roof:!0}))},e=s=>{for(let r=0;r<4;r++)t(de*r,s)},n=s=>{for(let r=0;r<4;r++)for(let o of[-1,1])t(de*r+o*Math.atan2(5,8.5),s)};e(s=>{s(379501,0,.2,5,2,.4,6),s(4178428,-2.5,.2,2.5,3,.4,3,"cut",de),s(4114001,0,.6,5,6,.4,4),s(6323161,1.5,.6,1.5,3,.4,3,"ring3");for(let r of[-2.5,-1.5,1.5,2.5])s(6092590,r,1,4,1,.4,2,"jumper");for(let r of[-2,2])s(6092590,r,1,5.5,2,.4,1,"jumper")}),e(s=>{s(6445320,0,.6,8,10,.4,2);for(let r of[-1,1])s(4502089,3*r,1,8.5,4,.4,1),s(4278275,4*r,.2,8,2,.4,2,"disk",0,Math.PI),s(300421,4*r,1.4,7.5,2,1.2,1);s(6001806,0,1,9.13,2,1.6,.35,"bracket"),s(379501,0,1,5,2,.4,6),s(6218047,0,1,2.5,2,.4,1),s(6218047,0,1.4,2.5,2,.4,1);for(let r of[-1,1])s(6060800,r*2,1.8,5.5,1,1.2,1,"round");s(6334203,2,1.8,2,2,.4,2,"ring2")}),e(s=>{s(6262898,0,1.8,4,2,.72,2.6,"lever",de*.5),s(4211483,0,1.8,4.3,.6,.6,1.6,"rod"),s(6130002,0,1.8,4.5,6,.38,.38,"axle"),s(6130007,3.1,1.8,5.7,3,.38,.38,"axle",-de*.5),s(6336539,3.75,1.8,6.24,1,1.2,1,"tech",-de*.5);for(let r of[-1,1])s(6219794,r*2,1.8,4,2,1.2,1,"tech",de);for(let r of[-.8,0,.8])s(6332148,r,1.8,4.4,.62,.8,.62,"round",0,0,de);s(4558170,3.45,2.6,5.9,2,.4,1,"tile",-de*.5);for(let r of[-1,1])s(6060800,r*1.5,1.6,2.5,1,1.2,1,"round");s(6323161,2.5,2.2,2.5,3,.4,3,"ring3");for(let r of[-1,1])s(6092590,r*2,2.6,5,1,.4,2,"jumper"),s(6275178,r*.5,2.4,3,2,.8,1,"slope",-de);s(300321,-3.9,1.4,5.53,2,1.2,2),s(6218047,-3.9,2.2,5.99,2,.4,1);for(let r of[-1,1])for(let o=0;o<2;o++)s(6325978,r*3.5,2.2+.4*o,7.5,1,.4,1,"round")}),e(s=>{s(6429734,0,3,6,8,.4,4),s(6513772,0,3.4,7.5,2,.4,1,"half",Math.PI),s(6516544,0,3.4,4.5,2,.4,1,"half");for(let r of[-1,1])s(6310198,r*1.02,3.4,4.97,2,.4,2,"waveIn",r<0?0:-de),s(6310198,r*2,3.4,7,2,.4,2,"waveOut",r<0?de:Math.PI),s(6448793,r*4.5,2.6,7.5,1,1.2,1,"side",r*.53),s(6093525,r*4.92,2.65,8.3,.35,.35,2.72,"rod",r*.53);s(6526570,6,3,6,4,.4,4,"triangle"),s(6375825,5,3.4,5,4,.4,4,"waveCorner"),s(6375825,4,3.4,4,4,.4,4,"waveCentre"),s(6003003,0,1.8,8.5,2,1.2,1),s(6134634,0,3.2,8.58,2,1.6,1,"bracket")}),e(s=>{for(let r of[-1,1])s(6458679,r*3,2.4,8.5,4,2.4,1,"fence"),s(4502089,r*3,3.8,8.5,4,.4,1),s(4622062,r*4,4.2,8.5,2,.4,1,"tile");s(6365966,0,4.2,8.5,6,.4,1,"tile")});for(let s=0;s<4;s++)t(de*s+de/2,r=>{for(let o of[-1,1])r(6526569,o,.6,8.93,2,.4,2,"cut",o>0?0:de);r(4502089,0,1,9.39,4,.4,1),r(302301,0,1,8.4,2,.4,1),r(6458679,0,2.4,9.39,4,2.4,1,"fence"),r(6196217,0,1.8,8.4,2,1.2,1,"tech"),r(4502089,0,3.8,9.39,4,.4,1),r(6072668,0,4.2,9.39,4,.4,1,"tile")});e(s=>{for(let r of[-1,1])s(6503258,0,2.35+r*1.35,9.6,2,.4,1,"half",0,de,r>0?Math.PI:0),s(6513937,r,2.4,9.58,2,.4,1.98,"cloud",0,de,r>0?0:Math.PI);s(6516513,0,2.4,9.97,2,.4,2,"coin",0,de)}),n(s=>{s(6449564,0,2.8,10.08,3,.4,1,"rounded",de,0,-de),s(6294331,0,2.88,11.47,3,2.4,1,"eave",-de),s(6030266,0,3.56,13.21,1,1.2,1,"side"),s(6341470,0,3.58,13.97,1,.83,1,"cap",de,0,de),s(6172437,0,4.64,11.47,3.82,1.38,.44,"curl",-de,0,Math.PI),s(6190252,0,2.7,9.68,.8,.36,.8,"stud",0,-de)}),n(s=>{s(6512378,0,2.02,13.21,.4,2.1,.4,"chain"),s(6219088,.37,.9,13.21,1.6,.5,1.5,"lotus"),s(6429055,0,.14,13.21,2,1.25,2,"dome"),s(6065839,0,-.9,13.21,2,.84,2,"bowl"),s(6514488,0,-2.57,13.21,1.2,2.6,1.2,"tassel")})}var L3=[0,4.25,8,12.9,16.9,18.55,24],Xc=i=>Math.max(0,Math.min(1,i)),Yr=i=>Xc(i)**2*(3-2*Xc(i)),o0=i=>{let t=Math.sin(i*412.839+2.295)*44217;return t-Math.floor(t)};function du(){let i=[];for(let[s,r]of[au,hu,uu].entries()){let o=0;r((a,c,l,h,u)=>{let f=s===0?u.step<22||u.step>=62&&u.step<=71?0:1:s===1?2:o>=384?4:3,d=s===0?(u.step>=62&&u.step<=71?u.step*.2:u.step)+l*.145:s===1?o>281?100+o*.1:o<77?l+o*.01:o<180?l+12:o*.28:o;i.push({id:String(a),x:c,y:l,z:h,...u,i:o++,section:s,phase:f,order:d})})}i.sort((s,r)=>s.phase-r.phase||s.order-r.order);let t=Array(5).fill(0),e=t.slice();for(let s of i)t[s.phase]++;let n=[4.21,7.99,12.45,16.86,18.55];return i.forEach((s,r)=>{let o=s.phase,a=e[o]++/t[o];s.number=r+1;let c=L3[o]+(o===0?1.3:.07);s.at=c+a*(n[o]-c),s.span=.38+.35*o0(r)*Math.min(1,s.size[0]*.53),s.angle=Math.atan2(s.x,s.z)+o0(r+183)-.5,s.length=6+o0(r+918)*7,s.spin=o0(r+6702)*2-1,s.q=new Te().setFromEuler(new Ue(s.rx||0,s.ry||0,s.rz||0,"YXZ"))}),i}var D3=new I,U3=new I,a0=new Te,fu=new Te,N3=new I(0,1,0);function qc(i,t,e,n){let{x:s,y:r,z:o,wing:a}=i;if(a0.copy(i.q),a){let u=a*1.445*e,f=Math.cos(u),d=Math.sin(u),x=s-a*7.5,_=o+2.5;s=a*7.5+x*f+_*d,o=-2.5+_*f-x*d,a0.premultiply(fu.setFromAxisAngle(N3,u))}i.roof&&(r+=.56*Math.sin(e*Math.PI));let c=t<1,l=c?Yr((t-.42-i.spin*.092)/.46):Xc((i.at-t)/i.span),h=1;if(l>0){if(l>=1)return n.makeScale(0,0,0),!1;h=1-Yr((l-.63)/.37);let u=l*l,f=i.length*u;s+=Math.sin(i.angle+.54*l)*f,o+=Math.cos(i.angle+.54*l)*f,r+=((c?4:12)+5*i.spin)*u+Math.sin(c0*l)*1.45,a0.premultiply(fu.setFromEuler(new Ue(.62*u*i.spin,u*2*i.spin,.21*Math.sin(l*c0))))}else!c&&t-i.at<.09&&(r+=.043*Math.sin((t-i.at)*c0/.09));return n.compose(D3.set(s,r,o),a0,U3.setScalar(h)),!0}var c0=Math.PI,h6=[[0,-.19,.265,14.3,39,44],[.37,-.1,.24,14.7,37,43],[1,.72,.89,4.5,25,31],[3,1.85,.53,4,22,29],[4.3,2.7,.41,7,24,29],[7.98,5.98,.32,13,35,34],[9.45,6.76,.69,15,36,41],[11.3,6.16,.34,16,35,42],[12.8,5.91,.25,16,35,42],[13.8,6.86,.7,19,37,36],[14.9,8.68,1.08,22,31,33],[16.65,11,.62,19,36,36],[18.5,12.79,.24,14.3,37,34],[19.2,12.99,.16,14,36,34],[20.67,12.5,.145,15.8,37,41],[22.42,12.11,.215,14.1,39,43.5],[24,4*c0-.19,.265,14.3,39,44]];function pu(){let i=du();for(let t of i)t.module=t.phase===0?0:t.section===2||t.step>=95?3:t.section===1||t.step>=80?2:1,t.sort=t.module===0?t.y+.32*Math.sin(t.i*.4):t.module===1?t.step<=33?t.step-34:t.y+(t.id==="6516508"?-.12:0):t.module===2?t.i>281&&t.section===1?40+t.i/30:t.y+t.i*.003:t.phase===4?52+Math.floor((t.i-384)/5)*.6+t.i%5*.01:t.section===0?47:t.i*.105;return i.sort((t,e)=>t.module-e.module||t.sort-e.sort)}var mu=[[-4.6224848,10.1591147,-11.9831507,-.1288808,-.205596,-.9615222,.1288216],[4.9714092,10.4206722,-7.4536566,-.4753816,.4753063,-.7337153,.0987827],[-2.9066069,14.9158394,-2.4383857,-.8060361,.3983542,.0467517,-.4352402],[9.1309435,10.3559835,-5.3664214,.4924754,.4842791,-.5134479,.5092279],[-1.7230798,11.9420807,7.663167,.9205124,-.0793127,.380459,-.0402164],[16.2540874,6.3813882,-3.7368937,.1934303,.618735,.0754687,-.757665],[10.7389673,8.9972999,7.793481,.8669871,.2579676,-.3043423,.2985999],[4.7035825,9.2414484,-13.2181983,-.5397279,.5139783,-.312548,-.588926],[11.1124798,7.4271311,10.1325734,.3277108,.7779116,.3707596,.3872939],[-1.7690229,12.5948556,.7881512,.1831429,.3078713,.1428931,-.9226351],[-.1414838,9.1526302,5.0485661,-.0682612,.3715213,.8399689,-.3895698],[-9.4446781,10.6632325,-10.4378986,-.0122489,.834349,.2120358,-.5086773],[13.2682331,6.3910645,6.3934726,.8828464,-.3888837,-.1230006,-.2328575],[7.3274599,6.920064,-8.2893564,.2946534,.4993606,-.6309689,.5154578],[-5.0581852,9.3045021,-13.591362,-.2342664,.7069744,-.0228607,.6669212],[7.8414159,8.4698615,8.7923357,.4091402,.5084481,-.7152879,-.2498961],[6.8290305,6.7734943,2.9683641,-.3360537,-.6007274,.7015592,.1844158],[-4.4879427,11.207323,-8.8299908,.8834171,.0843085,-.3888032,.2475851],[8.6303574,12.2327203,-7.8198228,.0248084,.0461415,-.7656503,-.6411202],[10.7737186,11.4017275,.4119263,.3393704,.1419393,-.8643038,-.343016],[-10.9495643,12.7809536,-3.3304041,.4470484,-.2609822,.537091,-.66601],[8.1784827,10.5733508,11.7479003,-.0875468,.2882041,-.1409968,.9430768],[-3.0131654,12.3087532,6.7065487,.3623568,.136056,.8057099,.4483501],[-8.7870249,10.1863454,-10.7970656,.1411404,.1710876,-.9669324,-.1258975],[-6.4735552,7.6201014,-7.2844505,-.3975905,.733332,-.5085512,.2133582],[1.6491853,11.3069887,-10.8239612,-.2430291,.9204505,-.2990024,-.0656151],[-7.6417998,8.3329229,13.0207826,.1538446,-.0556427,-.2279831,-.9598226],[2.5565502,11.0239365,11.8492668,.8182237,.1237289,.5466394,.1280098],[9.0233133,4.3230323,-15.3483049,.412541,-.4160504,-.0871918,.8056734],[8.9216908,11.7985622,-2.9635492,.0176678,.9352625,-.16151,.3144622],[3.5032242,12.2428598,-4.0184341,.0486074,.2138044,.177689,-.9593496],[.8172323,13.0942474,2.294025,.3571239,.469059,-.5577534,-.5842579],[7.6966476,10.0016776,7.1661059,-.7995157,.2302754,.0577174,-.5517395],[-5.2607355,8.8403324,-13.1126857,.0217392,.6704287,-.2343205,-.7036666],[-7.1404261,9.9920935,-10.7423934,-.1539474,.4938304,-.2693193,-.8123416],[11.7703538,11.8083965,-1.2307631,.1736727,-.0858626,-.1353272,.9716748],[4.7127462,12.4837364,8.4747691,-.2307168,.8251437,.2357238,-.4586306],[8.6017229,8.9296197,9.9626404,.4201615,.5102575,-.2123278,-.719735],[-11.7144335,12.9398547,3.4772249,.9927733,-.0377173,-.0620153,.0955649],[-5.2157637,8.9586615,14.8569996,-.0234097,.187648,.2062726,.9600478],[-8.2413755,13.1529119,-1.9925415,-.8210903,.0919987,-.3004452,-.4765288],[-11.0840082,5.9907692,-11.3584534,.2462109,.7048438,.5762976,.3323499],[-2.1066049,14.6537322,-5.4036907,-.167327,.6266253,-.6313329,-.4251601],[2.5785376,10.1070086,12.0102781,.7565484,.136482,.6292259,.1143763],[9.0512078,11.2925473,-7.6199078,.577442,-.4208832,.5053208,.4838067],[5.1140327,12.1307683,-2.2442043,.1699018,.0991372,.27106,.9422482],[4.3102773,11.8294907,2.9159838,-.0709161,.9080315,.0411135,.4108032],[-3.7008304,11.8881006,7.6991048,-.8332938,.2378942,-.2833449,-.410784],[9.0973731,11.119391,2.4550598,-.10591,.7789042,-.3792483,-.4881209],[2.4736343,10.5109507,-11.28044,-.0619179,.4369908,-.2242123,-.8688694],[-9.4485086,11.4692381,1.8591577,.2241019,.8141476,.5337705,.0450668],[-9.8527426,12.1092884,6.7905951,.7569176,.1901419,-.0229886,.6248146],[8.7935821,10.2075232,1.3554376,-.0360876,.6916088,-.5925845,-.4113619],[-1.0616951,10.3731109,14.5313759,-.1712096,.5342546,.0449274,-.8265838],[.6310137,7.1411344,-14.574433,-.0289665,.8468106,-.1119595,-.5191704],[8.8669131,11.134504,-2.014084,-.0385873,.5314542,-.1685212,.8292575],[1.1860399,13.6098147,-1.6556823,.3005675,-.1561878,-.9277707,-.1565442],[-7.2215181,12.6897553,-3.7434477,.5931332,.1499403,.76735,-.1920544],[-6.4383462,7.5843461,-13.066776,-.2152947,.9633375,-.1600557,.0033517],[2.9148693,10.7410646,3.8484138,.2247671,-.7974481,.2769655,.4866687],[-7.3804002,6.9995891,15.6519913,-.3673031,.7847529,.2743139,-.4171369],[-6.4935113,6.8134663,-6.7964722,-.8711193,.26782,-.3757505,-.1680333],[4.8607553,10.3753253,-10.6845146,.5166858,.5377462,-.4049458,.5290403],[8.1620446,9.0897244,7.889137,-.0617074,.8092084,.5667134,.1421612],[.017529,12.3136339,9.6276178,-.0034876,.2215122,-.0674962,-.9728126],[4.6724118,11.4498273,-1.1244827,-.1380217,.9787408,.0768087,-.1308318],[.962338,13.0371209,-7.555452,-.9180122,.1746354,.0439543,.3533045],[-13.5246143,12.2301683,-4.5296025,.0345493,.0056672,-.0888404,-.9954304],[-12.4000932,4.6003515,11.0416335,-.0280352,.2017598,.5687121,.796915],[-5.6770084,12.9954169,4.8107144,.6446327,.215136,-.3376891,.6512536],[-5.6057165,10.5784766,9.3192063,-.4931377,.2370809,-.8286078,.1183931],[4.3622307,10.1173339,-6.0116617,.4321803,-.0037295,-.5810688,.6896124],[-5.2206003,7.4159057,-8.391473,.8940084,-.4094328,-.1686189,.0684216],[14.7763236,2.2123765,10.8092824,.4314056,-.0289698,-.5867227,.6846944],[8.1750674,10.464982,-3.7469207,-.6931457,.4879915,-.4921213,-.1980654],[2.2414613,6.0350127,15.2148312,-.2012343,.8160987,-.2217604,-.4942772],[2.8435838,5.5883151,-15.330462,.4864434,-.69708,.2037131,-.4857502],[-1.2955298,13.7890966,-.5702451,.1938448,.8164463,.0919094,.5360899],[8.518269,3.3345941,-16.1561254,-.4862717,-.1808789,-.8481467,.1070976],[-9.3609853,9.3597598,-8.8281537,-.2463401,.7654553,.1812865,.5661537],[5.8541356,12.0909341,7.5232456,.8211365,-.0955614,.5252976,.2016562],[17.1742032,5.2163043,-5.7581572,.2357359,.5966118,-.1011905,-.7604232],[14.6703973,6.6851992,5.0870526,.7723547,-.3369058,-.2771501,.4616823],[-6.7876785,13.6027723,.2171614,.9780494,.0805791,-.1852918,.0509245],[2.1414425,10.4790541,10.2944127,-.6752179,.5420894,.0749845,-.4945677],[11.6520036,11.6885312,-7.6920584,-.0593541,.7668244,-.0328525,.6382618],[13.4081586,10.7857719,-.5218734,.1634279,-.3594487,.0224663,.9184679],[-3.8097302,10.2695975,7.5186574,-.823336,.0354675,-.4848792,.2928345],[6.5993761,10.3924005,12.5416992,.9711206,-.0779189,.0855741,-.2086398],[-4.9258698,13.168643,-3.0604867,.0397126,.2110155,.3168982,.9238349],[-12.9389373,12.183737,1.8650625,.0441056,.5704639,-.0277802,.8196669],[3.2579703,10.2009713,-11.3952622,-.0616723,.4362343,-.2242051,-.8692688],[-8.9943323,10.7899325,8.9380357,-.1266082,.6534672,.1144941,-.7374565],[-8.5584756,7.6860744,-8.9537752,.3190085,.7068587,.5613558,.2889015],[.4435687,9.6942756,14.0720481,.0338405,.1357995,.0179467,.9899956],[9.5899225,9.9214716,6.0504229,-.1805519,.5473085,.3677494,-.7298046],[-6.7601456,8.1146669,13.2388194,-.2494311,.5437064,.1153721,.7930049],[5.9051361,12.1122535,-3.4645866,.0965874,.8526386,-.0234793,.5129591],[-11.7113576,11.0545953,6.7352428,.1301887,.549598,-.1491929,.8116245],[15.5629195,8.3671725,-1.2567247,.0814633,.1420698,-.3514526,.9217705],[-11.781868,11.0343738,-5.0155398,-.2250968,.9035511,.0588842,.3598049],[-7.2786745,12.8469266,4.3130449,.9219871,.1262472,.3494806,-.1089255],[-2.2564351,9.9364948,14.1308235,.3675872,.1747052,-.9134048,-.0070346],[10.7221496,7.2366906,-13.3670603,-.2603867,.5632772,-.3857382,.6827325],[-1.5587037,11.0762111,3.6953774,-.2652804,.7942384,.2308299,-.4955091],[15.474497,5.4902486,8.1161112,.8513315,.2739678,.1471335,-.4225258],[-6.2670593,9.3785289,-10.4739465,-.4583,.7305657,-.1751071,-.4749446],[-13.4404464,11.6077139,1.9035945,.04607,.9942115,.027088,-.0932061],[8.9843144,8.8134825,10.7269674,.4523859,.3669981,-.1301462,-.8023225],[5.8717948,11.4352249,-3.586306,.1336959,-.1826106,.9679045,.1092688],[-.0774657,11.4819744,8.6050167,.9578013,.0671742,.2793718,-.0074614],[-7.0490632,7.2558785,13.3034636,-.2531335,.9525576,-.1071457,.1306802],[4.0952909,10.479464,2.7741572,.729819,.1945092,-.4641925,.4626616],[5.1744485,9.4120383,-8.209747,.236262,.218437,-.8813918,.3458527],[-14.262671,9.6158368,-2.0168932,-.4208882,.5329102,.6015187,-.4207555],[-9.3327293,12.9159461,.0388689,-.090065,.7556345,.031266,.6480179],[-11.5835223,3.7850547,-14.5950534,-.683124,.5676662,-.1010469,.4482033],[-1.1635944,10.8880719,-14.2114079,-.0871853,.4195973,.0922779,-.898789],[17.6022653,6.4177262,.1915072,.323247,.8008098,-.1612606,.4777135],[8.5196864,9.4902279,-10.39753,.3005773,.1522271,-.0316796,-.9409977],[4.8467264,4.0102835,-17.8467197,-.194339,-.6567915,-.6475878,-.3338972],[-13.2721448,10.885868,5.9613668,.1043887,.8985314,.1580064,.3959524],[.0582632,12.6199901,-2.4898191,.2266489,.8024341,.0476832,.5499602],[-9.8088263,12.1198566,-6.1119176,-.1965683,.7415471,.1657327,.6196786],[-5.3717599,9.4574649,-10.4442526,-.504808,.8505663,.0866395,-.1191613],[6.0254649,8.40431,-8.9281018,.1015575,.5261482,.4203518,-.7322284],[11.0006275,10.9473143,-5.7130923,.3213309,.6993059,.6314727,-.0946564],[5.7010255,10.707859,-3.5594907,.1311172,.4041622,-.0197835,.9050247],[12.2677539,8.9816313,6.4479513,-.0963784,.5624559,.2924744,-.7673417],[.4482081,12.3850239,6.0252599,-.1750676,.2920111,.052912,-.9387658],[1.7520807,12.9441333,-.426887,.6972066,-.2102451,-.6827221,-.0599205],[.0894054,5.6827407,-15.6792465,.4822304,-.2161339,.0697922,-.8460904],[-9.4149849,9.3297116,11.2012903,.1234044,.6880334,.1179615,.7053131],[9.2395933,10.4135357,-4.0741088,.0728952,-.2121734,.9339601,-.2781857],[9.7649746,7.7476349,9.9302073,.4036875,.4143229,-.0291173,-.8151841],[14.1215702,6.0690579,5.1569499,.3026729,.1316546,-.3842143,.8622271],[-2.8593092,9.0766907,-7.5257406,-.2056288,.0038689,-.7758802,.5964157],[12.1063593,11.5688395,-2.8217321,.3829706,.9116339,.08709,.1211298],[-12.7607973,4.7905066,-7.2004761,.6438174,.4792605,.5567643,-.2140609],[-8.29848,12.1535664,-3.2804265,.2972106,.5107265,.6982827,.4040119],[2.6449857,3.6670461,16.5809837,-.1594014,.2820343,.7273635,.6049712],[4.2724975,11.1341337,-4.3676349,.1101057,.9090691,.0740944,.3949432],[-.9401857,10.5921318,9.9387368,-.6566924,.7148087,.2163621,-.1048384],[3.0913893,10.8678282,1.2547109,.0529239,.9574152,.2012638,-.2001203],[-8.0000515,10.8211361,3.2452799,.2681479,.5179183,-.2059065,-.7857861],[11.8009036,5.8754263,7.1921436,-.1784139,.0886203,-.6105087,-.7665469],[-2.2436714,12.0766668,.9687412,.8118245,.5572155,-.0368131,.1705771],[-7.2939362,6.5301788,-7.7254108,-.321166,-.8037302,.1806244,-.467167],[4.0317313,9.3455466,-11.8594582,.6135527,.2126008,.1195803,-.7510357],[.2282898,9.02835,5.3168687,-.4879276,.5413247,-.0153988,.6845854],[7.6187739,7.8622541,7.9372234,.2657135,.5096143,-.7965149,-.1877593],[4.6404334,6.4659442,10.7588572,.2030559,.8498542,.4059674,.2677808],[1.8648137,13.4885378,-5.2807584,.8166553,.110542,.5606351,.0808876],[-10.3491239,11.9977254,-1.4688015,-.0949553,.9548955,-.0084866,.2812224],[-1.9679093,11.164629,-10.1978464,.1311941,.0516944,.2160842,-.9661384],[-.460879,8.7011871,14.7834568,-.3424842,.293887,.6627872,.597535],[-8.607707,11.2243471,6.7531281,.4790895,.2287735,.6451853,.5494287],[1.2295101,11.8311577,-1.0993027,.7999126,.5724099,.1797225,-.0136564],[3.8512165,9.9767678,11.1431979,.076003,.947608,.0462863,.30679],[14.1695698,5.6457463,6.3018358,.3877763,.3729443,.8330006,.1290433],[-6.4586188,6.6422823,14.0941341,-.3264184,-.6655387,-.316335,-.591981],[13.0172351,5.7237905,7.4703746,.449419,-.8818315,.0705696,.12416],[-2.7211145,9.9588843,6.7765484,.147258,.6782821,-.7128564,.1004205],[3.8019622,3.4843977,-17.2480361,.6416225,.0847114,.0555152,-.7603043],[4.9885787,10.8625084,4.7862482,-.0195199,.9218011,.3432888,-.1790377],[-6.5741029,5.6945272,-4.8668504,.6020421,.535283,.3741528,-.4593768],[6.0828261,8.564765,-11.9131727,.9487933,-.1890711,.2004209,-.1545146],[6.8020346,10.5759753,-6.8320264,.3124255,.5774238,-.3901369,.6455736],[-11.8599681,5.2600917,9.4907606,.4420645,.4292981,.3422417,.7093326],[10.3938862,8.1177427,8.6451377,.3701763,.4219129,-.0803881,.8237091],[1.8317296,12.5479878,-3.1046415,-.2309614,-.0110524,.8358991,-.4978026],[-1.3463339,10.9654668,2.6678393,.4623147,-.0405079,.7420673,.4836944],[6.1529908,11.0885677,-.605609,.0773884,.5900594,.7918203,.1373371],[2.0914669,9.3292599,6.0225344,.1540748,-.0322374,-.2383802,.9583301],[14.0538769,4.7935743,7.4852042,.3154072,.3675816,.8712685,.0793299],[15.3315868,5.7349691,-3.6455588,-.0021306,-.190583,.2412682,-.9515583],[-6.8906312,9.0189733,10.1462583,-.5489897,.686886,-.2512169,-.4045837],[6.9575277,10.5008332,4.7879788,.0539921,.2708387,.6369813,.7197125],[4.4519573,8.4396892,-13.018867,.0616712,.042101,-.1328757,.9883158],[-6.1407328,5.1072073,15.3695068,-.4130047,.7357268,.536397,.0202832],[7.2765708,9.3239231,-4.340425,.2712702,.8217176,-.2493125,.4347826],[8.2995369,8.2187202,-10.1368805,-.8016043,.2917118,.5162628,.0762064],[6.7492561,7.9883018,-7.5343976,.1678953,.1044753,.6118004,.7658958],[6.038609,8.7793757,8.3345911,.3191105,.529921,.4573876,.6388652],[-10.0688214,11.1616104,-4.4891348,.3715194,.6026106,-.3375969,.6203725],[1.8728543,12.7824422,-5.9237441,.1044113,.3546552,-.0886374,-.9249116],[-2.7323779,13.4896267,-1.7898834,.2282529,.7230659,-.6081131,.2351057],[6.9545699,9.373056,12.4559337,.1457102,.8294232,-.538707,.0249087],[-5.6505924,7.4324452,-10.2124776,.4787538,.7442458,.1153655,-.4512026],[5.307364,10.011249,3.3823685,.8628254,.0562489,-.3928348,-.3131282],[7.244517,9.4162615,-6.0224323,.1247921,-.0950674,-.7753556,-.6117294],[11.6577387,10.9163418,-7.0196171,.0043316,.1188993,.5908786,.797939],[4.027191,6.829969,15.7270088,-.6525703,-.3703108,.1154147,.6509234],[10.9206363,10.8081545,1.4538972,.2841362,.4185164,-.2670992,.8202247],[1.1759731,10.7307393,8.2211224,-.1381406,.4804004,.1052872,.8596786],[-1.0936539,10.1419224,-13.357778,.0835234,.9347398,.0956073,.3318803],[-9.5349578,6.90828,12.4386406,-.3961575,.9071085,-.1404494,.0220768],[-5.6455583,11.8664913,3.377936,-.5308769,.4243035,-.3632943,-.6373017],[4.0062099,7.8005486,-13.4096334,.5353984,-.7866397,.2209056,-.2138861],[15.3508522,5.8721005,5.2006667,.1785591,.1843794,.9214938,.2914963],[.2235267,10.5764307,9.5612655,-.1201421,.049713,.1761181,.9757443],[11.601881,6.6254985,10.4792497,.122097,.8123988,.4424448,-.359643],[-12.7296146,9.8730064,-5.2415907,.087125,.8984886,-.1722131,-.3942971],[8.8117728,8.1127726,-11.6878897,-.0117515,.1950825,.9447424,.2631853],[3.4280293,9.7248988,-8.8090592,-.2798639,.6672304,.2158065,.6556732],[2.7647706,11.6298931,-2.1320938,-.2579892,.6542418,.223578,.6748497],[-12.6487145,4.9752501,8.6047035,.2704425,.9427819,.0709776,.1816189],[-10.9509127,4.6212962,8.7566532,.0167148,.7420854,-.5519925,-.3799134],[4.1854563,6.2473054,-13.2544427,-.3336908,-.0373022,.7549415,.5633137],[4.8597077,4.7709458,16.8919354,.4589791,.3715539,-.2246864,-.7751141],[-2.0885424,13.5647194,-5.5086349,-.547106,.3482948,-.1774419,-.7401892],[-13.9837626,10.8696021,1.5144585,-.1609253,.5301188,.1038848,.8260055],[-4.5980489,10.5877946,2.0238966,.2591008,.2361915,-.4749678,.8071468],[3.9387197,10.3485491,6.4776992,-.0923744,.3900176,-.7586387,-.5136347],[-9.7042287,8.7453342,-12.2332726,.388703,.1477505,.0317534,.9088847],[10.2134038,11.650704,-1.3092864,.094355,.8655859,-.0170888,-.4914937],[1.2509006,8.9932855,14.4300529,-.0562841,.6132199,.0280806,.7874039],[-4.8538603,8.8944261,-14.5087796,.9771501,.11507,-.017744,.1778253],[-2.638461,10.9721719,-9.9137807,.2647289,-.0690335,.9191837,.2832918],[-3.8136302,10.9149908,11.1435559,.6353144,.3967482,-.1895361,.6348563],[-12.0022854,4.5833798,9.6914571,.2369912,.9486986,-.1201855,-.1713525],[15.3562777,5.167662,5.3762248,-.0813528,.4640251,-.3350182,.8159812],[6.1410867,8.3458189,8.0534972,-.4638335,.6335726,.3230227,-.5282997],[2.3049538,3.1481012,-16.9178041,-.5002983,-.0250311,-.6678144,-.5505443],[5.1883893,8.2475548,-8.4403631,.0765967,.3035327,-.8617632,-.3992054],[-12.1740884,10.2041949,-2.5724166,.4823901,.1425155,-.8112084,.2982114],[7.5677261,9.3428544,-3.0429944,.089509,.0394616,-.6057285,.7896353],[15.7269757,4.7156108,4.445129,.829057,-.4782014,.2733101,-.0963822],[11.2685033,8.3804791,.6629713,-.3835901,.2200409,-.215791,.8705601],[8.7135819,6.5980615,-12.1375297,.4420805,-.2861935,.8410467,-.1236872],[.3065082,12.1168741,-4.4994789,.1015297,.9284354,.1425895,-.32767],[10.298584,10.9751087,-1.2196448,.1633063,.8842115,-.0572401,-.4338486],[9.5207231,7.9917667,8.636736,.3182682,-.3134393,.8876649,.1118573],[-2.3703871,9.4497593,-12.1848359,-.0146934,.7825264,-.2420049,-.573472],[10.4036295,10.6065815,-8.120323,-.0901258,.9925035,-.010175,-.0819178],[-12.2155561,8.5261207,-4.4410741,.2363741,.3242974,.2526952,-.8803997],[-13.4307284,8.4702806,-.4412644,.4099604,.7319844,.2429397,.4869411],[5.6402068,5.5765824,-10.3932805,-.6750225,.7248592,-.0066178,-.1374044],[-2.3519797,12.0567409,4.8716929,.1669274,.1899471,.0562649,.9658621],[6.9106822,6.5063187,2.2184857,.2111965,.037177,.4516774,-.8660262],[-5.7847464,9.1464329,11.392543,-.136269,.8897578,.4354896,-.0105231],[6.6450387,7.9745214,12.9570786,.0168551,.9789247,.2033023,.0095181],[2.6038002,10.6762824,.1778227,.0580162,.8744791,.2033787,-.4365289],[-8.0029445,6.9747284,-14.2721893,.1934314,.3208293,-.5928317,.7128839],[10.2667587,6.6519146,9.7399108,.3326259,.6150421,.0077428,.7148589],[5.2067621,5.1274658,-11.2617208,-.1010822,.1122259,-.0372454,.9878262],[-9.7286295,6.977159,10.9396446,.4649098,.2840494,.7991098,-.2541619],[6.7723286,9.5909177,4.9204124,.1072868,.8233161,-.1240239,-.5433767],[-15.285368,6.451484,1.036015,-.5468172,.3794108,.1359488,.733864],[-5.0117292,10.0207026,7.2738181,.0372627,.3876581,-.4796995,.7862703],[-4.317136,8.927079,-11.8426617,-.2376719,.7549963,-.0478964,.6092607],[-5.2583116,7.7307082,13.5340103,.3308079,.1512155,-.7046534,.609232],[6.4145821,7.6095722,8.9001401,.0079445,-.5543009,.8316209,.033077],[10.4064591,1.7014984,15.1913732,.2745116,.6015238,.6929118,-.2875513],[2.2296524,5.8872378,13.5098309,.5481833,.25001,.1351372,-.7865926],[9.3310996,10.3388461,-1.3486541,.1397566,.1439912,.1017079,-.9743665],[17.0990247,3.5828089,4.9528335,.0910128,.6568464,.4320599,-.6112231],[-13.2920683,8.2773907,-3.5354115,.1365216,.444358,.1634198,-.8701734],[-1.1613471,12.5576899,-1.0992029,-.0811989,.4371539,.00486,-.8957006],[11.8542099,10.2535048,-6.4094143,.5568722,-.1555023,-.8135873,-.0615473],[-3.4288972,8.6361027,14.9280987,.127417,.3942458,.1197753,.9022134],[-5.1334342,9.3436951,9.249429,-.1344387,.3718287,.2652554,.87938],[-.6112381,10.8578568,1.8195003,-.0818415,.9390381,.3308477,-.0452676],[4.4543256,9.5029089,-6.3645074,.3219634,.3043052,-.8936097,.0721078],[-10.140823,6.4168179,-8.9623669,-.8144737,-.1775189,.1849598,.5204896],[12.1917161,4.3991424,11.7420522,-.0578306,.239517,.4294403,-.8688316],[-3.1975739,10.48725,4.3115213,.4437532,-.523647,-.7182096,.1142449],[3.2133213,8.8758257,6.9841811,-.5450349,.1690953,-.157561,.805927],[-7.9596068,6.1834736,13.450478,-.0052975,.4049393,-.0820737,.9106372],[9.5157447,9.9522234,-1.0064954,.9816047,-.1308208,-.0814914,.112682],[-5.7781819,10.7525867,3.6911627,.896262,-.0597575,-.2475116,.3631549],[-5.2140695,12.4341901,-.0316375,-.0344708,.1251459,-.2548216,-.958236],[-10.6544952,4.125607,-13.6179018,-.3876176,.7654713,-.0266512,.5129289],[10.9762159,9.8339498,-6.510797,.1631129,.6769567,.036485,-.7167933],[-14.0589828,8.0666838,-4.6190906,.1548645,.5449083,.1458875,-.8110541],[-5.6296134,6.9565105,12.5033846,.380717,.576262,.1945297,.6965162],[-7.9499555,5.79186,13.6022841,.8947788,-.0821568,-.4388801,.0023231],[1.5404779,10.3343124,2.2231081,.0347811,.9681402,.1253619,-.2139609],[4.2960901,9.5570993,10.8110085,.0690811,.0292232,-.0560168,.9956083],[-3.1121178,8.4092741,-7.4798994,.4792331,-.1905359,-.8566681,-.0123047],[15.9101248,3.86763,5.3754582,.2687071,.0330458,-.3496767,.8969006],[9.5496159,8.5787115,.3346071,.9157162,-.2145955,-.2077415,.2688047],[11.9958544,3.6128144,12.1691103,.1091253,.5494865,.38641,-.7326961],[6.1872067,7.6412735,-11.3019304,-.1168908,.5982611,-.0344561,-.7919804],[6.0622258,9.3343506,6.1739674,.1816719,.0230487,-.0369188,.9823956],[.6192204,4.3493705,-16.0235462,.0545832,-.3547431,.2840798,.8890876],[2.4076664,9.7383022,4.3247333,.8806893,.1715343,.3072207,-.31714],[-14.4852057,4.2058711,7.7809587,.3234877,-.3741308,.2347904,.8368126],[-13.9503802,7.1807982,-4.1531445,-.7810353,.1374093,-.5871677,-.1622858],[-15.0291689,6.6308724,-1.2137632,.6041348,-.2912152,.0016739,.7417628],[-6.8823263,4.6563606,-14.7811162,.0701183,.7559301,-.5675968,.3185702],[-1.8327554,7.552397,15.8659725,-.0580389,.9481541,.3123842,-.0071659],[1.457207,9.8099098,-10.5193341,-.1544593,.4186444,-.3184404,.8363462],[-3.255727,9.9941709,4.8331943,.3865826,-.5518996,-.736378,.0608948],[9.8424934,9.3878488,3.1410083,.2793611,.6332104,-.0293927,-.7212059],[8.283227,6.8047533,12.3000355,.3264874,.6733429,-.034317,.6624482],[9.6314575,9.414787,-5.7946745,-.0064105,.8584139,-.0228857,.5124068],[-11.2223359,11.42635,3.1026487,-.2881162,.6628942,-.0791204,.6865131],[.9824877,12.1736418,-3.3960501,.4082002,-.2208599,.8825408,.0755994],[-8.3762477,4.716292,15.441577,-.5039885,.2531919,-.0832409,-.8215597],[8.2075825,5.8901215,-7.3600292,.5639322,.6443842,.4948464,-.1479072],[12.1772709,1.8086315,11.8328962,.3192539,.8101329,-.3443988,.350929],[-2.5271257,9.2666272,2.7851393,.4970818,.0987055,.2398211,.8280415],[6.68472,7.2833176,-11.0292997,-.1089143,.4502956,-.0542235,-.8845515],[-1.322361,10.84908,7.7536179,.1141737,-.0736525,.9894722,.0498435],[11.945684,8.204962,3.4783089,-.2946881,.9072409,-.0925177,.2855053],[-15.7764453,4.5131773,-.0939389,-.2126801,.639573,.487826,.5547426],[-8.4316851,8.1279261,-10.8755564,-.2090428,.188931,.0191102,.9592919],[6.9089492,7.3594241,11.116003,.242431,.4765336,-.0859298,.8406896],[7.2474102,8.6751215,1.1106091,.4614948,.5710522,-.6474398,-.2043126],[2.2791313,9.1518149,3.2786691,-.5029312,-.1776833,-.25873,-.8053246],[-8.5236284,10.7235196,6.1395705,.2899329,.1689482,-.9381167,-.0856296],[-10.7883224,9.3158932,-7.61975,.2589716,-.1008148,-.9598205,.0389185],[-14.8342827,4.025372,5.9189084,.600182,.2655809,-.3113523,.6872468],[-3.3240045,6.3908734,17.4936149,.6267064,.6355609,-.2762886,.3563231],[12.2096194,6.2502407,8.937652,.2931908,.9046516,.144989,.2731719],[1.227874,12.1852465,-6.4081316,.058851,.6436199,.1226124,-.7531641],[.3586382,11.2715321,.7537254,.710436,.384496,-.4200362,.4135372],[.1644633,6.4929223,17.5005297,-.671937,.5875243,-.3390828,-.2972182],[5.1231168,9.9982722,-.4359832,.1694751,.7855266,-.5927936,-.0531205],[-9.0203407,6.7601709,-11.4629839,.0061196,.970468,-.0965656,-.2209738],[-8.4229455,3.7112087,-15.7654621,.4963322,.8113998,.224832,.2115072],[1.3010907,10.2889624,9.6030692,.4504706,-.0863579,.8883511,.0212326],[3.5221255,6.8287599,-14.1317154,-.0633499,.8306895,-.1513043,-.5320233],[8.9533295,8.9244142,-1.1174446,.2795282,.8081052,-.1108677,-.5064961],[-.7519556,9.810627,3.6709185,.2308286,-.1103631,.9463543,.1973617],[-10.657316,5.7105419,10.8314042,-.3934703,.8939704,.0362427,.2113872],[-3.5259767,9.7255845,9.2782381,-.3677331,.8998957,.1278046,.1965351],[-9.8237929,10.9465608,-.0123002,-.1273818,.4826108,.2234112,.8372264],[-13.7370834,10.7526331,3.9273994,-.160442,.9362842,-.2419185,.1977515],[4.9266814,8.6409377,-6.909343,.1844267,-.699129,.6095649,.325017],[3.2922777,5.3856665,14.732719,.2861915,.5207266,.7507002,.2887687],[7.1165542,8.2677808,4.2043759,.8900049,.4425116,-.017261,-.1085213],[3.8986533,11.0719093,-2.651483,.6973976,.5329761,.3809164,.2906472],[15.1361416,3.7477083,6.98744,.6014201,.3624477,-.0703065,-.7085073],[10.2382957,8.1099158,-11.5006322,.8504656,.5224198,-.0596868,-.0149427],[-1.1754332,8.6105555,2.5454838,.4485257,.4435417,-.3763608,.6785632],[3.6419474,8.7251005,5.1412986,.8495262,.5015163,.158316,-.0415038],[10.7795411,8.4484039,-1.5533878,.4152904,.3720188,.5188503,.6480202],[-6.8874115,7.0197613,-11.5277376,.1134929,.6591741,-.1067116,-.7356776],[-14.8548645,5.6137234,-3.4072904,.8045862,.4512795,-.3665669,.1208989],[-8.2682564,4.7481495,12.8460302,.0049386,.9541325,.1709326,.2457414],[4.4128634,5.8949809,-14.8598903,.6212092,.5225645,-.5459862,-.2071825],[17.8398221,5.5215639,-2.6180909,.4023962,.6373211,.1589772,-.6376718],[6.258905,8.2769761,6.2436411,-.0545696,-.5660788,-.8223071,-.0196979],[-14.157115,9.6968865,2.74567,.1943026,.1741107,.1625199,-.9515877],[2.6433138,6.6278868,-12.0573392,.5982236,-.2718333,.5957678,-.4618397],[4.35511,4.7731918,14.937802,-.3751653,.4189497,.4851511,.6695973],[.8605698,8.4562883,3.8365613,.587231,.387661,-.7035035,-.099807],[3.6530946,1.9994001,-18.1720991,.5477519,-.5472754,-.4472546,.4476839],[-7.1518134,7.7044661,1.2238358,-.2041612,.0138416,.5581434,.804116],[-11.7460099,4.2842833,10.5128749,.8359854,-.1038048,.4801653,.2445287],[11.9119708,6.7928613,-1.2675734,.3617022,-.6222577,-.6848549,-.1137572],[-7.4645189,9.7542407,7.8335565,-.0024243,.965617,.1895232,-.1779292],[-2.614907,6.3928561,16.8167782,-.6149317,.6468939,-.3648004,-.2651565],[10.7714539,8.923213,-8.6527815,-.6037323,.3115031,-.3425192,-.6489636],[10.0808067,7.887754,7.3318682,.1607737,.846596,-.4869332,-.1425589],[-11.9846649,7.6149178,-5.8937297,-.4677834,.58128,-.6224067,.2364363],[3.0233722,10.268899,.0920775,.7099251,.3852937,-.4206146,.4130841],[-.3822826,11.6252699,-2.6065855,-.7620434,.1360242,.0725997,-.6289011],[14.12817,5.7353673,4.8934746,-.1133975,.8351487,-.2473954,-.4779782],[-16.683918,3.6208582,-4.0542336,-.1208021,.6226052,-.5041252,.5861974],[11.0580522,8.5315378,-6.2557026,.2648088,.6257086,-.6730812,.2921073],[-9.131326,9.5220155,6.6590069,-.3017584,.7695636,-.5089012,-.2402777],[-2.8415248,8.5271991,-11.9690729,.5373418,.1741496,.0121899,.8250982],[1.1043326,9.4006274,9.4653489,-.485971,.5752802,-.4497304,-.4802369],[-8.4439884,10.9350128,-2.3850756,-.2372064,.6670042,-.695078,.12532],[15.1023811,7.6578238,.3974167,.702465,.1778879,-.5741348,.3811405],[-1.3843739,7.2658405,14.7966783,-.8901003,-.0629148,-.0258117,-.4506627],[2.3827281,10.5852646,-4.0784038,-.2926341,.7246132,-.5384806,-.3151819],[-6.6019466,3.364848,-14.2190014,-.1003272,.7814355,.0816946,.6104252],[4.1077759,4.7681677,13.1581875,.0959426,.9728816,.2060469,-.0429073],[-4.2143506,5.4632769,2.9303071,.2637083,.8658619,.3242758,-.2749296],[-1.1644884,9.3612114,5.6521575,-.1300658,.7977775,.5509768,.2075053],[-7.9000331,7.0375316,5.5107974,-.1089613,.1688563,-.0888749,.9755595],[5.7885405,6.0246924,-8.8882308,.3557186,.8018065,-.4580307,.1441476],[-1.7445546,6.5911243,-14.3103222,-.0703593,-.1013495,.0909514,.988183],[-17.2083073,1.9160025,-5.862787,.695863,-.1248041,.1248498,.6961402],[1.3461852,7.8678932,10.6059247,.2937144,.1914715,.7378943,.5766997],[12.9148469,6.9033374,-7.9687435,.5705749,.19349,.5799097,.5483709],[10.3015639,5.0908216,11.4333444,.602913,.6115386,-.3430081,-.3806072],[8.1267087,7.8917332,5.8852212,.4886671,.5171977,-.643689,-.2817365],[10.6199892,6.7770378,-1.6051717,.5154238,-.1171411,-.8396848,.1246825],[-8.2776333,4.2671376,14.3316982,.6623452,-.528863,-.1752034,-.5009057],[-15.1072429,3.5047275,9.5761175,.1762526,.5089962,-.6771308,-.50135],[15.9810607,2.9375085,6.73036,.6143143,.1540505,.5319296,.5620831],[6.2758979,8.4956094,-5.2796908,-.3246495,.519139,-.4522312,-.6485248],[-11.9498978,5.4447054,-10.412379,-.5975257,.2251512,-.6835683,-.3535596],[-6.4003845,2.4648912,-16.2655111,-.5471834,.1609681,.7445218,-.3469394],[13.2888362,7.2913741,-4.2165929,-.6141058,.4442359,-.2934546,-.5825915],[12.1116864,1.8967619,13.3340771,-.5790244,.2120782,.2079845,.7592734],[-13.0356607,4.4973694,-10.7544434,-.0219052,.4791214,-.3140085,.8193665],[-3.0854165,5.0286976,15.5347186,.1242935,.9356834,-.3075226,.1203225],[5.9103609,5.1823083,14.8229446,-.6042394,.661601,-.260418,-.3596683],[-12.4859223,4.8753345,7.4663253,.1060381,.2497524,.3387917,-.9008884],[-8.4401886,3.2401728,14.5914681,.8664333,.4298474,-.246943,.0595295],[-1.0245746,8.5874691,-7.4207591,-.5583188,.4638719,-.4724837,-.4998621],[5.4927,7.8750817,-3.6911582,-.093546,.7035181,-.6845351,-.1665028],[-1.3834592,8.9724314,4.3470651,.5402482,-.2337718,.1680604,.7907201],[5.4287263,7.8492843,4.9262831,-.8088409,.0329983,.2546126,-.5290179],[5.9633953,7.2315826,7.9769378,.5543609,.0080815,-.0332456,.8315729],[12.5659497,7.5104153,1.7620946,-.375596,.1974295,-.4999684,-.7549707],[-14.5899516,2.4986278,.6449771,-.4366757,-.2382727,.7471257,.4408442],[6.234648,5.891757,2.3938308,-.1060347,.789851,.5310305,-.2879214],[-7.3213097,9.8772709,3.5633967,.4433703,-23e-6,.8953916,.0411907],[-5.9822288,2.2220435,-15.3393488,-.0702258,.8589869,-.2529355,-.4395834],[-12.4418021,5.7863272,-3.3324235,.8038215,.2119733,-.2035925,-.5171927],[-15.4663477,3.7028782,5.3565526,-.0125782,.9676432,-.0685029,.2425196],[17.8804863,3.8308457,.3247765,.5709941,.2327346,-.6446972,.4518471],[9.8313645,7.5874773,4.4429854,.0452999,.6641104,-.7284161,.1622199],[-13.6146838,2.4717882,10.7521396,.7519385,.5597329,-.0604106,.3429841],[6.9596475,9.1209719,-1.214093,.2689635,.3660323,-.8842334,.1086751],[4.5284791,3.2490118,16.9305318,.9282124,.0499332,-.3341252,.1558483],[5.1511557,7.6242473,-7.1372604,.7178548,-.0865146,-.0771331,.6864766],[-.7058999,7.8926314,-11.9945582,.1372611,.4486978,-.8035749,.3661925],[12.0208048,6.6814784,-5.6858163,.0591689,.7483417,-.6592189,.0437514],[-3.5518644,7.8308465,2.9987616,.7346775,.6072532,-.1376275,.2693532],[11.484951,1.4818652,11.9732557,.8111465,-.533327,-.1901706,-.1464196],[-2.916109,3.9780275,16.5490424,.2145947,.6757797,-.1882635,-.6795791],[11.1176111,5.9492588,7.8289015,.1202168,.9082187,-.3718614,-.1496856],[2.373495,5.6517725,-13.8249805,.5793998,.7557504,-5455e-7,.3051834],[-6.7303995,7.2662918,-9.2062381,.9941084,.0107772,-.049209,.0959734],[1.8190488,9.931008,-6.8549495,.1101649,-.1347191,.8857361,-.4303325],[.9160773,8.3901838,-9.7132111,-.3138823,.8706297,.2903891,-.2432199],[13.6759595,5.891884,-1.3717656,.249188,-.9534165,-.1685934,-.0218783],[-1.0667445,7.463881,9.7841162,.1266873,.9540084,-.0291923,-.2701225],[-2.8033695,5.9556181,2.2347613,-.2182783,.3086322,.0569462,.9240443],[-14.5270487,1.5036665,.9810554,.4953912,-.0823405,.6569922,-.562289],[-2.2680435,7.3888442,-6.6255603,.2476397,.6234256,-.5444898,-.5035335],[-10.1392869,2.8437693,13.2998486,.9641113,.0435078,-.0500671,-.2570791],[-7.7333087,7.4973147,7.8562379,.4230115,-.349467,.6779929,-.4891418],[7.4823331,5.7907677,-9.0125659,-.329386,.4718134,.550238,-.605091],[8.1887796,7.2942274,-5.3580124,.2300471,-.0087713,-.9717145,-.0526521],[6.6678465,7.2102126,6.2686133,.1118938,.0637667,.0948934,-.9871215],[7.2986374,5.7711554,3.1372194,-.3735181,.8034726,.4352044,-.1597282],[10.5317018,2.755505,8.8941373,.3690139,.2099538,.3158103,-.8485352],[16.1758145,5.0457461,-5.0944179,-.2939008,.4282383,-.0814201,.8506498],[-7.859199,6.7088475,5.906765,.1277526,.8014841,-.0586268,-.5812619],[7.3838723,7.6744438,-4.0459238,-.6704148,.2163211,.1447924,.6948268],[7.3993767,8.2806604,-.29076,.2012248,.2235445,-.9417599,.1504152],[13.9335709,3.104821,7.7329988,.2523783,-.0427773,.4635244,.8483045],[3.2637722,7.5074536,8.026729,.2121528,.9461698,.2025005,-.1369215],[9.3372154,7.1973673,5.5345478,.825125,-.0846201,-.5537812,.0730376],[-.1758416,7.2415563,3.4474407,.3682692,-.1198905,.565965,-.7277965],[11.14468,7.1898818,-3.2625906,.1082268,.7913267,.0118113,.6016224],[-14.8746805,3.0987751,8.6285372,.4599311,-.010509,.8462687,-.2686676],[-12.0705738,2.2777047,11.201026,-.5498584,-.0792085,-.2669089,-.7874906],[-14.7273158,3.7912505,-5.7786464,-.0516353,.7918963,6887e-7,-.6084682],[10.3578889,3.9280601,10.8660537,.6229722,.6913636,.3612985,-.0581845],[-4.3301676,5.7722121,12.840572,.2180085,.2825617,.59295,.721832],[-7.6928393,6.2405937,-11.1403723,-.083566,.6329941,-.0487685,.7680864],[1.9185977,9.1913726,-3.8430305,.0153998,.0696054,.1367948,-.9880309],[-14.1844162,.7861451,-11.4658894,.0709958,.5164147,-.80376,-.2867843],[2.8725041,4.3609968,14.459256,-.0583394,.6598406,.1714524,-.7292537],[-11.4257198,5.8406396,-2.4383978,-.2736834,.4244909,-.6622156,.5535119],[4.3592933,9.1183373,-10.639533,.1039309,.9855818,.0286449,.1304086],[1.9241687,4.1020182,-15.6733945,.2309332,.4719974,-.3179443,-.7891766],[-12.1038891,1.6391208,12.0632642,.1264831,.3316393,.013712,.9347884],[-3.9037507,10.5182552,-5.2662153,.5059398,.7260681,-.2966111,-.3589873],[-3.4973926,4.1759991,-16.4745623,-.2180763,.8291875,-.3925045,.3329131],[10.660388,6.8115286,-9.9398547,.9478246,-.214161,.2165153,.0942584],[-4.534987,4.4239755,16.3669167,-.2662485,.4906636,.186542,-.8084325],[12.5969315,5.918489,-1.0094689,-.1063096,.5926545,-.0946012,.7927859],[5.9108319,8.7802076,-.2572138,.1539347,.5133965,-.0348527,.8435126],[4.5902619,6.718976,-4.2676001,-.0049454,-.1961055,.8467686,.4944705],[-6.7049974,9.1689393,4.5251206,.2006228,.6644805,-.7026099,.1567022],[9.5609875,6.7524419,7.5229952,-.2154999,.7851205,-.4529186,-.3633322],[11.4687303,6.5225224,-3.3732673,.090554,.219689,-.06048,.9694735],[7.370141,6.9652548,-11.9283991,.0333679,.5768935,.0695999,-.8131644],[-.699051,3.0338514,17.2988319,-.5354663,.0257464,-.0158098,-.844016],[-13.492487,4.6234097,-8.4514389,.5043819,.2697513,-.6743268,.4670294],[4.1308685,5.6920489,-5.5338317,.5102125,.1625002,.244695,.8083324],[-3.8334666,7.938745,-7.247763,.1705505,.55758,-.0208998,-.8121455],[-.9841943,8.2873918,4.7778418,.370332,.1085005,.9106929,.1473782],[-3.5943071,7.0686621,-12.6818897,.9477603,.1050832,-.1723878,.2469622],[14.0669717,6.3904667,1.1020659,.0843099,.0243321,.1558972,-.9838678],[9.7017009,6.4178287,3.3189439,-1134e-7,.6399796,.2052039,.7404846],[-6.7126511,5.567701,8.0791156,.0217915,-.9945806,-.1004539,-.0156049],[10.0024206,5.847582,8.3421023,-.11856,.2286308,.2278129,-.9390276],[15.4485435,5.6343794,-.2958594,-.1235636,.8060842,-.1875492,-.5475268],[4.1946123,2.267103,16.0708624,-.1955647,.6298618,.2271607,-.716538],[-13.3499231,4.7820454,-4.6917391,-.5047303,.6357169,.3071844,.4967384],[-4.2899812,7.2309553,-6.0706251,-.1690642,-.9580863,-.1442108,.1808071],[-5.008997,8.1910019,10.0562267,-.0860235,.9564846,.1702381,-.2208081],[2.5349154,8.8628826,-8.2695351,.3775024,-.076874,.9197603,.0749889],[3.0409338,5.3018547,11.8270562,.2396583,-.4588806,.8522336,-.0754345],[4.21828,8.5809754,-2.235241,.1840986,.7718283,.0270135,-.6079959],[-5.9232192,1.8530481,-15.4458012,-.2612514,.7199131,-.0258461,.6424988],[-6.6953104,3.9478038,-11.3120682,-.4191309,.6840303,-.1149123,.5858558],[-15.8680114,2.8290256,.2520819,.0990153,.8641049,-.0822667,-.4865705],[-3.0219069,7.8334935,4.8398153,.1785434,.6851085,-.0401402,-.7050797],[11.7940905,.4988687,14.2664255,.265995,-.6573402,.6515719,.2694522],[9.5330236,4.9728873,3.2451891,.6319407,.7404975,.0641003,-.2195575],[-12.8689588,4.2558571,7.321088,-.130078,.6979681,-.392735,-.5845336],[10.3263174,6.5347422,-4.576415,.9865223,-.1179163,.0781403,.0822415],[7.0824725,7.1331562,4.4022421,.074326,.6574134,.0496341,.748211],[-9.2814962,7.0517868,1.2471328,.1883574,.9666165,-.1694407,.0382597],[14.1227694,4.1022673,1.8645929,-.2190972,.1975332,.7632143,.5748747],[11.8536777,5.3885245,8.7909184,.0700226,.4843214,.0777985,-.8686063],[2.518501,8.3680897,-3.4094038,.0288456,.3395054,.2318735,-.9111195],[3.9652865,4.9927831,-14.9170732,.958972,.1058966,.1346016,.2259225],[.9070581,7.7115769,8.941824,-.4180549,.7897,.2621868,-.3645025],[-4.1209726,6.9405036,-7.2131743,.1914633,.3261129,-.0709264,.9230177],[16.7685755,4.5340069,-3.8255314,.0474353,.3661687,-.2363747,.8987755],[-6.0789431,6.8658218,10.4094769,.1249067,.3045486,.038816,-.9434733],[2.6798973,8.260106,-8.9400837,.0842933,.9608305,.066517,-.2554896],[3.5847544,8.3503514,.6201024,-.1318361,.2902855,.3517439,-.8801306],[-14.5271838,4.2490061,-3.09234,-.1707743,.539496,-.3971034,.7225573],[-11.2844936,4.9450664,-9.8268469,-.266281,.822237,-.2530452,-.4347285],[-16.3672894,2.4573972,1.136815,.971004,.0319372,.2102392,-.1092275],[10.3585305,5.7875067,-5.759796,.7217311,-.1244251,-.5851656,-.3481433],[-9.6916659,2.1675061,14.9735718,-.4393222,.2669545,-.0406388,-.8567846],[-8.6415161,7.920372,2.7029542,.1598335,.7116192,-.0889693,-.6783331],[-12.4526835,3.1750496,-10.370656,.276912,-.1610806,-.3670667,-.8732896],[12.2112751,5.4597759,-8.1682739,-.2997476,.8226903,-.2951546,-.3823818],[-4.6052642,3.9851387,13.8982296,-.1181062,.8479992,-.2708576,.4399823],[7.9953308,6.1980593,4.572212,.1429977,.6347123,.1958584,.7337107],[14.9816973,2.0460001,7.0922413,.3240038,.6718371,.0367411,.6650613],[-2.7891086,7.8299476,-9.5367882,-.2002304,.6224529,-.1454333,-.7425021],[-.9611175,7.427719,4.8725411,-.093649,.4573131,-.157301,.8702591],[-8.0463018,4.5021768,-11.8412571,-.2323,.7256954,-.632406,-.1395189],[8.8419838,4.4329324,9.9947777,.1067596,.4823123,.6030385,.626356],[-9.8657461,5.3454213,10.1291409,-.6150453,-.1116054,-.4265017,-.6537276],[4.8945227,5.1484356,-13.5763475,-.0061347,.9321818,-.2494013,-.2622944],[6.9722856,2.3412305,16.5435972,-.3066265,.4822,.5783257,-.5822395],[5.848201,7.9980639,-.0222365,-.0391694,.5168489,.1527377,-.8414298],[16.7388169,4.0050927,1.0511041,.143606,.062782,.2670034,-.9508654],[-14.9620408,3.2251158,5.705864,-.0193931,.9386068,-.0667214,.3379194],[-.6645891,5.0950437,15.0383274,.0699327,-.4261031,.8945854,-.115163],[13.1233141,5.9862889,-5.8651415,-.0332675,.3557778,-.0345819,-.9333378],[-10.1472388,3.8388693,-12.9778724,-.1452574,.7403463,-.3525446,-.5536245],[-3.7897303,1.3643281,-17.4160133,-.0173604,.6212826,-.2512697,-.7420041],[-6.7934175,10.8236475,-1.894441,-.1923686,.7260955,.1705651,.6377204],[10.0985489,7.6023761,.8444518,.2753568,.700073,-.0619655,.6559243],[-3.2967928,7.5449054,5.1106217,.4158009,.1009332,.8908611,.1526063],[10.572699,5.5687253,6.5436424,.1440054,.9347445,.2127137,-.2454954],[-9.9820318,3.3097358,11.260355,-.6640329,.0725801,-.071539,-.7407257],[3.666199,7.2540311,-7.9330714,.6572724,.1690922,.3228641,-.6596663],[6.8207554,4.6750027,12.9398476,.990282,-.0188237,-.0971017,.0977679],[-2.2088924,10.9980555,-.0911612,.2925356,.0643703,.9276711,.2229476],[17.3357029,.9072388,1.4679399,.2286948,.2286947,.6691056,.6691002],[11.1745138,4.2002778,-5.0185862,.5951579,.1391812,-.0456778,.7901451],[-6.2979007,6.5702944,-8.0695028,.1080634,.275673,.3501057,.8886803],[-.7768291,1.8570333,15.9143648,.1722042,-.933011,-.0888019,.3032333],[3.7529716,8.1161137,-1.7616212,.3803446,-.1063933,.9120315,-.1105306],[10.278162,3.9579422,2.5938764,.4551501,-.291426,-.8408708,-.0290789],[5.1827439,6.8015072,6.7936765,-.0675284,.4625006,.3914633,-.7926472],[-13.026142,1.0035913,-12.5049727,-.4264666,.8153072,.0892605,.3813567],[13.2160326,1.7994281,7.7191879,-.3013769,.1675343,.1968898,-.9177901],[5.745156,3.9419355,14.5019684,.0819006,.339333,-781e-6,.9370938],[-7.5734898,5.8138127,9.8095543,-.1377922,.9866038,.0553179,.0675737],[-.6016432,7.7780136,-8.958613,-.0069617,.7628163,.0411198,.645269],[-12.1565733,.4987658,12.5895758,.6120266,-.3541491,-.3541397,-.6120351],[-6.9064379,3.2340941,-12.3102684,.1870551,.7801935,.3326978,.4956014],[-14.4844055,3.4737866,-4.1273155,-.0682129,.9186806,.379628,-.0851795],[1.7982138,3.2357752,-16.4806747,-.2183901,.0516779,-.4180197,.880281],[3.6520439,3.9310755,15.3125502,.1715522,.7291153,.0583967,.6599625],[-9.6983566,4.6630563,6.3602509,-.1779103,-.4819943,-.0984434,-.8522548],[3.2594885,4.6631644,12.6811916,.2493766,.8300156,.2328,.4412364],[-5.2759334,6.1778195,-3.7964798,-.1361526,.5489637,.7290916,-.3853918],[15.7233516,.9988654,8.6757745,.0076219,-.0076188,.7070662,-.7070653],[8.5872919,5.2966648,-11.0624928,-.5842377,.2335516,-.2504773,-.735786],[-14.0607417,2.902459,8.3111077,-.156194,.0798747,-.2188347,-.9598619],[17.1536783,1.7195817,.5748458,-.0562142,.4148866,-.6984174,.5804501],[-5.9008019,6.6706178,3.9595897,.1474754,.1025128,-.8828695,-.4339166],[-14.399699,3.2041383,-5.8581629,.016756,.3310577,.0488115,.9421982],[8.2208719,7.8923564,-1.6646473,.0495422,.9486847,.0200255,-.3116759],[-.5462134,6.6378209,-7.5054876,-.1151455,.9499844,-.254297,.1400151],[3.8872588,5.080635,-11.7764975,-.1237822,.2417904,-.0147569,.9622877],[9.8609705,5.3898084,4.6272782,.1509903,.0560173,-.4389382,-.8839668],[.2968166,2.0388185,15.4601672,.2093281,.7359235,-.5254152,.3722058],[3.1506631,5.4278326,9.1980371,.3676989,.09831,-.3923354,-.8373802],[8.5096292,5.5707564,-8.3657875,-.0698083,.5825237,-.0821654,.8056313],[-8.9198732,3.1647999,-12.2243938,-.4626484,.7695959,-.0017483,-.4400858],[-1.3780305,5.1506028,-8.1174021,.1529806,.1146426,-.7339278,-.65177],[2.8184392,4.559319,-12.0806675,-.2552784,.4671339,.0948484,-.8412031],[-16.8478662,1.0090112,.4031166,.6513505,-.2658342,-.2800776,-.6531702],[-3.0703569,6.7697265,-11.803882,-.1128738,.8370481,-.0219686,.5349087],[12.2201971,4.8104096,4.3872087,-.1208293,.6724281,.1564245,.7132826],[-5.712733,6.0148219,-7.9893082,.3494354,.8642982,-.1937369,-.3055316],[4.566947,7.7540177,-1.8427563,-.1683524,.5266105,.0349711,-.8325358],[-5.6470972,5.9471067,6.8238737,.4375151,.4417508,-.5272015,.5792196],[-12.8074557,1.8884973,9.8887238,.2506063,.4654695,-.8285619,-.1844444],[-2.1628113,6.3528786,5.4935036,.1006519,.8576015,.0313619,.5033938],[13.9940202,4.1896632,-.4472146,.1933723,.8868301,.1558976,-.3896606],[4.6703387,5.8728212,-7.8450801,-.0426896,.0024798,-.2495969,-.9674052],[9.5663046,3.1748761,12.3977342,.3157593,.0020749,.3769136,.8707628],[8.4105548,7.4573037,-.5896131,.8880015,-.0456688,-.4567357,-.0275724],[-10.9932376,1.9977105,-12.5527509,-.0362851,.1110783,-.3699834,-.9216601],[-1.9019224,7.1136848,-10.6565951,-.083026,.9954749,.0347215,.0305092],[8.1817091,5.5097315,3.9503449,.5589585,.6149003,.4053209,-.3810223],[3.5982191,1.4458154,15.5866702,.1937917,.498299,.5274735,.6602383],[2.7043054,3.1511624,-13.896286,-.0308296,.0633214,.0366882,-.996842],[-4.2146106,6.5447922,-5.2890978,.7423384,-.1124708,-.6529886,-.0994476],[-14.2287397,2.204349,7.6135149,.6997756,.4491375,.5553592,-.0128759],[-1.8533902,1.4322642,16.3042412,-.6585157,-.1935997,.7271894,-.008475],[11.2824678,4.019887,-5.771091,-.0539473,.2091226,.6110501,-.761561],[.2883754,6.6928552,-5.7996514,.6646686,.7324261,-.0560669,.1364703],[-14.172908,.6355735,-10.2944312,-.2096672,.3724317,-.2345255,.8731163],[-14.9993911,.9338074,1.719277,-.2054079,.3420404,.8756,-.2722877],[-12.0487923,4.0568675,7.3816097,-.0517097,.9742818,-.2097953,.0639304],[9.2646854,2.8596069,11.0382841,.6574974,.4641588,.5222805,-.2819164],[-6.334394,5.0202543,3.0317087,-.4529406,.5967871,.4668612,-.4698197],[9.3180862,5.0629322,-11.5921425,.8444365,.0341376,.523197,.1096657],[-6.9337481,2.2571539,10.9338126,-.196039,.6531902,-.4673801,.5625541],[-5.1554121,6.1115637,-5.33253,-.3348949,.6222523,.4751341,.5243043],[7.0441618,6.6987639,6.2700512,.8282773,-.0322468,.5387393,.150588],[1.0304962,6.5185997,-9.2312529,-.1606728,.7766495,.1314405,-.5947464],[-15.8613507,3.2238504,-3.6090755,.6385055,.2214949,-.0974681,.7305825],[4.9325048,3.9951349,13.0827337,.6813461,-.0812225,-.7259347,-.0467892],[11.3317146,1.0030411,6.2605581,-.723765,.1521211,.659037,-.136725],[-14.0856284,.9978541,10.1812414,.6342341,.3126463,.3126422,-.6342352],[-4.8360486,5.2288713,2.5561323,-.1275803,.6934346,-.5805062,.4072889],[12.6073874,.7786278,12.6829393,.5885354,-.7350006,.2912956,.1689589],[-3.2174401,.9145832,-16.731748,.0207781,.2644416,.0109989,-.9641151],[9.136255,5.7990843,-6.5549943,-.6251997,.4813807,-.0673321,-.6106262],[-15.48884,2.5805384,-7.5963729,-.9049365,.0835247,.3104559,-.2788021],[-.9305714,6.5566041,-5.8015427,-.2688697,.4923898,-.7303774,-.3896282],[-7.7509921,3.6439553,-13.8471154,.3945706,-.5488247,.3609118,.6425326],[-5.3833867,5.9101147,5.4194807,.3888246,.5015753,-.7722187,-.0302633],[1.3611912,7.5236939,-3.3775672,-.5604014,.2215939,-.2131636,-.7690304],[1.4800035,6.0014032,-10.1756061,.9226243,-.3053168,-.1983425,.1273039],[6.4823768,5.8985228,5.5731997,-.1741573,.4031249,-.0916813,.8937304],[-7.6829563,2.6606587,-14.7570693,.4752515,.0643431,-.8702836,.1122604],[7.0880356,5.6543855,-10.243883,.03521,.9898734,-.1018054,-.0924472],[10.576187,1.969637,11.9481612,-.0553674,-.0968656,-.5356563,.8370327],[-5.0527232,3.3285871,16.1745815,.9348114,.2093162,-.1948993,.2105436],[10.1309499,4.4759395,-5.5297837,.7491608,-.5507408,-.2739798,.2457187],[8.9098206,2.2683889,4.4387815,-.1999189,.5653271,.0204041,-.8000133],[15.0532476,3.7188756,3.8463897,.1253789,.7346821,.5460108,.3826154],[4.7158367,1.2422056,16.3191734,-.7855356,.4482917,-.1882511,-.3827922],[-12.7592049,3.7260017,-7.4732189,-.270951,.014142,.0744521,-.9596054],[-.3193917,6.061459,-6.7378821,-.1043944,.9019583,-.0537921,-.4155471],[-.9136391,6.2242055,4.9337993,.704291,-.0463207,-.7035831,.0824585],[-12.3939306,.4015517,9.9566238,-.2515436,.6608523,-.6608544,-.2515383],[2.0949067,9.4311831,1.6484816,.1925658,.3712742,.1297256,-.8990245],[4.4383588,7.3275414,-1.8834911,-.1541327,.7197425,.0762742,-.6726039],[-4.098891,4.324515,1.9654233,.0593871,.8522464,-.378449,-.3562663],[-12.0345538,8.3169969,1.4594366,.2446174,.8797828,-.066161,-.402203],[-13.7817115,3.4088746,-8.3429272,-.1869377,.7177463,.189444,-.6434326],[3.1849482,2.9478481,-16.6187782,.2721153,.5267073,.0335254,.8046171],[12.0449986,4.6494766,9.132555,.6074314,-.7355578,.2459644,-.171707],[-7.7319079,6.3703324,6.3065499,.9208711,-.1091006,-.3636429,.0886416],[-2.6125631,4.6721763,13.1595872,.2734638,.3517433,.8951989,.0106342],[12.3565519,4.4277617,4.4805827,.1954377,.6933776,-.5432194,.4312125],[-8.6790245,3.2418985,-13.3393804,.7068393,.1644219,-.338356,.5990483],[-17.9497757,.9817395,-1.0479785,-.7071052,.7071049,.001566,-.0015636],[.0569612,5.3737765,-7.0923858,-.4187788,.6017524,.5954598,.3285515],[4.1022792,.91464,16.679451,.4327907,-.2935901,.5211818,.674438],[7.9794731,3.7614319,13.3172703,.001164,.7427232,-.098749,-.662276],[4.4024022,5.0114401,-6.0696529,-.1649769,-.0991209,.9442752,-.2670243],[-12.3874335,3.2202102,8.3246431,-.0057321,.6098116,.1520056,.7778118],[11.6071577,4.853868,-10.5095263,.2136113,.9340004,.0595403,-.2801223],[10.5778427,2.5283861,10.1175852,-.1106647,-.576592,.4970022,-.6389709],[-15.555696,2.5393175,7.0675987,.5297513,.5037565,-.4686866,-.495909],[1.0526054,2.8175178,-16.5943069,-.5949349,-.0305346,-.1365862,-.791495],[-5.8539773,3.37799,14.697395,-.0482568,.4024733,-.3991753,-.8224023],[7.9645761,3.328165,10.7972259,-.0073091,-.0647513,.571599,-.8179416],[-2.5900916,5.6655017,5.7110645,.2128594,.8388078,-.1400259,.4811291],[-7.3577943,4.2353725,8.2346945,.2915428,-.3307811,.7344488,-.5159182],[7.7757298,2.9811466,-14.9142296,.359851,.4185411,-.0758341,-.8304094],[2.7419999,3.904624,14.5619462,.1689394,.1373631,-.0649975,.9738409],[-13.7466679,2.8321104,-8.5620375,-.071324,.9383073,.2595025,-.2171421],[-2.5711128,2.0633583,18.0040845,.8502329,.4734339,.2211615,-.0636555],[6.6720092,5.9126029,-7.5885077,.2245838,.5423165,.5719266,.5730226],[-14.2789072,4.0561698,-1.1295961,.5398505,-.7128105,.3125308,-.3206043],[-8.337491,.4210013,-14.0531693,-.1546786,.6899823,-.6899817,-.1546743],[-8.560955,3.3729007,12.5612059,-.0585818,.1640683,-.8260172,-.536046],[-2.1773539,3.7148751,13.9459541,.6568914,.7337917,.0646178,-.1608349],[16.8661289,1.0356653,6.9549427,.8024183,-.2137179,-.5386396,.1425373],[-4.3972604,5.8649628,-5.1429098,.6311174,.4661344,.3689415,.4982887],[-7.4168694,1.5934927,-16.0920803,.6041181,.2511139,-.083904,.751627],[13.9358397,.75337,1.6729472,241e-7,.6714983,184e-7,.7410061],[-11.3504736,7.673946,-.4565498,.0681147,.1831724,.8093197,-.5539042],[12.1898046,4.8020396,-5.9626412,.0658291,.7395756,.6539666,-.14499],[-13.1446836,2.2058832,8.3968949,.6761034,.6432785,.1646451,.3193257],[-14.899538,2.1891329,-7.8173409,.1547768,-.4462071,.8352235,.2816827],[7.6001024,5.6157813,-6.4020443,.0777389,.2515293,.0745119,-.9618408],[11.7722044,.4987662,7.7499571,.6006138,.3731778,.373182,-.6006136],[2.6524766,7.049599,-4.4406163,.2906672,.8669803,.0936174,-.3938192],[5.8604496,4.6975448,-13.0854971,.5728355,.0708338,.8125496,.0812723],[-6.7879021,5.4177396,5.3668114,-.4825184,.3424594,-.6409352,-.4889782],[3.3157501,7.678183,5.218558,-.6460092,.4877652,-.0921184,-.5798892],[7.4008026,7.0789351,-1.9059937,-.0417121,.7084565,-.694912,-.1159605],[-8.4655,8.9723357,-3.8510082,-.2815351,.6479865,-.7056011,.0545762],[-1.9070766,6.5148349,-12.8334475,.4186079,.496032,-.4909789,.5810848],[15.2013344,4.4173835,-5.1949151,.6689428,-.0926809,-.2473165,.6948096],[-13.0211255,.8503238,12.5666629,-.2276464,.1889802,-.1504833,-.9433018],[4.6943884,5.5191264,11.0608149,-.2861767,.9041174,-.2752674,-.1578054],[-15.9428253,2.3501666,-6.3167286,-.4258141,.1383931,-.120565,-.8859988],[-16.7366155,1.0962477,4.8375024,-.0115476,.5539664,.2450682,.7955687],[-8.82524,6.5561114,.4162213,.1999449,.9668733,-.1556474,-.0308527],[-11.0485986,2.0545696,10.0843535,.8549714,.3267848,.0611859,.3981104],[-8.2204065,5.5640297,3.4214048,.8844065,.4463891,.0499562,.1267528],[-.7177854,9.0802143,-.8334001,.5733732,.2151903,-.5433917,.5741618],[7.1272583,4.8883929,-10.5690432,-.3218694,.5407444,-.6462429,-.431701],[-2.1475046,6.9177743,9.2412695,.6125684,.2504431,-.4342163,.6111419],[10.1791,6.0152702,.0943401,.5018885,.2261555,-.3918793,.7371514],[9.7360001,2.1748815,11.1410246,.6156269,.2488739,.2873453,.6902883],[-9.9089707,5.3643623,-7.3930406,-.5156612,-.1976919,-.1574282,-.8186744],[4.517212,2.6328339,-16.2311998,.0617166,-.2437327,-.9638677,-.0880022],[-3.2524109,5.6181092,9.6342459,-.3749071,.4965095,-.6484877,-.4386192],[-2.8694868,6.008944,-11.2839013,-.6143729,.209357,-.3625249,-.6687984],[9.7226124,4.6450796,-8.8943024,-.6176793,.2490614,-.146837,-.7313546],[-11.778259,7.598776,2.1659398,.5277614,-.2549063,.0338119,.8095353],[6.0979605,5.9504633,6.4012132,-.538696,.1314196,-.1766394,-.8132245],[9.1390969,3.8268541,-11.4710828,.2471509,-.5744182,.7271945,-.2831049],[4.0481116,3.1609223,13.80785,.7233868,-.2305082,.1614507,.6304848],[8.6420705,2.0995034,9.4392524,.7105569,.1581235,.3285854,.6017787],[-13.909655,2.0073086,-7.6768787,.4183014,.2820094,-.0039631,.8634112],[2.529175,4.0356005,7.6273703,.7420081,.6352087,.204811,-.0631374],[-3.261757,8.7856153,.2114378,-.5545034,.1460227,-.0805105,-.8153045],[12.3457661,3.7455652,1.9207319,.4367781,.5479623,-.4970322,.5117824],[1.8387391,7.4384451,2.4534919,.6421944,.7055474,.1493984,.2597486],[3.6069294,4.2699583,-4.7747005,-.3062431,.9497756,.0643466,9952e-7],[-5.1361299,5.3269463,-4.9970021,.1542727,.61844,-.742785,.2049446],[-2.3871355,5.0473237,10.0885291,.6844343,.6810877,.0617673,.2526935],[-8.4120953,5.4132298,6.0789677,-.1682673,.6221292,-.0386069,.7636432],[4.8722271,1.4375757,-16.0257472,.1416385,.739353,.0105003,-.6581682],[-6.4885446,2.6491964,-12.6955819,-.2151273,.8977742,-.3779975,-.0695675],[-18.0418225,1.0018258,.5829753,6e-7,.9304169,8e-7,.366503],[-13.5674037,1.6534556,8.6427989,-.9888423,.0497454,-.0985562,-.1000151],[7.1536083,2.898654,-14.1717968,-.1102869,.9537267,-.0756611,.269291],[-.5005309,1.6708413,17.6636765,.6467226,.6975612,.3060001,-.039014],[-.1857242,3.3254462,-14.6345505,.3878997,.6656233,.3642799,-.5232396],[4.5435605,7.2983327,.7277887,.0446213,.603593,.0022443,.7960398],[-17.1419097,.4986542,6.3288961,.1107825,.6984027,.6983642,-.1106724],[7.6657261,4.5308284,8.6058167,-.20641,.8311372,-.0956073,-.5074102],[10.2735376,6.2343621,-3.8736486,.1119228,.9800031,-.0860325,.1402343],[14.652329,2.0004992,8.7430356,317e-7,.0923692,212e-7,.9957248],[-10.609757,4.084833,-.8217682,.9464265,.0014522,-.15494,.2833167],[-10.2779379,2.141506,-10.8031912,.4217624,.1994372,.8744366,-.1330483],[3.6873522,5.3977856,9.7835979,.4018854,.0872686,.6160966,.6717867],[-1.7622448,5.2380766,-3.0195601,.8725637,.1821838,.3390593,.3007997],[-4.7825474,4.8852867,3.7145672,-.1584729,.9240193,-.345946,-.0373643],[5.2717729,4.8236003,-6.7377954,.5967083,.4469725,-.6338879,.205769],[8.2030185,5.9744114,1.8348772,.4326679,.2380325,.7238776,.4818094],[-3.6731279,4.1606046,10.8133564,.1756709,.9198624,.1722345,-.3054967],[-2.0438635,4.3739333,-10.3863392,.3719298,.6969723,.0162297,-.6128903],[-3.3032281,3.8188441,12.1363802,-.4103995,.5892479,-.6591628,-.2233013],[12.4559695,3.2199302,9.1210257,.076413,.8586914,-.071517,.5016926],[2.9577162,4.2415525,11.6043027,.2979925,.6690835,-.5124021,-.4482988],[1.5880966,6.4310007,3.3744278,.1373447,.8383765,.0644434,.5235535],[1.3187017,6.5224075,-.670579,.1287569,.3506195,.1138011,.9206177],[4.9287688,5.1901308,7.6533752,-.1210908,.8385107,-.4775896,.2326907],[16.633362,2.4725588,-2.1182862,.630686,-.1549454,.7511885,-.1180802],[-3.0210419,.333378,-17.2954941,.2236155,.2236191,-.6708173,-.6708165],[-6.3644956,5.741074,-6.5620797,.6791635,-.1247774,.706715,-.1540179],[8.6153206,4.51092,1.3869364,-.2828639,.5294476,-.3409544,.72348],[12.4451193,3.130082,1.4525467,.3246885,.9123162,.0451347,.2453963],[12.6740306,2.0919721,-10.3323539,.6242398,.118884,-.5441971,-.5477598],[-11.860322,3.4208386,-5.7459168,.7948062,.2632766,-.4528826,.3063755],[-6.5431062,3.0959171,13.871859,.809805,.4467339,.3488021,-.1515976],[10.5591356,3.8485741,-6.2544583,-.1393199,.7576893,-.0249922,-.637081],[.5674751,6.4288911,4.9354726,.6235725,.0869128,.7760318,.0371238],[-2.0432645,5.3434891,-6.3026045,-.2688362,.8927849,.0680013,-.3550184],[-8.5965124,2.2431754,-13.1967115,.3454811,.2884084,-.5256079,-.7219416],[-4.3455807,1.7365593,16.8591682,.2866873,.2039535,.1483589,.924231],[-13.3809849,2.2480595,-9.3238897,.3897603,.0333318,.7137703,.5809543],[-13.0168393,.6829003,11.2996982,.1047412,.3695078,.2518799,.8882848],[10.7584805,5.4745669,-3.2156284,.7549147,.6079315,.0926169,.2279149],[10.8757757,.4986342,13.8169636,.2822671,-.6483244,-.6483252,-.2822681],[-6.3517851,4.8866088,-8.5919888,.4824369,.322312,-.6202808,-.527846],[-3.5754738,2.8611162,-4.0085959,.2414852,-.3771953,-.8850519,-.1268534],[8.3043765,2.3555605,-12.6845894,-.1105932,.2300591,.170979,.9516345],[-4.7813076,3.6818176,10.2351034,-.1258555,.6916631,.0331405,-.7103972],[-12.9569028,3.4732089,6.0156862,.0501432,.2166221,.1286246,.9664451],[4.4626894,3.6511579,3.7874978,-.0152269,.9895689,-.0930245,-.1089406],[-8.9037373,3.0722114,-2.2087399,.0122614,.9836311,.1741493,-.0446272],[2.6941787,2.3522768,-4.2209677,.1361011,-.1469903,.9056573,.3737047],[7.816034,2.0718555,-13.5288326,.4350772,.1867979,-.1000443,.8751032],[5.547423,4.7742195,6.1082009,-.0737824,.8054493,-.0584505,.585142],[2.4506805,5.9954707,-6.4180042,-.0812274,.0127867,-.6637321,-.7434369],[-17.0227741,.4517999,4.5073338,-.3209337,.6993418,.2664154,-.58047],[-4.2260919,.3598932,-16.7255974,34e-7,.3454531,-6e-7,.938436],[-3.2096135,5.4735977,-7.9092314,-.0323611,.8202708,.0752526,.5660792],[1.6401654,5.1532633,-10.3862094,.0297637,.1431991,-.0566182,-.9876247],[-1.5378839,4.0001546,-2.3755015,.3523877,.9164844,.1715369,-.0803385],[-12.3110434,3.98437,-2.0953733,.0253622,.970562,.0976261,-.2187129],[13.0309882,3.9218373,-4.1794376,-.2649267,.808073,.3671414,.3768806],[-12.656106,1.8647977,-10.8027296,.1634654,.2252075,.9522171,-.1258699],[7.4271154,2.8880351,12.8420124,-.0729253,.9885502,-.06666,.1140474],[6.7805412,5.0765538,-5.7652043,-.4813603,.3808254,-.3574677,-.7039042],[-14.7663108,.6216577,8.0118604,-.0949636,.6273967,-.19432,-.7480608],[14.2583542,3.1622715,-8.3138771,.2490282,.0785419,.9640896,-.0484496],[4.7040985,6.5570696,.4984736,-.0096832,.9402827,.171695,.2937608],[-9.2484709,1.8559803,14.3239295,.4592484,.5036712,.2263495,.6958248],[1.7173859,6.235494,1.3799267,.1140669,.1058071,-.0731642,.9851094],[12.6524652,3.655321,-6.5374752,.0695509,.5091657,.0622034,-.8555955],[-1.4017917,3.6233161,10.608355,-.4565157,.1180354,.0744599,.8787018],[-14.2734421,3.2010433,-1.8227272,.0692862,.0859275,-.1008959,.9887547],[5.9211535,1.0556464,-13.7359695,.3096592,.7029989,.6017852,-.2185367],[-14.8100586,1.3088161,-8.0178468,-.2275113,.6010641,-.1786039,.7450243],[-8.8188525,5.2863298,-4.8641334,-.0933286,.2998625,-.0167311,.9492588],[-6.8742071,.5536047,-16.0861587,-.1563031,.9271727,-.0203728,.3398603],[-.8114457,3.0907021,-14.6389694,.2132703,.7534026,.1256816,-.6091834],[-6.7979653,5.1503,6.3029997,.1461527,.0459249,-.1521104,-.9764183],[8.3256855,4.6581764,3.4588177,-.1223614,.7011006,9354e-7,-.7024848],[-1.5935766,5.5123854,-4.0175157,-.5629832,.3078396,-.2201226,-.7347317],[11.0237598,1.9139026,10.0535479,.1617299,.2245606,.9116355,-.3038695],[5.7938857,3.9283149,-9.4322586,-.137761,.6393495,-.0111751,.7563923],[3.9688281,4.016759,-5.7382893,-.3096131,.5892391,-.0026274,.7462775],[-11.2789184,2.3883275,-7.8109078,.971029,-.0545051,-.0270381,-.231086],[-9.0366306,3.6378567,3.6470797,-.6277125,.0418554,-.1667474,.7592236],[4.1095825,3.9190349,-12.0238693,-.2673085,.2973784,.0444697,-.915497],[10.180312,1.3379631,10.9872063,.4639263,-.5841797,-.6618839,.0735949],[-.291679,4.9455752,-1.5698947,-.7083228,.4927228,.5034101,.0456213],[-5.1068874,2.8689652,12.7040622,.6029281,.2505889,.5811197,-.4857806],[12.3553314,1.8798941,10.2773544,-.1071635,.7235793,.045647,.680342],[13.3760366,3.0841296,-6.6455998,.9805736,-.0784472,.1785759,.0207859],[-3.2507787,4.0745568,-1.5389339,-.6563584,.6363948,-.2944203,.2784097],[5.9817276,3.7159429,7.6811752,.5821854,.5428668,.0701891,.6011899],[-12.4782128,2.8072173,-3.4238496,-.1006128,.8875738,-.3849209,-.2322191],[18.1510934,.9988544,.0930193,.6862915,-.6862903,.1703073,-.1703085],[.3513115,2.3181412,2.8749316,-.8168721,-.4120833,-.1289433,-.3824669],[6.7839737,4.0829916,-7.1066179,.1452025,.4291788,-.0225249,-.8911871],[8.2095638,4.06776,3.0890986,.0655677,.2248147,.1032261,.9666973],[-3.6477469,4.7161849,-8.9313943,-.0697123,.4409088,-.0429265,-.8938104],[-1.7516677,1.7532803,-16.0091171,.018168,.2737014,-.3650884,-.8896449],[-9.7892218,4.8978877,5.0161142,-.0286783,.8871372,-.4056371,-.2182286],[15.9889301,1.9017619,-3.4367384,.663864,.6511749,-.2169544,.2969623],[4.7011099,.3333553,17.5549488,-.7058749,.7058745,.0417222,-.0417254],[9.6497011,2.4528217,-11.3931837,-.3029975,.5766198,-.7529996,-.0932397],[-4.7609138,1.6779902,7.9101501,-.1744616,.5325833,.0563496,.8262826],[7.1299752,4.2544838,1.1602883,.3801369,.8212932,.3131518,-.2879398],[7.4358697,2.3185833,12.0270624,.7895642,.2000881,-.5751445,-.0759075],[3.1910037,2.5322002,-13.6167044,-.2726425,.3010965,.0783858,.9104189],[-1.41346,1.4154111,11.0589695,-.056438,-.2067438,.569542,-.7935324],[-10.0788171,2.9661397,-3.9322913,-.1940728,.9755236,-.1033226,.0037384],[8.9172422,3.1373376,-7.2829308,-.0782065,-.9791928,.0697745,.173772],[-3.2583132,1.304633,16.9362939,-.3194193,.6696496,.085251,-.6650361],[-11.8214861,1.9724146,-8.2125481,.2372202,.2212734,-.0068439,.9458952],[10.452713,4.1372366,5.5679674,.8464324,.402967,-.2217047,.2683593],[.1275083,5.4821668,-4.1945353,.174227,.3518319,-.0715517,-.9169186],[-7.3606815,2.1205845,14.6819382,-.1212004,.8946878,-.1451243,-.4047013],[-1.1082127,6.9179053,1.5436357,.5390778,-.6104029,.2865206,-.5046873],[-13.9548894,.6684351,8.1951326,-.5859873,.3252902,-.5955203,-.4429003],[6.1627998,3.1203961,14.3852272,-.7578453,.0458582,-.0019001,-.6508179],[-5.7822247,7.3796635,-.282746,.3490587,-.1895872,-.9078207,-.1344483],[3.1252201,6.5053496,3.3984375,.679104,.6807186,-.2492421,-.1154054],[-8.9567966,.9194451,-14.9831734,-.1488711,-7e-7,-.9888566,2e-7],[-10.3054881,4.4230579,5.8016018,.9786911,.027729,-.1201519,-.1641902],[-3.7327189,5.3973346,5.9735775,.6777907,.159659,-.4869526,.5272438],[16.2428513,2.6612842,2.6509333,.7967307,-.2933256,.0487151,.5261246],[-3.5541017,3.7201726,-11.0903368,-.2600926,.0384446,-.6601629,.7036042],[13.8163662,2.0575004,-8.3652668,.0251514,.4682517,-.0888383,-.878758],[6.9203696,3.8714244,1.9903426,-.2337614,.1002256,-.6815541,.6861446],[-10.9690278,.8283259,-6.8776655,-.6374879,-.3060552,.3061121,-.6373655],[-2.0025003,3.777332,-4.6201953,.4233731,-.6136058,.5944764,-.3013983],[8.6799326,3.9739983,7.7710795,.272871,.6441146,-.5414284,.466383],[-6.5216613,5.6359425,1.1989697,.9217612,-.2244767,-.3104098,.0601016],[6.9651437,1.585163,-14.7916117,.7059655,.484145,-.2297986,-.4630432],[5.6474919,3.1415887,9.9632645,-.2273096,.5028224,.8337226,.0201631],[-1.4281987,.7225751,11.4918113,.6602263,-.2532221,-.2532363,-.6601903],[-6.3016391,4.3144858,7.6756211,.1055919,.6407585,.5885143,.4815909],[-13.3811197,.3325928,8.725028,29e-7,.6159743,-16e-7,.7877663],[.4532686,.4367212,-12.3854704,-.4113742,.5751308,-.5751262,-.4113705],[.04226,5.4675441,-9.7441082,-.0485606,.2311505,.0416375,.9708129],[-13.6045179,6.2320948,2.6905398,.2586492,.7137197,-.544727,.3563388],[-6.6337986,2.4255092,12.3542566,.0358067,.3809109,-.7507063,-.5385766],[15.9277401,1.5897912,-5.3885226,.1269128,.5673266,-.1296556,.8032578],[-.1396717,3.7801337,-5.1469979,.4654832,.3311008,-.4853057,.6619487],[11.5605807,.8812739,11.177172,.2217715,.4994202,.3397428,.7654879],[10.3894034,4.838036,-3.2110284,.3524595,.0209629,.9251018,.1397123],[-.6887497,5.5997906,1.4510399,-.0725083,.9714323,.1451501,-.1731856],[-6.8771702,4.5404772,-5.7293133,-.0379893,.9554854,-.0869087,.2793766],[2.5281383,5.2521374,-7.864252,.0794853,.3220768,-.0357237,.9426942],[-3.2448266,2.9490076,11.4515547,.3823803,.8384144,.2439818,.3021912],[-13.9875859,2.3256029,-.5821102,.1056211,.4227158,-.0588538,.8981602],[-11.6431296,1.610855,-8.4490626,.5923242,.144767,-.7699827,-.1879393],[-2.6830938,3.3308888,-6.7364869,-.0551491,.0160538,-.7771354,.6267068],[8.0211749,1.8692176,8.4536083,-.1653872,.2988362,.4552668,-.8222385],[-7.2787102,4.1526454,-4.8017561,.6095752,-.0193865,.7850527,.1083259],[-8.1945401,4.1420721,2.0559852,-.1964031,.7954481,.2982967,-.4895991],[8.7795832,3.3191105,-9.3840207,.9391323,-.2983581,-.1559018,.0686119],[3.1749711,5.9366629,-.1812569,.1204298,.4152589,.1226382,.8933178],[-1.8084063,3.0702778,13.114758,-.0897789,.941005,.1424703,-.2935157],[-15.759073,.9022718,2.9398036,-.4210798,.4210261,.5680876,-.5680716],[-12.2524738,1.2900698,-10.5075522,-.0860854,.9111168,-.2431062,-.3214884],[8.9233064,3.6311007,1.7444305,.3719092,.1608943,.9137045,.0306715],[-.8442914,3.496407,-2.8282495,.521912,-.0453457,.570708,-.6323322],[-3.6979763,5.6057452,.6460119,.0685039,.6719973,-.0153343,.7372189],[9.6711322,1.0463212,10.5383694,-.3502206,-.1683752,.830686,.398693],[3.9094809,3.8382355,9.2762028,-.1828904,-.0600063,.5350065,-.822629],[-9.9556448,3.610346,-.0793919,-.2812062,.0329139,.0274733,.9586892],[.8338638,4.3926509,-8.9957131,-.0552495,.4029907,.0321538,.9129688],[-5.7345131,3.685173,-8.3109038,-.0315899,.0760663,-.0887646,-.9926414],[15.6177438,.8295356,-8.2875409,.3988051,-.2105154,-.8875283,-.0945055],[7.4774559,4.4820521,5.7607625,-.0848303,.7538375,.1933766,-.6222044],[17.7080054,.8865964,-1.5417151,.0333802,.9018256,.3780703,-.2065412],[-7.7295374,1.1643527,10.8724544,.1709773,-.1043937,.3313027,-.9220126],[-8.5824678,3.3992845,1.5160575,.2126138,.1992904,-.952599,-.0873717],[13.552078,3.7602327,4.7068355,.0996086,.4995886,-.1309638,-.8504927],[-13.872026,2.7798278,-5.0863179,.9514043,.1084372,.2879452,.0126016],[-2.8538356,4.0898867,-14.2342158,.2302998,.3405491,.9032126,-.1232691],[3.9779068,5.3314675,-.0305314,-.1631831,.6182775,.0539318,-.7669391],[-2.6029922,4.9056282,.1315135,.0565331,.3207589,-.041449,.9445632],[2.8447732,4.3047554,-6.4644787,-.0295583,.1875337,.0418215,-.9809222],[-3.769809,3.6367309,9.0270582,.5184725,.2157181,-.8170122,.1309313],[-9.3716764,2.5250219,-3.0020211,.950609,.2536476,.0949992,-.1515937],[7.9533452,1.2041999,-12.1578262,76e-7,.1679231,1134e-7,-.9858001],[5.493839,1.9994775,11.4320465,.220031,-.0317483,-.9745642,.0283379],[5.6971493,4.2084725,6.1071057,.5845572,.0882012,.8058814,.0326905],[1.5053028,3.896738,12.8377977,.650326,.2053145,-.7298044,-.0480375],[10.7443423,2.1210202,-10.4871697,.031042,.6886865,.0555811,-.722259],[-8.5465813,4.9747696,7.496284,.2446208,-.3044017,-.920569,-.0072832],[5.2561078,4.4747585,-3.3632294,.3314373,-.139196,-.0231995,.9328642],[-2.6219203,2.3001155,13.7905412,.6140978,-.1295467,.7704138,-.11209],[-8.3267784,.9847905,14.2534294,.6979232,.6979169,.1136107,.1136123],[17.6670791,.4985589,-3.0007841,.5717305,.4160784,.4160829,-.5717325],[7.7111396,2.2364604,10.2263834,.6090875,-.1205771,-.7129785,.325784],[-15.486568,1.6217415,-3.8725335,.0379067,.0552308,-.0383151,-.9970179],[-.2753867,2.9722669,-8.8848235,-.1221739,.6209192,.626181,-.455445],[-2.2212947,3.3352187,-2.7213045,-.2590843,.619524,.1270792,-.7300111],[4.8667764,3.9766039,.5363475,.435325,.3108809,-.5601423,.6325234],[-4.3916009,4.5134437,6.216153,.5923145,.3662334,-.6290045,.3455285],[5.0674616,3.5759646,-7.1283646,.1154216,.2526254,-.4114365,.8680888],[-7.6746757,2.8947213,-2.8839145,-.2677565,.7262018,.2998995,.5576717],[-16.1881728,1.7623946,1.0721681,.4168379,.0197208,.8990013,-.1328682],[12.6403551,3.5418096,-3.6365633,-.1894001,.1906006,-.2701042,.924577],[-.5198561,4.2251722,-.4444101,-.8787426,.0562352,-.2753919,-.3857569],[3.0362437,3.1553192,-11.934837,.9186113,.0519576,-.0880427,-.3817095],[-11.0937538,4.1600423,4.4540095,.3480104,.1123035,-.9272866,.0801014],[10.557495,3.0014481,4.7000975,.7696485,.5152822,-.1537714,.3442089],[-13.9254825,1.2096526,-7.5776816,.4657612,.1397922,.2939983,.8228546],[6.5387073,2.2968158,14.3076207,.697345,.034833,-.7120547,-.073991],[-10.2097183,2.0709048,-2.0746559,.0212711,.3964955,.8221635,.4079045],[-4.7728048,2.749545,.0055749,-.4206616,.2901215,.234832,.826878],[4.9104201,3.548986,2.3028877,.5612534,.0078333,.081102,.8236235],[-8.1311844,1.4805718,-6.8992113,.4957928,.7090117,-.2456113,.4372265],[14.3559592,2.4202466,-3.3970512,-22e-7,.9327518,-541e-7,.3605191],[-5.7993171,3.1254699,-11.7530582,-.4148294,.259423,.1294366,.8624746],[-11.5735949,1.3942393,-5.7085731,.0272241,.8597271,-.3914517,.3269459],[16.4541759,.434886,3.4126036,-.0538215,.8896589,.1089575,.4401574],[-9.1648696,4.2250547,8.8503921,.1378575,-.7464877,.6501848,-.0317974],[-7.6796736,2.960019,3.82061,.0072267,.612317,-.3153804,.7249489],[7.6929603,4.0430527,5.6838226,.7513221,.0855401,-.6252724,-.1929571],[-4.6397152,1.6224692,14.5348128,.2094222,.3935804,-.0879552,.8907866],[-5.3037202,3.6234021,-1.8543629,-.6490592,.2584283,-.2989592,-.6500465],[1.1811917,5.5890916,4.7900865,-.0772238,.7715678,-.0543689,.6290975],[-4.6157855,2.6730204,10.8118407,-.0994759,.3427611,.003021,-.9341361],[6.7628527,1.2041712,13.1355009,843e-7,.54678,467e-7,-.8372763],[-16.566767,.4986343,1.4829129,.5083344,.491523,-.4915241,.5083359],[5.2655334,2.5336411,-5.9268642,.2148935,.1046067,-.5573912,.7951058],[10.0151437,1.5654512,-10.8899405,.0585775,.9723496,.0235493,.224834],[5.6080489,4.7910922,-.936825,-.0262501,.9940949,-.0433353,.0959599],[2.2447753,2.3341633,-13.9930314,-.4520028,-.2695429,.1557969,-.8359231],[8.1832237,1.7190474,12.0181513,-.0558468,.8477707,.0027923,.5274071],[-2.1672769,3.5128089,.3642242,-.6498908,.7311073,.143973,.1496524],[-11.2558978,2.5916112,.7688403,.0516693,.9242738,.3197901,-.201947],[16.1441612,.54126,-5.7923841,.1381527,.6381467,-.1175188,.7482459],[-6.4468229,2.9414229,-4.4256482,-.1004031,.7988752,-.5533241,.2134247],[12.0248121,3.8194786,-1.3640506,-.6080586,.4050841,-.3278852,-.5988846],[.3058716,4.389512,8.5681821,-.1602657,.8726487,.1118568,-.4475345],[-7.3128637,1.6167903,.9604675,-.192903,.8459788,.1439382,.4758047],[-12.9590847,.201517,-11.1678912,33e-7,.795587,-44e-7,.6058394],[2.3222602,3.0058063,1.1589839,.3097416,.7913822,-.4409022,.2887553],[-1.1868327,3.0957494,-5.4779294,.6936826,.5790834,.2456147,.3509135],[3.1136585,3.7556692,-7.5833213,.042793,.1894162,-.0278482,.9805686],[-5.2179399,3.7520305,6.38671,.1679206,.679254,-.1920727,.6881313],[11.4592819,.2885793,-11.9566545,48e-7,.1729809,-16e-7,.9849252],[5.7913213,1.1863159,13.7872877,.3619684,-267e-7,-.9321904,-208e-7],[2.7050829,1.9666755,1.6634387,.2486879,.7593684,.0355954,.6002057],[9.2420914,2.876515,.5566247,.1940466,.1678648,-.2734695,.9270285],[-17.3037061,.60167,-4.8644695,-22e-7,.5099616,12e-7,.8601972],[1.3235742,3.0457175,-8.7846855,.2584563,.7678432,-.1748205,.5595131],[-4.6364961,3.139982,1.618868,-.279168,.0879305,.5729412,.7655532],[.1845759,2.926244,1.4444007,.0182957,.1890731,-.3198808,.9282203],[-11.2982702,.4789134,-12.8970861,.1017056,.4852719,-.8665765,.0566776],[-1.3443382,3.0281045,-.8712887,.3378688,.3975498,-.8501976,-.0704475],[-4.1253889,1.9176284,-14.8389876,-.2479181,-.3687341,-.4184944,.7921074],[7.0043049,2.2473326,7.5810035,-.5585613,.599537,-.5492043,-.1641319],[7.9728464,4.1109432,-4.3645361,.181532,.5084509,-.0207413,-.841483],[-1.4287701,4.134628,5.5964931,.1803704,.6141601,.1284797,.757474],[-10.6167412,1.614562,-3.8965733,-.0500424,.6908383,-.3430231,.6344867],[.1321004,2.7637309,-6.2247121,-.5130942,.6024594,-.4912524,.3639342],[6.6996827,3.7947013,3.7970428,-.0746952,.7964392,-.0574208,.5973341],[14.0223439,.998716,-10.5125146,.7023334,-.7023341,-.0820188,.082021],[-.936299,.2015165,11.7433598,45e-7,-.3842155,2e-6,.9232434],[-12.173252,2.363269,-.0823399,-.1700287,.7460205,.088052,-.6378014],[3.5193048,1.078846,3.1182641,-.4028978,.6013965,.1116466,.6808308],[6.2902546,1.8580764,9.6160763,-.193859,.9099973,.3177482,-.1826466],[-.7375854,.4987319,3.2840797,.2169152,-.2169197,.6730136,-.6730128],[-5.6205201,3.1149274,5.4758907,.7570989,-.1894893,.6014623,.1706989],[-3.106653,3.3098075,-5.1951237,-.0056752,.2490553,-.1100641,.9621981],[-4.1570573,2.0495214,-12.939887,-.1083016,.6949853,-.7064412,-.0787847],[-.5701447,3.612781,7.3528628,.1371222,.2388617,-.169556,-.9462523],[4.1960391,3.5724799,-4.5063245,-.2139383,.6483651,-.7263415,-.0792529],[5.4706833,3.6105091,-.3406036,.0308509,.9713271,-.2225983,.0776006],[-9.7917438,1.0391526,-5.962823,.6867088,.274147,.1689654,.6517094],[4.4529309,2.8029876,-8.1036758,.6534049,.2275757,-.0870961,.7167187],[-4.1092315,2.8150084,-1.4891037,-.5742619,.0966105,-.8100661,-.0684295],[-4.818181,1.3127744,16.0580883,-.5523387,.4415579,-.44147,-.5523159],[-6.3594766,1.6471077,1.1235585,.9605807,.2404605,-.1394647,.0036118],[-8.4537546,1.9062147,-8.4206061,.3794501,.255175,-.4217387,.7829686],[-1.7745256,3.1309617,-6.8227324,-.0362697,-.6825519,.72089,.1145644],[1.0681068,2.2655752,-15.8278468,.0651119,.5368515,-.1703248,-.8237356],[6.8519701,4.0170999,-1.8708425,-.1032313,.7799117,.0380341,.6161448],[-12.4794283,1.8157815,-4.0924969,.1978903,.95742,-.2028695,-.055048],[1.8944645,5.0780033,5.2939252,-.0918029,.4835632,-.0218736,.8702071],[13.2837715,.7939351,-7.9494729,-1295e-7,.9969021,-285e-7,-.0786529],[-6.0492011,2.6379559,8.631945,-.0333428,.8815779,-.2729443,-.3836796],[-5.0658509,2.9609794,-10.3916031,-.4233551,.5782484,.3866598,.5804252],[2.9943111,.4987318,8.103972,.6359124,-.309221,-.3092171,-.6359108],[3.2053211,2.4747723,-.005543,.0671685,.9891846,.1292855,-.0169544],[-10.7317798,2.2019989,-.9591,-.0502717,.3565981,.0194029,.9327026],[-2.368111,3.1358383,-3.2955847,.9651833,.1015151,-.0867739,-.2249137],[2.8843295,2.655787,-6.5071252,-.0447145,.366121,.0978274,.9243299],[3.9105489,.7907785,8.7984953,-.3737229,.3107995,.1349321,.8634397],[-15.662921,.4314141,7.6662846,-.5975928,.0101098,.7997951,.0557523],[10.7424059,1.0369357,6.5958657,.3264604,.3227168,.5875431,-.6663862],[1.7478602,2.3914751,-10.022692,-.0044651,.6493239,-.6517013,-.3919745],[-10.0441406,2.1957714,13.0376414,-.0696208,.8631895,-.5000126,-.006657],[-6.1580373,1.5144713,-14.1189846,.3955386,.2997833,-.196779,.8455514],[.871109,3.5850627,7.9324384,.6143888,.0779573,-.0739359,.7816538],[-2.2085342,2.3918767,-4.002656,.3257108,.9122476,-.0727209,.2375469],[9.780447,3.255311,-.8071516,.6433672,.3463126,-.3743743,.5709554],[-2.5746753,4.3424582,2.7949355,-.0083109,.2715492,-.9579128,.0927091],[.2008444,2.2585961,14.0783564,.7243171,-.2462928,.3980087,.5062546],[-10.0135568,1.7607216,-8.1132698,.0631138,.7029458,-.6205744,.341718],[5.271834,2.8289284,.3321152,.1819472,.7285899,-.1319173,-.6470315],[-8.0101929,1.4664602,2.1666632,.9508195,-.2915588,-.0723954,.0754625],[1.4830509,2.0432784,2.0907197,-.5231724,.0912571,-.0038682,-.847318],[-2.4125497,2.633156,-1.2003631,.8167073,-.1342845,.5611561,-.0077909],[-13.6585617,.9497087,-5.9548869,.2063524,.455588,-.6761183,.5410382],[-13.4665244,4.1753762,3.4441739,-.0507245,.8163902,.1283317,.5607718],[-9.5077429,.8494307,-8.0205216,.4930899,.5025604,-.5027597,.5015258],[-10.1648553,1.6179169,-12.7095311,-.1087522,.8070162,-.1348048,.5645578],[2.9922874,.4987322,9.1285974,.4061906,.5787973,-.5788008,.4061927],[1.0777911,1.3193184,13.5632219,.6015584,.747778,-.1391464,-.2441184],[-1.7720538,2.1146554,-3.4083593,.0295915,.460967,-.4777549,-.747251],[5.3071526,.6279086,-15.4567504,-.045607,.3176653,-.1344276,.9375169],[6.42981,2.3952675,-7.0725002,.1959897,.1210098,-.9384322,.2574677],[-2.3374686,1.5535692,-14.6905022,.1386014,-.1089012,-.9785021,.1070692],[-8.6362495,1.5285436,1.0429451,-.7207942,.6673264,.1484053,-.1144859],[5.2614107,2.1270226,1.0503861,.0487414,-.320402,-.8063082,.494807],[3.9593991,3.7055501,-2.6462394,-.6315314,.2593271,-.4123514,-.6032279],[-2.054087,3.6613133,4.0182406,.4830824,.3030124,-.5548924,.6057304],[-5.227232,1.2645347,7.6320853,.7954891,.2299294,-.557613,.0582854],[-7.9235044,1.8734,-4.1807323,.4211494,.6550736,-.3073981,.5468256],[-10.0111504,.3139649,-2.2787163,-.3728148,.600845,-.6008405,-.372807],[10.6593781,1.8488575,4.4422598,-.7047401,.057763,-.0577592,-.7047473],[-2.3168302,3.483653,8.3611112,.7721307,-.1394255,.3905965,.4814655],[-5.0733719,.498633,16.6236704,.6730795,.2167059,.2167121,-.6730813],[-8.600366,1.3041167,-11.8882104,-.1723833,.1571773,-.015938,.9722784],[11.6510297,3.0342361,-1.5991491,.0365124,.0613619,-.0409216,.9966077],[-3.071979,3.573221,2.3271515,-.0459122,.2477513,.2575919,.9328225],[-3.6489471,2.5453172,-2.6480144,.1324694,.8593039,-.0547531,-.4909691],[1.0818891,1.4091377,-10.3835058,-.4806325,.4700679,.6544566,.3459987],[2.8339802,4.1102769,5.4000489,.0398424,.7559244,-.0853894,-.6478422],[-1.2577095,.8938492,-14.094622,-.1375568,.6759944,-.7017446,.1779444],[7.330886,3.3074261,1.9865167,-.0930992,.1096098,.0151737,.9894888],[3.9712596,1.8342439,1.4323501,.5682771,.0459934,-.7835343,-.2470217],[-8.6404548,.4612776,-6.2267526,-.2893755,.8728172,.1237914,-.3729982],[-.8793132,2.6189563,-7.0876698,.0943429,.6595995,.0566081,-.743521],[-11.3294448,3.2559498,5.7502493,-.0847337,.9410309,.1088532,.3089206],[-6.6896281,2.524344,6.0704739,-.1461559,.5775882,-.0081191,-.8030967],[-6.983452,.4096156,-13.1936945,-.0687308,.6289685,.0825521,-.7699739],[2.3514331,1.9763334,-13.1694589,.8184483,.2597882,.4995092,.1146433],[5.5593416,.7935529,15.8810044,.0084904,.9389492,.3431786,-.023036],[-12.0832732,2.5060999,-2.5675806,.0051391,.1257667,.8044126,.580583],[7.0552273,1.1620598,10.9153843,.6969185,.7155354,-.0470397,-.010052],[16.4233258,1.0646965,-.1144951,.3440318,.4566937,-.3037363,.7621137],[-5.4980463,2.5935147,-1.5599802,.0668005,.714621,.1492578,-.6801299],[14.8754899,.4986085,9.0749433,.381829,.3818315,-.5951518,-.5951518],[-11.7402172,.1735543,-12.4234943,-3e-7,.7864397,-44e-7,-.617667],[-4.0279693,2.0214628,11.1385763,-.0950483,.5782117,.029292,-.8098018],[-2.4944154,3.0922311,-10.5732456,-.1549744,.1641568,.0382506,.9734333],[5.487974,3.2246621,-3.1312591,-.1074545,.9891661,-.0237091,.0971693],[-4.7900422,2.0962649,2.4977162,-.5787628,.7354429,-.3508232,-.0328704],[.1751347,3.5594998,-3.8851983,-.280934,.4708514,-.7839532,-.2911913],[4.6733691,3.0239879,4.6108087,-.0933496,.1366908,.0126062,.986125],[-3.3855945,1.773235,9.6786277,-.9873977,-.0588162,.128795,-.0706986],[12.5348005,.5000501,-11.092825,.6461143,.2872842,-.2872885,.6461188],[-10.1973315,1.113259,-10.0119628,.8986605,-.0349189,.4348729,.0455582],[4.170363,1.3424881,5.7078238,.9782023,.0457878,-.1486514,.1375737],[5.8048476,.4986091,14.6505837,.69549,.6954906,-.1276481,-.1276418],[2.2349026,.5567546,10.7778864,.025524,.8645364,-.1434134,.4809967],[15.7473283,1.1613555,1.689846,.2950234,-.3080956,-.4191407,.8014733],[14.8797018,.6021654,-6.4362443,-.0386354,.0583025,.1817876,-.9808473],[-7.0356969,.8142368,9.4183097,.37771,-5e-7,.925924,-13e-7],[-11.5528517,2.0505466,-1.7347873,.1176334,-.0354576,-.9915897,.0406822],[.5621556,1.3202637,-16.3684467,.1316853,.1248807,-.1262252,-.9752594],[-12.0157063,2.7752393,5.1109393,-.0582571,.8480985,.1250373,.5115669],[9.3063565,3.1823685,-4.8620437,-.0092891,.85815,-.1522656,-.4902116],[9.2711268,2.9029748,2.4325237,-.5052507,.2965981,-.4591969,-.6677495],[-1.3736246,3.0060553,1.7464072,.6628092,-.1273427,-.3285858,.6606808],[-1.6245082,2.1954668,-6.3262626,.0513091,.1786638,.0972621,-.9777457],[-.0834608,.7501438,-15.8562864,.0666088,.2344209,-.1004895,-.9646305],[-6.5464963,2.4035084,-2.8252767,.8496816,.1175995,-.5049629,.0960414],[-2.2896931,1.5928938,1.8503154,.003301,.6438169,.5187451,-.5624878],[-5.6795234,1.9187308,5.5635932,.0529793,.6200252,.1701266,-.7640804],[3.8676753,3.7795768,-9.8159249,.1798726,.4124293,.652064,.6102134],[-9.0527067,.7075987,-10.5983152,-.1285812,.7649809,.1581421,.6109519],[12.0729026,.9973152,-8.750873,.1097184,-.1097171,-.6985417,.6985438],[-14.2777667,1.8120839,6.1284411,-467e-7,.7228701,402e-7,.6909839],[.0477476,.4986096,-6.9427,-.1038527,.1038563,-.699439,.699438],[-8.9904337,.1735544,-8.5336695,.3989302,4e-6,-.9169813,-3e-7],[13.849318,2.168327,6.3618704,.157216,-.3507518,.9195683,.0815501],[11.0006201,2.7219664,-2.155667,.0404963,.1630301,-.0369457,.9850971],[.4915754,2.9906292,7.7194369,.3895458,-.1016648,-.9133881,.0603363],[5.9990873,1.6269768,8.4553,.0994471,.8413493,-.5092978,.1511865],[.6482218,3.333877,-1.5291988,.3786052,.4079442,-.3252104,.7645115],[-13.3602776,1.3560182,-1.3700578,.0206748,.4266976,-.0497325,-.9027892],[-6.5262395,.2034721,-15.2396627,-39e-7,.8550725,-64e-7,-.5185084],[17.3130038,.2034723,1.7381068,-45e-7,.6842461,-45e-7,-.7292511],[10.9595048,2.5777651,1.311327,.0904139,.3606545,-.1610497,-.9142301],[.7785557,2.1481005,6.339052,.0936828,.8315725,-.1348822,-.5305822],[3.5264007,1.9011679,-5.4772847,.5996563,.7657516,-.1822257,-.144328],[5.8588548,1.2060444,7.1637793,-.0372688,.8837578,.0081806,-.4663864],[-16.3256274,.200946,3.3932814,-29e-7,.1397747,-5e-7,-.9901833],[1.6502286,2.3777486,.5460032,.197993,.2133539,-.8656274,-.4073917],[-3.7462791,1.8488955,-1.7430185,.6689694,.6689275,.2291028,.2291896],[-3.8391151,1.8557464,-5.6082425,.1386988,.4730513,.3298553,.8050966],[4.2971623,2.5524325,-11.0424905,-.1490944,.8712179,-.0751156,.4616361],[-1.9762121,1.1449501,15.6712378,-.1885491,.5115703,-.0443595,-.8371244],[-7.136936,1.9258203,6.0591907,.1481117,.5568532,-.099107,.8112677],[4.1426933,1.2586139,14.2586852,-.5017439,.6355727,-.498189,-.310013],[7.4088814,1.9486423,.8433058,.6151365,.3487196,-.3487339,.6151312],[-5.5968425,2.1202077,-9.4361664,-.0434033,.6960627,-.6564674,-.2875124],[.1308559,2.5714305,9.119274,.191723,-8205e-7,.0071378,-.9814228],[-3.4980998,1.6344059,-13.088212,.0513092,.2305353,-.0102643,-.971656],[14.8881016,1.9240763,-.1745862,.6645355,-.4071299,-.241641,.5781413],[8.4711559,2.323194,6.0942355,-.012971,.5834111,-.2250953,-.7802534],[-8.0749445,.8625378,-7.3219471,-.5852219,.0716959,-.7381896,.3277974],[1.4459984,.917525,-14.029767,.3806339,-.0501144,-.9168422,.1095753],[-9.566499,1.4354466,12.3056436,-.5913616,.6325524,-.3875003,-.3162474],[-9.9490367,2.3392134,3.3105644,-2031e-7,.4429555,-106e-7,.8965436],[-2.8451507,2.038764,-3.0903273,.0989741,.8511166,.2173605,.4675029],[-2.7600771,2.8367682,4.6155127,.4121626,.3595618,-.6638006,.510104],[-11.9219927,.4587559,-1.4707528,.3116093,.0791241,.0260369,-.9465522],[-1.8496523,.4986908,-7.4066377,-.255356,.6593917,.6593868,.2553527],[7.2659268,2.0963027,-5.5328288,-.1187907,.9847391,.0169983,.1260509],[.8850867,1.1225691,15.7326309,-.733184,.2184038,-.3785185,-.5210228],[6.6002272,1.5319481,-6.9370731,.3033069,-.6939541,.6460767,-.0949604],[-7.0271125,.8855649,2.4245601,.7558103,-.1776021,.5871372,.2290812],[-5.9199515,.8453143,13.0984192,-.4217483,.6315021,-.5408672,-.3616575],[9.1194053,1.2040991,13.2893685,-697e-7,.5099949,-2681e-7,.8601774],[-10.8584318,.8497674,7.6425653,.3013421,.7269726,.2364791,.5698959],[-12.9065313,.7364029,1.6055819,-.0187234,.4406503,-.0868161,.8932747],[13.8810625,1.7113351,5.4255205,.5771418,.6903707,-.4085202,.1529933],[-3.4105302,1.6916729,8.0672427,-.3725102,.8522855,-.2163603,-.2967048],[4.943347,.9691095,-12.2072601,-.3302892,-.0917859,.2888492,.8938963],[-6.0206481,2.039162,-4.580587,.0870668,.8004326,-.4890125,.3355499],[1.9347683,2.3269116,-1.4824132,.0365073,.9061886,.0110949,-.4211487],[5.9409328,1.4251875,2.4064569,-.0025457,.9999844,2142e-7,.0049754],[-4.1282635,.9011056,-14.393342,.041693,.9070602,-.1538878,-.3896435],[3.0872953,.5039604,6.1194359,.1380018,.5164674,.081128,-.8412106],[-1.5245672,1.5561461,.2747396,.3076113,-.2450722,.7682264,-.5051169],[-15.0999173,.2015002,-1.8447341,49e-7,.405048,-21e-7,.9142954],[3.7378907,1.5722585,-1.5636893,-.0666515,.9795896,.1113541,.1534991],[11.2189203,1.6054587,8.83236,-.8906499,.1590051,-.1392377,-.4025829],[-3.0308096,.6016705,3.2624737,15e-7,.1365443,2e-7,-.990634],[.2194581,1.5320125,4.4260493,-.1679887,.9372219,.2927882,.087579],[9.5585527,1.2041061,-11.717309,12e-7,.4617527,-195e-7,.8870087],[-14.0516009,1.4098398,5.6426391,.3008795,751e-7,.9536622,-495e-7],[5.4275986,1.1221826,10.9912304,275e-7,.8723534,-.0425473,-.4870209],[-.9924883,1.9852926,-2.9594837,-.3193539,.6933611,-.2141683,.6094222],[-9.4586047,.4986578,1.9878366,.7028491,.0774948,-.0775007,.7028451],[10.8793247,1.4142179,-5.2241658,-.5734922,-46e-7,-.819211,33e-7],[12.5451173,2.1811142,1.8657647,-.6135314,.2306105,-.3351137,-.6768285],[-7.9853965,1.551791,-2.844286,567e-7,.9579791,-24e-6,.286838],[-8.7711716,.9516833,10.7295599,-.0287075,.4290686,.0363078,-.9020852],[2.9181298,1.3325641,-8.7368196,.1539277,.2078488,-.690225,.6757918],[-5.371486,1.2547069,-6.748291,.1031597,-.02359,-.1322903,.985546],[-7.8732689,.2014995,11.3198941,83e-7,.2228285,-19e-7,.9748577],[-8.2017427,.4986578,-5.2801492,-.657678,.2597395,.2597365,.6576717],[13.2079321,1.7201327,-2.5098724,.5610864,.4302779,-.4303065,.5611411],[-4.0102142,2.3422045,.9917223,.416219,.7852071,-.4501821,.0868775],[-7.2641629,.7414749,-10.9780881,-.138736,.8768073,.0027732,.4603841],[10.2009697,1.4273062,7.6271925,.6892707,-.2477075,.6408846,-.2298126],[-2.6855121,1.2667995,9.8733435,-.0756484,.9854709,-.0521975,.1428281],[-.6675082,2.1650588,-9.9255087,.0439512,.253711,.2521579,.9327998],[5.7850949,.4986218,12.2969984,-.6846773,.1766918,.1766892,.6846736],[.8895945,1.5127458,6.3917598,.1192471,.7060161,-.1129451,-.6888866],[6.1361621,2.2929935,-9.0798744,-.2190702,.6562533,-.7177978,-.0781425],[-2.0334009,1.4592533,-5.7451463,-.6516299,.3429164,-.288153,-.6121721],[-9.2673962,1.2750177,-.5820921,.8512876,.1212833,-.508894,-.0403332],[5.1593189,.9369376,4.3083248,-.2203032,.8951452,.2299134,.3119639],[1.0419593,1.7364809,-.5982624,-781e-7,.6569647,-108e-6,-.7539213],[6.0374107,1.5477822,-2.8607658,29e-7,.9872046,-555e-7,-.1594585],[-2.8838338,.490673,-7.3884614,.6211833,.33783,.3378358,-.6211837],[-13.8529348,.7442661,-.1521924,13e-6,.8102896,-264e-7,-.5860297],[3.8187628,.5108805,-13.8425844,.4693041,-.0702933,.8769696,.0757419],[-11.8496027,.4786062,6.9876603,.1139296,.1895325,.0749318,.9723594],[-5.3049372,.8460116,-12.2364849,.0065111,.6623594,-.0120606,-.7490609],[4.9674572,.4906733,6.1119032,-.5372552,.4597401,.4597386,.5372488],[12.5152254,1.6108909,3.7226303,.9889891,.0344541,-.1379004,.0411936],[3.8152778,.202451,14.6836425,4e-7,.9995627,-29e-7,.0295694],[-1.4155046,2.4200142,8.0926228,.9811091,-.0116898,-.0245308,.191537],[-3.8092633,.5319464,14.3032858,.0902051,.486177,.1584928,.8546198],[9.9792419,1.1048053,-1.2009802,-.3585432,.3067193,.3257299,.8193108],[-5.1954466,.918348,-7.3514024,.1630977,.8875607,.0391622,.4290704],[3.66182,.8035771,-3.0661069,.085042,.9100325,-.3335797,.2309399],[-5.5829228,.5012807,3.6464124,.0987329,.3455782,.0991345,.9279008],[1.1702019,1.6302016,4.1781456,-.0962939,.8920394,.3239722,.3000587],[-7.7519091,.810201,-1.0147962,.1396513,.3740789,-.3279402,-.8561645],[8.4803416,.7266923,-14.2334179,.2962432,.2295531,.0735874,-.9241917],[12.7401502,.544767,-3.8191345,-.0091677,.718316,.1241031,.6844973],[9.2580575,1.8063024,-8.4836927,.9977399,-.0519946,.0391284,.0167534],[.194885,1.6659573,8.7622287,-.1212378,.5451999,-.8069523,-.1920582],[-3.3944757,1.3989544,-4.2372561,-.518577,.4807162,.4807166,.5185571],[2.7321522,.4001,16.6501236,-31e-7,.8750195,-48e-7,-.4840877],[5.443285,.6713256,8.7930578,.6756806,.2952257,-.2587445,.6239782],[-11.0178003,.1838704,-6.7237057,117e-7,.185305,-32e-7,.982681],[3.0620859,1.0338811,-4.9333095,.9866803,.0261667,-.1591549,-.0211444],[9.8136865,1.9863195,2.7372976,.0389624,-.584629,.8103538,-.0042023],[.0266322,.4985884,5.5083376,.373943,.3739488,-.6001388,-.6001353],[5.9129913,1.7029833,-.0059091,-.0084331,.0933102,-.0899237,.9915321],[-10.1610836,.2194531,6.197108,.6937808,-.136629,.1366273,.6937822],[-3.6109295,.1838708,-6.8519416,-58e-7,.626651,-52e-7,-.7793001],[1.1646696,1.1174503,-.5546313,-942e-7,.7454708,58e-6,.6665383],[-1.6018268,1.112304,-12.188722,-.4749599,.449242,-.5620973,-.5065977],[11.9274081,.7262243,1.1854775,.5250879,.4735832,-.4735853,.5250891],[1.3004782,1.3155011,3.1502502,-473e-7,.9534381,-97e-7,.3015887],[1.2467909,.7084139,13.0463617,-.3391057,.6955192,-.6064618,-.1829329],[3.5258313,.4015589,-7.2174264,.016384,.0163798,.7069187,.7069153],[13.6904723,.2020051,-5.1601144,-38e-7,.4050597,-17e-7,-.9142902],[8.5360172,1.4448913,5.6445019,-.2872786,.5442339,-.7843886,-.0775562],[-11.4492429,.8227064,10.5940306,.4102619,-.0119809,-.5759764,.7069602],[-4.4615774,.4952054,7.5325363,.4014603,.5820885,-.5820909,.4014633],[-.7219736,1.3363629,-8.8345297,.6545826,.171149,.2676068,.6860148],[-5.4974928,.1781105,-1.6371352,.1747536,-79e-7,.9846122,18e-7],[-5.3557175,.2020052,-14.0850337,32e-7,.5589626,-21e-7,.8291929],[7.8191542,.5004881,13.303066,.325797,.6275782,-.6275797,.3257999],[7.6156019,.4985893,-4.5790409,.6847509,.6847481,.1764006,.1764058],[-2.1724005,.4000999,-4.2435923,-36e-7,.7257566,-31e-7,-.6879516],[3.1253637,.6264988,-2.4201192,.3018842,-.3223668,.1092956,.8905055],[-10.0261955,.1781108,1.2427965,.7812692,52e-7,-.6241943,6e-6],[-6.6784266,.4651085,7.8158458,-.0868715,.9695818,-.0200954,.2279489],[8.9347562,.5004894,-11.7726288,-.6830318,.182942,-.1829406,-.6830319],[-13.4960355,.4985886,6.2575486,.4599077,.4599102,-.5371072,-.5371065],[.5033293,1.0728494,-9.0070293,-856e-7,.5240424,-272e-7,.8516922],[11.6308683,.752681,2.511705,.0565893,81e-7,.9983975,-4e-7],[-10.5528097,.7303616,9.0562044,-1438e-7,.5435445,1053e-7,.8393803],[-2.3972044,.4976307,9.6430408,-.2824872,.6482314,-.6482283,-.2824837],[-11.7211024,.5004881,-8.6426213,.3711121,.6018916,-.6018935,.3711152],[.3314706,.7581601,-4.9115743,.1402535,.4186768,-.6930329,-.5698632],[9.5455694,.4024818,-2.1551416,.9181452,16e-7,-.3962442,22e-7],[-6.4666119,.2194513,1.9805936,.1507765,.6908438,-.6908449,.1507803],[4.5667114,.1838707,9.055829,-31e-7,.8915986,-72e-7,-.4528266],[-3.4839811,.7844496,-11.7779866,.1029057,.7101668,-.0261343,-.6959817],[3.6070475,1.2176416,.7081031,-.3140974,.7600431,-.4133086,-.3909646],[-11.6189514,.7886899,2.3023394,.2585471,-.1674517,.7986956,-.5169126],[-6.5862503,.4000997,-5.4844198,26e-7,.536688,-4e-7,.8437808],[.88887,.2194527,-13.7716203,-.7060147,.0392736,-.0392715,-.706016],[-3.5110743,.1781103,-12.4722891,.2815744,115e-7,-.9595394,28e-7],[-1.1527649,.9847153,-1.6179874,-.091321,.0913238,-.7011849,.7011849],[8.1624631,.6030961,-7.7658599,15e-7,.1362269,-1e-7,.9906777],[6.95468,.6125498,3.90681,-5e-7,.9721034,-26e-7,-.2345529],[14.0189476,.2029466,-7.5549212,.96204,-7e-7,.2729084,38e-7],[6.2269072,.2029682,-12.2342515,-4e-6,.8184746,-57e-7,-.5745428],[-4.4829941,.2312518,10.8723326,-.0981241,.7002668,-.7002655,-.0981139],[-14.0015068,.2324681,-.3121533,-22e-7,.6754751,-26e-7,-.7373828],[6.0400308,.6125819,-2.0774694,8e-7,.9454896,-18e-7,.3256523],[-6.716367,.5081135,-7.9856236,13e-7,.9418466,-33e-7,.3360431],[-.2692983,.7839114,10.5349426,.5314878,.7369832,.2693612,.3190942],[.7046663,.335572,-8.9292393,-.5335673,.4640154,-.4640107,-.5335633],[-10.0407247,.2324682,9.6687389,-11e-7,.8660986,-29e-7,-.4998732],[-5.6242653,1.0272129,.0695229,.0178025,.0676277,.2554811,.9642816],[2.039226,.5081136,3.7682709,26e-7,.730136,-27e-7,.6833018],[-9.048027,1.2958701,3.7939242,.7046429,.7047498,.0583043,.0583664],[-5.6381512,.3355722,-10.7382345,-.545451,.4499848,-.4499815,-.545448],[1.6439382,.3124118,7.5572095,.1283309,45e-7,-.9917314,4e-7],[5.1566533,.6125821,-10.3409718,8e-7,.9709142,-16e-7,.2394278],[8.0872581,.5081142,9.5440312,-15e-7,.4982344,-15e-7,-.8670424],[11.1986833,.3804339,-1.5474788,.3682231,.3682219,.6036652,.6036661],[-1.0814594,.3355726,-10.7388325,.6931178,.139948,-.1399554,.6931196],[-2.538275,.2324686,12.824672,-29e-7,.5645318,-26e-7,-.8254113],[11.0432777,.6125821,4.8522618,-19e-7,.0406635,3e-7,-.9991729],[-3.5173203,.8692292,1.0407473,-.1654604,.5998016,.1286709,.7722077],[5.9292694,.6104355,1.0047758,.7055482,-.0469261,-.0469249,-.7055478],[1.3384671,.3355722,11.7531681,.3078449,-.6365802,.6365779,.3078404],[1.8957869,.3124115,-5.7389132,.9358843,-15e-7,.3523076,41e-7],[-3.2808917,.7360823,-2.2004888,.7245644,-29e-7,.6892071,22e-7],[2.1238222,.508114,-.3348637,-17e-7,.5645298,-17e-7,-.8254127],[-3.6084478,1.3737178,5.8250387,.3687779,.2962765,-.8391802,-.2683277],[-3.1316097,.3355722,-4.7487607,-.6652648,.239632,-.2396307,-.6652642],[-13.6294133,.2324679,2.276137,18e-7,.9004688,-32e-7,.4349206],[2.4403015,.7360817,-15.7244671,.4501541,21e-7,-.8929509,5e-7],[2.0699643,.4056339,-10.8221037,.1526782,-17e-7,.988276,8e-7],[15.2052752,.3804342,-2.150096,-.0303291,-.0303355,.7064561,.7064557],[-3.4824889,.3355722,-10.8686047,.6162402,.3467662,-.3467681,.6162412],[6.4512276,.2324684,6.9976533,4e-7,.9943249,-36e-7,.1063862],[-2.592384,.6125823,6.9446043,-8e-7,.3274285,-7e-7,-.9448759],[-12.1987199,.5081145,-4.4971006,5e-7,.9866361,-22e-7,.1629393],[10.8599288,.8404337,-9.3051976,.4485231,-.4485226,.5466509,-.546651],[4.4156713,.3355721,-6.1591525,.7070288,.0105205,-.0105225,.7070282],[1.0775253,.232468,-2.2948059,12e-7,.9658817,-52e-7,.2589838],[-7.9568322,.612582,-3.3075919,-9e-7,.9093923,-25e-7,-.4159395],[-7.9204423,.5081137,4.2043344,-8e-7,.971497,-35e-7,-.2370519],[7.8516949,.3804338,.4773348,.5566248,.556624,.4360838,.4360843],[-1.6722258,.3355722,1.3398013,.6708009,.2236597,-.223665,.6708028]];var x6=2*Math.PI,zt=(i,t,e)=>Yr((i-t)/(e-t)),Zr=i=>{let t=Math.sin(i*183.49+3789)*38139.573;return t-Math.floor(t)},sn=(i,t,e)=>i+(t-i)*e,O3=56,gu=[17,6],_u=[-19,5],B3=[0,6.4,14.77,20.85];var z3=[0,8,16,24,32,38,44,50,53,56],f0=i=>zt(i,21.05,22.32)-zt(i,23.49,24.46)+zt(i,44.22,45.99),Jc=i=>zt(i,42.236,42.77),$c=i=>zt(i,39.55,40.2),k3=i=>zt(i,38.12,39.07)-zt(i,40.34,41.03),yu=i=>[17*(1-zt(i,32.14,34.33)),.76,6*(1-zt(i,32.14,34.33))];function vu(){let i=pu(),t=[[1.78,6.99],[8.86,14.99],[16.86,22.99],[24.86,30.99]];for(let[e,[n,s]]of t.entries()){let r=i.filter(o=>o.module===e);r.forEach((o,a)=>{let c=a/(r.length-1),l=o.number,h=i.indexOf(o),u=e===0?.6*c+.4*Math.sqrt(c):e===3?.72*c+.28*c**1.8:c;o.at=sn(n,s,u),o.arriveIndex=h,o.span=.77+.052*Zr(l*2)+.005*o.size[0]+(e===0?.344*(1-zt(a,0,16)):0),o.lift=o.at-o.span,o.random=Zr(l+619);let[f,d,x,_,m,p,b]=mu[h];o.home=new I(f+_u[0],d,x+_u[1]),o.rotation=new Te(_,m,p,b).normalize();let S=new $t;qc(o,45,f0(o.at),S),S.premultiply(d0(o.module,o.at,new $t)),o.landing=new Te().setFromRotationMatrix(S).normalize(),o.lane=(h%4-1.5)/1.5,o.apex=18.8+1.71*o.lane+1.38*o.random+.23*d-3.3*(h/1293),o.axis=new I(Zr(l*5)-.5,Zr(l*7)-.5,Zr(l*12)-.5).normalize()})}return i}var V3=new I,H3=new Te,G3=new I(0,1,0),$i=new $t,Jr=new $t,Zc=new I(1,1,1),W3=[-24,0,24],X3=[-31,-32,-31],q3=[.34,-.31,-.26],Y3=[1.27,8.1,16.2,24.25],Yc=[7.8,15.8,23.8],l0=[32.72,32.44,32.32,31.96],xu=[34.25,34.29,34.32,34.12],h0=[35,36,37,37.54],Z3=[3,7,11.6,16.7];function d0(i,t,e){let n=zt(t,Y3[i],(Yc[i]||31.71)-.2),s=[-2.82,-3.72,-2.23,-4.95][i]*(1-n)+[.26,.24,0,-.26][i]*n,r=gu[0],o=.76-B3[i],a=gu[1];if(i<3){let c=zt(t,Yc[i],Yc[i]+1.07);r=sn(r,W3[i],c),a=sn(a,X3[i],c),o+=Math.sin(Math.PI*c)*5.5-.72*c,s=sn(s,q3[i],c)}if(t>l0[i]){let c=zt(t,l0[i],xu[i]),l=zt(t,l0[i],xu[i]-.18),h=zt(t,h0[i]-[.55,.66,.68,.58][i],h0[i]);r*=1-c,a*=1-c;let u=i===3?zt(t,l0[i],33.18):l;o=sn(o,.76+Z3[i],u)+Math.sin(Math.PI*u)*[1.5,2.8,2.1,1.2][i],o=sn(o,.76,h),s=s*(1-c)+[.47,-.45,.41,-.85][i]*Math.sin(c*Math.PI),o+=.055*Math.sin(Math.PI*zt(t,h0[i],h0[i]+.11))}return e.compose(V3.set(r,o,a),H3.setFromAxisAngle(G3,s),Zc)}var Ti=new I,u0=new Te,J3=new I,$3=new Te;function Mu(i,t,e,n,s=k3(t)){if(t<=i.lift)return n.compose(i.home,i.rotation,Zc),!1;if(qc(i,45,e,Jr),d0(i.module,t,$i),n.multiplyMatrices($i,Jr),t>=37.7){if(i.step>=73&&i.step<=78){let l=zt(s,.32,1),h=zt(s,0,.62);n.premultiply($i.makeTranslation(0,-11.16,6.5)),n.premultiply($i.makeRotationY(-.41*l)),n.premultiply($i.makeTranslation(6.18*l,11.16+.5*h,-6.5-3.11*h))}if(i.step>=24&&i.step<=32){let l=Math.PI*(zt(t,37.78,38.82)-zt(t,41.18,42.12));if(i.step===32){let h=zt(t,39.52,40.33),u=i.id==="6516511",f=u?h:1-h,d=(u?zt(t,38.92,39.51):zt(t,39.44,40.01))*(1-zt(t,u?39.7:39.97,u?40.24:40.44)),x=u?-1:1,_=x*(2.5*f+1.22*d*Math.sin(f*Math.PI)),m=5.7-3.7*f+d*3.2,p=zt(m,3.8,4.88)*(1-zt(m,8.13,8.85))*zt(f,.02,.23);_=sn(_,x*1.24,p),Jr.makeRotationY(x*sn(f,.9,p)*Math.PI*.5),Jr.setPosition(_,11.16+d*.27,m),n.copy(Jr)}n.premultiply($i.makeRotationY(l))}if(i.step>=95&&i.step<=98){let l=zt(t,41.22,41.61)-zt(t,41.84,42.16);n.premultiply($i.makeRotationY(Math.PI*(zt(t,37.78,38.82)-zt(t,41.18,42.12)))),n.elements[13]-=.325*l}}if(t>=i.at){let l=t-i.at;return l<.09&&(n.elements[13]+=.046*Math.sin(Math.PI*l/.09)),!0}n.decompose(Ti,u0,J3);let r=(t-i.lift)/i.span,o=zt(r,.04,.915),a=zt(r,.08,.92),c=Math.sin(Math.PI*r);return Ti.x=sn(i.home.x,Ti.x,a)+c*i.lane*.67,Ti.z=sn(i.home.z,Ti.z,a)+c*(i.lane*3.6+2*i.random-1),Ti.y=r<.45?sn(i.home.y,i.apex,1-(1-r/.45)**2):sn(i.apex,Ti.y,((r-.45)/.55)**1.72),u0.copy(i.landing).slerp(i.rotation,1-o),u0.premultiply($3.setFromAxisAngle(i.axis,c*(i.random-.5)*2.36)),n.compose(Ti,u0,Zc),!1}var Ki=[[0,-.055,.376,-2.43,10.12,5.6,46.9],[3.86,-.012,.413,-2.2,10.15,5.68,45.92],[6.99,.058,.44,-2.2,10.16,5.6,46.6],[7,.38,.32,17,4.58,6,20.45],[7.799,.025,.236,17,4.54,6,19.73],[7.8,.017,.455,-2.3,10.67,4.12,48.1],[11.72,-.044,.463,-2.25,10.6,4.2,47.8],[14.999,.043,.45,-2.1,10.38,4.1,47.82],[15,-.38,.362,17,5.5,6,18.54],[15.799,-.055,.263,17,5.43,6,17.95],[15.8,.042,.473,-1.92,10.68,4.54,48.2],[20.09,-.013,.479,-1.44,10.8,4.2,48.3],[22.999,-.024,.408,-.22,10.4,4.5,47.9],[23,-.149,.127,17,6.4,5,26.37],[23.799,.09,.19,17,6.1,5,25.71],[23.8,-.04,.469,-1.5,10.4,4.46,48.9],[27.44,.033,.534,-1.63,10.82,3.73,50.1],[30.999,-.04,.512,-1.2,10.75,3.33,49.35],[31,.162,.275,17,5.15,6,22.8],[31.899,-.19,.137,17,5.5,6,21.2],[31.9,.015,.554,0,8.24,-6.4,48.94],[32.41,.053,.49,0,10.33,-5.01,51.7],[32.93,.124,.347,1.4,20,-1.53,60.2],[33.42,.152,.237,0,23.8,0,62.4],[34.42,.02,.157,0,24.3,0,61.3],[35.54,-.241,.135,0,23.8,0,60.6],[36.9,-.485,.108,0,23.6,0,59.46],[37.62,-.408,.177,0,15.61,0,41.23],[37.999,-.29,.22,0,15.12,0,39.97],[38,3.53,.064,.43,11.1,-6.2,13.4],[39.1,3.249,.064,1.4,11.4,-7.42,10.6],[39.72,3.12,.028,.8,11.42,-7.88,8.64],[40.31,3.048,.036,.68,11.34,-7.69,8.29],[41.099,2.913,.093,0,11.25,-6.3,11.7],[41.1,1.21,1.136,0,29.4,0,9.33],[42.199,.455,.788,0,29.52,0,7.76],[42.2,-.175,.045,0,11.21,6.57,9.19],[43.999,.113,.05,0,11.18,6.65,7.4],[44,.349,.094,0,21.35,3.04,23.3],[46.149,-.1,.071,0,21.1,1.49,25.45],[46.15,-.205,.044,-10.37,19.85,.04,12.34],[47.4,-.058,.038,-4.53,20.03,.9,11.46],[48.65,.026,.048,3.5,20.13,1.36,11.76],[49.999,.173,.089,11.7,19.99,.5,12.7],[50,.702,.012,6.3,25.9,10.8,11.35],[51.38,.043,.154,1.04,27.8,10.66,11.96],[52.999,-.563,.914,-1.9,28.17,3.82,19.24],[53,-.596,.29,-6.76,14.79,1,42.3],[54.4,-.302,.21,-6.17,15.18,1,41.39],[56,-.088,.198,-5.85,15.16,1,41.52]];function Kc(i){let t=Ki.findIndex(c=>c[0]>i);if(t<1)return Ki.at(-1);let e=Ki[t-1],n=Ki[t],s=Ki[Math.max(0,t-2)],r=Ki[Math.min(Ki.length-1,t+1)],o=n[0]-e[0],a=(i-e[0])/o;return n.map((c,l)=>{let h=e[0]-s[0]<.1?0:(c-s[l])/(n[0]-s[0]),u=r[0]-n[0]<.1?0:(r[l]-e[l])/(r[0]-e[0]);return sn(e[l],c,Yr(a))+o*.76*(h*a*(1-a)**2-u*a*a*(1-a))})}var p0=class extends Ni{constructor(){super();let t=new hn;t.deleteAttribute("uv");let e=new ze({side:Ne}),n=new ze,s=new gi(16777215,900,28,2);s.position.set(.418,16.199,.3),this.add(s);let r=new Qt(t,e);r.position.set(-.757,13.219,.717),r.scale.set(31.713,28.305,28.591),this.add(r);let o=new Fi(t,n,6),a=new we;a.position.set(-10.906,2.009,1.846),a.rotation.set(0,-.195,0),a.scale.set(2.328,7.905,4.651),a.updateMatrix(),o.setMatrixAt(0,a.matrix),a.position.set(-5.607,-.754,-.758),a.rotation.set(0,.994,0),a.scale.set(1.97,1.534,3.955),a.updateMatrix(),o.setMatrixAt(1,a.matrix),a.position.set(6.167,.857,7.803),a.rotation.set(0,.561,0),a.scale.set(3.927,6.285,3.687),a.updateMatrix(),o.setMatrixAt(2,a.matrix),a.position.set(-2.017,.018,6.124),a.rotation.set(0,.333,0),a.scale.set(2.002,4.566,2.064),a.updateMatrix(),o.setMatrixAt(3,a.matrix),a.position.set(2.291,-.756,-2.621),a.rotation.set(0,-.286,0),a.scale.set(1.546,1.552,1.496),a.updateMatrix(),o.setMatrixAt(4,a.matrix),a.position.set(-2.193,-.369,-5.547),a.rotation.set(0,.516,0),a.scale.set(3.875,3.487,2.986),a.updateMatrix(),o.setMatrixAt(5,a.matrix),this.add(o);let c=new Qt(t,Hs(50));c.position.set(-16.116,14.37,8.208),c.scale.set(.1,2.428,2.739),this.add(c);let l=new Qt(t,Hs(50));l.position.set(-16.109,18.021,-8.207),l.scale.set(.1,2.425,2.751),this.add(l);let h=new Qt(t,Hs(17));h.position.set(14.904,12.198,-1.832),h.scale.set(.15,4.265,6.331),this.add(h);let u=new Qt(t,Hs(43));u.position.set(-.462,8.89,14.52),u.scale.set(4.38,5.441,.088),this.add(u);let f=new Qt(t,Hs(20));f.position.set(3.235,11.486,-12.541),f.scale.set(2.5,2,.1),this.add(f);let d=new Qt(t,Hs(100));d.position.set(0,20,0),d.scale.set(1,.1,1),this.add(d)}dispose(){let t=new Set;this.traverse(e=>{e.isMesh&&(t.add(e.geometry),t.add(e.material))});for(let e of t)e.dispose()}};function Hs(i){return new Cr({color:0,emissive:16777215,emissiveIntensity:i})}function bu(i,t=!1){let e=i[0].index!==null,n=new Set(Object.keys(i[0].attributes)),s=new Set(Object.keys(i[0].morphAttributes)),r={},o={},a=i[0].morphTargetsRelative,c=new _e,l=0;for(let h=0;h<i.length;++h){let u=i[h],f=0;if(e!==(u.index!==null))return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+". All geometries must have compatible attributes; make sure index attribute exists among all geometries, or in none of them."),null;for(let d in u.attributes){if(!n.has(d))return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+'. All geometries must have compatible attributes; make sure "'+d+'" attribute exists among all geometries, or in none of them.'),null;r[d]===void 0&&(r[d]=[]),r[d].push(u.attributes[d]),f++}if(f!==n.size)return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+". Make sure all geometries have the same number of attributes."),null;if(a!==u.morphTargetsRelative)return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+". .morphTargetsRelative must be consistent throughout all geometries."),null;for(let d in u.morphAttributes){if(!s.has(d))return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+".  .morphAttributes must be consistent throughout all geometries."),null;o[d]===void 0&&(o[d]=[]),o[d].push(u.morphAttributes[d])}if(t){let d;if(e)d=u.index.count;else if(u.attributes.position!==void 0)d=u.attributes.position.count;else return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed with geometry at index "+h+". The geometry must have either an index or a position attribute"),null;c.addGroup(l,d,h),l+=d}}if(e){let h=0,u=[];for(let f=0;f<i.length;++f){let d=i[f].index;for(let x=0;x<d.count;++x)u.push(d.getX(x)+h);h+=i[f].attributes.position.count}c.setIndex(u)}for(let h in r){let u=Su(r[h]);if(!u)return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed while trying to merge the "+h+" attribute."),null;c.setAttribute(h,u)}for(let h in o){let u=o[h][0].length;if(u===0)break;c.morphAttributes=c.morphAttributes||{},c.morphAttributes[h]=[];for(let f=0;f<u;++f){let d=[];for(let _=0;_<o[h].length;++_)d.push(o[h][_][f]);let x=Su(d);if(!x)return console.error("THREE.BufferGeometryUtils: .mergeGeometries() failed while trying to merge the "+h+" morphAttribute."),null;c.morphAttributes[h].push(x)}}return c}function Su(i){let t,e,n,s=-1,r=0;for(let l=0;l<i.length;++l){let h=i[l];if(t===void 0&&(t=h.array.constructor),t!==h.array.constructor)return console.error("THREE.BufferGeometryUtils: .mergeAttributes() failed. BufferAttribute.array must be of consistent array types across matching attributes."),null;if(e===void 0&&(e=h.itemSize),e!==h.itemSize)return console.error("THREE.BufferGeometryUtils: .mergeAttributes() failed. BufferAttribute.itemSize must be consistent across matching attributes."),null;if(n===void 0&&(n=h.normalized),n!==h.normalized)return console.error("THREE.BufferGeometryUtils: .mergeAttributes() failed. BufferAttribute.normalized must be consistent across matching attributes."),null;if(s===-1&&(s=h.gpuType),s!==h.gpuType)return console.error("THREE.BufferGeometryUtils: .mergeAttributes() failed. BufferAttribute.gpuType must be consistent across matching attributes."),null;r+=h.count*e}let o=new t(r),a=new be(o,e,n),c=0;for(let l=0;l<i.length;++l){let h=i[l];if(h.isInterleavedBufferAttribute){let u=c/e;for(let f=0,d=h.count;f<d;f++)for(let x=0;x<e;x++){let _=h.getComponent(f,x);a.setComponent(f+u,x,_)}}else o.set(h.array,c);c+=h.count*e}return s!==void 0&&(a.gpuType=s),a}function Tu(i,t=1e-4){t=Math.max(t,Number.EPSILON);let e={},n=i.getIndex(),s=i.getAttribute("position"),r=n?n.count:s.count,o=0,a=Object.keys(i.attributes),c={},l={},h=[],u=["getX","getY","getZ","getW"],f=["setX","setY","setZ","setW"];for(let b=0,S=a.length;b<S;b++){let g=a[b],T=i.attributes[g];c[g]=new T.constructor(new T.array.constructor(T.count*T.itemSize),T.itemSize,T.normalized);let E=i.morphAttributes[g];E&&(l[g]||(l[g]=[]),E.forEach((C,L)=>{let y=new C.array.constructor(C.count*C.itemSize);l[g][L]=new C.constructor(y,C.itemSize,C.normalized)}))}let d=t*.5,x=Math.log10(1/t),_=Math.pow(10,x),m=d*_;for(let b=0;b<r;b++){let S=n?n.getX(b):b,g="";for(let T=0,E=a.length;T<E;T++){let C=a[T],L=i.getAttribute(C),y=L.itemSize;for(let v=0;v<y;v++)g+=`${~~(L[u[v]](S)*_+m)},`}if(g in e)h.push(e[g]);else{for(let T=0,E=a.length;T<E;T++){let C=a[T],L=i.getAttribute(C),y=i.morphAttributes[C],v=L.itemSize,R=c[C],D=l[C];for(let U=0;U<v;U++){let B=u[U],V=f[U];if(R[V](o,L[B](S)),y)for(let k=0,$=y.length;k<$;k++)D[k][V](o,y[k][B](S))}}e[g]=o,h.push(o),o++}}let p=i.clone();for(let b in i.attributes){let S=c[b];if(p.setAttribute(b,new S.constructor(S.array.slice(0,o*S.itemSize),S.itemSize,S.normalized)),b in l)for(let g=0;g<l[b].length;g++){let T=l[b][g];p.morphAttributes[b][g]=new T.constructor(T.array.slice(0,o*T.itemSize),T.itemSize,T.normalized)}}return p.setIndex(h),p}var wu={"6314487":"#fffbf2","6474222":"#fffbf2","6337079":"#fffbf2","6210272":"#fffbf2","302301":"#fffbf2","302201":"#fffbf2","6448303":"#fffbf2","302001":"#fffbf2","6350399":"#fffbf2","379501":"#fffbf2","6508751":"#edcc88","6514488":"#e4b158","6232135":"#edcc88","4278422":"#edcc88","6219794":"#edcc88","4114322":"#edcc88","6211966":"#edcc88","4114001":"#edcc88","614121":"#d80d1b","6223427":"#d80d1b","4558886":"#d80d1b","6278441":"#d80d1b","6187620":"#d80d1b","300521":"#d80d1b","407021":"#d80d1b","307021":"#d80d1b","6348058":"#d80d1b","302421":"#d80d1b","6030266":"#d80d1b","6516544":"#d80d1b","6065839":"#d80d1b","4651524":"#d80d1b","4278275":"#d80d1b","6429055":"#d80d1b","6102138":"#d80d1b","614321":"#d80d1b","4585146":"#d80d1b","4513174":"#d80d1b","6275178":"#d80d1b","6430676":"#d80d1b","302321":"#d80d1b","6184782":"#d80d1b","4143832":"#d80d1b","6347308":"#d80d1b","300421":"#d80d1b","306921":"#d80d1b","6196217":"#d80d1b","6092565":"#d80d1b","6173961":"#d80d1b","6029946":"#d80d1b","6001806":"#d80d1b","6089698":"#d80d1b","6262898":"#d80d1b","242021":"#d80d1b","302221":"#d80d1b","6384910":"#d80d1b","6219819":"#d80d1b","300321":"#d80d1b","6217194":"#d80d1b","6310198":"#d80d1b","6105976":"#d80d1b","306821":"#d80d1b","6365716":"#d80d1b","362321":"#d80d1b","6251410":"#d80d1b","6294331":"#d80d1b","6529812":"#d80d1b","4178428":"#d80d1b","6168619":"#d80d1b","371021":"#d80d1b","243121":"#d80d1b","6278445":"#d80d1b","6375825":"#d80d1b","302021":"#d80d1b","6130002":"#d80d1b","4113858":"#d80d1b","379521":"#d80d1b","6335578":"#d80d1b","416221":"#d80d1b","389521":"#d80d1b","428221":"#d80d1b","302323":"#1551aa","6055065":"#1551aa","389523":"#1551aa","4651443":"#ffd900","6328341":"#ffd900","6153335":"#ffd900","6312495":"#ffd900","302324":"#ffd900","6130007":"#ffd900","6465547":"#ffd900","6335910":"#202128","6321194":"#202128","6168646":"#202128","6332148":"#202128","300526":"#202128","4653226":"#202128","4516843":"#202128","6420572":"#202128","6338428":"#202128","6157554":"#202128","6409763":"#202128","6252373":"#202128","6279875":"#202128","4109810":"#202128","6106280":"#202128","6195325":"#202128","6299658":"#202128","241226":"#202128","6248496":"#202128","302326":"#202128","4107761":"#202128","6093525":"#202128","302226":"#202128","6286381":"#202128","4558170":"#202128","6435928":"#202128","302126":"#202128","370626":"#202128","4517986":"#202128","6516511":"#fee0a0","6516510":"#fee0a0","6311437":"#00958d","6325978":"#00958d","6314091":"#00958d","6529721":"#00958d","6438775":"#00958d","6323161":"#00958d","6526568":"#00958d","6254100":"#00958d","4183133":"#a0c632","6516506":"#a0c632","4537937":"#a0c632","6392867":"#a0c632","6361361":"#ab8164","6055172":"#ab8164","6449564":"#ab8164","6031821":"#ab8164","6132768":"#ab8164","6301330":"#11294e","4255413":"#11294e","6236571":"#11294e","6328107":"#11294e","4162916":"#11294e","6164071":"#11294e","6097498":"#11294e","6092588":"#11294e","6132566":"#11294e","4502089":"#11294e","6526570":"#11294e","4667595":"#11294e","6384913":"#11294e","6442566":"#11294e","6037887":"#11294e","6027627":"#11294e","6106692":"#11294e","6429734":"#11294e","6301335":"#771327","4541376":"#771327","6384234":"#771327","6212040":"#771327","4541496":"#771327","6219655":"#771327","4539062":"#771327","6037995":"#771327","6092035":"#ffb329","6065504":"#ffb329","6341470":"#ffb329","6073040":"#ffb329","6513772":"#ffb329","6028736":"#ffb329","4622062":"#ffb329","6003003":"#ffb329","6526569":"#ffb329","6134634":"#ffb329","6003033":"#ffb329","6514142":"#fff4dc","6444576":"#ffb329","6334203":"#ffb329","6020073":"#ffb329","6072668":"#ffb329","6416696":"#ffb329","6132408":"#ffb329","6097511":"#ffb329","6020074":"#ffb329","6365966":"#ffb329","6192205":"#ffb329","6445320":"#ffb329","6341968":"#72351f","6401027":"#72351f","6341553":"#72351f","6325717":"#72351f","6451002":"#72351f","6269973":"#72351f","6092590":"#72351f","6226436":"#72351f","6428805":"#72351f","4211152":"#72351f","6311441":"#72351f","4595889":"#72351f","6153594":"#72351f","6214343":"#72351f","6004996":"#72351f","6329581":"#a3a6a9","6448793":"#a3a6a9","4211483":"#a3a6a9","6336539":"#a3a6a9","6134378":"#a3a6a9","6066097":"#a3a6a9","4211632":"#a3a6a9","4211421":"#a3a6a9","4515351":"#a3a6a9","4211385":"#a3a6a9","4211640":"#a3a6a9","6452834":"#cde4ed","6274711":"#e4a13d","6335932":"#e4a13d","6209691":"#e4a13d","6060800":"#e4a13d","6520665":"#e4a13d","6190252":"#e4a13d","6489198":"#e4a13d","6069887":"#e4a13d","6262138":"#e4a13d","6503258":"#e4a13d","6219088":"#e4a13d","4490599":"#e4a13d","6207933":"#e4a13d","6218047":"#e4a13d","6092594":"#e4a13d","6132730":"#e4a13d","6338242":"#e4a13d","4585493":"#e4a13d","6388241":"#e4a13d","4211044":"#535966","6307616":"#535966","6486104":"#b56c42","6262262":"#b56c42","6429472":"#f4ba63","6516508":"#ffecbe","371028":"#16854b","6121893":"#53677a","6107194":"#dca042","6516513":"#dca042","6512378":"#dca042","6172437":"#dca042","6458679":"#dca042","6287530":"#e4b158","6513937":"#e4b158","6516514":"#eb3d25"};var En=Math.PI,ye=En/2,We=[-1,1],Qc=new Map,jc=new Map,tl=new Map,Eu={};for(let[i,t]of Object.entries({fence:[6458679],curl:[6172437],window:[6526568,6438775],pane:[6516508],lotus:[6219088],light:[6429472],triangle:[6278445],slide:[6516511,6516510],separator:[6254100],tile:[243121,416221,4113858,6072668,6365966,4622062,6335578,6207933,6311437],grille:[4490599],round:[4183133,614121,614321,6252373,6106280,6286381,370626,4109810,4513174,6031821],stud:[6209691],disk:[4515351,6102138,6195325,4516843,4585146],gear:[6107194],rod:[6279875],side:[6232135,6030266,4558886,6092035,407021],tech:[389521,389523,4211640],slope:[4211421,4651524,4114322,6365716,6287530,6105976,6097498,6435928],arch:[6184782],corner:[242021,6384910,6388241],jumper:[6092588,6092565,6219819],cap:[6278441],cut:[6173961,6164071],rounded:[6236571],clip:[6347308,6328107]}))for(let e of t)Eu[e]=i;var Q3=new Set(["#dca042","#e4a13d","#e4b158"]),j3=new ze({vertexColors:!0,roughness:.295,metalness:.01}),t4=new ze({vertexColors:!0,metalness:.52,roughness:.29}),e4=new ze({vertexColors:!0,metalness:.14,roughness:.35});function Au(i){let t=Number(i.id),[e,n,s]=i.size,r=i.shape||Eu[t]||"block",o=wu[t]||"#ef3355",a=[t,r,...i.size].join("-");if(Qc.has(a))return Qc.get(a);let c=i.custom||new Me,l=[],h=(y,v=0,R=0,D=0,U=o,B=0,V=0,k=0)=>{jc.has(U)||jc.set(U,new ln({color:U}));let $=new Qt(y,jc.get(U));return $.position.set(v,R,D),$.rotation.set(B,V,k,"YXZ"),c.add($),$},u=(y,v,R,D,U,B,V=.055,k=o)=>h(new zs(D,U,B,1,V),y,v,R,k),f=(y,v,R,D,U,B=o,V=0,k=0,$=D,W=20)=>h(new Ln(D,$,U,W),y,v,R,B,V,0,k),d=(y,v,R,D,U,B=o,V=0)=>h(new di(D,U,7,28),y,v,R,B,V),x=(y,v,R,D,U,B,V=o)=>{let k=h(new ki(1,18,11),y,v,R,V);return k.scale.set(D,U,B),k},_=(y,v=.11,R=o)=>h(new Vi(new fi(y.map(([D,U,B=0])=>new I(D,U,B))),Math.max(6,y.length*3),v,8,!1),0,0,0,R),m=(y,v,R=!1,D=.034)=>{let U=new Dn(y.map(([V,k])=>new it(V,k))),B=new Bi(U,{depth:v-D*2,bevelSegments:1,bevelSize:D*.85,bevelThickness:D});return B.translate(0,0,-v/2+D),R&&B.rotateX(ye),h(B)},p=(y,v,R,D=!1)=>f(y,v+(D?0:.105),R+(D?.105:0),.298,.217,o,D?ye:0,0,.304,16),b=(y=Math.round(e),v=Math.round(s),R=n*.5-.012,D=()=>!0)=>{for(let U=0;U<y;U++)for(let B=0;B<v;B++){let V=U-(y-1)/2,k=B-(v-1)/2;D(V,k)&&p(V,R,k)}},S=(y,v=0,R=0,D=0,U=o)=>h(new zi(y.map(B=>new it(...B)),32),v,R,D,U),g=(y,v,R,D,U,B,V=0,k=0,$=0,W=!1)=>{if(!tl.has(y)){let gt=typeof document>"u"?new De:n0(y);gt.colorSpace=ve,gt.anisotropy=4,tl.set(y,new ze({map:gt,roughness:y==="pane"?.71:.44,metalness:y==="coin"?.36:.01,emissiveMap:gt,emissive:new Gt(y==="pane"?16768954:16777215),emissiveIntensity:y==="pane"?.22:.06}))}let ct=W?new Qn(v/2,48):new un(v,R);ct.applyMatrix4(new $t().makeRotationFromEuler(new Ue(V,k,$,"YXZ"))).translate(D,U,B),l.push({geo:ct,mat:tl.get(y),art:y})},T=()=>u(0,0,0,e-.028,n-.022,s-.028,Math.min(.055,n*.1));if(!i.custom)switch(r){case"window":for(let y of We)u(y*(e/2-.157),0,0,.29,n-.03,s-.025),u(0,y*(n/2-.14),0,e-.49,.26,s-.04),u(y*(e/2-.32),0,.39,.09,n-.45,.15,.02,"#007573");if(b(4,1),t===6526568)for(let y of We)u(0,y*(n/2-.34),-.08,e-.53,.5,.64),u(y*(e/2-.062),0,-.05,.53,n-.02,.97);break;case"pane":case"slide":case"screen":if(T(),r==="slide"){for(let y of We)u(0,y*1.03,-.32,1.986,.32,.82);for(let y of We)p(y*.5,1.2,-.34)}for(let y of We)g(r==="slide"?t===6516511?"deer":"mouse":r,e-.03,n-.03,0,0,y*(s/2+.003),0,y<0?En:0);break;case"banner":T(),g("banner",s-.04,e-.04,0,n/2,0,-ye,0,-ye);break;case"food":case"packet":case"fortune":case"blessing":T(),g(r,r==="packet"?s:e,r==="packet"?e:s,0,n/2,0,-ye,0,r==="packet"?-ye:0);break;case"fence":{for(let y of We){u(0,y*.99,0,3.97,.4,.97),u(1.15*y,0,0,.17,1.66,.28,.04);for(let v of We){let R=h(new di(.8,.128,8,18,En/2),1.96*y,.02*v,.12,o);R.rotation.z=y===1?v===1?ye:En:v===1?0:-ye,u(1.04*y,.43*v,.22,.68,.098,.17,.025),x(y*1.17,.45*v,.32,.117,.117,.09)}}d(0,0,.07,.81,.135),d(0,0,.195,.719,.047,"#ffca60"),b();break}case"curl":{_([[-1.74,.37],[-1.72,.04],[-1.46,-.38],[-.88,-.48],[-.32,-.27],[.68,.31],[1.32,.48],[1.72,.26],[1.74,-.09],[1.45,-.32],[1.12,-.18],[1.11,.08]],.123),x(1.11,.08,0,.159,.159,.159),_([[-.78,-.46],[-.49,-.03],[-.15,.02],[.03,-.22],[-.12,-.42],[-.27,-.34]],.091),f(-1.74,.47,0,.207,.54);break}case"lotus":{f(-.37,0,0,.405,.4),d(-.37,.22,0,.307,.082,o,ye),f(-.37,.21,0,.17,.04,"#874823");for(let y of[-1,0,1]){let v=y*.8,R=.59*Math.cos(v)-.2,D=.59*Math.sin(v);x(R,0,D,.61,.22,.243).rotation.y=-v,x(R,.162,D,.477,.094,.096,"#ffcc68").rotation.y=-v}break}case"coin":f(0,0,0,.988,.38),d(0,.182,0,.928,.062,"#ffcf63",ye),g("coin",1.81,1.81,0,.201,0,-ye,0,0,!0);break;case"dome":S([[0,-.6],[.94,-.6],[.986,-.558],[.986,-.36],[.964,-.13],[.9,.09],[.76,.29],[.59,.45],[.3,.544],[0,.544]]),p(0,.51,0);break;case"bowl":S([[0,-n*.59],[e*.2,-n*.59],[e*.22,-n*.46],[e*.338,-n*.34],[e*.431,-n*.12],[e*.484,n*.18],[e*.488,n*.468],[0,n*.468]]);break;case"tassel":{let v=[],R=(U,B)=>{let V=U*En/24,k=B/8,$=(.293+.31*k*k)*(U%2?1:.86);return[Math.cos(V)*$+.23*k*k,n*(.5-k),Math.sin(V)*$]};for(let U=0;U<48;U++)for(let B=0;B<8;B++)v.push(...R(U,B),...R(U+1,B),...R(U,B+1),...R(U,B+1),...R(U+1,B),...R(U+1,B+1));let D=new _e;D.setAttribute("position",new Zt(v,3)),D.computeVertexNormals(),h(D),f(.23,-n*.5,0,.576,.03);for(let U=0;U<3;U++)d(0,n*.5-U*.1,0,.266,.064,o,ye);break}case"chain":for(let y of We){f(0,y*.79,0,.179,.57),f(0,y*.633,0,.297,.128);let v=d(0,.25*y,0,.235,.088);v.rotation.y=y===1?ye:0,v.scale.y=1.69}break;case"eave":m([[-1.44,1.14],[-1.44,-1.14],[-.93,-1.14],[-.89,-.87],[-.8,-.47],[-.58,-.1],[-.2,.19],[.2,.33],[.65,.39],[1.48,.39],[1.48,1.14]],.976);break;case"arch":case"slope":case"cap":{let y=e*.5-.06,v=n*.5-.055,R=r==="cap"?Array.from({length:11},(D,U)=>[-y*Math.cos(U*En/10),-v+2*v*Math.sin(U*En/10)]):[[-y,-v*.55],[-y*.63,.035],[-y*.02,v*.72],[y*.47,v],[y,v]];m([[-y,-v],[y,-v],...R.reverse()],s-.035),[4114322,4211421,6365716,6097498].includes(t)&&p(e*.5-.5,n*.5,0);break}case"waveIn":case"waveOut":case"waveCentre":case"waveCorner":case"ring2":case"ring3":{let y=e,v=(D,U)=>[-y*.5+.05+U*Math.cos(D),-y*.5+.05+U*Math.sin(D)],R=[...Array.from({length:19},(D,U)=>v(U*ye/18,y-.095)),...Array.from({length:19},(D,U)=>v((18-U)*ye/18,y-1))];if(m(R,n-.023,!0),r.startsWith("ring"))for(let D=0;D<4;D++){let[U,B]=v(.18+D*.4,y-.57);p(U,.18,B)}break}case"cloud":case"half":{r==="cloud"?(u(-.23,0,0,1.45,.37,1.92,.15),f(.235,0,0,.8,.37),f(.69,0,0,.46,.366)):(m(Array.from({length:28},(y,v)=>[.941*Math.cos(v*En/27),.91*Math.sin(v*En/27)-.45]),.382,!0),t===6503258&&p(0,.2,0));break}case"plane":case"tile":T();break;case"clip":case"grille":u(0,-.088,0,e-.03,.205,s-.03,.025);for(let y of[-1,0,1])u(0,.06,y*s*.32,e-.035,.246,.156,.028);break;case"cut":case"triangle":case"corner":{let y=e/2-.065,v=s/2-.065,R=r==="corner"?[[-y,-v],[y,-v],[y,0],[0,0],[0,v],[-y,v]]:r==="triangle"?[[-y,-v],[y,-v],[y,-v+.92],[-y+.92,v],[-y,v]]:[[-y,-v],[y,-v],[y,v*.02],[0,v],[-y,v]];m(R,n-.026,!0),[6217194,6388241].includes(t)||b(Math.round(e),Math.round(s),n/2-.015,(D,U)=>r==="triangle"?D+U<.12:D+U<.89);break}case"round":case"disk":case"gear":case"stud":case"dumpling":{let y=.486*Math.min(e,s);if(r==="dumpling")x(0,0,0,e/2,n/2,s/2);else if(r==="stud")S([[y*.5,-n*.476],[y*.89,-n*.476],[y,-n*.302],[y,n*.33],[y*.87,n*.46],[y*.59,n*.46],[y*.59,-n*.43]]),f(0,-n*.32,0,y*.565,.041,"#5f311e");else{if(f(0,0,0,y,n-.019),r==="gear")for(let v=0;v<24;v++)f(.96*Math.cos(v*En/12),0,.96*Math.sin(v*En/12),.092,n);r==="round"&&e>.82&&b(e>1.2?2:1,e>1.2?2:1),t===4585146&&p(0,.18,0)}break}case"light":T(),b(),f(1.5,0,0,.55,.32,"#ffdf70",0,ye),u(-.35,-.42,0,2.38,.8,2,.08,"#494d57");break;case"pave":if(T(),t===6134378)for(let y of We)u(0,n/2,y*s*.32,e*.6,.024,.26,.01,"#ccc9bf");else for(let y of We)p(y*(e>2?1:0),.19,y*(s>2?1:0));break;case"rod":case"axle":{let y=f(0,0,0,.46*n,Math.max(e,s));y.rotation[e>s?"z":"x"]=ye;break}case"statue":f(0,-.16,0,.22,.77,o,0,0,.347),x(0,.44,0,.263,.29,.25),f(0,-.64,0,.419,.2);break;case"post":f(0,0,0,.17,n),f(0,n/2,.42,.17,1.77,o,ye);break;case"fork":case"scissors":case"sticks":for(let y of We)_([[0,-.77,0],[.12*y,0,0],[y*(r==="sticks"?.13:.43),.78,0]],.093),r==="scissors"&&d(.31*y,.82,0,.28,.08);break;case"handle":for(let y of We)d(.57*y,0,0,.385,.147,o,ye);f(0,0,0,.134,1.23,o,0,ye);break;case"rounded":u(0,0,0,e>s?e-1:e-.04,n-.025,s>e?s-1:s-.04,.09);for(let y of We)f(y*(e-1)/2,0,y*(s-1)/2,.485,n-.021);b();break;case"jumper":T(),p(0,n/2,0);break;case"bin":u(0,-n*.41,0,e,.2,s);for(let y of We)u(y*(e/2-.086),0,0,.15,n,s),u(0,0,y*(s/2-.094),e,n,.15);break;case"separator":u(0,0,0,8,.58,2,.24);for(let y=0;y<13;y++)u(y*.34-2,.32,0,.12,.13,1.68,.04);for(let y of We)p(-3.47,.28,y*.5);break;default:if(T(),r==="tech")for(let y=1;y<e;y++){let v=y-e/2;f(v,0,s/2,.31,.04,"#331a24",ye),d(v,0,s/2,.346,.04)}if(r==="side"||r==="bracket"){t===6030266&&f(0,0,-s/2-.105,.298,.217,o,-ye);let y=n>1.45?2:1;for(let v=.5;v<e;v++)for(let R=0;R<y;R++)p(v-e/2,R-(y-1)/2,s/2,!0)}s>=.7&&b()}c.updateMatrixWorld(!0);let E=[];c.traverse(y=>{if(!y.isMesh)return;let v=y.geometry.index?y.geometry.toNonIndexed():y.geometry.clone();v.deleteAttribute("uv"),v.applyMatrix4(y.matrixWorld);let R=new Float32Array(v.attributes.position.count*3),D=y.material.color;for(let U=0;U<R.length;U+=3)D.toArray(R,U);v.setAttribute("color",new be(R,3)),E.push(v)});let C=Tu(bu(E),1e-5);C.computeBoundingSphere();let L={key:a,shape:r,surfaces:[{geo:C,mat:Q3.has(o)?t4:o==="#ffb329"?e4:j3},...l]};return Qc.set(a,L),L}function n4(){let i=document.createElement("canvas");i.width=i.height=1536;let t=i.getContext("2d");t.translate(768,768);let e=t.createRadialGradient(0,-70,20,0,-70,890);for(let[r,o]of[[0,"#881d31"],[.65,"#5c1021"],[1,"#2c1420"]])e.addColorStop(r,o);t.fillStyle=e,t.fillRect(-768,-768,1536,1536);function n(r,o,a){t.lineWidth=o,t.strokeStyle=a,t.beginPath(),t.arc(0,0,r,0,Math.PI*2),t.stroke()}for(let r=5;r<680;r+=1.7)n(r,.55,"#ffb87817");for(let[r,o]of[[763,9],[750,2],[691,2],[684,1.6],[645,2]])n(r,o,"#ffb153");t.strokeStyle="#f8a74a",t.lineWidth=2.6;for(let r=0;r<96;r++)t.rotate(Math.PI/48),t.stroke(new Path2D("M0 699H23V737H-16V710H12V727H-5V720H4M0 699H-24V737"));let s=new Sn(i);return s.colorSpace=ve,s.anisotropy=8,s}function Cu(i,t){let e=new Me;i.add(e);function n(_,m,p){return new ze({color:_,metalness:m,roughness:p})}let s=n(15311682,.58,.275),r=n(6689058,.05,.23);function o(_,m,p,b,S){let g=new Qt(new Ln(_,m,b,160),S);g.position.y=p,g.receiveShadow=!0,e.add(g)}o(14.26,14.14,-.57,.36,r),o(14.36,14.36,-.54,.087,s),o(14.98,14.38,-.35,.25,r),o(15.02,14.99,-.218,.08,s),o(15.04,15.04,-.092,.17,r);let a=new Qt(new Qn(15.04,160),new ze({map:n4(),roughness:.55,metalness:.04}));a.receiveShadow=!0,a.rotation.x=-Math.PI/2,e.add(a);let c=[];function l(_,m,p,b=.018){let S=new Qt(new un(_,m),new ln({map:t,color:656150,transparent:!0,depthWrite:!1,opacity:p}));return S.rotation.x=-Math.PI/2,S.position.y=b,i.add(S),c.push(S),S}let h=l(53,52,.96),u=l(60,56,.97),f=l(39,34,.78,.77),d=[0,1,2].map(()=>l(35,33,.78)),x=new Qt(new un(320,320),new Ar({color:331031,opacity:.32}));return x.rotation.x=-Math.PI/2,x.position.y=-.012,x.receiveShadow=!0,i.add(x),(_,m,p=!1)=>{let[b,S,g]=yu(_);e.position.set(b,S,g),h.position.set(b,.009,g),u.position.set(-19,.009,5),u.material.opacity=p?0:.94*(1-zt(_,22.3,30.98));let T=Math.min(3,Math.floor((_-2)/6)+1),E=0;for(let C=0;C<4;C++){let L=m[C].elements,y=L[13]+[0,6.4,14.77,20.85][C],v=zt(_,1.25+C*8,2.3+C*8)*(1-zt(y,.7,6.2));Math.hypot(L[12]-b,L[14]-g)<10&&(E=Math.max(E,v)),C<3&&(d[C].position.set(L[12],.022,L[14]),d[C].material.opacity=p?0:.86*v*zt(Math.hypot(L[12]-b,L[14]-g),9,22))}f.position.set(b,.772,g),f.material.opacity=E*.86}}function z6(i,{rabbit:t=!1}={}){let e=new ja({canvas:i,antialias:!0,alpha:!0,preserveDrawingBuffer:!1,powerPreference:"high-performance"});e.shadowMap.enabled=!0,e.shadowMap.autoUpdate=!1,e.shadowMap.type=na;let n=new Ni,s=new Le(24,16/9,1.3,380),r=null,o=new p0,a=new Fs(e);n.environment=a.fromScene(o,.04).texture,n.environmentIntensity=.315,o.dispose(),a.dispose();let c=new _i(16772562,1.92);c.castShadow=!0,Object.assign(c.shadow.camera,{top:47,bottom:-47,left:-47,right:47,near:1,far:170}),c.shadow.mapSize.setScalar(1024),c.shadow.bias=-146e-6,c.shadow.normalBias=.038,c.shadow.radius=2;let l=new _i(16759131,2.88);l.position.set(24,23,-36);let h=new _i(10674943,.86);h.position.set(34,12,19);let u=new _i(6346495,1.58);u.position.set(-29,13,-28);let f=new gi(16764550,0,9,1.65);f.position.set(0,12,-8.4),n.add(f),n.add(c,c.target,l,h,u,new Ir(16772051,15432018,.29));let d=document.createElement("canvas");d.width=d.height=128;let x=d.getContext("2d"),_=x.createRadialGradient(64,64,0,64,64,64);for(let[rt,ut]of[[0,1],[.26,.77],[.48,.35],[.75,.068],[1,0]])_.addColorStop(rt,"rgba(255,255,255,"+ut+")");x.fillStyle=_,x.fillRect(0,0,128,128);let m=new Sn(d),p=n.children.length,b=Cu(n,m),S=n.children.slice(p),g=[[-7,22,8],[7,22,8],[0,11,8],[.1,21,-1]].map(rt=>{let ut=new gi(16753452,0,13,1.7);return ut.position.set(...rt),n.add(ut),ut}),T=vu(),E=new Map,C=new Set,L=new $t,y=new Set;for(let rt of T)rt.temp=Au(rt),E.has(rt.temp)||E.set(rt.temp,[]),E.get(rt.temp).push(rt);let v=t?Bc(!1):null,R=new Me;n.add(R);for(let[rt,ut]of E){let Vt=rt.surfaces.map(({geo:It,mat:q,art:tt})=>{v&&tt==="mouse"&&(q=q.clone(),q.map=q.emissiveMap=v),["6429055","6065839","6429472"].includes(ut[0].id)&&(q=q.clone(),q.emissive.setHex(ut[0].id==="6429472"?16763748:16727815),y.add(q));let mt=new Fi(It,q,ut.length);return mt.castShadow=!tt,mt.receiveShadow=!0,mt.frustumCulled=!1,mt.userData.pieces=ut,tt==="pane"&&C.add(q),R.add(mt),mt});ut.forEach((It,q)=>{It.meshes=Vt,It.index=q})}let D=[];function U(rt,ut,Vt,It,q,tt){let mt=new pr(new bs({map:m,color:It,transparent:!0,depthWrite:!1,blending:Dr}));mt.position.set(rt,ut,Vt),mt.scale.setScalar(q),n.add(mt),D.push({sprite:mt,power:tt})}for(let rt=0;rt<8;rt++){let ut=rt*Math.PI/4;U(Math.sin(ut)*7.09,11.12,Math.cos(ut)*7.09,16756803,8,.215)}for(let rt of T.filter(ut=>ut.id==="6429055"))U(rt.x,rt.y+.43,rt.z,16734230,5.55,.38),U(rt.x*1.075,rt.y+.43,rt.z*1.075,16747040,2.24,.48);let B=["shadow","silhouette"].map(rt=>{let Vt=t&&rt==="silhouette"?Bc(!0):n0(rt),It=new Qt(new un(3.12,3.12),new ln({map:Vt,transparent:!0,depthWrite:!1}));return It.position.set(0,11.19,6.939),It.renderOrder=3,n.add(It),It}),V=Array.from({length:4},()=>new $t);function k(rt,ut={}){let{open:Vt=f0(rt),light:It=Jc(rt),slide:q=$c(rt),zoom:tt=1,az:mt=0,el:Pt=0}=ut,[,bt,Wt,ie,P,et,K]=ut.lens??Kc(rt);ut.interactive&&(rt>=53&&(ie=0),rt>37.7&&rt<41.1&&ut.door===0&&(ie=0)),bt+=mt,Wt=Math.min(1.49,Math.max(.045,Wt+Pt));let J=K/tt/2/Math.tan(s.fov*Math.PI/360);s.position.set(ie+Math.sin(bt)*J*Math.cos(Wt),P+J*Math.sin(Wt),et+Math.cos(bt)*J*Math.cos(Wt)),s.lookAt(ie,P,et),s.updateMatrixWorld();let Z=53-32*zt(rt,32.8,37.7);Object.assign(c.shadow.camera,{top:Z,bottom:-Z,left:-Z,right:Z}),c.shadow.camera.updateProjectionMatrix(),c.position.set(-38,82,41),c.target.position.set(0,13,0);let dt=ut.isolate===!0,st=0;if(ut.rebuild!==!1){for(let Q of T){Mu(Q,rt,Vt,L,ut.door)&&st++,dt&&Q.module!==Math.floor(rt/8)&&L.makeScale(0,0,0),ut.parts&&ut.parts(Q,L);for(let Dt of Q.meshes)Dt.setMatrixAt(Q.index,L)}for(let Q of R.children)Q.instanceMatrix.needsUpdate=!0,Q.boundingSphere=null}V.forEach((Q,Dt)=>d0(Dt,rt,Q)),b(rt,V,dt),S[0].visible=S[1].visible=S[3].visible=!ut.heap,S[2].visible=!!ut.heap||!!ut.alsoPile,S.at(-1).visible=!1,h.intensity=ut.heap?1.18:1.08,u.intensity=ut.heap?3.85:2.32,c.color.setHex(ut.heap?13822719:16773079),l.color.setHex(ut.heap?9689599:16755531),e.shadowMap.needsUpdate=ut.rebuild!==!1;for(let[Q,Dt]of B.entries())Dt.material.opacity=.895*It*(Q?zt(q,.44,1):1-zt(q,0,.56)),Dt.visible=Dt.material.opacity>.001;f.intensity=14*zt(rt,38,39.05)*(1-zt(rt,40.42,41.08)),ut.core?(f.position.set(.7,11.48,4.26),f.intensity=ut.core*6.5):(f.position.set(0,12,-8.4),ut.macro&&rt>38&&rt<41&&(f.intensity*=.26+.36*zt(ut.door??0,0,1)));for(let Q of y)Q.emissiveIntensity=Q.emissive.getHex()===16763748&&ut.core?.4*ut.core:It*.54;for(let Q of g)Q.intensity=It*(Q.position.x===0?4.5:23);c.intensity=1.94-It*.38,l.intensity=2.94+It*.82;for(let Q of C)Q.emissive.setHex(16757573),Q.emissiveIntensity=.035+It*.94,Q.color.setScalar(.82-It*.46);for(let{sprite:Q,power:Dt}of D)Q.visible=It>0,Q.material.opacity=Dt*It;if(ut.highlight){let Q=ut.highlight;Q.meshes[0].getMatrixAt(Q.index,ct.matrix),ct.matrixWorldNeedsUpdate=!0,ut.onPosition(W.setFromMatrixPosition(ct.matrix).project(s))}return r&&ut.ambient!==!1?r(n,J,ut.macro||0):e.render(n,s),st}function $(rt,ut){let Vt=new Lr;Vt.setFromCamera(new it(rt,ut),s);let It=Vt.intersectObjects(R.children,!1)[0];return It?.object.userData.pieces[It.instanceId]}let W=new I,ct=new Me;ct.matrixAutoUpdate=!1,n.add(ct);let gt=new ln({color:16769666,transparent:!0,opacity:.78,depthWrite:!1,depthTest:!1});function Mt(rt){if(ct.clear(),!!rt)for(let ut of rt.meshes){let Vt=new Qt(ut.geometry,gt);Vt.renderOrder=45,Vt.frustumCulled=!1,ct.add(Vt)}}return{renderer:e,camera:s,scene:n,pieces:T,draw:k,pick:$,markPiece:Mt}}export{Jc as lightAt,z3 as marks,f0 as openAt,O3 as seconds,Kc as shot,$c as slideAt,zt as smooth,z6 as studio};
/*! Bundled license information:

three/build/three.core.js:
three/build/three.module.js:
  (**
   * @license
   * Copyright 2010-2025 Three.js Authors
   * SPDX-License-Identifier: MIT
   *)
*/
