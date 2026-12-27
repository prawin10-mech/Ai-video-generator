// The picture engine: triangles in, finished film frame out.
// gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC render.c -o render.so -lm
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
typedef struct {float x,y,z;} v3;
static inline v3 V(float x,float y,float z){v3 r={x,y,z};return r;}
static inline v3 add(v3 a,v3 b){return V(a.x+b.x,a.y+b.y,a.z+b.z);}
static inline v3 sub(v3 a,v3 b){return V(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline v3 mul(v3 a,float s){return V(a.x*s,a.y*s,a.z*s);}
static inline v3 had(v3 a,v3 b){return V(a.x*b.x,a.y*b.y,a.z*b.z);}
static inline float dot(v3 a,v3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline v3 cross(v3 a,v3 b){return V(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static inline v3 norm(v3 a){return mul(a,1.f/(sqrtf(dot(a,a))+1e-9f));}
static inline v3 mixv(v3 a,v3 b,float t){return add(mul(a,1-t),mul(b,t));}
static inline float clampf(float x,float a,float b){return x<a?a:x>b?b:x;}
static inline float sat(float x){return clampf(x,0,1);}
static inline float sstep(float a,float b,float x){x=sat((x-a)/(b-a));return x*x*(3-2*x);}
#define L3(p) V((p)[0],(p)[1],(p)[2])

// materials
enum{GROUND,BARK,LEAF,CLOTH,SMOOTH,STONE,PELT,LITTER,TREE,NEEDLE,WATER,GLOW,LEATHER,METAL,SNOWM,PAINT,SKIN,COTTON,FURM,TILE,WALL,WOOD,GLASSY,FOODM};

// every knob is a float so Python can fill it by name (see engine.py for the same list)
typedef struct {
  float w,h,jx,jy,fov,time,seed,exposure;
  float pos[3],R[9];
  float sun[3],suncol[3],ambup[3],ambdn[3];
  float zenith[3],horizon[3],glow[3];
  float disc,stars,aurora,clouds;
  float fogdens,fograys,snow,wet;
  float lpos[3],lcol[3],lrad;        // fire or lantern
  float torch,tcol[3];               // head torch
  float fire[3],firesize;            // flames are drawn here
  float focus,focusfull,blur,far;
  float ao,melt,wind;
} P;

typedef struct {int n;float *VV,*N,*K,*U;uint8_t *M;float *c;int dyn;} Mesh;   // c: centre+radius
typedef struct {float x[3],y[3],q[3];const Mesh*m;int src;float w[9];int y0,y1;} ST;

static float TAB[256][256];static int ready=0;
static void init(){if(ready)return;uint32_t s=12345;for(int i=0;i<256;i++)for(int j=0;j<256;j++){s^=s<<13;s^=s>>17;s^=s<<5;TAB[i][j]=(s>>8)/16777216.f;}ready=1;}
static inline float noise(float x,float y){
  float fx=floorf(x),fy=floorf(y);int a=(int)fx&255,b=(int)fy&255,c=(a+1)&255,d=(b+1)&255;x-=fx;y-=fy;
  x=x*x*(3-2*x);y=y*y*(3-2*y);
  return (TAB[a][b]*(1-x)+TAB[c][b]*x)*(1-y)+(TAB[a][d]*(1-x)+TAB[c][d]*x)*y;}
static inline float noise3(float x,float y,float z){float f=floorf(z);float t=z-f;t=t*t*(3-2*t);
  return noise(x+f*37.3f,y+f*17.7f)*(1-t)+noise(x+(f+1)*37.3f,y+(f+1)*17.7f)*t;}
static inline float fbm(float x,float y){return noise(x,y)*.5f+noise(x*2.1f+5,y*2.1f)*.27f+noise(x*4.3f,y*4.3f+9)*.15f+noise(x*8.7f+3,y*8.7f)*.08f;}
static inline float rnd(uint32_t*s){*s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return (*s>>8)/16777216.f;}

// leaf outlines. u is offset by 10 for oval leaves, 20 for pine needles
static inline int leafmask(float u,float v,float px){
  if(u>15){u-=20;float a=fabsf(u);if(v<-1.2f||v>1.25f)return 0;
    if(a<.05f)return 1;
    if(px<1.9f){float fr=px>.95f?24.f:px>.47f?12.f:px>.23f?6.f:3.f;float lm=.95f*(1-.55f*sat(v))*sat((v+1.25f)*2.5f)*(.62f+.38f*TAB[(int)((v-a*.7f+3)*17)&255][5+(u>0)]);return a<lm&&TAB[(int)((u+2)*fr)&255][(int)((v-a*.7f+3)*fr*1.6f)&255]<.64f-.34f*a/lm;}
    float lim=.95f*(1-.55f*sat(v))*sat((v+1.25f)*2.5f);if(a>lim)return 0;
    float j=TAB[(int)((v+2)*23)&255][u>0];float s=(v-a*(.62f+.25f*j))*17.f+(u>0?.5f:0);s-=floorf(s);if(a>lim*(.72f+.28f*TAB[(int)((v-a*.7f+3)*17)&255][5+(u>0)]))return 0;return s<.52f-.26f*a/lim;}
  if(u>5){u-=10;float a=fabsf(u);if(a<.03f&&v<0&&v>-1.3f)return 1;float k=1-v*v;if(k<=0)return 0;
    return a<.56f*powf(k,.75f)*(1-.22f*v)+.02f*cosf(v*40);}
  if(fabsf(u)<.035f&&v<0&&v>-1.25f)return 1;
  float vv=v+.12f,r=u*u+vv*vv;if(r>1.05f)return 0;if(r<.12f)return 1;float a=atan2f(u,vv);
  float e=.40f+.56f*powf(fabsf(cosf(2.5f*a)),.8f)*(.8f+.2f*cosf(a))+.045f*cosf(21*a);return r<e*e;}

void*mesh_new(int n,const float*VV,const float*N,const float*K,const float*U,const uint8_t*M){
  init();Mesh*m=malloc(sizeof(Mesh));m->n=n;m->dyn=0;size_t f=sizeof(float);
  m->VV=malloc(n*9*f);memcpy(m->VV,VV,n*9*f);m->N=malloc(n*9*f);memcpy(m->N,N,n*9*f);
  m->K=malloc(n*3*f);memcpy(m->K,K,n*3*f);m->U=malloc(n*6*f);memcpy(m->U,U,n*6*f);m->M=malloc(n);memcpy(m->M,M,n);
  m->c=malloc(n*4*f);
  #pragma omp parallel for
  for(int i=0;i<n;i++){const float*p=VV+9*i;v3 c=mul(add(add(L3(p),L3(p+3)),L3(p+6)),1/3.f);float r=0;
    for(int k=0;k<3;k++){v3 d=sub(L3(p+3*k),c);float q=dot(d,d);if(q>r)r=q;}
    m->c[4*i]=c.x;m->c[4*i+1]=c.y;m->c[4*i+2]=c.z;m->c[4*i+3]=sqrtf(r);}
  return m;}
void mesh_moving(void*m){((Mesh*)m)->dyn=1;}
// evenly spread noise: far less grain than plain random numbers
static inline float ign(int x,int y){float f=.06711056f*x+.00583715f*y;f=52.9829189f*(f-floorf(f));return f-floorf(f);}
void mesh_free(void*p){Mesh*m=p;if(!m)return;free(m->VV);free(m->N);free(m->K);free(m->U);free(m->M);free(m->c);free(m);}

// ------------------------------------------------------------ drawing with a depth buffer
static void rast(const ST*t,float*zb,int*id,int idx,int W,int y0,int y1){
  float ax=t->x[0],ay=t->y[0],bx=t->x[1],by=t->y[1],cx=t->x[2],cy=t->y[2];
  float ar=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay);if(fabsf(ar)<1e-7f)return;float ia=1/ar;
  float mnx=fminf(ax,fminf(bx,cx)),mxx=fmaxf(ax,fmaxf(bx,cx)),mny=fminf(ay,fminf(by,cy)),mxy=fmaxf(ay,fmaxf(by,cy));
  int X0=mnx<0?0:(int)ceilf(mnx-.5f),X1=mxx>W?W-1:(int)floorf(mxx-.5f),Y0=mny<y0?y0:(int)ceilf(mny-.5f),Y1=mxy>y1?y1-1:(int)floorf(mxy-.5f);
  if(X1>=W)X1=W-1;if(Y1>=y1)Y1=y1-1;if(X0<0)X0=0;if(Y0<y0)Y0=y0;
  const uint8_t mat=t->m->M[t->src];int cut=(mat==LEAF||mat==LITTER||mat==NEEDLE);const float*U=t->m->U+6*t->src;
  if(cut&&U[0]==0&&U[1]==0&&U[2]==0&&U[3]==0)cut=0;
  float pxs=0;if(cut){const float*v=t->m->VV+9*t->src;v3 e=sub(L3(v+3),L3(v+6));float len=sqrtf(dot(e,e)),dx=(bx-cx),dy=(by-cy),qm=.5f*(t->q[1]+t->q[2]);pxs=sqrtf(dx*dx+dy*dy)/(len*qm+1e-6f)*.016f;}
  float d0=-(cy-by)*ia,d1=-(ay-cy)*ia;
  for(int y=Y0;y<=Y1;y++){float py=y+.5f,px=X0+.5f;
    float b0=((bx-px)*(cy-py)-(cx-px)*(by-py))*ia,b1=((cx-px)*(ay-py)-(ax-px)*(cy-py))*ia;
    float*z=zb+(size_t)y*W;int*d=id?id+(size_t)y*W:0;
    for(int x=X0;x<=X1;x++,b0+=d0,b1+=d1){float b2=1-b0-b1;if(b0<0||b1<0||b2<0)continue;
      float q=b0*t->q[0]+b1*t->q[1]+b2*t->q[2];if(q<=z[x])continue;
      if(cut){float w0=b0*t->q[0]/q,w1=b1*t->q[1]/q,w2=1-w0-w1;float o0=w0*t->w[0]+w1*t->w[3]+w2*t->w[6],o1=w0*t->w[1]+w1*t->w[4]+w2*t->w[7],o2=1-o0-o1;
        if(!leafmask(o0*U[0]+o1*U[2]+o2*U[4],o0*U[1]+o1*U[3]+o2*U[5],pxs*q))continue;}
      z[x]=q;if(d)d[x]=idx;}}}

typedef struct {ST*a;int n,cap;} List;
static ST*push(List*l){if(l->n==l->cap){l->cap=l->cap?l->cap*2:65536;l->a=realloc(l->a,l->cap*sizeof(ST));}return l->a+l->n++;}

// project triangles through a camera (persp) into lists, cutting those that cross the lens
static float WT=0,WA=0;   // wind time and strength
static inline v3 blow(v3 p,float a){float g=.6f+.4f*sinf(WT*.55f+p.x*.12f+p.z*.09f);float h=fminf(p.y*.12f,1);
  float s=sinf(WT*1.35f+p.x*.55f+p.z*.37f)*.6f+sinf(WT*3.1f+p.x*1.9f+p.y*1.1f+p.z*1.3f)*.28f+sinf(WT*6.7f+p.x*5+p.z*4+p.y*3)*.10f;return V(p.x+a*g*h*(s+.5f),p.y+a*.45f*g*h*sinf(WT*2.2f+p.x*1.3f+p.z*1.7f),p.z+a*.5f*g*h*s);}
static void project(const Mesh*m,const float*pos,const float*R,float foc,float cx,float cy,int W,int H,float nearz,float farz,List*out){
  float ax=(W*.5f+2)/foc,ay=(H*.5f+2)/foc,sx=sqrtf(1+ax*ax),sy=sqrtf(1+ay*ay);v3 o=L3(pos),r0=L3(R),r1=L3(R+3),r2=L3(R+6);
  #pragma omp parallel for schedule(static) num_threads(omp_get_max_threads())
  for(int part=0;part<omp_get_max_threads();part++){int np=omp_get_max_threads();List*L=out+part;
    for(int i=(long)m->n*part/np;i<(long)m->n*(part+1)/np;i++){const float*c=m->c+4*i;v3 d=sub(L3(c),o);float rad=c[3];
      float z=dot(d,r2);if(z<-rad+nearz||z>farz)continue;float x=dot(d,r0);if(fabsf(x)>z*ax+rad*sx)continue;float y=dot(d,r1);if(fabsf(y)>z*ay+rad*sy)continue;
      v3 p[3];int in=0;const float*v=m->VV+9*i;
      int sw=WA>0&&!m->dyn&&(m->M[i]==NEEDLE||m->M[i]==LEAF);for(int k=0;k<3;k++){v3 q0=L3(v+3*k);if(sw)q0=blow(q0,WA);v3 e=sub(q0,o);p[k]=V(dot(e,r0),dot(e,r1),dot(e,r2));in+=p[k].z>nearz;}
      if(!in)continue;
      float poly[5][6];int n=0;
      if(in==3){for(int k=0;k<3;k++){poly[k][0]=p[k].x;poly[k][1]=p[k].y;poly[k][2]=p[k].z;for(int j=0;j<3;j++)poly[k][3+j]=j==k;}n=3;}
      else for(int k=0;k<3;k++){int b=(k+1)%3;
        if(p[k].z>nearz){float*q=poly[n++];q[0]=p[k].x;q[1]=p[k].y;q[2]=p[k].z;for(int j=0;j<3;j++)q[3+j]=j==k;}
        if((p[k].z>nearz)!=(p[b].z>nearz)){float s=(nearz-p[k].z)/(p[b].z-p[k].z);float*q=poly[n++];q[0]=p[k].x+s*(p[b].x-p[k].x);q[1]=p[k].y+s*(p[b].y-p[k].y);q[2]=nearz;
          for(int j=0;j<3;j++)q[3+j]=(j==k)*(1-s)+(j==b)*s;}}
      for(int k=1;k+1<n;k++){int id[3]={0,k,k+1};ST t;t.m=m;t.src=i;float mn=1e9,mx=-1e9;
        for(int j=0;j<3;j++){float*q=poly[id[j]];float iz=1/q[2];t.x[j]=cx+foc*q[0]*iz;t.y[j]=cy-foc*q[1]*iz;t.q[j]=iz;memcpy(t.w+3*j,q+3,12);mn=fminf(mn,t.y[j]);mx=fmaxf(mx,t.y[j]);}
        if(mx<0||mn>H)continue;t.y0=mn<0?0:(int)mn;t.y1=mx>H?H:(int)mx+1;*push(L)=t;}}}}

static void drawall(List*L,int nl,float*zb,int*id,int W,int H){
  int B=omp_get_max_threads()*6;int base[64];int s=0;for(int i=0;i<nl;i++){base[i]=s;s+=L[i].n;}
  #pragma omp parallel for schedule(dynamic,1)
  for(int b=0;b<B;b++){int y0=(long)H*b/B,y1=(long)H*(b+1)/B;
    for(int l=0;l<nl;l++)for(int i=0;i<L[l].n;i++){ST*t=L[l].a+i;if(t->y1<y0||t->y0>=y1)continue;rast(t,zb,id,base[l]+i,W,y0,y1);}}}

// ------------------------------------------------------------ shadows from the sun or moon
typedef struct {int n;float px,o[3],B[9];float*z;} SMap;
void*sun_new(const void**ms,int nm,const float*sun,const float*centre,float reach,int n,const void*under){
  SMap*s=malloc(sizeof(SMap));s->n=n;s->px=2*reach/n;v3 S=L3(sun);v3 r=norm(cross(V(0,1,0),S)),u=cross(S,r);
  float B[9]={r.x,r.y,r.z,u.x,u.y,u.z,S.x,S.y,S.z};memcpy(s->B,B,36);v3 c=L3(centre);
  s->o[0]=roundf(dot(r,c)/s->px)*s->px-reach;s->o[1]=roundf(dot(u,c)/s->px)*s->px-reach;s->o[2]=roundf(dot(S,c))-150;
  s->z=calloc((size_t)n*n,4);if(under)memcpy(s->z,((SMap*)under)->z,(size_t)n*n*4);
  int T=omp_get_max_threads();List*L=calloc(T*nm,sizeof(List));
  for(int q=0;q<nm;q++){const Mesh*m=ms[q];
    #pragma omp parallel for
    for(int part=0;part<T;part++)for(int i=(long)m->n*part/T;i<(long)m->n*(part+1)/T;i++){const float*c=m->c+4*i;v3 p=L3(c);
      float x=(dot(p,r)-s->o[0])/s->px,y=(dot(p,u)-s->o[1])/s->px,R=c[3]/s->px;if(x<-R||y<-R||x>n+R||y>n+R||m->M[i]==WATER||m->M[i]==GLOW)continue;
      ST t;t.m=m;t.src=i;float mn=1e9,mx=-1e9;const float*v=m->VV+9*i;
      for(int k=0;k<3;k++){v3 a=L3(v+3*k);t.x[k]=(dot(a,r)-s->o[0])/s->px;t.y[k]=(dot(a,u)-s->o[1])/s->px;t.q[k]=dot(a,S)-s->o[2];for(int j=0;j<3;j++)t.w[3*k+j]=j==k;mn=fminf(mn,t.y[k]);mx=fmaxf(mx,t.y[k]);}
      if(mx<0||mn>n)continue;t.y0=mn<0?0:(int)mn;t.y1=(int)mx+1;*push(L+q*T+part)=t;}}
  drawall(L,T*nm,s->z,0,n,n);for(int i=0;i<T*nm;i++)free(L[i].a);free(L);return s;}
void sun_free(void*p){SMap*s=p;if(s){free(s->z);free(s);}}
static inline float sgap(const SMap*s,float x,float y,float d){int i=(int)floorf(x),j=(int)floorf(y);if(i<0||j<0||i>=s->n||j>=s->n)return 0;return s->z[(size_t)j*s->n+i]-d;}
static inline v3 smp(const SMap*s,v3 p){return V((dot(p,L3(s->B))-s->o[0])/s->px,(dot(p,L3(s->B+3))-s->o[1])/s->px,dot(p,L3(s->B+6))-s->o[2]);}
static float softsun(const SMap*s,v3 p,float bias,float ig){
  v3 q=smp(s,p);float e=sat((.5f*s->n-fmaxf(fabsf(q.x-.5f*s->n),fabsf(q.y-.5f*s->n)))/(s->n*.1f));if(e<=0)return .6f;
  float turn=ig*6.283f,far=0;int c=0;q.z+=bias;
  for(int k=0;k<4;k++){float a=turn+k*2.4f,r=sqrtf((k+.5f)/4)*.18f/s->px;float g=sgap(s,q.x+cosf(a)*r,q.y+sinf(a)*r,q.z);if(g>0){far+=g;c++;}}
  float rad=clampf((c?far/c:0)*.022f,.02f,.32f)/s->px,lit=0;
  for(int k=0;k<7;k++){float a=turn+k*2.4f+1,r=sqrtf((k+.5f)/7)*rad;lit+=sgap(s,q.x+cosf(a)*r,q.y+sinf(a)*r,q.z)<=0;}
  return lit/7*e+.6f*(1-e);}

// shadows around a fire: six pictures, one per direction
typedef struct {int n;float pos[3];float*z[6];} CMap;
static const float FR[6][9]={{0,0,-1,0,1,0,1,0,0},{0,0,1,0,1,0,-1,0,0},{1,0,0,0,0,-1,0,1,0},{1,0,0,0,0,1,0,-1,0},{1,0,0,0,1,0,0,0,1},{-1,0,0,0,1,0,0,0,-1}};
void*cube_new(const void**ms,int nm,const float*pos,int n,float farz,const void*under){
  CMap*c=malloc(sizeof(CMap));c->n=n;memcpy(c->pos,pos,12);int T=omp_get_max_threads();
  for(int f=0;f<6;f++){c->z[f]=calloc((size_t)n*n,4);if(under)memcpy(c->z[f],((CMap*)under)->z[f],(size_t)n*n*4);
    List*L=calloc(T,sizeof(List));for(int q=0;q<nm;q++)project(ms[q],pos,FR[f],n*.5f,n*.5f,n*.5f,n,n,.12f,farz,L);
    drawall(L,T,c->z[f],0,n,n);for(int i=0;i<T;i++)free(L[i].a);free(L);}
  return c;}
void cube_free(void*p){CMap*c=p;if(c){for(int f=0;f<6;f++)free(c->z[f]);free(c);}}
static float softfire(const CMap*c,v3 p,v3 Ng,float ig,int sub4){float lit=0;v3 d=sub(p,L3(c->pos));float len=sqrtf(dot(d,d));v3 dn=mul(d,1/len),t1=norm(cross(fabsf(dn.y)<.9f?V(0,1,0):V(1,0,0),dn)),t2=cross(dn,t1);
  for(int k=0;k<3;k++){float an=ig*6.283f+(k*4+sub4)*2.4f,rr=sqrtf((k*4+sub4+.5f)/12)*(.03f+.022f*len);v3 of=add(mul(t1,cosf(an)*rr),mul(t2,sinf(an)*rr));if(dot(of,Ng)<0)of=mul(of,-1);v3 e=add(d,of);float ax=fabsf(e.x),ay=fabsf(e.y),az=fabsf(e.z);
    int f=ax>ay&&ax>az?(e.x>0?0:1):ay>az?(e.y>0?2:3):(e.z>0?4:5);const float*R=FR[f];float z=dot(e,L3(R+6)),x=dot(e,L3(R)),y=dot(e,L3(R+3));if(z<.12f){lit+=1;continue;}
    int i=(int)((x/z*.5f+.5f)*c->n),j=(int)((.5f-y/z*.5f)*c->n);i=i<0?0:i>=c->n?c->n-1:i;j=j<0?0:j>=c->n?c->n-1:j;
    float q=c->z[f][(size_t)j*c->n+i];lit+=q<=0||1/q>z-.07f-.045f*z;}
  return lit/3;}

// ------------------------------------------------------------ sky and air
static v3 airc(const P*p,v3 d){v3 S=L3(p->sun);float s=sat(dot(d,S)),up=sat(d.y);
  v3 b=mixv(L3(p->horizon),L3(p->zenith),powf(up,.55f));return add(b,mul(L3(p->glow),.45f*powf(s,5)+.9f*powf(s,40)));}
static v3 skyc(const P*p,v3 d){v3 b=airc(p,d);v3 S=L3(p->sun);float s=sat(dot(d,S));float cl=0;
  if(d.y>.015f&&p->clouds>0){float k=1/(d.y+.12f);float f=fbm(d.x*k*1.6f+p->time*.006f,d.z*k*1.6f+3);cl=sstep(.62f-.34f*p->clouds,.95f-.22f*p->clouds,f)*sat(d.y*7)*p->clouds;
    v3 cc=add(mul(add(L3(p->horizon),L3(p->zenith)),.62f),mul(L3(p->glow),.10f+.7f*powf(s,3)));b=mixv(b,cc,cl*.85f);}
  float az=atan2f(d.x,d.z)*2.2f+20;float ri=.045f+.15f*powf(fbm(az*1.3f,7.7f),1.5f)+.012f*noise(az*26,3);
  if(d.y<ri){v3 mt=add(mul(airc(p,d),.70f),mul(L3(p->zenith),.22f));float sn=sat((d.y/ri-.55f)*2.2f)*(.4f+.6f*noise(az*30,d.y*90));mt=add(mt,mul(add(L3(p->ambup),mul(L3(p->suncol),.15f)),sn*.16f));return mixv(b,mt,.82f*(1-sat(p->fogdens*18-.45f)));}
  if(p->stars>0&&d.y>0){float x=d.x/(1+d.y)*230,y=d.z/(1+d.y)*230;float fx=floorf(x),fy=floorf(y);int a=(int)fx&255,c=(int)fy&255;float h=TAB[a][c];
    if(h>.93f){float ox=x-fx-.2f-.6f*TAB[c][a],oy=y-fy-.2f-.6f*TAB[(a+7)&255][c];float m=(h-.93f)/.07f;float tw=.75f+.25f*sinf(p->time*(3+6*m)+h*900);
      b=add(b,mul(V(.8f+.2f*m,.86f,1.f),p->stars*tw*m*m*2.6f*expf(-(ox*ox+oy*oy)*60)*(1-cl)*sat(d.y*4)));}}
  if(p->aurora>0&&d.y>.04f){float k=1/(d.y+.25f);float x=d.x*k*1.3f,z=d.z*k*1.3f;float w=fbm(x*.8f+p->time*.02f,z*.8f)*3.2f;float band=powf(1-fabsf(sinf(z*1.7f+w*1.6f)),5);
    float ray=.55f+.45f*noise(x*9+w*3+p->time*.25f,z*.6f);float a=p->aurora*band*ray*sat(d.y*3)*sat(1.5f-d.y);b=add(b,add(mul(V(.10f,.95f,.45f),a*.55f),mul(V(.50f,.15f,.75f),a*.28f*sat(d.y*2))));}
  float ds=sstep(.99935f,.99960f,dot(d,S));if(p->disc>0){float cr=.8f+.2f*noise(d.x*400,d.y*400);b=add(b,mul(V(1,.95f,.85f),p->disc*ds*cr*(1-.7f*cl)));}
  return b;}
static float fogamt(const P*p,float dist,float y){float d=dist*p->fogdens*(.75f+.6f*expf(-clampf(y,0,50)*.35f));return 1-expf(-powf(d,1.35f));}

static float plates(float q,float y){float w=q*8+1.6f*noise(q*2,y*1.4f);return 1-fabsf(2*noise(w,y*1.3f+7*noise(q*1.1f,y*.2f))-1);}

typedef struct {v3 col;float dist;} Hit;
static v3 shade(const P*p,const Mesh*m,int s,v3 W,v3 N,float u,float v,v3 d,const SMap*sm,const CMap*cm,float ao,float ig,float ig2,int sub4){
  float SNOW=m->dyn?0:p->snow;if(p->melt>0&&SNOW>0){float a=W.x-p->fire[0],b=W.z-p->fire[2];SNOW*=sstep(p->melt*.62f,p->melt*1.25f,sqrtf(a*a+b*b)+.35f*(noise(W.x*4,W.z*4)-.5f));}
  int M=m->M[s];v3 K=L3(m->K+3*s),col=K;if(dot(N,d)>0)N=mul(N,-1);float x=W.x,y=W.y,z=W.z;
  if(M==GLOW)return K;
  int toon=M==SKIN||M==COTTON||M==FURM;
  if(m->dyn&&M!=CLOTH&&M!=LEAF&&M!=LITTER&&M!=NEEDLE&&(u||v)){x=u;y=v;z=u*.73f-v*.41f;}
  int leafy=M==LEAF||M==LITTER||M==NEEDLE;float spec=0,shin=30,snowy=0;v3 G=N;
  if(M==TREE||M==BARK){float a=N.x*N.x+1e-3f,b=N.z*N.z+1e-3f,ia=1/(a+b);v3 T=V(-N.z,0,N.x);
    float sc=M==BARK?3.2f:1;float X=x*sc,Z=z*sc,Y=y*sc;
    float r0=(plates(Z,Y)*a+plates(X+31,Y)*b)*ia,r1=(plates(Z+T.z*.02f,Y)*a+plates(X+T.x*.02f+31,Y)*b)*ia;float fine=noise(X*45+Z*37,Y*16);
    float g=sat(1.5f-r0*1.35f+(fine-.5f)*.5f);v3 c=mixv(V(.105f,.062f,.034f),V(.197f,.118f,.060f),g);float g2=noise(X*24+Z*20,Y*7)*.6f+noise(X*70+Z*62,Y*30)*.4f;col=had(mul(c,(.42f+.8f*g)*(.55f+.9f*g2)),K);
    float li=sstep(.60f,.76f,noise(x*2.3f+z*2.1f,y*1.7f)*.6f+noise(x*11+z*9,y*10)*.4f);col=mixv(col,V(.20f,.215f,.185f),li*.55f);
    float bu=noise(X*24+Z*20+.6f,Y*7)-noise(X*24+Z*20,Y*7);N=norm(add(N,mul(T,bu*.9f)));
    N=norm(add(N,mul(T,(r1-r0)*5)));if(M==TREE&&SNOW<.3f){float mo=sat(1.1f-y*.9f+(noise(x*3,y*3+z*3)-.6f)*3)*g*.5f;col=mixv(col,V(.055f,.085f,.022f),mo);}}
  else if(leafy&&(u||v)){int k=u>15?2:u>5;float uu=u-10*k;
    if(k<2){float vv=v+.12f,rr=sqrtf(uu*uu+vv*vv),a=atan2f(uu,vv);float ve=k?fabsf(sinf((v-fabsf(uu)*.9f)*11))*fmaxf(fabsf(uu),.1f)*1.2f:fabsf(sinf(2.5f*a))*rr*.8f;ve=fminf(ve,fabsf(uu)*1.2f);
      col=mul(col,1.05f-.5f*sat(rr-.45f)+.55f*(noise(uu*5+x*3,v*5+z*3)-.5f)+(ve<.035f?.35f:0));}
    else col=mul(col,.7f+.5f*noise(x*7,z*7+y*5));}
  else if(M==GROUND){float n=noise(x*2.2f,z*2.2f)*.5f+noise(x*9,z*9)*.3f+noise(x*34,z*34)*.2f;float e=.02f;
    #define BP(X,Z) (noise((X)*5,(Z)*5)*.05f+noise((X)*17,(Z)*17)*.02f+noise((X)*55,(Z)*55)*.006f)
    float h=BP(x,z);N=norm(sub(N,V((BP(x+e,z)-h)/e*.9f,0,(BP(x,z+e)-h)/e*.9f)));
    float cr=sat((noise(x*21+5,z*25)-.5f)*9)*(1-SNOW),t=noise(x*11+80,z*9);v3 bits=add(add(mul(V(.578f,.08f,.013f),.45f*t),mul(V(.89f,.35f,.033f),.30f*(1-t))),V(.05f,.017f,.007f));
    bits=mul(bits,1-.72f*sat(p->snow*1.5f));col=mul(col,1-.45f*sat(p->snow*1.5f));
    col=mul(mixv(mul(col,.35f+1.2f*n),mul(bits,.6f),cr*.65f),.55f+.9f*noise(x*60,z*52));
    if(p->wet>0){col=mul(col,1-.45f*p->wet);float pud=sstep(.55f,.68f,noise(x*.9f+7,z*.9f))*p->wet;spec=.15f*p->wet+pud*.8f;shin=60;N=norm(mixv(N,V(0,1,0),pud*.95f));}}
  else if(M==STONE){float n=noise(x*6+y*4,z*6)*.45f+noise(x*31,z*29+y*31)*.3f+noise(x*110+y*90,z*105)*.25f;col=mul(col,.30f+1.25f*n);if(noise(x*60,z*60+y*50)>.80f)col=mul(col,1.5f);N=norm(add(N,mul(V(noise(y*18,z*18)-.5f,noise(x*18,z*18+4)-.5f,noise(x*18,y*18)-.5f),.55f)));}
  else if(M==CLOTH){   // u,v run along and round the sleeve or glove
    float a=v*1.0f,b=u;float r=fabsf(sinf(a*3.1416f)),t=fabsf(sinf((b+floorf(a)*.5f)*3.1416f));float kn=r*.6f+t*.4f;
    col=mul(col,.45f+.75f*kn+.25f*(noise(x*90,y*90+z*70)-.5f));N=norm(add(N,mul(V(noise(x*70,z*70)-.5f,noise(y*70,x*70)-.5f,noise(z*70,y*70)-.5f),.5f)));}
  else if(M==LEATHER){if(m->dyn&&(u||v)){float we=K.x+K.y+K.z>1.1f?0:sinf(u*1500)*sinf(v*1500);col=mul(col,1+.22f*we);float e=.0015f;
      #define FO(A,B) (noise((A)*34+3,(B)*19)*.010f+noise((A)*80,(B)*46)*.0035f)
      float h=FO(u,v);N=norm(add(N,add(mul(L3(p->R),(FO(u+e,v)-h)/e*.55f),mul(L3(p->R+3),(FO(u,v+e)-h)/e*.55f))));}
    float n=noise3(x*55,y*55,z*55),f=noise3(x*210,y*210,z*210),wr=noise3(x*17,y*17,z*17);col=mul(col,.55f+.55f*n+.25f*f+.2f*wr);spec=.13f*(.4f+n);shin=14;
    N=norm(add(N,mul(V(noise3(x*130,y*130,z*130)-.5f,noise3(x*130+9,y*130,z*130)-.5f,noise3(x*130,y*130+9,z*130)-.5f),.42f)));}
  else if(M==METAL){spec=1.3f;shin=70;col=mul(col,.7f+.4f*noise(x*160+z*20,y*160));}
  else if(M==SMOOTH){spec=.8f;shin=45;col=mul(col,.82f+.36f*noise(x*90+y*40,z*90));}
  else if(M==PAINT){   // riveted, scratched, dirty sheet metal. u,v are places on the plane
    float a=u/.46f,b=v/.58f,fa=fabsf(a-roundf(a))*.46f,fb=fabsf(b-roundf(b))*.58f;float ln=fminf(fa,fb);
    float seam=1-sstep(.0022f,.0060f,ln);float r1=fb<.035f?hypotf(fb-.018f,(u/.036f-roundf(u/.036f))*.036f):1,r2=fa<.035f?hypotf(fa-.018f,(v/.036f-roundf(v/.036f))*.036f):1;float rv=1-sstep(.0032f,.0052f,fminf(r1,r2));
    float dirt=fbm(u*2.3f,v*1.7f+3)*.6f+noise(u*9,v*2.2f)*.4f;float sc=noise(u*7+v*160,v*5)*noise(u*3,v*3+9);float bare=sstep(.72f,.80f,noise(u*9,v*9)*.45f+noise(u*47,v*43)*.55f);
    float tone=.9f+.2f*TAB[((int)floorf(a+99))&255][((int)floorf(b+99))&255];col=mul(col,tone*(1.10f-.50f*sat(dirt*1.6f-.45f)));col=mixv(col,V(.20f,.205f,.21f),bare*.55f);col=mixv(col,V(.30f,.30f,.30f),sat(sc*6-2.6f)*.5f);
    col=mul(col,1-.75f*seam);col=mul(col,1+.35f*rv);spec=(.35f+.8f*bare)*(1-seam);shin=26;float w=noise(u*5+2,v*5);N=norm(add(N,V((noise(u*4,v*4)-.5f)*.10f,(w-.5f)*.10f,(noise(u*4+7,v*4)-.5f)*.10f)));}
  else if(M==PELT){float n=noise(x*34+y*20,z*30);col=mul(col,.4f+1.1f*n);N=norm(add(N,mul(V(noise(x*40,y*40)-.5f,noise(y*40,z*40)-.5f,noise(z*40,x*40)-.5f),.9f)));}
  else if(M==SKIN){spec=.10f;shin=18;}
  else if(M==COTTON){col=mul(col,.93f+.10f*noise(x*260,y*260+z*200));}
  else if(M==FURM){col=mul(col,.82f+.36f*noise(x*70+z*30,y*50));}
  else if(M==GLASSY){spec=2.2f;shin=120;}
  else if(M==FOODM){float n=noise(x*160,z*160);col=mul(col,.6f+.8f*n);spec=.25f;N=norm(add(N,mul(V(noise(x*140,z*140)-.5f,0,noise(x*140+9,z*140)-.5f),1.2f)));}
  else if(M==WALL){float n=fbm(x*3+z*3,y*3);col=mul(col,.93f+.12f*n);N=norm(add(N,mul(V(noise(y*40,z*40+x*40)-.5f,noise(x*40+z*40,y*40)-.5f,noise(y*40+7,x*40+z*40)-.5f),.05f)));}
  else if(M==WOOD){float g=noise(x*3+z*2,y*22+z*18+2*noise(x*2,z*2));col=mul(col,.72f+.45f*g+.15f*noise(x*30,y*160+z*140));spec=.22f;shin=30;}
  else if(M==TILE){float a=x/.42f,b=z/.42f;float fa=fabsf(a-roundf(a)),fb=fabsf(b-roundf(b));int ck=((int)floorf(a+.5f)+(int)floorf(b+.5f))&1;float gr=1-sstep(.012f,.022f,fminf(.5f-fa,.5f-fb));
    float t=TAB[((int)floorf(a+.5f))&255][((int)floorf(b+.5f))&255];col=mul(col,(ck?1.f:.80f)*(.94f+.10f*t)*(1-.35f*gr)*(.92f+.14f*fbm(x*5,z*5)));
    v3 q=sub(d,mul(N,2*dot(N,d)));float fr=.05f+.5f*powf(1-sat(-dot(N,d)),4);col=mixv(col,mul(add(L3(p->ambup),mul(L3(p->suncol),.15f)),.8f),fr*(1-gr)*sat(q.y*.6f+.5f));spec=.5f;shin=60;}
  if(SNOW>0&&M!=CLOTH&&M!=LEATHER&&M!=METAL&&M!=PELT&&M!=WATER&&M!=SMOOTH&&M!=SNOWM){
    float th=1.15f-1.35f*SNOW+.35f*(noise(x*3+y,z*3+y)-.5f)+.22f*(noise(x*19,z*19+y*9)-.5f);float up=M==LITTER?fabsf(G.y)*.9f:leafy?G.y*.95f:G.y;
    float wind=(M==TREE)?.30f*sat(-N.x*.8f+N.z*.2f)*sstep(.45f,.6f,noise(x*4+z*4,y*1.5f)):0;
    snowy=sstep(th-.10f,th+.14f,up*.95f+wind+(M==GROUND?.35f*sat(SNOW*2):0)+(M==LITTER?-.1f:0));
    if(snowy>0){float a=noise(x*1.7f,z*1.7f)*.6f+noise(x*23,z*21)*.4f,e=.012f;
      #define SB(X,Z) (noise((X)*2.3f,(Z)*2.3f)*.10f+noise((X)*7,(Z)*8)*.020f+noise((X)*19+3,(Z)*21)*.008f+noise((X)*47,(Z)*44)*.0042f+noise((X)*120,(Z)*118)*.0022f)
      float h=SB(x,z);v3 sn=norm(sub(M==GROUND?G:mixv(G,V(0,1,0),.4f),V((SB(x+e,z)-h)/e*.75f,0,(SB(x,z+e)-h)/e*.75f)));
      col=mixv(col,mul(V(.80f,.84f,.92f),.86f+.14f*a),snowy);N=norm(mixv(N,sn,snowy));
      {int gx=(int)floorf(x*170),gz=(int)floorf(z*170+y*60);float g1=TAB[gx&255][gz&255],g2=TAB[(gz+91)&255][(gx+37)&255];float vw=d.x*31+d.z*23+d.y*17+g2*6.28f;if(g1>.955f&&snowy>.6f)spec=fmaxf(spec,(10.f*powf(.5f+.5f*sinf(vw*3),12))*snowy);}shin=snowy>.5f?24:shin;leafy=leafy&&snowy<.5f;}}
  v3 S=L3(p->sun);
  if(M==WATER){float t=p->time;float n1=noise(x*1.5f+t*.5f,z*2.6f-t*.8f),n2=noise(x*6-t*.9f,z*9-t*1.6f);float e=.05f;
    float a1=noise((x+e)*1.5f+t*.5f,z*2.6f-t*.8f),b1=noise(x*1.5f+t*.5f,(z+e)*2.6f-t*.8f),a2=noise((x+e)*6-t*.9f,z*9-t*1.6f),b2=noise(x*6-t*.9f,(z+e)*9-t*1.6f);
    N=norm(V(-((a1-n1)*.10f+(a2-n2)*.028f)/e,1,-((b1-n1)*.10f+(b2-n2)*.028f)/e));v3 r=sub(d,mul(N,2*dot(N,d)));r.y=fabsf(r.y);
    float fr=.03f+.97f*powf(1-sat(-dot(N,d)),5);v3 sk=mul(airc(p,r),.55f);float lit=softsun(sm,W,.05f,ig);
    v3 c=add(mul(K,.35f+.5f*lit),mul(sk,fr*1.4f+.08f));float h=sat(dot(r,S));c=add(c,mul(L3(p->suncol),lit*powf(h,160)*1.8f));
    float fo=sstep(.70f,.85f,n1*.5f+n2*.55f);c=add(c,mul(add(L3(p->ambup),mul(L3(p->suncol),.3f*lit)),fo*.35f));
    if(p->lrad>0){v3 l=sub(L3(p->lpos),W);float q=dot(l,l);c=add(c,mul(L3(p->lcol),powf(sat(dot(r,mul(l,1/sqrtf(q)))),40)*3/(q+.5f)));}
    return c;}
  static const float BI[]={.05f,.05f,.10f,.05f,.03f,.05f,.10f,.03f,.07f,.12f,0,0,.05f,.04f,.05f,.05f,.03f,.03f,.04f,.03f,.03f,.03f,.02f,.02f};
  float ndl=dot(N,S);float sun=leafy?.35f*fabsf(ndl)+.55f*sat(-ndl)+.25f:sat(ndl);if(snowy>.5f)sun=sat(ndl*.85f+.15f);if(toon)sun=sat(ndl*.72f+.28f);
  float lum=p->suncol[0]+p->suncol[1]+p->suncol[2];float lit=(lum>.004f&&sun>.001f)?softsun(sm,add(W,mul(G,.03f)),BI[M],ig):0;
  float hm=N.y*.5f+.5f;v3 amb=mul(mixv(L3(p->ambdn),L3(p->ambup),hm),ao);
  v3 E=add(amb,mul(L3(p->suncol),sun*lit));
  v3 half=norm(sub(S,d));v3 out;v3 sp=V(0,0,0);if(spec>0&&lit>0)sp=mul(L3(p->suncol),spec*lit*powf(sat(dot(N,half)),shin)*.35f);
  if(p->lrad>0){v3 l=sub(L3(p->lpos),W);float q=dot(l,l),len=sqrtf(q);l=mul(l,1/len);float n=dot(N,l);n=leafy?.55f*fabsf(n)+.25f:sat(n*.88f+.12f);float at=1/(q+.55f)*sat(1.2f-len/p->lrad);
    if(at>0&&n>0){float s2=cm?softfire(cm,add(W,mul(G,.03f)),G,ig2,sub4):1;E=add(E,mul(L3(p->lcol),n*at*s2*(.5f+.5f*ao)));if(spec>0)sp=add(sp,mul(L3(p->lcol),spec*at*s2*powf(sat(dot(N,norm(sub(l,d)))),shin)*.5f));}}
  if(p->torch>0){v3 e=sub(W,L3(p->pos));float q=dot(e,e);v3 f=L3(p->R+6);float c=dot(d,f);float be=sstep(.80f,.975f,c)*.85f+.15f*sstep(.55f,.9f,c);float n=sat(-dot(N,d));n=leafy?.5f+.5f*n:n;
    float at=p->torch*be/(q*.55f+1.2f);E=add(E,mul(L3(p->tcol),n*at*(.4f+.6f*ao)));if(spec>0)sp=add(sp,mul(L3(p->tcol),spec*at*powf(n,shin)*.6f));}
  if(p->firesize>.05f&&!m->dyn&&(M==BARK||M==GROUND)){v3 c0=sub(W,L3(p->fire));float rr=sqrtf(c0.x*c0.x+c0.z*c0.z);if(rr<.36f&&c0.y<.30f){float n=noise3(W.x*42,W.z*42,W.y*42+p->time*.25f),q=noise3(W.x*13,W.z*13,p->time*.6f);
    float hot=sat((n-.42f)*3.2f)*sat(1.15f-rr*3.1f)*sat(1.1f-c0.y*3.4f)*(.55f+.75f*q)*sat(p->firesize*2.2f);col=mul(col,1-.75f*sat(1.3f-rr*3));sp=add(sp,mul(V(1.5f,.26f,.026f),hot));}}
  float rim=powf(1-fabsf(dot(N,d)),3)*sat(dot(d,S))*(.2f+.8f*lit)*(M==TREE?.22f:M==PELT?.10f:M==CLOTH?.3f:0);
  if(toon){float ed=powf(1-fabsf(dot(N,d)),2.5f);out=add(had(col,E),sp);if(M==SKIN)out=add(out,had(had(col,V(1.f,.32f,.20f)),mul(L3(p->ambup),.30f+.35f*ed)));out=add(out,mul(add(mul(L3(p->ambup),.55f),mul(L3(p->suncol),.05f*lit)),ed*.35f));return out;}
  out=add(had(col,E),sp);return add(out,mul(L3(p->suncol),rim*.18f));}

// flames: walk through a flickering column of hot gas
static v3 flame(const P*p,v3 o,v3 d,float maxd,uint32_t*rs){v3 F=L3(p->fire);float S=p->firesize;v3 c=V(0,0,0);v3 e=sub(o,F);float a=d.x*d.x+d.z*d.z,b=e.x*d.x+e.z*d.z,q=e.x*e.x+e.z*e.z-.42f*S*S,D=b*b-a*q;if(D<=0)return c;
  D=sqrtf(D);float t0=fmaxf(0,(-b-D)/a),t1=fminf(maxd,(-b+D)/a);if(t1<=t0)return c;float dt=(t1-t0)/22,t=t0+dt*rnd(rs);
  for(int i=0;i<22;i++,t+=dt){v3 w=add(e,mul(d,t));float h=w.y/S;if(h<-.05f||h>1.7f)continue;float sw=h*.26f;float nx=w.x/S+(noise3(h*1.5f-p->time*2.2f,3,p->time*.7f)-.5f)*sw,nz=w.z/S+(noise3(h*1.5f-p->time*2.2f,43,p->time*.7f)-.5f)*sw;
    float r=sqrtf(nx*nx+nz*nz);float n=noise3(nx*6,nz*6+h*3.2f-p->time*5.2f,h*3.f-p->time*3.1f)*.65f+noise3(nx*14,nz*14+h*7-p->time*9,h*6-p->time*6)*.35f;
    float env=(1-r/(.38f*(1-.36f*h)+.03f))*1.05f-h*.62f+(n-.5f)*2.6f;float de=sat(env*1.5f);if(de<=0)continue;float hot=sat(de*1.25f-h*.42f);
    c=add(c,mul(add(mul(V(1.35f,.24f,.018f),1-hot),mul(V(2.1f,.80f,.13f),hot)),de*dt/S*3.0f));}
  return c;}

// one moment in time. layers: 3 focus layers x (r,g,b,share), added to acc with weight wt
void expose(const P*p,const void**ms,int nm,const SMap*sm,const CMap*cm,const float*part,int np,float*acc,float wt){
  int W=(int)p->w,H=(int)p->h;size_t NP=(size_t)W*H;float foc=H*.5f/tanf(p->fov*.5f*.0174533f),cx=W*.5f+p->jx,cy=H*.5f+p->jy;int T=omp_get_max_threads();
  float*zb=calloc(NP,4);int*id=malloc(NP*4);memset(id,255,NP*4);List*L=calloc(T,sizeof(List));WT=p->time;WA=.035f*p->wind;
  for(int i=0;i<nm;i++)project(ms[i],p->pos,p->R,foc,cx,cy,W,H,.03f,p->far,L);
  drawall(L,T,zb,id,W,H);int base[65];base[0]=0;for(int i=0;i<T;i++)base[i+1]=base[i]+L[i].n;
  v3 O=L3(p->pos),r0=L3(p->R),r1=L3(p->R+3),r2=L3(p->R+6);float*img=malloc(NP*12);WA=0;
  // light shafts, at quarter size
  int RW=W/4+2,RH=H/4+2;float*ray=calloc((size_t)RW*RH,4);
  if(p->fograys>0){
    #pragma omp parallel for schedule(dynamic,8)
    for(int j=0;j<RH;j++)for(int i=0;i<RW;i++){int x=i*4+1,y=j*4+1;x=x>=W?W-1:x;y=y>=H?H-1:y;v3 d=norm(add(add(mul(r0,(x+.5f-cx)/foc),mul(r1,(cy-y-.5f)/foc)),r2));float q=zb[(size_t)y*W+x];float dist=q>0?1/(q*dot(d,r2)):60;
      static const float by[16]={0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5};float jt=(by[(j&3)*4+(i&3)]+.5f)/16+p->seed*.37f;jt-=floorf(jt);float ds=fminf(dist,26)/30,tot=0,ful=1e-6f;
      for(int k=0;k<30;k++){float s=(k+jt)*ds;v3 w=smp(sm,add(O,mul(d,s)));float f=expf(-s*.05f)*ds;int in=w.x>=0&&w.y>=0&&w.x<sm->n&&w.y<sm->n;tot+=(in?(sgap(sm,w.x,w.y,w.z)<=0):.5f)*f;ful+=f;}
      float f=sat((tot/ful-.28f)/.55f);ray[(size_t)j*RW+i]=ful*f*f*(3-2*f)*(.22f+1.1f*powf(sat(dot(d,L3(p->sun))),3));}
    for(int pass=0;pass<3;pass++)for(int ax=0;ax<2;ax++){float*o=malloc((size_t)RW*RH*4);for(int j=0;j<RH;j++)for(int i=0;i<RW;i++){int s=ax?RW:1,k=j*RW+i;int a=(ax?j:i)>0?k-s:k,b=(ax?j<RH-1:i<RW-1)?k+s:k;o[k]=(ray[a]+2*ray[k]+ray[b])*.25f;}free(ray);ray=o;}}
  #pragma omp parallel for schedule(dynamic,8)
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){size_t k=(size_t)y*W+x;uint32_t rs=(uint32_t)(k*2654435761u)^(uint32_t)(p->seed*7919+13)*40503u;if(!rs)rs=1;rnd(&rs);rnd(&rs);int s4=((int)p->seed)&3;int fr=((int)p->seed)>>2;float ig=ign(x+(fr*5)%64,y+(fr*7)%64);
    v3 dr=add(add(mul(r0,(x+.5f-cx)/foc),mul(r1,(cy-y-.5f)/foc)),r2);float dl=sqrtf(dot(dr,dr));v3 d=mul(dr,1/dl);v3 c;float dist=999;
    if(id[k]<0)c=skyc(p,d);
    else{int g=0;while(id[k]>=base[g+1])g++;ST*t=L[g].a+id[k]-base[g];float X=x+.5f,Y=y+.5f;float ar=(t->x[1]-t->x[0])*(t->y[2]-t->y[0])-(t->x[2]-t->x[0])*(t->y[1]-t->y[0]);
      float b0=((t->x[1]-X)*(t->y[2]-Y)-(t->x[2]-X)*(t->y[1]-Y))/ar,b1=((t->x[2]-X)*(t->y[0]-Y)-(t->x[0]-X)*(t->y[2]-Y))/ar,b2=1-b0-b1;b0*=t->q[0];b1*=t->q[1];b2*=t->q[2];float s=1/(b0+b1+b2);b0*=s;b1*=s;b2*=s;
      float o0=b0*t->w[0]+b1*t->w[3]+b2*t->w[6],o1=b0*t->w[1]+b1*t->w[4]+b2*t->w[7],o2=1-o0-o1;const Mesh*m=t->m;const float*nn=m->N+9*t->src,*u=m->U+6*t->src;
      v3 N=norm(add(add(mul(L3(nn),o0),mul(L3(nn+3),o1)),mul(L3(nn+6),o2)));dist=dl/zb[k];v3 w=add(O,mul(d,dist));
      float ao=1;if(p->ao>0&&dist<22){v3 Q=dot(N,d)>0?mul(N,-1):N;float oc=0;float R=.10f+.028f*dist;int nsa=7;
        for(int a=0;a<nsa;a++){int ii=a*4+s4;float ph=ig*6.283f+ii*2.39996f,cz=(ii+.5f)/28,sz=sqrtf(1-cz*cz);v3 h=V(cosf(ph)*sz,cz,sinf(ph)*sz);if(dot(h,Q)<0)h=mul(h,-1);float rr=ii*.618034f+ig*.37f;rr-=floorf(rr);v3 e=sub(add(w,mul(add(mul(h,.9f),mul(Q,.25f)),R*(.12f+rr*(a&1?3.2f:1)))),O);float ez=dot(e,r2);if(ez<.02f)continue;
          int sx=(int)(cx+foc*dot(e,r0)/ez),sy=(int)(cy-foc*dot(e,r1)/ez);if(sx<0||sy<0||sx>=W||sy>=H)continue;float q=zb[(size_t)sy*W+sx];if(q<=0)continue;float gap=ez-1/q;if(gap>.006f+.002f*dist&&gap<R*4.5f)oc+=1;}
        ao=1-p->ao*oc/nsa;ao=ao*ao*.6f+ao*.4f;}
      c=shade(p,m,t->src,w,N,o0*u[0]+o1*u[2]+o2*u[4],o0*u[1]+o1*u[3]+o2*u[5],d,sm,cm,ao,ig,rnd(&rs),s4);
      float f=fogamt(p,dist,w.y);if(m->M[t->src]==GLOW)f*=.45f;c=mixv(c,airc(p,d),f);}
    if(p->fograys>0){float fx=(x-1)*.25f,fy=(y-1)*.25f;fx=fmaxf(fx,0);fy=fmaxf(fy,0);int i=(int)fx,j=(int)fy;fx-=i;fy-=j;if(i>RW-2)i=RW-2;if(j>RH-2)j=RH-2;float*r=ray+(size_t)j*RW+i;float v=(r[0]*(1-fx)+r[1]*fx)*(1-fy)+(r[RW]*(1-fx)+r[RW+1]*fx)*fy;c=add(c,mul(L3(p->suncol),v*.026f*p->fograys));}
    if(p->lrad>0){v3 e=sub(L3(p->lpos),O);float b=dot(e,d),q=sqrtf(fmaxf(dot(e,e)-b*b,0)+.03f);float I=(atanf((fminf(dist,60)-b)/q)+atanf(b/q))/q;c=add(c,mul(L3(p->lcol),I*(.0035f+p->fogdens*.10f)));}
    if(p->torch>0){float cc=dot(d,r2);c=add(c,mul(L3(p->tcol),p->torch*.012f*sstep(.80f,.99f,cc)*(1-expf(-dist*.3f))*(.3f+p->fogdens*18)));}
    if(p->firesize>0)c=add(c,flame(p,O,d,dist,&rs));
    img[3*k]=c.x*p->exposure;img[3*k+1]=c.y*p->exposure;img[3*k+2]=c.z*p->exposure;}
  // focus layers
  #pragma omp parallel for
  for(size_t k=0;k<NP;k++){int x=k%W,y=k/W;float X=(x+.5f-cx)/foc,Y=(cy-y-.5f)/foc;float dist=id[k]<0?999:sqrtf(X*X+Y*Y+1)/zb[k];float f=sstep(p->focus,p->focusfull,dist);float s[3]={sat(1-2*f),1-fabsf(2*f-1),sat(2*f-1)};
    for(int l=0;l<3;l++)if(s[l]>0){float*a=acc+4*(NP*l+k);a[0]+=wt*s[l]*img[3*k];a[1]+=wt*s[l]*img[3*k+1];a[2]+=wt*s[l]*img[3*k+2];a[3]+=wt*s[l];}}
  // snow, rain, sparks: soft dots or streaks. part: p0 p1 radius r g b alpha blur
  #pragma omp parallel for schedule(dynamic,1)
  for(int b=0;b<T*4;b++){int y0=(long)H*b/(T*4),y1=(long)H*(b+1)/(T*4);
    for(int i=0;i<np;i++){const float*q=part+12*i;v3 a=sub(L3(q),O),e=sub(L3(q+3),O);float za=dot(a,r2),ze=dot(e,r2);if(za<.12f||ze<.12f)continue;float ax=cx+foc*dot(a,r0)/za,ay=cy-foc*dot(a,r1)/za,bx=cx+foc*dot(e,r0)/ze,by=cy-foc*dot(e,r1)/ze;
      float r=foc*q[6]/za,rb=r+fminf(H*.03f,H*.0014f*sat(1.4f/za-.5f)*6*q[11])+.45f;if(rb>H*.35f)continue;float al=(q[6]<.02f?sat((za-.25f)*2.2f):1)*q[10]*fminf(1,(r*r+.02f)/(rb*rb)*2.2f+.04f);
      float mny=fminf(ay,by)-rb,mxy=fmaxf(ay,by)+rb,mnx=fminf(ax,bx)-rb,mxx=fmaxf(ax,bx)+rb;if(mxy<y0||mny>y1||mxx<0||mnx>W)continue;float dx=bx-ax,dy=by-ay,ll=dx*dx+dy*dy;float iz=1/za;
      for(int y=(int)fmaxf(mny,y0);y<y1&&y<=mxy;y++)for(int x=(int)fmaxf(mnx,0);x<W&&x<=mxx;x++){size_t k=(size_t)y*W+x;if(zb[k]>iz)continue;float px=x+.5f-ax,py=y+.5f-ay;float t=ll>1e-4f?sat((px*dx+py*dy)/ll):0;px-=t*dx;py-=t*dy;float d2=(px*px+py*py)/(rb*rb);if(d2>=1)continue;
        float w=(1-d2);w=al*fminf(1,w*1.6f)*wt;float gl=q[10]>1?w:w;float cov=q[10]>1?0:gl/wt;for(int l=0;l<3;l++){float*o=acc+4*(NP*l+k);if(cov>0&&wt>0){float rem=1-cov*wt;for(int c=0;c<4;c++)o[c]*=rem;}}
        float*o=acc+4*k;o[0]+=gl*q[7]*p->exposure;o[1]+=gl*q[8]*p->exposure;o[2]+=gl*q[9]*p->exposure;if(cov>0)o[3]+=gl;}}}
  for(int i=0;i<T;i++)free(L[i].a);free(L);free(zb);free(id);free(img);free(ray);}

static void gauss(float*a,int W,int H,int C,float s){if(s<.15f)return;int n=(int)ceilf(s*2.3f);float k[128],t=0;for(int i=-n;i<=n;i++)t+=k[i+n]=expf(-.5f*i*i/(s*s));for(int i=0;i<=2*n;i++)k[i]/=t;float*b=malloc((size_t)W*H*C*4);
  #pragma omp parallel for
  for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int c=0;c<C;c++){float v=0;for(int i=-n;i<=n;i++){int q=x+i;q=q<0?0:q>=W?W-1:q;v+=k[i+n]*a[((size_t)y*W+q)*C+c];}b[((size_t)y*W+x)*C+c]=v;}
  #pragma omp parallel for
  for(int y=0;y<H;y++){float*o=a+(size_t)y*W*C;memset(o,0,W*C*4);for(int i=-n;i<=n;i++){int q=y+i;q=q<0?0:q>=H?H-1:q;const float*r=b+(size_t)q*W*C;float f=k[i+n];for(int x=0;x<W*C;x++)o[x]+=f*r[x];}}
  free(b);}

// film: focus blur, glow, colour, vignette, grain, eyelids, fade
void develop(float*acc,int W,int H,float blur,float bloom,float vig,float grain,float satu,const float*tint,float lids,float fade,float red,uint32_t seed,uint8_t*out){
  size_t N=(size_t)W*H;float*img=malloc(N*12);
  for(int l=1;l<3;l++)gauss(acc+4*N*l,W,H,4,blur*H*(l==1?.5f:1.f)/1.6f);
  // edges of each layer are normalised so near things keep a clean outline
  #pragma omp parallel for
  for(size_t k=0;k<N;k++){float r=0,g=0,b=0,w=0;float w0=acc[4*k+3];r=acc[4*k];g=acc[4*k+1];b=acc[4*k+2];float rest=fmaxf(0,1-w0),a1=acc[4*(N+k)+3],a2=acc[4*(2*N+k)+3],t=a1+a2+1e-6f;(void)w;
    for(int l=1;l<3;l++){float*a=acc+4*(N*l+k);r+=a[0]/t*rest;g+=a[1]/t*rest;b+=a[2]/t*rest;}img[3*k]=r;img[3*k+1]=g;img[3*k+2]=b;}
  int s=6,w=W/s+1,h=H/s+1;float*g=calloc((size_t)w*h*3,4),*g2;
  #pragma omp parallel for
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float c[3]={0,0,0};int n=0;for(int j=0;j<s;j++)for(int i=0;i<s;i++){int X=x*s+i,Y=y*s+j;if(X<W&&Y<H){float*q=img+3*((size_t)Y*W+X);float m=fmaxf(q[0],fmaxf(q[1],q[2]));float f=m>.62f?fminf(1,(m-.62f)/m)*fminf(1,2.2f/m):0;for(int k=0;k<3;k++)c[k]+=q[k]*f;n++;}}if(n)for(int k=0;k<3;k++)g[3*(y*w+x)+k]=c[k]/n;}
  g2=malloc((size_t)w*h*12);memcpy(g2,g,(size_t)w*h*12);gauss(g,w,h,3,h*.012f);gauss(g2,w,h,3,h*.045f);
  #pragma omp parallel for
  for(int y=0;y<H;y++){uint32_t rs=(seed*2654435761u)^(y*40503u+77);if(!rs)rs=1;for(int i=0;i<4;i++)rnd(&rs);
    for(int x=0;x<W;x++){size_t k=(size_t)y*W+x;float fx=fmaxf((x+.5f)/s-.5f,0),fy=fmaxf((y+.5f)/s-.5f,0);int i=(int)fx,j=(int)fy;fx-=i;fy-=j;int i1=i+1<w?i+1:i,j1=j+1<h?j+1:j;float c[3];
      float cu=(x+.5f)/W*2-1,cv=(y+.5f)/H*2-1,ca=.0011f*(cu*cu+cv*cv)*W;for(int q=0;q<3;q++){int sx=x+(int)lrintf(cu*ca*(q-1)),sy=y+(int)lrintf(cv*ca*(q-1));sx=sx<0?0:sx>=W?W-1:sx;sy=sy<0?0:sy>=H?H-1:sy;size_t kk=(size_t)sy*W+sx;
        #define BL(G) ((G[3*(j*w+i)+q]*(1-fx)+G[3*(j*w+i1)+q]*fx)*(1-fy)+(G[3*(j1*w+i)+q]*(1-fx)+G[3*(j1*w+i1)+q]*fx)*fy)
        float v=(img[3*kk+q]+bloom*(BL(g)*.6f+BL(g2)*.55f))*tint[q];v=v*(2.51f*v+.03f)/(v*(2.43f*v+.59f)+.14f);c[q]=powf(sat(v),1/2.2f);}
      float l=c[0]*.3f+c[1]*.59f+c[2]*.11f;float u=(x+.5f)/W*2-1,v=(y+.5f)/H*2-1,rr=(u*u+v*v)*.5f;float vg=1-vig*powf(sat(rr),1.25f);
      float n=(rnd(&rs)+rnd(&rs)+rnd(&rs)-1.5f)*2*grain*(.45f+2.2f*l*(1-l));float op=1;if(lids>0){float e=(1-lids)*(1.25f+.75f*(1-lids))*(1-.35f*u*u);op=sat((e-fabsf(v))/.12f);}
      for(int q=0;q<3;q++){float z=(l+(c[q]-l)*satu)*vg+n;if(red>0){float e=red*sat(rr*1.6f-.1f);z=z*(1-e)+(q==0?.35f:.01f)*e;}z=z*op+(1-op)*(q==0?.05f:.03f);out[3*k+q]=(uint8_t)(sat(z)*(1-fade)*255+.5f);}}}
  free(img);free(g);free(g2);}
