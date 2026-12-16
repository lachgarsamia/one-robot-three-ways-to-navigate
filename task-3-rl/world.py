"""2D differential drive, metres and radians. Rays start at axle centre."""
import numpy as np
DT=.1
R=.12
ANGLES=np.arange(36)*np.pi/18
def scan(x,y,a,obs):
    t=a[:,None]+ANGLES
    c,s=np.cos(t),np.sin(t)
    with np.errstate(divide="ignore"):
        d=np.minimum(3,np.minimum(np.where(c>=0,6-x[:,None],-x[:,None])/c,
                                  np.where(s>=0,4-y[:,None],-y[:,None])/s))
    for cx,cy,r in obs.transpose(1,2,0):
        dx,dy=(cx-x)[:,None],(cy-y)[:,None]
        dot=dx*c+dy*s
        det=r[:,None]**2-(dx*s-dy*c)**2
        d=np.minimum(d,np.where((dot>0)&(det>=0),dot-np.sqrt(det.clip(0)),3))
    return d.clip(0,3)

class World:
    def __init__(self,n,seed,k=4):
        self.n=n
        self.k=k
        self.rng=np.random.default_rng(seed)
        self.reset(np.ones(n,bool))
    def reset(self,mask):
        m=mask.sum()
        u=lambda l,h:self.rng.uniform(l,h,m)
        for key,val in dict(x=u(.4,.7),y=u(.55,3.45),gx=u(5.3,5.6),gy=u(.55,3.45),
                            a=u(-np.pi,np.pi),l=u(0,0),r=u(0,0),time=u(0,0)).items():
            if not hasattr(self,key): setattr(self,key,np.zeros(self.n))
            getattr(self,key)[mask]=val
        if not hasattr(self,'obs'): self.obs=np.zeros((self.n,self.k,3))
        for j in range(self.k):
            cx=1.45+j*3.1/max(1,self.k-1)+u(-.13,.13) if self.k>1 else u(2.5,3.5)
            cy=u(.5,3.5)
            if j==self.k//2:
                f=(cx-self.x[mask])/(self.gx[mask]-self.x[mask])
                cy=self.y[mask]*(1-f)+self.gy[mask]*f+u(-.25,.25)
            self.obs[mask,j]=np.c_[cx,cy,u(.19,.38)]
    def dist(self): return np.hypot(self.gx-self.x,self.gy-self.y)
    def features(self):
        d=scan(self.x,self.y,self.a,self.obs)
        b=np.arctan2(self.gy-self.y,self.gx-self.x)-self.a
        z=np.clip((1.05-d)/.93,0,1)
        f=z[:,[35,0,1]].max(1)
        left=z[:,1:6].max(1)
        right=z[:,-5:].max(1)
        return np.c_[np.ones(self.n),np.sin(b),np.cos(b),self.dist().clip(0,3)/3,
            (self.r-self.l)/.4,(self.r+self.l)/.9,f,left,right,
            np.tanh(8*(right-left))*f,f*np.sin(b),np.maximum(left,right),
            z[:,6:12].max(1),z[:,25:31].max(1),z[:,12:25].max(1)]
    def step(self,u):
        prev=self.dist()
        v=.22+.22*u[:,0]
        turn=.2*u[:,1]
        self.l+=.6*((v-turn).clip(-.5,.5)-self.l)
        self.r+=.6*((v+turn).clip(-.5,.5)-self.r)
        da=(self.r-self.l)*DT/.15
        ds=(self.r+self.l)*DT/2
        self.x+=ds*np.cos(self.a+da/2)
        self.y+=ds*np.sin(self.a+da/2)
        self.a+=da
        self.time+=1
        clear=np.minimum.reduce([self.x,6-self.x,self.y,4-self.y])-R
        for cx,cy,r in self.obs.transpose(1,2,0):
            clear=np.minimum(clear,np.hypot(self.x-cx,self.y-cy)-r-R)
        hit=clear<=0
        dist=self.dist()
        win=(dist<.22)&~hit
        done=hit|win|(self.time>=260)
        reward=25*(prev-dist)-.065-.035*u[:,1]**2-.25*np.clip(1-clear/.16,0,1)+12*win-14*hit
        return reward,done,win,hit

