"""Live PPO. The browser requests one rollout at a time, so pause stops compute."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from world import World
from collections import deque
from pathlib import Path
import json, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

N,T,LIMIT=64,48,200

def actor(x,params):
    a,b,c=params
    h=np.tanh(x@a)
    k=np.tanh(h@b)
    return k@c,h,k

def scene(env,include=True):
    return [env.gx[0],env.gy[0],env.obs[0].tolist() if include else None]

def pose(env):
    return [env.x[0],env.y[0],env.a[0]]

class FixedWorld(World):
    """Same scene and starting pose in every lane. Exploration varies per robot."""
    def __init__(self,n,layout):
        x,y,a,gx,gy=map(float,layout["pose"])
        obs=np.asarray(layout["obs"],dtype=float).reshape(-1,3)
        if (not np.isfinite([x,y,a,gx,gy]).all() or not np.isfinite(obs).all()
                or len(obs)>500 or (obs[:,2]<=0).any() or (obs[:,2]>1).any()
                or np.hypot(x-gx,y-gy)<.35):
            raise ValueError("Invalid map")
        for X,Y,r in [(x,y,.12),(gx,gy,.22)]:
            if min(X,6-X,Y,4-Y)<=r or (np.hypot(obs[:,0]-X,obs[:,1]-Y)<=obs[:,2]+r).any():
                raise ValueError("Blocked start or goal")
        self.n=n
        self.start=(x,y,a,gx,gy)
        self.obs=np.broadcast_to(obs,(n,len(obs),3))
        self.x,self.y,self.a,self.gx,self.gy,self.l,self.r,self.time=np.zeros((8,n))
        self.reset(np.ones(n,bool))

    def reset(self,mask):
        for ar,value in zip((self.x,self.y,self.a,self.gx,self.gy),self.start):
            ar[mask]=value
        self.l[mask]=self.r[mask]=self.time[mask]=0


class Learner:
    def __init__(self,layout=None):
        self.rng=np.random.default_rng(42)
        self.env=World(N,43) if layout is None else FixedWorld(N,layout)
        self.p=[self.rng.normal(size=(i,j))*scale for i,j,scale in
                [(15,32,.28),(32,32,.18),(32,2,.015)]]
        self.m=[0]*3
        self.q=[0]*3
        self.v=np.zeros(30)
        self.history=[self.p.copy()]
        self.episodes=0
        self.recent=deque(maxlen=100)
        self.total=np.zeros(N)

    def update(self):
        epoch=len(self.history)-1
        if epoch>=LIMIT: raise ValueError("Run complete")
        env=self.env
        sigma=np.array([.52,.48])*(1-.55*epoch/LIMIT)
        data=[]
        frames=[]
        for _ in range(T):
            x=env.features()
            mu=actor(x,self.p)[0]
            z=mu+self.rng.normal(size=mu.shape)*sigma
            r,d,win,hit=env.step(np.tanh(z))
            data.append((x,mu,z,r,d))
            self.total+=r
            frames.append([*pose(env),*scene(env,not isinstance(env,FixedWorld)),int(env.time[0]),self.total[0],
                           'Goal' if win[0] else 'Collision' if hit[0] else 'Timeout' if d[0] else 'Exploring'])
            if isinstance(env,FixedWorld):
                # Record all 64 lanes before resetting the ones that terminated.
                state=np.select([win,hit,d],[1,2,3],default=0)
                frames[-1].append(np.column_stack(
                    (env.x,env.y,env.a,env.time,self.total,state)).round(5).tolist())
            if d.any():
                self.recent.extend(zip(self.total[d],win[d],hit[d]))
                self.episodes+=int(d.sum())
                self.total[d]=0
                env.reset(d)
        X,M,Z,R,D=map(np.stack,zip(*data))
        # Quadratic baseline and generalized advantage estimates.
        F=np.concatenate([X,X**2],axis=2)
        values=F@self.v
        x=env.features()
        nxt=np.c_[x,x**2]@self.v
        adv=np.empty_like(R)
        a=0
        for i in reversed(range(T)):
            a=R[i]-values[i]+.98*(~D[i])*(nxt+.94*a)
            adv[i]=a
            nxt=values[i]
        f=F.reshape(-1,30)
        self.v=np.linalg.solve(f.T@f+np.eye(30)*.1,f.T@(adv+values).ravel())
        A=((adv-adv.mean())/(adv.std()+1e-8)).reshape(-1,1)
        x,old,z=[arr.reshape(-1,arr.shape[-1]) for arr in (X,M,Z)]
        for j in range(5):
            mu,h,k=actor(x,self.p)
            diff=z-mu
            logratio=(.5*((z-old)**2-diff**2)/sigma**2).sum(1,keepdims=True)
            ratio=np.exp(logratio.clip(-20,20))
            use=np.where(A>0,ratio<1.2,ratio>.8)
            g=use*A*ratio*diff/sigma**2/len(x)
            dk=(g@self.p[2].T)*(1-k*k)
            dh=(dk@self.p[1].T)*(1-h*h)
            t=epoch*5+j+1
            for i,grad in enumerate([x.T@dh,h.T@dk,k.T@g]):
                self.m[i]=.9*self.m[i]+.1*grad
                self.q[i]=.999*self.q[i]+.001*grad**2
                self.p[i]=self.p[i]+.0025*(self.m[i]/(1-.9**t))/(np.sqrt(self.q[i]/(1-.999**t))+1e-8)
        self.history.append(self.p.copy())
        stats=np.mean(self.recent,axis=0).tolist() if self.recent else None
        return dict(frames=frames,stats=stats,count=self.episodes,epoch=epoch+1,steps=(epoch+1)*N*T)

    def test(self,epoch,seed=9281,layout=None,weights=None):
        env=World(1,seed)
        params=self.history[epoch]
        if weights is not None:
            params=[np.asarray(w,dtype=float) for w in weights]
            if len(params)!=3 or any(w.shape!=ref.shape or not np.isfinite(w).all()
                    for w,ref in zip(params,self.p)):
                raise ValueError("Invalid checkpoint")
        if layout is not None:
            env=FixedWorld(1,layout)
        frames=[]
        total=0
        for j in range(260):
            r,d,w,h=env.step(np.tanh(actor(env.features(),params)[0]))
            total+=r[0]
            frames.append([*pose(env),*scene(env,layout is None),j+1,total,
                          'Goal' if w[0] else 'Collision' if h[0] else 'Timeout' if d[0] else 'Testing'])
            if d[0]:break
        return frames

class Dashboard(BaseHTTPRequestHandler):
    def send_data(self,data,mime='application/json',status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!='/': return self.send_error(404)
        self.send_data(Path(__file__).with_name('live.html').read_bytes(),'text/html; charset=utf-8')

    def do_POST(self):
        if self.headers.get('X-Training')!='1' or self.headers.get('Host')!=self.server.address:
            return self.send_error(403)
        try:
            args=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path=='/reset':
                model=Learner(args.get("layout"))
                if "from_epoch" in args:
                    if args.get("token")!=self.server.token:
                        return self.send_data(b'{}',status=409)
                    model.p=self.server.model.history[args["from_epoch"]].copy()
                    model.history=[model.p.copy()]
                self.server.model=model
                self.server.token=os.urandom(12).hex()
                result=dict(fleet=True,fixed=True,custom=True,token=self.server.token,limit=LIMIT,first=[*pose(self.server.model.env),*scene(self.server.model.env),0,0,'Ready'])
            elif args.get('token')!=self.server.token:
                return self.send_data(b'{}',status=409)
            elif self.path=='/step':
                result=self.server.model.update()
            elif self.path=='/test':
                result=self.server.model.test(args['epoch'],9281+args['map'],
                    args.get('layout'),args.get('weights'))
                if args.get('layout') is not None:
                    for frame in result: frame[5]=None
            elif self.path=='/weights':
                result=[w.tolist() for w in self.server.model.history[args['epoch']]]
            else: return self.send_error(404)
            self.send_data(json.dumps(result,allow_nan=False).encode())
        except (OverflowError,IndexError,TypeError,ValueError,KeyError):
            self.send_error(400)

    def log_message(self,*args): pass

if __name__=='__main__':
    with HTTPServer(('127.0.0.1',0),Dashboard) as server:
        server.address='127.0.0.1:'+str(server.server_port)
        server.token=''
        url='http://'+server.address+'/'
        print('Live PPO training:',url,'  |  Ctrl+C to stop',flush=True)
        webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass


