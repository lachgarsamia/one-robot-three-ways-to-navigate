import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from world import World

def train(rounds=160,seed=11):
    rng=np.random.default_rng(seed)
    env=World(96,seed)
    w=np.zeros((15,2))
    # Warm start with goal alignment only. No obstacle steering or path supplied.
    w[1,1]=1.25
    w[2,0]=.85
    v=np.zeros(30)
    m=q=0
    t=0
    for epoch in range(rounds):
        sigma=np.array([.48,.43])*(1-.55*epoch/rounds)
        data=[]
        for _ in range(48):
            x=env.features()
            mu=x@w
            z=mu+rng.normal(size=mu.shape)*sigma
            r,d,_,_=env.step(np.tanh(z))
            data.append((x,mu,z,r,d))
            if d.any(): env.reset(d)
        X,M,Z,V,D=map(np.stack,zip(*data))
        F=np.concatenate([X,X**2],axis=2)
        values=F@v
        x=env.features()
        nxt=np.c_[x,x**2]@v
        adv=np.empty_like(V)
        a=0
        for i in reversed(range(len(V))):
            a=V[i]-values[i]+.98*(~D[i])*(nxt+.94*a)
            adv[i]=a
            nxt=values[i]
        f=F.reshape(-1,30)
        v=np.linalg.solve(f.T@f+np.eye(30)*.1,f.T@(adv+values).ravel())
        A=((adv-adv.mean())/(adv.std()+1e-8)).reshape(-1,1)
        x,old,z=[arr.reshape(-1,arr.shape[-1]) for arr in (X,M,Z)]
        for _ in range(6):
            diff=z-x@w
            ratio=np.exp((.5*((z-old)**2-diff**2)/sigma**2).sum(1,keepdims=True).clip(-20,20))
            use=np.where(A>0,ratio<1.2,ratio>.8)
            g=x.T@(use*A*ratio*diff/sigma**2)/len(x)
            t+=1
            m=.9*m+.1*g
            q=.999*q+.001*g*g
            w+=.01*(m/(1-.9**t))/(np.sqrt(q/(1-.999**t))+1e-8)
        if epoch%20==19:
            np.save("weights.npy",w)
            print(epoch,V.mean(),flush=True)
if __name__=="__main__": train()
