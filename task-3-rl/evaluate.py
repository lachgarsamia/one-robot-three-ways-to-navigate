import numpy as np, json,csv
from pathlib import Path
from world import World,scan
w=np.load("weights.npy")
base=w*0
base[1,1]=1.25
base[2,0]=.85
assert np.allclose(scan(np.array([1.]),np.array([2.]),np.array([0.]),np.array([[[2.,2.,.3]]]))[0,[0,9,18,27]],[.7,2,1,2])
maps=[]
with open("scores.csv","w",newline="") as file:
    out=csv.writer(file)
    out.writerow(["obstacles","policy","goals","collisions","timeouts","mean_goal_seconds"])
    for k in (0,1,4,6):
        for name,p in (("Initial",base),("PPO",w)):
            env=World(100,9281,k)
            if name=="PPO" and k==4:
                maps=[dict(x=env.x[i],y=env.y[i],a=env.a[i],gx=env.gx[i],gy=env.gy[i],obs=env.obs[i].tolist()) for i in range(100)]
            live=np.ones(100,bool)
            times=[]
            collisions=0
            for t in range(260):
                _,done,win,hit=env.step(np.tanh(env.features()@p))
                times.extend([t+1]*sum(live&win))
                collisions+=sum(live&hit)
                live&=~done
                if not live.any(): break
            row=[k,name,len(times),collisions,100-len(times)-collisions,round(float(np.mean(times))*.1,2) if times else "-"]
            print(row)
            out.writerow(row)
if Path("template.html").exists():
    Path("Navigate.html").write_text(Path("template.html").read_text(encoding="utf-8").replace("__DATA__",json.dumps([w.tolist(),base.tolist(),maps])),encoding="utf-8")
