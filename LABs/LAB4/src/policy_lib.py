"""NumPy-only observation helpers and transparent reference policies."""
from collections import deque
import hashlib
import json
from pathlib import Path
import numpy as np

DIRS=((0,-1),(0,1),(1,0),(-1,0))

def feature_tensor(obs,role):
    """Reconstruct the frozen engine's 26 channels, tested against JaxMARL."""
    grid=np.asarray(obs["objects"],dtype=np.uint8).copy()
    status=np.asarray(obs["pot_timers"],dtype=np.uint8)
    h,w=grid.shape; out=np.zeros((h,w,26),dtype=np.uint8)
    for j,p in enumerate(obs["players"]):
        x,y=p["position"]; k=0 if j==role else 1
        out[y,x,k]=1; out[y,x,2+4*k+p["direction"]]=1
        grid[y,x]=p["inventory"]
    pot=(grid==8); soup=(grid==9)
    out[:,:,10]=pot; out[:,:,11]=(grid==2); out[:,:,12]=(grid==4)
    out[:,:,14]=(grid==6); out[:,:,15]=(grid==7)
    out[:,:,16]=np.minimum(23-status,3)*(status>=20)*pot
    out[:,:,18]=np.minimum(23-status,3)*(status<20)*pot+3*soup
    out[:,:,20]=status*(status<20)*pot
    out[:,:,21]=(pot&(status==0))|soup
    out[:,:,22]=(grid==5); out[:,:,23]=(grid==3)
    out[:,:,25]=obs["remaining"]<40
    return out

def map_signature(obs):
    # Visible static geometry only. No private map ID is ever sent to agents.
    objects=np.asarray(obs["objects"])
    payload=[obs["walls"],[(objects==k).astype(int).tolist() for k in [4,6,7,8]]]
    return hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()

def reachable(walls,start):
    reach={start:(0,4)}; q=deque([start])
    h,w=walls.shape
    while q:
        x,y=q.popleft(); d,first=reach[(x,y)]
        for a,(dx,dy) in enumerate(DIRS):
            p=x+dx,y+dy
            if 0<=p[0]<w and 0<=p[1]<h and not walls[p[1],p[0]] and p not in reach:
                reach[p]=(d+1,a if d==0 else first); q.append(p)
    return reach

def greedy(obs,role,rng,style="balanced"):
    noise={"balanced":.05,"delivery":.035,"patient":.025}[style]
    if rng.random()<noise: return int(rng.integers(0,5))
    walls=np.asarray(obs["walls"]); objects=np.asarray(obs["objects"]); timers=np.asarray(obs["pot_timers"])
    me,other=obs["players"][role],obs["players"][1-role]
    pos=tuple(me["position"]); op=tuple(other["position"])
    reach=reachable(walls,pos); oreach=reachable(walls,op)
    pots=[tuple(p[::-1]) for p in np.argwhere(objects==8)]
    need=any(timers[y,x]>20 for x,y in pots); cooking=any(timers[y,x]<=20 for x,y in pots)
    can_pot=any(any((x-dx,y-dy) in reach for dx,dy in DIRS) for x,y in pots)
    options=[]; inv=me["inventory"]
    def add(x,y,priority,shared=False):
        if shared and not any((x-dx,y-dy) in oreach for dx,dy in DIRS): return
        for a,(dx,dy) in enumerate(DIRS):
            p=x-dx,y-dy
            if p in reach:
                distance,first=reach[p]
                action=first if distance else (5 if me["direction"]==a else a)
                options.append((priority+distance+(.1 if me["direction"]!=a else 0),action))
    for y,x in np.ndindex(objects.shape):
        obj=int(objects[y,x]); status=int(timers[y,x])
        if inv==9 and obj==7: add(x,y,0)
        elif inv==3:
            if obj==8 and status>20: add(x,y,0)
            elif not can_pot and obj==2: add(x,y,3,True)
            elif not need and obj==2: add(x,y,12)
        elif inv==5:
            if obj==8 and status<=20: add(x,y,float(status)*(.1 if style=="patient" else .2))
            elif not can_pot and obj==2: add(x,y,3,True)
            elif not cooking and obj==2: add(x,y,12)
        elif inv==1:
            if obj==9: add(x,y,-20 if style=="delivery" else -12)
            if cooking and other["inventory"]!=5 and obj in (5,6):
                if can_pot or (obj==6 and np.sum(objects==5)==0): add(x,y,(-8 if style=="delivery" else -4)+(obj==6))
            if need and obj in (3,4):
                if can_pot or (obj==4 and np.sum(objects==3)<2): add(x,y,0 if obj==3 else 1)
    if not options: return int(rng.integers(0,5)) if rng.random()<.15 else 4
    options.sort(key=lambda x:x[0]); action=options[0][1]
    if action<4:
        dx,dy=DIRS[action]
        if (pos[0]+dx,pos[1]+dy)==op: return int(rng.integers(0,5)) if rng.random()<(.1 if style=="patient" else .25) else 4
    return int(action)

class ReferenceAgent:
    def __init__(self,artifact_dir):
        self.root=Path(artifact_dir)
        self.config=json.loads((self.root/"config.json").read_text())
        self.weights={}
        for signature,name in self.config.get("models",{}).items():
            with np.load(self.root/name,allow_pickle=False) as w: self.weights[signature]={k:w[k] for k in w.files}

    def reset(self,episode_seeds,role):
        self.role=role; self.rng=[np.random.default_rng(int(s)) for s in episode_seeds]

    def act_batch(self,observations):
        output=[]; mode=self.config["mode"]
        for ob,rng in zip(observations,self.rng):
            if mode=="idle": a=4
            elif mode=="random": a=int(rng.integers(0,6))
            elif mode=="ppo" and map_signature(ob) in self.weights:
                p=self.weights[map_signature(ob)]; x=feature_tensor(ob,self.role).reshape(-1).astype(np.float32)
                x=np.tanh(x@p["actor_0.kernel"]+p["actor_0.bias"])
                x=np.tanh(x@p["actor_1.kernel"]+p["actor_1.bias"])
                logits=x@p["policy.kernel"]+p["policy.bias"]
                prob=np.exp(logits-logits.max()).astype(float); prob/=prob.sum(); a=int(rng.choice(6,p=prob))
            else: a=greedy(ob,self.role,rng,self.config.get("style","balanced"))
            output.append(a)
        return output
