"""Student-owned development only: directly imports the local policy."""
import argparse
from pathlib import Path
import time
import numpy as np
from arena.engine import Engine
from arena.maps import classic_maps,generate
from arena.common import write_json
from policy_lib import greedy
from submission import Agent

def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',default='cramped_room'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--episodes',type=int,default=4); p.add_argument('--partner',choices=['self','greedy'],default='greedy'); p.add_argument('--policy',choices=['submission','greedy','random'],default='submission'); p.add_argument('--role',type=int,choices=[0,1],default=0); p.add_argument('--output',default='dev-result.json'); a=p.parse_args()
    spec=generate(a.map.split(':',1)[1],a.seed) if a.map.startswith('generated:') else next(m for m in classic_maps() if m['id']==a.map)
    case=dict(env_seeds=[a.seed+i for i in range(a.episodes)],random_spawn=spec['source']=='generated',swap_starts=False)
    started=time.perf_counter(); engine=Engine(spec); obs=engine.reset(case)
    agents=[Agent(str(Path(__file__).resolve().parent)) for _ in range(2)]
    for role in [0,1]: agents[role].reset([a.seed+2*i+role for i in range(a.episodes)],role)
    rng=[np.random.default_rng(a.seed+i) for i in range(a.episodes)]; rewards=np.zeros(a.episodes)
    for _ in range(400):
        actions=[]
        for role in [0,1]:
            mode=a.policy if role==a.role or a.partner=='self' else 'greedy'
            if mode=='submission': actions.append(agents[role].act_batch(obs))
            elif mode=='random': actions.append([int(rng[i].integers(0,6)) for i in range(a.episodes)])
            else: actions.append([greedy(o,role,rng[i]) for i,o in enumerate(obs)])
        a0,a1=actions
        if len(a0)!=a.episodes or len(a1)!=a.episodes or any(type(x) is not int or not 0<=x<6 for x in a0+a1): raise ValueError('Invalid actions')
        obs,r,_=engine.step(a0,a1); rewards+=r
    result=dict(map=spec['id'],partner=a.partner,policy=a.policy,role=a.role,soups=rewards.tolist(),wall_seconds=time.perf_counter()-started)
    write_json(a.output,result); print(result)

if __name__=='__main__': main()
