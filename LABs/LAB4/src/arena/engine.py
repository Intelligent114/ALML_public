"""Trusted simulator. Student code never receives this state or test manifest."""
import os
os.environ.setdefault("JAX_PLATFORMS","cpu")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict
from jaxmarl.environments.overcooked import Overcooked
from .maps import neighbours

class Engine:
    def __init__(self,spec,horizon=400):
        grid=spec["grid"]; h=len(grid); w=len(grid[0])
        fields={"wall_idx":[],"onion_pile_idx":[],"plate_pile_idx":[],"pot_idx":[],"goal_idx":[]}
        names={"O":"onion_pile_idx","B":"plate_pile_idx","P":"pot_idx","X":"goal_idx"}
        for y,row in enumerate(grid):
            for x,c in enumerate(row):
                if c!=" ": fields["wall_idx"].append(y*w+x)
                if c in names: fields[names[c]].append(y*w+x)
        layout={k:jnp.array(v,dtype=jnp.int32) for k,v in fields.items()}
        layout.update(height=h,width=w,agent_idx=jnp.array([p[1]*w+p[0] for p in spec["starts"]]))
        self.env=Overcooked(layout=FrozenDict(layout),max_steps=horizon)
        self.spec=spec; self.h=h; self.w=w; self.horizon=horizon
        floor={(x,y) for y in range(h) for x in range(w) if grid[y][x]==" "}
        components=[]
        for start in spec["starts"]:
            reached={tuple(start)}; queue=[tuple(start)]
            while queue:
                x,y=queue.pop()
                for p in neighbours(x,y,w,h):
                    if p in floor and p not in reached: reached.add(p); queue.append(p)
            components.append(sorted(reached))
        c0=jnp.array(components[0]); c1=jnp.array(components[1]); shared=components[0]==components[1]

        def reset_one(seed,index,random_spawn,swap_starts):
            key=jax.random.PRNGKey(seed)
            obs,state=self.env.reset(key)
            k0,k1=jax.random.split(jax.random.fold_in(key,1947))
            i0=jax.random.randint(k0,(),0,len(c0))
            i1=(i0+jax.random.randint(k1,(),1,len(c1)))%len(c1) if shared else jax.random.randint(k1,(),0,len(c1))
            new_pos=jnp.stack([c0[i0],c1[i1]]).astype(state.agent_pos.dtype)
            pos=jnp.where(random_spawn,new_pos,state.agent_pos)
            pos=jnp.where(swap_starts & (index%2==1),pos[::-1],pos)
            pad=(state.maze_map.shape[0]-h)//2
            maze=state.maze_map.at[pad+state.agent_pos[:,1],pad+state.agent_pos[:,0],:].set(jnp.array([1,0,0],dtype=jnp.uint8))
            # The private colour field is cosmetic; observations use positions,
            # orientations and inventories, never these display colours.
            for i in range(2):
                maze=maze.at[pad+pos[i,1],pad+pos[i,0],:].set(jnp.array([10,i,state.agent_dir_idx[i]],dtype=jnp.uint8))
            state=state.replace(agent_pos=pos,maze_map=maze)
            return self.env.get_obs(state),state
        self.reset_fn=jax.jit(jax.vmap(reset_one,in_axes=(0,0,None,None)))
        self.step_fn=jax.jit(jax.vmap(self.env.step_env))

    def reset(self,case):
        n=len(case["env_seeds"])
        self.keys=jax.vmap(jax.random.PRNGKey)(jnp.asarray(case["env_seeds"],dtype=jnp.uint32))
        self.obs,self.state=self.reset_fn(jnp.array(case["env_seeds"]),jnp.arange(n),case["random_spawn"],case["swap_starts"])
        self.t=0
        return self.compact()

    def compact(self):
        state=jax.device_get(self.state)
        pad=(state.maze_map.shape[1]-self.h)//2
        grids=state.maze_map[:,pad:pad+self.h,pad:pad+self.w,:]
        result=[]
        for i in range(len(state.agent_pos)):
            objects=grids[i,:,:,0].copy()
            # Agent presence is represented separately; keep the terrain grid
            # stable instead of leaking renderer-specific agent object markers.
            objects[objects==10]=1
            result.append(dict(width=self.w,height=self.h,step=self.t,remaining=self.horizon-self.t,
                objects=objects.tolist(),pot_timers=grids[i,:,:,2].tolist(),walls=state.wall_map[i].astype(np.uint8).tolist(),
                players=[dict(position=state.agent_pos[i,j].tolist(),direction=int(state.agent_dir_idx[i,j]),inventory=int(state.agent_inv[i,j])) for j in range(2)]))
        return result

    def step(self,a0,a1):
        before=np.asarray(self.state.agent_pos)
        keys=jax.vmap(lambda k:jax.random.fold_in(k,self.t))(self.keys)
        self.obs,self.state,rewards,dones,info=self.step_fn(keys,self.state,{"agent_0":jnp.array(a0,dtype=jnp.int32),"agent_1":jnp.array(a1,dtype=jnp.int32)})
        self.t+=1
        after=np.asarray(self.state.agent_pos)
        raw=np.asarray(rewards["agent_0"],dtype=float)
        if not np.array_equal(raw,np.asarray(rewards["agent_1"])): raise AssertionError("Expected shared team reward")
        actions=np.stack([a0,a1],axis=1)
        blocked=((actions<4)&np.all(before==after,axis=-1)).sum(1)
        return self.compact(),raw/20,blocked
