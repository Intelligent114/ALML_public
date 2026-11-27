"""Deterministic resource/topology variation, independent of students."""
from collections import deque
import random
from .common import digest

FAMILIES=("open","ring","bottleneck","handoff","multiroom")
CLASSIC={
 "cramped_room":(4,5,[0,1,2,3,4,5,9,10,14,15,16,17,18,19],[6,8],[18],[16],[5,9],[2],"open"),
 "coord_ring":(5,5,[0,1,2,3,4,5,9,10,12,14,15,19,20,21,22,23,24],[7,11],[22],[10],[15,21],[3,9],"ring"),
 "forced_coord":(5,5,[0,1,2,3,4,5,7,9,10,12,14,15,17,19,20,21,22,23,24],[11,8],[23],[15],[5,10],[3,9],"handoff"),
 "asymm_advantages":(5,9,[0,1,2,3,4,5,6,7,8,9,11,12,13,14,15,17,18,22,26,27,31,35,36,37,38,39,40,41,42,43,44],[29,32],[12,17],[39,41],[9,14],[22,31],"handoff"),
 "counter_circuit":(5,8,[0,1,2,3,4,5,6,7,8,15,16,18,19,20,21,23,24,31,32,33,34,35,36,37,38,39],[10,30],[23],[16],[35,36],[3,4],"ring")
}
DIRS=((0,-1),(0,1),(1,0),(-1,0))

def neighbours(x,y,w,h):
    return [(x+dx,y+dy) for dx,dy in DIRS if 0<=x+dx<w and 0<=y+dy<h]

def finish(name,family,grid,starts,source):
    result=dict(id=name,family=family,grid=["".join(r) for r in grid],starts=[list(p) for p in starts],source=source)
    result["map_hash"]=digest({k:result[k] for k in ["grid","starts"]})
    validate_map(result)
    return result

def classic_maps():
    result=[]
    for name,(h,w,walls,agents,goals,plates,onions,pots,family) in CLASSIC.items():
        grid=[[" " for _ in range(w)] for _ in range(h)]
        for indices,symbol in [(walls,"W"),(goals,"X"),(plates,"B"),(onions,"O"),(pots,"P")]:
            for k in indices: grid[k//w][k%w]=symbol
        result.append(finish(name,family,grid,[(i%w,i//w) for i in agents],"classic"))
    return result

def generate(family,seed,name=None):
    rng=random.Random(seed)
    w=rng.choice([7,9]); h=rng.choice([7,9])
    if family=="multiroom": w=9
    grid=[["W" if x in (0,w-1) or y in (0,h-1) else " " for x in range(w)] for y in range(h)]
    if family=="ring":
        for y in range(2,h-2):
            for x in range(2,w-2): grid[y][x]="W"
    elif family in ("bottleneck","handoff"):
        mid=w//2
        for y in range(1,h-1): grid[y][mid]="W"
        if family=="bottleneck":
            door=rng.randint(1,h-2); grid[door][mid]=" "
    elif family=="multiroom":
        for x in [3,5]:
            for y in range(1,h-1): grid[y][x]="W"
            grid[rng.randint(1,h-2)][x]=" "
    elif family!="open":
        raise ValueError(family)
    floor=[(x,y) for y in range(h) for x in range(w) if grid[y][x]==" "]
    candidates=[(x,y) for y in range(h) for x in range(w) if grid[y][x]=="W" and any(grid[yy][xx]==" " for xx,yy in neighbours(x,y,w,h))]
    rng.shuffle(candidates)
    if family=="handoff":
        left=[p for p in candidates if p[0]<w//2]
        right=[p for p in candidates if p[0]>w//2]
        placements=list(zip(left[:2],"OB"))+list(zip(right[:3],"PPX"))
        starts=[rng.choice([p for p in floor if p[0]<w//2]),rng.choice([p for p in floor if p[0]>w//2])]
    else:
        placements=list(zip(candidates[:5],"OBPPX"))
        starts=rng.sample(floor,2)
    for (x,y),symbol in placements: grid[y][x]=symbol
    return finish(name or f"{family}-{seed}",family,grid,starts,"generated")

def validate_map(spec):
    grid=spec["grid"]; h=len(grid); w=len(grid[0])
    assert 4<=h<=11 and 5<=w<=11
    assert all(len(r)==w for r in grid)
    assert all(c in " WOBPX" for r in grid for c in r)
    assert all(grid[y][x]!=" " for y in range(h) for x in range(w) if x in (0,w-1) or y in (0,h-1))
    assert all(any(c==symbol for r in grid for c in r) for symbol in "OBPX")
    floor={(x,y) for y in range(h) for x in range(w) if grid[y][x]==" "}
    starts=[tuple(p) for p in spec["starts"]]
    assert len(starts)==len(set(starts))==2 and all(p in floor for p in starts)
    labels={}; components=[]
    for origin in sorted(floor):
        if origin in labels: continue
        k=len(components); component={origin}; labels[origin]=k; q=deque([origin])
        while q:
            x,y=q.popleft()
            for p in neighbours(x,y,w,h):
                if p in floor and p not in labels:
                    labels[p]=k; component.add(p); q.append(p)
        components.append(component)
    # Every disconnected working region must have a robot, and empty counters
    # must connect these regions for item handoffs.
    assert len(components)<=2 and {labels[p] for p in starts}==set(range(len(components)))
    graph={i:set() for i in range(len(components))}
    for y,row in enumerate(grid):
        for x,c in enumerate(row):
            if c in "OBPX": assert any(p in floor for p in neighbours(x,y,w,h))
            if c in "WP":
                near={labels[p] for p in neighbours(x,y,w,h) if p in labels}
                for a in near: graph[a].update(near-{a})
    reached={0}; changed=True
    while changed:
        new=reached|set.union(set(),*(graph[k] for k in reached)); changed=new!=reached; reached=new
    assert len(reached)==len(components),"Disconnected regions cannot exchange items"
    return dict(width=w,height=h,floor_cells=len(floor),components=len(components))
