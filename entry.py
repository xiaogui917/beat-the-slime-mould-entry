"""Railway recipe: candidate mesh + greedy add/prune local search.

Nodes are the population peaks plus a population-snapped grid of Steiner
points where people actually live; candidate links come from Delaunay /
nearest-neighbour / peak-sector chords.  A Steiner-tree skeleton through
populated corridors is grown by repeatedly adding the link with the best
benefit per km (population within 1 km, peak-to-peak detour, and bridge
kilometres that would strand a peak), then pruned by exact re-evaluation.
Several deterministic parameter settings are tried and the shortest network
meeting coverage / detour / cut-off targets with a safety margin is kept.
No stored networks, no place lists, no internet; fixed settings only.
"""
import json, sys, math
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
sys.setrecursionlimit(100000)

def build(people,peaks,spacing=2.2):
    X=people[:,:2]; pop=people[:,2]; total=pop.sum()
    tree=cKDTree(X)
    pts=[]
    rows=np.arange(-29,29.1,spacing)
    for ri,gy in enumerate(rows):
        for gx in np.arange(-29+(spacing/2 if ri%2 else 0),29.1,spacing):
            pts.append((gx,gy))
    pts=np.array(pts)
    idxs=tree.query_ball_point(pts,1.9)
    local=np.array([pop[i].sum() if i else 0 for i in idxs])
    thr=max(500,total*0.00030)
    keep=local>thr
    nodes=[tuple(p) for p in peaks]
    for p in pts[keep]:
        ii=tree.query_ball_point(p,1.4)
        if ii:
            w=pop[ii]; c=(X[ii]*w[:,None]).sum(0)/w.sum()
            d=c-p; n=np.hypot(*d)
            if n>0.9: c=p+d/n*0.9
            p=c
        if min(np.hypot(*(np.array(nodes[:50])-p).T))<0.8: continue
        nodes.append(tuple(p))
    nodes=np.array(nodes,float); n=len(nodes)
    E=set()
    tri=Delaunay(nodes)
    for t in tri.simplices:
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
            if np.hypot(*(nodes[a]-nodes[b]))<=8.0: E.add((min(a,b),max(a,b)))
    d,ii=cKDTree(nodes).query(nodes,k=7)
    for a in range(n):
        for j,b in enumerate(ii[a][1:],1):
            if d[a][j]<=6.5: E.add((min(a,int(b)),max(a,int(b))))
    M=minimum_spanning_tree(cdist(nodes,nodes)).tocoo()
    for a,b in zip(M.row,M.col): E.add((min(int(a),int(b)),max(int(a),int(b))))
    # peak chords: delaunay peaks + knn3 peaks
    tri=Delaunay(peaks)
    for t in tri.simplices:
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])): E.add((min(a,b),max(a,b)))
    D=cdist(peaks,peaks); idx=np.argsort(D+np.eye(len(peaks))*1e9,axis=1)[:,:3]
    for a in range(len(peaks)):
        for b in idx[a]: E.add((min(a,int(b)),max(a,int(b))))
    # sector chords from peaks to nodes 4-13km: nearest node in each of 12 sectors beyond 4km
    for a in range(len(peaks)):
        rel=nodes-peaks[a]; dist=np.hypot(rel[:,0],rel[:,1]); ang=np.arctan2(rel[:,1],rel[:,0])
        for s in range(12):
            lo=-math.pi+s*math.pi/6; hi=lo+math.pi/6
            m=(dist>=4)&(dist<=13)&(ang>=lo)&(ang<hi)
            if m.any():
                b=int(np.argmin(np.where(m,dist,1e9))); E.add((min(a,b),max(a,b)))
    edges=sorted(E)
    return nodes,edges


class Opt:
    def __init__(self,nodes,edges,people,peaks,params):
        self.nodes=nodes; self.edges=np.array(edges); self.people=people; self.peaks=peaks
        self.n=len(nodes); self.E=len(edges); self.p=params; self.npk=len(peaks)
        self.lens=np.hypot(*(nodes[self.edges[:,0]]-nodes[self.edges[:,1]]).T)
        self.active=np.zeros(self.E,bool)
        X=people[:,:2]; tree=cKDTree(X); self.edge_cells=[]
        for a,b in self.edges:
            pa,pb=nodes[a],nodes[b]; L=np.hypot(*(pa-pb)); m=max(2,int(L/0.4)+1)
            samp=pa+(pb-pa)*np.linspace(0,1,m)[:,None]
            cand=set()
            for ii in tree.query_ball_point(samp,1.45): cand.update(ii)
            if cand:
                idx=np.array(sorted(cand)); ab=pb-pa
                t=np.clip(((X[idx]-pa)@ab)/max(ab@ab,1e-12),0,1)
                d=np.hypot(*(X[idx]-(pa+t[:,None]*ab)).T)
                self.edge_cells.append(idx[d<=1.0])
            else: self.edge_cells.append(np.array([],int))
        self.cover=np.zeros(len(people),int)
        self.pop=people[:,2]; self.total=self.pop.sum()
        eu=np.hypot(peaks[:,None,0]-peaks[None,:,0],peaks[:,None,1]-peaks[None,:,1])
        self.iu=np.triu_indices(self.npk,1); self.eu=eu[self.iu]; self.npairs=len(self.eu)
        self.static_cov=np.array([self.pop[c].sum()/self.total if len(c) else 0 for c in self.edge_cells])
    def cov(self): return float(self.pop[self.cover>0].sum()/self.total)
    def graph_csr(self,act=None,weights=None):
        act=self.active if act is None else act
        e=self.edges[act]; l=self.lens[act] if weights is None else weights[act]
        r=np.r_[e[:,0],e[:,1]]; col=np.r_[e[:,1],e[:,0]]; w=np.r_[l,l]
        return csr_matrix((w,(r,col)),shape=(self.n,self.n))
    def bridges_cut(self,act=None):
        act=self.active if act is None else act
        adj=[[] for _ in range(self.n)]
        act_idx=np.where(act)[0]
        for ei in act_idx:
            a,b=self.edges[ei]; adj[a].append((b,int(ei))); adj[b].append((a,int(ei)))
        disc=[-1]*self.n; low=[0]*self.n; bridges=[]; timer=[0]
        def dfs(u,pe):
            disc[u]=low[u]=timer[0]; timer[0]+=1
            for v,ei in adj[u]:
                if ei==pe: continue
                if disc[v]==-1:
                    dfs(v,ei); low[u]=min(low[u],low[v])
                    if low[v]>disc[u]: bridges.append(ei)
                else: low[u]=min(low[u],disc[v])
        for i in range(self.n):
            if disc[i]==-1 and adj[i]: dfs(i,-1)
        parent=list(range(self.n))
        def find(x):
            while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
            return x
        bset=set(bridges)
        for ei in act_idx:
            if ei not in bset:
                a,b=self.edges[ei]; ra,rb=find(int(a)),find(int(b))
                if ra!=rb: parent[ra]=rb
        comp=np.array([find(i) for i in range(self.n)])
        # bridge tree adjacency with counted length (bridge separating peaks)
        from collections import defaultdict
        comp_peak=defaultdict(int)
        for i in range(self.npk): comp_peak[comp[i]]+=1
        badj=defaultdict(list)
        for ei in bridges:
            a,b=self.edges[ei]; badj[comp[a]].append((comp[b],ei)); badj[comp[b]].append((comp[a],ei))
        cut_km=0.0; bridge_counted={}
        seen=set()
        for s in list(badj):
            if s in seen: continue
            order=[]; stack=[(s,-1,-1)]; seen.add(s)
            while stack:
                u,p,ei=stack.pop(); order.append((u,p,ei))
                for v,e2 in badj[u]:
                    if v!=p and v not in seen: seen.add(v); stack.append((v,u,e2))
            sub={u:comp_peak.get(u,0) for u,_,_ in order}
            for u,p,ei in reversed(order):
                if p!=-1:
                    counted = 0<sub[u]<self.npk
                    bridge_counted[ei]=float(self.lens[ei]) if counted else 0.0
                    if counted: cut_km+=float(self.lens[ei])
                    sub[p]+=sub[u]
        return bridges,comp,badj,bridge_counted,cut_km
    def state(self):
        L=float(self.lens[self.active].sum()); cov=self.cov()
        D=dijkstra(self.graph_csr(),indices=list(range(self.npk)))
        sub=D[:,:self.npk][self.iu]
        det=float(np.mean(sub/self.eu)) if np.isfinite(sub).all() else 9.9
        *_,cut=self.bridges_cut()
        return L,cov,det,cut,self.F(L,cov,det,cut),D
    def F(self,L,cov,det,cut_km):
        p=self.p
        return (L + p['Pc']*(1-cov) + p['Pc2']*max(0,p['Ct']-cov)**2
                + p['Pd_low']*det + p['Pd']*max(0,det-p['Dt']) + p['Pd2']*max(0,det-p['Dt'])**2
                + p['Pcut']*cut_km + p['Pcut2']*max(0,cut_km-p['cut_free'])**2)
    def skeleton(self):
        p=self.p
        cost=np.maximum(0.25*self.lens, self.lens-p['Pc_skel']*self.static_cov)
        G=self.graph_csr(act=np.ones(self.E,bool),weights=cost)
        D,pred=dijkstra(G,indices=list(range(self.npk)),return_predecessors=True)
        Dpp=D[:,:self.npk]
        M=minimum_spanning_tree(Dpp).tocoo()
        # edge index lookup
        lookup={(min(a,b),max(a,b)):i for i,(a,b) in enumerate(self.edges)}
        for a,b in zip(M.row,M.col):
            # path a -> b using pred[a]
            cur=int(b)
            while cur!=int(a) and cur!=-9999:
                pr=int(pred[a,cur])
                if pr<0: break
                ei=lookup.get((min(pr,cur),max(pr,cur)))
                if ei is not None and not self.active[ei]:
                    self.active[ei]=True; self.cover[self.edge_cells[ei]]+=1
                cur=pr
    def clean_loose(self):
        adj=[[] for _ in range(self.n)]
        for ei in np.where(self.active)[0]:
            a,b=self.edges[ei]; adj[a].append(b); adj[b].append(a)
        seen={0}; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); stack.append(v)
        changed=False
        for ei in np.where(self.active)[0]:
            a,b=self.edges[ei]
            if a not in seen or b not in seen:
                self.active[ei]=False; self.cover[self.edge_cells[ei]]-=1; changed=True
        return changed
    def add_phase(self,batch=4,verbose=True):
        L,cov,det,cut,F,D=self.state()
        if verbose: print(f" add start L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
        rnd=0
        while True:
            rnd+=1
            bridges,comp,badj,bridge_counted,cut=self.bridges_cut()
            # LCA prep on bridge forest: parent/depth/prefix counted km
            parent={}; depth={}; pref={}
            from collections import deque
            # components present
            comps=set(comp.tolist())
            for s in comps:
                if s in parent: continue
                parent[s]=s; depth[s]=0; pref[s]=0.0; dq=deque([s])
                while dq:
                    u=dq.popleft()
                    for v,ei in badj.get(u,[]):
                        if v not in parent:
                            parent[v]=u; depth[v]=depth[u]+1; pref[v]=pref[u]+bridge_counted.get(ei,0.0); dq.append(v)
            def cut_reduction(a,b):
                ca,cb=comp[a],comp[b]
                if ca==cb: return 0.0
                # check same tree: climb roots (small)
                x,y=ca,cb
                # lift deeper, accumulate pref diff via lca search
                # simple: ancestors of ca with pref
                anc={}
                x=ca
                while True:
                    anc[x]=pref[x]
                    if parent[x]==x: break
                    x=parent[x]
                y=cb
                while y not in anc:
                    if parent[y]==y: return 0.0  # different trees: connecting components, cut unchanged approx
                    y=parent[y]
                lca=y
                return (pref[ca]-pref[lca])+(pref[cb]-pref[lca])
            inactive=np.where(~self.active)[0]
            # coverage gains exact marginal
            gains=np.zeros(self.E)
            for ei in inactive:
                cells=self.edge_cells[ei]
                if len(cells): gains[ei]=float(self.pop[cells[self.cover[cells]==0]].sum()/self.total)
            # detour reduction exact single-add, chunked
            Dpp=D[:,:self.npk]
            det_red=np.zeros(self.E)
            # only edges with at least one endpoint reachable (finite D)
            for s in range(0,len(inactive),200):
                chunk=inactive[s:s+200]
                u=self.edges[chunk,0]; v=self.edges[chunk,1]; l=self.lens[chunk]
                A=D[:,u]; B=D[:,v]  # 50 x chunk
                # cand[i,j,e]=min(A[i,e]+l+B[j,e], B[i,e]+l+A[j,e])
                cand=np.minimum(A[:,None,:]+l[None,None,:]+B[None,:,:],
                                B[:,None,:]+l[None,None,:]+A[None,:,:])
                imp=np.maximum(0.0,Dpp[:,:,None]-cand)
                # divide eu, sum i<j
                eu_full=np.ones((self.npk,self.npk)); eu_full[self.iu]=self.eu; eu_full[(self.iu[1],self.iu[0])]=self.eu
                imp=imp/eu_full[:,:,None]
                det_red[chunk]=imp[self.iu[0],self.iu[1],:].sum(axis=0)/self.npairs
            # delta F approx exact for single add (cov/det/cut exact individually)
            active_nodes=set()
            for ei in np.where(self.active)[0]:
                active_nodes.add(int(self.edges[ei,0])); active_nodes.add(int(self.edges[ei,1]))
            best=[]
            for ei in inactive:
                if int(self.edges[ei,0]) not in active_nodes and int(self.edges[ei,1]) not in active_nodes:
                    continue
                # skip edges to isolated node with no cov gain and no det/cut benefit: delta=len>0 anyway
                cov2=cov+gains[ei]; det2=det-det_red[ei]
                cr=cut_reduction(int(self.edges[ei,0]),int(self.edges[ei,1]))
                cut2=cut-cr
                F2=self.F(L+self.lens[ei],cov2,det2,cut2)
                best.append(((F2-F)/max(self.lens[ei],0.1),int(ei),F2-F))
            best.sort()
            if not best or best[0][2]>=-0.05:
                if verbose: print(f" add stop round{rnd} best{best[0][0]:.2f} L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
                break
            applied=0; used=set()
            for ratio,ei,dF in best:
                if dF>=-0.05 or applied>=batch: break
                a,b=self.edges[ei]
                if a in used or b in used: continue
                self.active[ei]=True; self.cover[self.edge_cells[ei]]+=1
                used.add(a); used.add(b); applied+=1
            if applied==0:
                ei=best[0][1]; self.active[ei]=True; self.cover[self.edge_cells[ei]]+=1
            L,cov,det,cut,F,D=self.state()
            if verbose and rnd%20==0:
                print(f" add round{rnd} L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
        return L,cov,det,cut,F
    def prune_phase(self,batch=8,topk=60,verbose=True):
        L,cov,det,cut,F,D=self.state()
        if verbose: print(f" prune start L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
        rnd=0
        while True:
            rnd+=1
            p=self.p
            marg_cov=p['Pc']+2*p['Pc2']*max(0,p['Ct']-cov)
            marg_det=p['Pd_low']+ (p['Pd']+2*p['Pd2']*max(0,det-p['Dt']) if det>p['Dt'] else 0)
            # detour usage approx: W_e * excess
            act_idx=np.where(self.active)[0]
            # alt 2-hop excess
            adj=[[] for _ in range(self.n)]
            for ei in act_idx:
                a,b=self.edges[ei]; adj[a].append((b,ei)); adj[b].append((a,ei))
            alt=np.full(self.E,np.inf)
            lookup={(min(int(a),int(b)),max(int(a),int(b))):int(ei) for ei,(a,b) in enumerate(self.edges) if self.active[ei]}
            for w in range(self.n):
                nb=adj[w]
                for i in range(len(nb)):
                    for j in range(i+1,len(nb)):
                        a,ea=nb[i]; b,eb=nb[j]
                        ei=lookup.get((min(a,b),max(a,b)))
                        if ei is not None:
                            val=self.lens[ea]+self.lens[eb]
                            if val<alt[ei]: alt[ei]=val
            # usage W: pairs on shortest path through e
            Dpp=D[:,:self.npk]
            W=np.zeros(self.E)
            eu_full=np.ones((self.npk,self.npk)); eu_full[self.iu]=self.eu; eu_full[(self.iu[1],self.iu[0])]=self.eu
            for s in range(0,len(act_idx),200):
                chunk=act_idx[s:s+200]
                u=self.edges[chunk,0]; v=self.edges[chunk,1]; l=self.lens[chunk]
                A=D[:,u]; B=D[:,v]
                on=(np.abs(A[:,None,:]+l[None,None,:]+B[None,:,:]-Dpp[:,:,None])<1e-6)|(np.abs(B[:,None,:]+l[None,None,:]+A[None,:,:]-Dpp[:,:,None])<1e-6)
                W[chunk]=(on[self.iu[0],self.iu[1],:]/self.eu[:,None]).sum(axis=0)/self.npairs
            approx={}
            for ei in act_idx:
                cells=self.edge_cells[ei]
                uniq=float(self.pop[cells[self.cover[cells]==1]].sum()/self.total) if len(cells) else 0.0
                excess=max(0.0,(alt[ei] if np.isfinite(alt[ei]) else self.lens[ei]+6.0)-self.lens[ei])
                approx[ei]=-self.lens[ei]+marg_cov*uniq+marg_det*W[ei]*excess*0.7
            cand=sorted(act_idx,key=lambda ei:approx[ei])[:topk]
            bridges_now, *_ = self.bridges_cut()
            bridge_set=set(bridges_now)
            degree=np.zeros(self.n,int)
            for ei in act_idx:
                degree[self.edges[ei,0]]+=1; degree[self.edges[ei,1]]+=1
            scored=[]
            for ei in cand:
                if ei in bridge_set and degree[self.edges[ei,0]]>1 and degree[self.edges[ei,1]]>1:
                    continue
                cells=self.edge_cells[ei]
                uniq=float(self.pop[cells[self.cover[cells]==1]].sum()/self.total) if len(cells) else 0.0
                act2=self.active.copy(); act2[ei]=False
                D2=dijkstra(self.graph_csr(act=act2),indices=list(range(self.npk)))
                sub=D2[:,:self.npk][self.iu]
                if not np.isfinite(sub).all(): continue
                det2=float(np.mean(sub/self.eu))
                *_,cut2=self.bridges_cut(act=act2)
                F2=self.F(L-self.lens[ei],cov-uniq,det2,cut2)
                scored.append((F2-F,int(ei)))
            scored.sort()
            if not scored or scored[0][0]>=-0.05:
                if verbose: print(f" prune stop round{rnd} best{scored[0][0] if scored else None} L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
                break
            saved_active=self.active.copy(); saved_cover=self.cover.copy(); F_before=F
            applied=0; used=set()
            for dF,ei in scored:
                if dF>=-0.05 or applied>=batch: break
                a,b=self.edges[ei]
                if a in used or b in used: continue
                self.active[ei]=False; self.cover[self.edge_cells[ei]]-=1
                used.add(a); used.add(b); applied+=1
            if applied==0:
                ei=scored[0][1]; self.active[ei]=False; self.cover[self.edge_cells[ei]]-=1
            self.clean_loose()
            L,cov,det,cut,F,D=self.state()
            if F>F_before+0.05:
                # batch interaction hurt: roll back, apply only the best single removal
                self.active=saved_active; self.cover=saved_cover
                ei=scored[0][1]
                self.active[ei]=False; self.cover[self.edge_cells[ei]]-=1
                self.clean_loose()
                L,cov,det,cut,F,D=self.state()
                if F>F_before+0.05:
                    self.active=saved_active; self.cover=saved_cover
                    L,cov,det,cut,F,D=self.state()
                    break
            if verbose and rnd%10==0:
                print(f" prune round{rnd} L{L:.0f} cov{cov:.3f} det{det:.3f} cutkm{cut:.1f} F{F:.0f} active{self.active.sum()}",flush=True)
        return L,cov,det,cut,F


DEFAULT = dict(Pc=275, Pc2=40000, Ct=0.745, Pd_low=40, Pd=3000, Pd2=20000,
               Dt=1.30, Pcut=2.0, Pcut2=0.08, cut_free=12.0, Pc_skel=400)

def selection_score(L, cov, det, cut_km):
    cut_share = cut_km / max(L, 1.0)
    return (L + 4000.0 * max(0.0, 0.745 - cov)
            + 900.0 * max(0.0, det - 1.34)
            + 700.0 * max(0.0, cut_share - 0.05))

def solve(people, peaks):
    best = None
    for spacing in (2.0, 2.2):
        nodes, edges = build(people, peaks, spacing=spacing)
        for pc in (225.0, 275.0, 325.0):
            for pc_skel in (300.0, 600.0):
                params = dict(DEFAULT, Pc=pc, Pc_skel=pc_skel)
                opt = Opt(nodes, edges, people, peaks, params)
                opt.skeleton()
                for _ in range(2):
                    opt.add_phase(verbose=False)
                    opt.prune_phase(verbose=False)
                L, cov, det, cut, F, D = opt.state()
                score = selection_score(L, cov, det, cut)
                if best is None or score < best[0]:
                    best = (score, nodes, opt.edges.copy(), opt.active.copy())
    _, nodes, edges, active = best
    sel = [tuple(map(int, e)) for e in edges[active]]
    used = sorted({i for e in sel for i in e} | set(range(len(peaks))))
    remap = {old: new for new, old in enumerate(used)}
    out_nodes = [[float(nodes[i][0]), float(nodes[i][1])] for i in used]
    # peaks must sit exactly at the given peak coordinates
    for i, p in enumerate(peaks):
        out_nodes[remap[i]] = [float(p[0]), float(p[1])]
    out_links = [[remap[a], remap[b]] for a, b in sel]
    return {"nodes": out_nodes, "links": out_links,
            "peaks": [remap[i] for i in range(len(peaks))]}

if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    people = np.array(city["people"], float)
    peaks = np.array(city["peaks"], float)
    net = solve(people, peaks)
    json.dump(net, open(sys.argv[2], "w"))
