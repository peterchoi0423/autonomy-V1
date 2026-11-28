"""Two-scale optimizer on unchanged V2 rollout/model, with observed alternate-gap metadata."""
import time, math
import numpy as np
import planner as P
from mode import ModeSelector

_original_select=ModeSelector.select

def select_with_alternate(self,s_ego,d_ego=0.0):
    m=_original_select(self,s_ego,d_ego)
    if m['name']!='avoid': return m
    ref,c=self.ref,self.c
    _,idx=self.tree.query(self.pts)
    dx,dy=self.pts[:,0]-ref.gx[idx],self.pts[:,1]-ref.gy[idx]
    cy,sy=np.cos(ref.gyaw[idx]),np.sin(ref.gyaw[idx])
    sr=ref.ds_wrap(ref.gs[idx]+dx*cy+dy*sy,s_ego)
    d=-dx*sy+dy*cy
    ahead=(sr > -c['behind_margin']) & (sr < c['detect_range'])
    sr,d=sr[ahead],d[ahead]
    cluster=sr<=sr.min()+c['cluster_len']
    lo,hi=sr[cluster].min(),sr[cluster].max()
    dlo,dhi=d[cluster].min(),d[cluster].max()
    wr,wl=ref.d_bounds(s_ego+.5*(lo+hi))
    gaps={'left':float(wl-dhi),'right':float(dlo-wr)}
    targets={'left':.5*(dhi+float(wl)),'right':.5*(dlo+float(wr))}
    # Original selector's returned mode carries the chosen side; no altered decision.
    chosen=m['info'].split(' ',1)[0]
    assert chosen in gaps and abs(m['d_target']-targets[chosen])<1e-9
    other='right' if chosen=='left' else 'left'
    m=dict(m,alt_gap=gaps[other],alt_target=targets[other],alt_need=self.car_w+2*c.get('pass_clearance',.1))
    return m


def plan(self,x0,u_prev,i0,mode):
    if isinstance(mode,(list,tuple)): raise ValueError('Only static obstacle mode is supported')
    t0=time.perf_counter();tm={}
    self.x0=np.asarray(x0,float);self.u_prev=np.asarray(u_prev,float);self.i0=int(i0)
    self._ckey=self._gkey=None;self.n_rollouts=0
    self.tm=dict(single_rollout_ms=0.,grad_batch_ms=0.,candidates_ms=0.,n_single=0,n_batch=0)
    gr=[dict(mode,name='prev_tight'),dict(mode,name='pp_wide')]
    if mode['name']=='avoid' and mode.get('alt_gap',0)>=mode.get('alt_need',float('inf')):
        gr.append(dict(mode,name='alt_wide',d_target=mode['alt_target']))
    t=time.perf_counter(); noms=[]
    for g in gr:
        u=np.zeros((self.nb,2))
        P.nominal_pp(self.x0,self.p,self.nb,self.nblk,self.nsub,self.h,self.dt,self.refarr,self.i0,self.grid_ds,
            self.ref.length,self.cfgv[0],self.amax,self.dmax,np.asarray(g['zone'],float),float(g['d_target']),u,self.vprof)
        noms.append(u.ravel())
    if self.plan_steps is not None:
        shifted=np.vstack([self.plan_steps[1:],[[self.plan_steps[-1,0],-self.amax]]])
        noms[0]=shifted.reshape(self.nb,self.nblk,2).mean(axis=1).ravel()
    tm['nominal_ms']=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    counts=[150,200,150] if len(gr)==3 else [200,300]
    assert sum(counts)==self.M==500
    bounds=np.cumsum([0]+counts); idx=[np.arange(bounds[k],bounds[k+1]) for k in range(len(counts))]
    eps=self.rng.standard_normal((self.M,self.nb*2))
    eps[idx[0]]*=np.tile([.07,1.5],self.nb)
    for ii in idx[1:]: eps[ii]*=self.sigma
    base=np.empty_like(eps); gid=np.empty(self.M,dtype=int)
    for k,ii in enumerate(idx):
        eps[ii[0]]=0.;base[ii]=noms[k];gid[ii]=k
    Us=np.clip(base+eps,self.lb,self.ub)
    if self.speed_clip:
        P.clip_speed(Us.reshape(self.M,self.nb,2),float(self.x0[3]),float(self.ref.gs[self.i0]),self.ref.length,self.grid_ds,
                     self.vprof,float(self.cfgv[1]),self.nblk*self.dt,-self.amax,self.speed_clip_margin,5)
    tm['sample_ms']=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    P.rollout_batch(self.x0,Us.reshape(self.M,self.nb,2),self.u_prev,self.p,self.N,self.nsub,self.h,self.nblk,
        self.refarr,self.i0,self.edt,*self.eo,self.body,self.cfgv,self.sJ,self.sG,self.sT,self.vprof,self.opt_batch,self.opp)
    self.n_rollouts+=self.M;tm['rollouts_ms']=(time.perf_counter()-t)*1000;tm['rerun_ms']=0.
    t=time.perf_counter();vmax=np.maximum(0.,-self.sG).max(axis=1);feas=vmax<=self.feas_tol
    vsum=np.maximum(0.,-self.sG).sum(axis=1);S=self.sJ+self.c_hit*(~feas)+self.c_viol*vsum
    averages=[];ess=[];group_counts=[]
    for ii in idx:
        group_counts.append(int(feas[ii].sum()))
        if not feas[ii].any(): averages.append(None);ess.append(0.);continue
        w=np.exp(-(S[ii]-S[ii].min())/self.lam);w/=w.sum()
        averages.append(w@Us[ii]);ess.append(float(1./np.sum(w*w)))
    tm['weights_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
    fallback='';chosen=0
    if feas.any():
        results=[]
        for avg in averages:
            if avg is None: results.append(None);continue
            J,g,tr=self.evaluate(avg);results.append((float(J),g.copy(),tr.copy()))
        ok=[k for k,r in enumerate(results) if r is not None and np.maximum(0.,-r[1]).max()<=self.feas_tol]
        if ok:
            chosen=min(ok,key=lambda k:results[k][0]);J,g,tr=results[chosen];sol=averages[chosen];status='mppi'
        else:
            k=int(np.argmin(np.where(feas,self.sJ,np.inf)));chosen=int(gid[k]);sol=Us[k];J=float(self.sJ[k]);g=self.sG[k].copy();tr=self.sT[k].copy();status='best_sample'
        steps=np.repeat(sol.reshape(self.nb,2),self.nblk,axis=0)
    else:
        shift=None
        if getattr(self,'safety_valid',False) and self.plan_steps is not None:
            U=np.vstack([self.plan_steps[1:],[[self.plan_steps[-1,0],-self.amax]]])
            j,gg,tt=self._eval_steps(U)
            if np.maximum(0.,-gg).max()<=self.feas_tol: shift=(j,gg,tt,U)
        if shift:
            J,g,tr,steps=shift;status='VERIFIED_SHIFT';fallback='shift_prev'
        else:
            ab=-self.amax if self.x0[3]>.05 else 0.
            def brake(u,a):
                v=np.asarray(u).reshape(self.nb,2).copy();v[:,1]=a;return np.repeat(v,self.nblk,axis=0)
            cand=[('pp_wide_brake',brake(noms[1],ab))]
            if len(gr)==3: cand.append(('alt_wide_brake',brake(noms[2],ab)))
            for name,delta in [('hold_steer_brake',self.x0[6]),('straight_brake',0.),('left_brake',self.x0[6]+.15),('right_brake',self.x0[6]-.15)]:
                cand.append((name,np.tile([np.clip(delta,-self.dmax,self.dmax),ab],(self.N,1))))
            cand.append(('mild_pp_brake',brake(noms[1],.5*ab)))
            ev=[]
            for name,U in cand:
                j,gg,tt=self._eval_steps(U);cv=np.maximum(0.,-gg[:self.N]);sv=np.maximum(0.,-gg[self.N:])
                ev.append((name,j,gg,tt,U,float(gg[:self.N].min()+self.cfgv[4]),(float(cv.max()),float(cv.sum()),float(sv.max()))))
            ok=[e for e in ev if max(e[6][0],e[6][2])<=self.feas_tol]
            if ok: pick=min(ok,key=lambda e:(-e[5],e[1]));status='VERIFIED_BRAKE'
            else: pick=min(ev,key=lambda e:e[6]);status='INFEASIBLE'
            fallback,J,g,tr,steps=pick[:5]
        sol=steps.reshape(self.nb,self.nblk,2).mean(axis=1).ravel()
    tm['check_ms']=(time.perf_counter()-t)*1000
    self.plan_steps=steps.copy();self.prev=sol.copy();self.prev_group=gr[chosen]['name'];self.safety_valid=status!='INFEASIBLE'
    show=self.rng.choice(self.M,size=min(40,self.M),replace=False)
    return dict(u=steps,J=float(J),viol=float(np.maximum(0.,-g).max()),clear_min=float(g[:self.N].min()+self.cfgv[4]),
        traj=tr,status=status,start=gr[chosen]['name'],group=gr[chosen]['name'] if not fallback else fallback,iters=0,rollouts=self.n_rollouts,
        ms=(time.perf_counter()-t0)*1000,timing=tm,ess=ess[chosen],n_feasible=int(feas.sum()),
        nominal_traj=self.sT[idx[chosen][0]].copy(),sample_trajs=self.sT[show,:,:2].copy(),
        nominal_u=np.asarray(noms[1]).reshape(self.nb,2).copy(),group_stats={gr[k]['name']:{'n':len(idx[k]),'feasible':group_counts[k],'ess':ess[k]} for k in range(len(gr))},fallback_candidate=fallback)

def install():
    ModeSelector.select=select_with_alternate
    P.SamplingPlanner.plan=plan
