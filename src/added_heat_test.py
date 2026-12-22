"""2026-12-16: where does added heat go? Two 8-yr runs (same start, 2014-10-20..) of a base JEPA, the second with +1 W/m2 of surface heat flux on every ocean cell.
Difference of decoded heat by layer (ZJ) against the heat put in. usage: added_heat_test.py RUN [RUN ...]"""
import sys, json, numpy as np, torch, evaluate as ev
ctx=ev.Ctx(); T=[str(t) for t in ctx.times]; t0=T.index('2014-10-20'); L=((0,10,'0-700'),(10,14,'700-2000'),(14,19,'2000+')); out={}
for n in sys.argv[1:]:
    from train_flowdec import load_jepa
    m,_,_,_=load_jepa(f'{ev.C}/results/{n}/best.pt','cuda'); hc=m.flux_capacity.double(); A=m.flux_area; per=float(A.sum())*5*86400*1e-21
    bump=torch.zeros(2,3,180,360,device='cuda'); bump[1,2]=(1./m.flux_hfds_std)*(A>0); rep=lambda x:x[None].expand(2,*x.shape).contiguous()
    s=m.initialize(rep(ctx.A(t0-2)),rep(ctx.A(t0-1))); r=[]; acc=0
    with torch.no_grad():
        for k in range(598):
            t=t0+k
            with torch.autocast('cuda',dtype=torch.bfloat16): s=m.advance(s,rep(ctx.Fo(t-2))+bump,rep(ctx.Fo(t-1))+bump,torch.full((2,),float(ctx.phase[t]),device='cuda'),rep(ctx.Fo(t))+bump)
            d=(s[1][1,38:57].double()-s[1][0,38:57].double())*hc; r.append([float(d[a:b].sum()) for a,b,_ in L]+[per*(k+1)])
            if k>=598-73: acc=acc+d/73
    r=np.array(r); print('\n',n,'heat put in by year 8: %.1f ZJ'%r[-1,3])
    for y in (1,2,4,8): i=slice(max(0,int(y*73)-73),min(598,y*73)); q=r[i].mean(0); print(f' year {y}: kept {100*q[:3].sum()/q[3]:.0f}% of added heat | share of added heat in', {L[j][2]: f'{100*q[j]/q[3]:.0f}%' for j in range(3)})
    np.savez(ev.C/f'results/added_heat_{n}.npz',series=r,last_year=acc.cpu().numpy())
