"""2026-12-16: how much of a heat decoder's 2014-22 warming is painted by the network and how much is added by the closure (nd_paint2.step), by layer. usage: closure_share.py RUN=JEPA_RUN ..."""
import sys, numpy as np, torch, evaluate as ev, nd_field
ctx=ev.Ctx(); T=[str(t) for t in ctx.times]; t0=T.index('2014-10-20'); L=((0,4,'0-80'),(4,10,'80-700'),(10,14,'700-2000'),(14,19,'2000+')); Y=598*5/365.25
for a in sys.argv[1:]:
    n,j=a.split('='); q=nd_field.load(f'{ev.C}/results/{j}/best.pt+ndfield:{ev.C}/results/{n}','cuda'); m=q[0] if isinstance(q,tuple) else q
    pm=next(o for o in [m]+[getattr(m,k,None) for k in ('paint','model','field','readout','nd','D')]+list(m.modules()) if hasattr(o,'last_share') or type(o).__name__=='PaintModel2'); hc=m.flux_capacity.double() if hasattr(m,'flux_capacity') else pm.jepa.flux_capacity.double()
    s=m.initialize(ctx.A(t0-2)[None],ctx.A(t0-1)[None]); x0=s[1][0,38:57].double()*hc; first=x0.sum((-2,-1)).cpu().numpy(); G=[]; S=[]; H=[]
    with torch.no_grad():
        for k in range(598):
            t=t0+k
            with torch.autocast('cuda',dtype=torch.bfloat16): s=m.advance(s,ctx.Fo(t-2)[None],ctx.Fo(t-1)[None],torch.full((1,),float(ctx.phase[t]),device='cuda'),ctx.Fo(t)[None])
            G.append(float(pm.last_gap)); S.append((pm.last_share/73).double().cpu().numpy()); H.append((s[1][0,38:57].double()*hc).sum((-2,-1)).cpu().numpy())
    G=np.array(G); S=np.array(S); H=np.array(H); tt=np.arange(598)*5/365.25; tr=lambda z: np.polyfit(tt,z,1)[0]; C=np.cumsum(S,0); N=H-first-C
    print(n,'closure per step: mean %.4f, rms %.4f ZJ; summed over 8 yr %.1f ZJ; check %.2e'%(G.mean(),np.sqrt((G**2).mean()),G.sum(),abs(S.sum()-G.sum())))
    for i,e,b in L+((0,19,'all'),): print('  %-9s trend ZJ/yr: total %.2f = network %.2f + added by the rule %.2f'%(b,tr(H[:,i:e].sum(1)),tr(N[:,i:e].sum(1)),tr(C[:,i:e].sum(1))))
