"""Match with OM4 of the 2014-22 heat-gain map, by layer (area-weighted correlation, spatial error in W/m2). usage: warm_map_match.py RUN ..."""
import sys, numpy as np; n=sys.argv[1:]; sys.argv=sys.argv[:1]
import paper_metrics as P; s=P.s; R=s.runs_default(); t=np.arange(P.NT)*5/365.25; t=t-t.mean(); B=(('0-700',0,10),('700-2000',10,14),('2000+',14,19)); O=None
for k in ['OM4']+n:
    m=[]
    for b,i,j in B:
        h=0
        for l in range(i,j): h=h+s.field(*R[k],38+l)*(s.mask[38+l]*P.dz[l])
        m.append(np.tensordot(t,h.astype('f8'),(0,0))/(t@t)*1025*3850/(365.25*86400))
    if O is None: O=m; W=[P.area*(s.mask[38+i]>0) for _,i,_ in B]; continue
    r=[]
    for z,o,w in zip(m,O,W):
        w=w/w.sum(); a=z-(z*w).sum(); c=o-(o*w).sum(); r.append((round(float((a*c*w).sum()/np.sqrt((a*a*w).sum()*(c*c*w).sum())),3), round(float(np.sqrt(((z-o)**2*w).sum())),2)))
    print(k,dict(zip([b for b,_,_ in B],r)),flush=True)
