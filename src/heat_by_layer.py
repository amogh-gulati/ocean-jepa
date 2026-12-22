"""2014-22 heat trend by depth layer, ZJ/yr, same volume weights for every run. usage: heat_by_layer.py RUN ..."""
import sys, numpy as np; n=sys.argv[1:]; sys.argv=sys.argv[:1]
import paper_metrics as P; s=P.s; R=s.runs_default(); t=np.arange(P.NT)*5/365.25; B=(('0-80',0,5),('80-700',5,10),('700-2000',10,14),('2000+',14,19)); c=1025*3850*1e-21*5.101e14/P.area.sum()
for k in n:
    h=np.stack([(s.field(*R[k],38+l)*(s.mask[38+l]*P.dz[l]*P.area)).sum((1,2),dtype='f8') for l in range(19)]); g=np.array([np.polyfit(t,x,1)[0] for x in h])*c
    print(k,{b:round(float(g[i:j].sum()),2) for b,i,j in B},'total',round(float(g.sum()),2),flush=True)
