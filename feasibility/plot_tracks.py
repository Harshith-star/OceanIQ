"""Plot five real tracks with the three arrival definitions. Run arrivals.py first."""
import pickle,random,numpy as np
from pathlib import Path
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
DATA=(Path.home() / "OceanIQ_raw/feasibility").as_posix()
E,tr,start,end=pickle.load(open(DATA+"/ev.pkl","rb"));H=3600
BOX={"LA/LB":[(-118.30,33.59),(-118.0,33.59),(-118.0,33.80),(-118.30,33.80)],
"Houston":[(-94.85,28.95),(-94.35,28.95),(-94.35,29.80),(-95.32,29.80),(-95.32,29.30),(-94.85,29.30)],
"New York":[(-74.28,40.36),(-73.55,40.36),(-73.55,40.60),(-73.90,40.60),(-73.90,40.95),(-74.28,40.95)]}
E=E[(E.length>=100)&E.entry.notna()&E.berth.notna()]
random.seed(1); pick=[]
for p,anch,n in (("LA/LB",False,1),("LA/LB",True,1),("Houston",False,1),("Houston",True,1),("New York",True,1)):
    g=E[(E.port==p)&(E.anchor.notna()==anch)]; pick+=[g.iloc[i] for i in random.sample(range(len(g)),n)]
C={"entry":("#257de0","(a) enters port area","o"),"anchor":("#d95926","(b) stops at anchor","s"),"berth":("#1baf7a","(c) stops at berth","^")}
f,ax=plt.subplots(5,2,figsize=(13,23),gridspec_kw=dict(width_ratios=[1,1.35]))
for r,e in enumerate(pick):
    t,y,x,s,st,nm=tr[(e.port,e.mmsi,e.t_in)];t=np.array(t);y=np.array(y);x=np.array(x);s=np.array(s,float);s[s<0]=np.nan
    b=np.array(BOX[e.port]+BOX[e.port][:1]);m,v=ax[r]
    w=(t>=e.entry-8*H)&(t<=e.berth+3*H)
    m.plot(x[w],y[w],color="#666666",lw=1);m.plot(b[:,0],b[:,1],color="#191919",lw=1,ls="--")
    mx,my=.25*np.ptp(b[:,0]),.25*np.ptp(b[:,1]);m.set_xlim(b[:,0].min()-mx,b[:,0].max()+mx);m.set_ylim(b[:,1].min()-my,b[:,1].max()+my);m.set_aspect(1/np.cos(np.radians(y.mean())))
    v.plot((t[w]-e.entry)/H,s[w],color="#666666",lw=1);top=np.nanmax(s[w])
    for k,(c,l,mk) in C.items():
        if e[k]==e[k] and e[k] is not None:
            i=int(np.searchsorted(t,e[k]));m.plot(x[i],y[i],mk,color=c,ms=10,mec="white",mew=2,label=l,zorder=5)
            v.axvline((e[k]-e.entry)/H,color=c,lw=2,label=f"{l}: {(e[k]-e.entry)/H:+.1f} h")
    m.set_title(f"{e.port}: {nm} (MMSI {e.mmsi})",loc="left",fontsize=10,color="#191919");m.set_xlabel("longitude");m.set_ylabel("latitude")
    v.set_xlabel("hours from entering port area");v.set_ylabel("speed (knots)");v.set_ylim(0,top*1.05);v.legend(fontsize=8,frameon=False,loc="lower left",bbox_to_anchor=(0,1),ncols=3)
    for a in (m,v):
        a.grid(color="#e7e7e7",lw=.6);a.set_axisbelow(True);a.tick_params(colors="#666666",labelsize=8);[a.spines[k].set_visible(False) for k in("top","right")]
    print(e.port,nm,e.mmsi,"anchor h",None if e.anchor!=e.anchor else round((e.anchor-e.entry)/H,1),"berth h",round((e.berth-e.entry)/H,1),"berth status",e.berth_status)
f.suptitle("Three arrival definitions on five real tracks, 10-12 June 2025 (dashed line = port area)",fontsize=12,y=.995);f.tight_layout();f.savefig(Path(__file__).parents[1]/"arrival_tracks.png",dpi=70)
