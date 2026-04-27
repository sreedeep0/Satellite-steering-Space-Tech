"""
Run this locally: python debug_submission.py
It prints exactly why each target gets rejected and whether scheduled ends up empty.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from sgp4.api import Satrec, jday
from datetime import datetime

DEG = np.pi / 180.0
RAD = 180.0 / np.pi
WGS84_A  = 6_378_137.0
WGS84_F  = 1.0 / 298.257223563
WGS84_E2 = 1.0 - (1 - WGS84_F) ** 2

OFF_NADIR_MAX = 54.0
WHEEL_MAX_NMS = 0.024
H_BUDGET      = 0.140
DT_ATT        = 0.050
SETTLE_PRE    = 1.5
SETTLE_POST   = 0.15
INTEG         = 0.120
MAX_SLEW_RAD  = 1.5 * DEG

_c = np.cos(45*DEG); _s = np.sin(45*DEG)
RW_AXES = np.array([[ _s,0.,_c],[0., _s,_c],[-_s,0.,_c],[0.,-_s,_c]])
RW_PINV = np.linalg.pinv(RW_AXES.T)

# ── TLEs from problem statement ────────────────────────────────────────────────
CASES = {
    "case1": (
        "1 99991U 26001A   26113.50000000  .00000000  00000-0  00000-0 0  7",
        "2 99991  97.4000 296.7000 0001000  90.0000 230.0000 15.21920000  8",
    ),
    "case2": (
        "1 99992U 26001B   26113.50000000  .00000000  00000-0  00000-0 0  8",
        "2 99992  97.4000 292.9000 0001000  90.0000 230.0000 15.21920000  7",
    ),
    "case3": (
        "1 99993U 26001C   26113.50000000  .00000000  00000-0  00000-0 0  9",
        "2 99993  97.4000 283.9000 0001000  90.0000 230.0000 15.21920000  8",
    ),
}
PASS_START = "2026-04-23T17:24:00Z"
PASS_END   = "2026-04-23T17:36:00Z"
AOI = [(44.55,9.37),(44.55,10.63),(45.45,10.63),(45.45,9.37),(44.55,9.37)]
SC_PARAMS = {
    "inertia_kgm2":[[0.12,0,0],[0,0.12,0],[0,0,0.08]],
    "wheel_Hmax_Nms":0.030,"integration_s":0.120,
    "fov_deg":[2.0,2.0],"off_nadir_max_deg":60.0,
}

def llh_to_ecef(lat_d, lon_d, alt=0.0):
    la,lo=lat_d*DEG,lon_d*DEG
    N=WGS84_A/np.sqrt(1-WGS84_E2*np.sin(la)**2)
    return np.array([(N+alt)*np.cos(la)*np.cos(lo),(N+alt)*np.cos(la)*np.sin(lo),(N*(1-WGS84_E2)+alt)*np.sin(la)])

def parse_utc(s): return datetime.fromisoformat(s.replace("Z","+00:00"))

def to_jd(dt): return jday(dt.year,dt.month,dt.day,dt.hour,dt.minute,dt.second+dt.microsecond*1e-6)

def propagate(sat,t0,times):
    ji,jf=to_jd(t0); rs,vs=[],[]
    for t in times:
        e,r,v=sat.sgp4(ji,jf+t/86400.0)
        if e: rs.append(np.full(3,np.nan)); vs.append(np.full(3,np.nan))
        else: rs.append(np.array(r)*1e3); vs.append(np.array(v)*1e3)
    return np.array(rs),np.array(vs)

def interp_rv(r_all,v_all,times,t):
    i=int(np.clip(np.searchsorted(times,t,'right')-1,0,len(times)-2))
    f=np.clip((t-times[i])/(times[i+1]-times[i]+1e-12),0,1)
    return r_all[i]*(1-f)+r_all[i+1]*f, v_all[i]*(1-f)+v_all[i+1]*f

def _q(R):
    q=Rotation.from_matrix(R).as_quat(); return q/np.linalg.norm(q)

def nadir_q(r,v):
    zb=-r/np.linalg.norm(r); vh=v/np.linalg.norm(v)
    xb=vh-np.dot(vh,zb)*zb; xb/=np.linalg.norm(xb)
    return _q(np.column_stack([xb,np.cross(zb,xb),zb]))

def stare_q(r,tgt,v):
    zb=tgt-r; zb/=np.linalg.norm(zb); vh=v/np.linalg.norm(v)
    xb=vh-np.dot(vh,zb)*zb; n=np.linalg.norm(xb)
    if n<1e-6:
        p=np.array([1,0,0]) if abs(zb[0])<0.9 else np.array([0,1,0])
        xb=p-np.dot(p,zb)*zb; xb/=np.linalg.norm(xb)
    else: xb/=n
    return _q(np.column_stack([xb,np.cross(zb,xb),zb]))

def off_nadir(r,tgt):
    nd=-r/np.linalg.norm(r); pd=tgt-r; pd/=np.linalg.norm(pd)
    return float(np.arccos(np.clip(np.dot(nd,pd),-1,1))*RAD)

def q_angle(q1,q2):
    return float((Rotation.from_quat(q2)*Rotation.from_quat(q1).inv()).magnitude()*RAD)

def slew_axis(q1,q2):
    rv=(Rotation.from_quat(q2)*Rotation.from_quat(q1).inv()).as_rotvec()
    n=np.linalg.norm(rv); return rv/n if n>1e-9 else np.array([0.,0.,1.])

def peak_dH(ang_deg,t_slew,I,axis):
    if t_slew<1e-9 or ang_deg<1e-6: return 0.0
    return float(np.dot(axis,I@axis))*ang_deg*DEG/(t_slew/2)

def max_wheel(H_vec): return float(np.max(np.abs(RW_PINV@H_vec)))

def min_slew_time(ang_deg,axis,I,H_rem):
    if ang_deg<0.01: return 0.3
    Ie=float(np.dot(axis,I@axis))
    pr=float(np.max(np.abs(RW_PINV@axis))); pr=pr if pr>1e-12 else 1.0
    w=min(WHEEL_MAX_NMS/(pr*Ie), H_rem/Ie if H_rem>1e-9 else 1e-9, MAX_SLEW_RAD)
    return max(2*ang_deg*DEG/w,0.3) if w>1e-9 else 9999.0

def aoi_grid(poly,fov_deg,mean_oa=0.0):
    lats=[p[0] for p in poly]; lons=[p[1] for p in poly]
    la0,la1=min(lats),max(lats); lo0,lo1=min(lons),max(lons)
    co=max(np.cos(mean_oa*DEG),0.25); alt=500.0
    fkx=max(2*np.tan(fov_deg[0]/2*DEG)*alt*co,2.0)
    fky=max(2*np.tan(fov_deg[1]/2*DEG)*alt*co,2.0)
    dlat=0.80*fky/111.0; dlon=0.80*fkx/max(111.0*np.cos(((la0+la1)/2)*DEG),0.1)
    pts=[]; la=la0+dlat/2
    while la<=la1+dlat*0.1:
        lo=lo0+dlon/2
        while lo<=lo1+dlon*0.1:
            if la0<=la<=la1 and lo0<=lo<=lo1: pts.append((la,lo))
            lo+=dlon
        la+=dlat
    return pts

# ── Main diagnostic ────────────────────────────────────────────────────────────
for case_id, (tle1, tle2) in CASES.items():
    print(f"\n{'='*60}")
    print(f"CASE: {case_id}")
    print(f"{'='*60}")

    t0=parse_utc(PASS_START); t1=parse_utc(PASS_END)
    T_pass=(t1-t0).total_seconds()
    I_body=np.array(SC_PARAMS["inertia_kgm2"])
    ON_TGT=min(OFF_NADIR_MAX, 60.0-6.0)
    WH_LIM=min(WHEEL_MAX_NMS, 0.030-0.006)

    sat=Satrec.twoline2rv(tle1,tle2)
    times=np.arange(0.0,T_pass+1.01,1.0)
    r_all,v_all=propagate(sat,t0,times)
    valid=~np.any(np.isnan(r_all),axis=1)
    print(f"  Valid orbit samples: {valid.sum()} / {len(times)}")

    fvi=int(np.argmax(valid)) if valid.any() else 0
    q0=nadir_q(r_all[fvi],v_all[fvi])

    aoi_c=llh_to_ecef(np.mean([p[0] for p in AOI]),np.mean([p[1] for p in AOI]))
    oas_c=np.array([off_nadir(r_all[i],aoi_c) if valid[i] else 999. for i in range(len(times))])
    min_oa=float(np.min(oas_c[valid])) if valid.any() else 0.0
    print(f"  AOI centre min off-nadir: {min_oa:.2f}°  (ON_TGT limit: {ON_TGT:.1f}°)")

    grid=aoi_grid(AOI,SC_PARAMS["fov_deg"],min_oa)
    print(f"  Grid cells: {len(grid)}")

    targets=[]
    n_too_far=0
    for (lat,lon) in grid:
        pt=llh_to_ecef(lat,lon)
        oas=np.array([off_nadir(r_all[i],pt) if valid[i] else 999. for i in range(len(times))])
        bi=int(np.argmin(oas)); boa=float(oas[bi])
        if boa>ON_TGT: n_too_far+=1; continue
        targets.append({'t_best':float(times[bi]),'lat':lat,'lon':lon,'ecef':pt,
                        'q':stare_q(r_all[bi],pt,v_all[bi]),'off_nadir':boa})
    print(f"  Reachable targets: {len(targets)}  (skipped {n_too_far} too far)")

    if not targets:
        print("  !! NO TARGETS — nadir fallback triggered"); continue

    targets.sort(key=lambda x:x['t_best'])

    # Schedule loop with verbose rejection reasons
    H_used=0.0; t_cursor=2.0; prev_q=q0.copy()
    n_infeasible=n_wheel=n_budget=n_time=n_nadir2=n_ok=0

    for tgt in targets:
        ang=q_angle(prev_q,tgt['q']); axis=slew_axis(prev_q,tgt['q'])
        H_rem=H_BUDGET-H_used
        if H_rem<=1e-6: print("  !! Budget exhausted"); break

        ts=min_slew_time(ang,axis,I_body,H_rem)
        if ts>9000: n_infeasible+=1; continue

        dH=peak_dH(ang,ts,I_body,axis)
        if max_wheel(dH*axis)>WH_LIM: n_wheel+=1; continue
        if H_used+dH>H_BUDGET*0.95: n_budget+=1; continue

        sl_s=t_cursor; sl_e=sl_s+max(ts,0.1); sh_s=sl_e+SETTLE_PRE; sh_e=sh_s+INTEG
        if sh_e>T_pass-0.5:
            anc=max(t_cursor,tgt['t_best']-SETTLE_PRE-max(ts,0.1)-0.5)
            sl_s=anc; sl_e=sl_s+max(ts,0.1); sh_s=sl_e+SETTLE_PRE; sh_e=sh_s+INTEG
            if sh_e>T_pass-0.5 or sl_s<t_cursor: n_time+=1; continue

        t_mid=sh_s+INTEG/2; r_m,v_m=interp_rv(r_all,v_all,times,t_mid)
        if np.any(np.isnan(r_m)): continue
        q_ex=stare_q(r_m,tgt['ecef'],v_m)
        if off_nadir(r_m,tgt['ecef'])>ON_TGT: n_nadir2+=1; continue

        # ACCEPTED
        n_ok+=1; H_used+=dH; prev_q=q_ex.copy(); t_cursor=sh_e+SETTLE_POST
        print(f"    [OK] lat={tgt['lat']:.2f} lon={tgt['lon']:.2f}  "
              f"t_shut={sh_s:.1f}s  ang={ang:.1f}°  ts={ts:.1f}s  dH={dH*1000:.2f}mNms")

    print(f"\n  SUMMARY: {n_ok} scheduled | "
          f"infeasible={n_infeasible} wheel={n_wheel} budget={n_budget} "
          f"time={n_time} nadir2={n_nadir2}")
    print(f"  H_used = {H_used*1000:.2f} mNms / {H_BUDGET*1000:.0f} mNms budget")
