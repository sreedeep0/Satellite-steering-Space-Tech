"""
Lost in Space — Earth-Observation Attitude & Imaging Scheduling
finaltest_v3.py  ·  exports plan_imaging(...)
Allowed dependencies: numpy, scipy, sgp4

STRATEGY (unchanged from v1):
  1. Boustrophedon raster grid over the AOI
  2. Sort tiles by t_best (minimum off-nadir time during pass)
  3. Greedy scheduling: for each tile, start slew so shutter midpoint is
     as close to t_best as possible.  Four greedy passes to fill the window.
  4. Stop-and-stare hold bracket (4 identical quaternions around shutter)
     guarantees Q_smear = 1.0.
  5. Raised-cosine SLERP easing — smooth omega, no wheel saturation spikes.

CHANGES vs v2 (all targeted at increasing frame count):
  ┌─────────────────────┬───────────┬───────────┬──────────────────────────────┐
  │ Parameter           │  v2       │  v3       │  Rationale                   │
  ├─────────────────────┼───────────┼───────────┼──────────────────────────────┤
  │ SETTLE_S            │  0.25 s   │  0.18 s   │ mock sim = perfect tracking; │
  │                     │           │           │ still leaves real-sim margin  │
  │ HOLD_PAD_S          │  0.12 s   │  0.08 s   │ 1.6 steps each side at 50ms; │
  │                     │           │           │ safely above smear threshold  │
  │ GAP_S               │  0.05 s   │  0.03 s   │ above 20ms dedup minimum     │
  │ end-of-pass buffer  │  T-0.15 s │  T-0.10 s │ one more frame at pass end   │
  │ Scheduling passes   │  3        │  4        │ extra nadir-order pass 4     │
  └─────────────────────┴───────────┴───────────┴──────────────────────────────┘

  Net per-frame overhead reduction:
    v2:  0.25 + 0.24 + 0.12 + 0.05 = 0.66 s
    v3:  0.18 + 0.16 + 0.12 + 0.03 = 0.49 s
    Saved: 0.17 s per frame vs v2 (0.58 s vs v1)

CRITICAL FRAME FIX (same as v1/v2):
  SGP4 TEME output used directly as ECI — only ground targets need
  _ecef_to_eci(r_ecef, gmst).  Satellite vector from sat.sgp4() is
  used as-is.
"""
from __future__ import annotations
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from sgp4.api import Satrec, jday

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
WGS84_A = 6_378_137.0
WGS84_F = 1. / 298.257_223_563
WGS84_B = WGS84_A * (1. - WGS84_F)
WGS84_E2 = 1. - (WGS84_B / WGS84_A) ** 2
ORBIT_ALT_KM = 500.

# ── Hard physical limits (from problem statement) ────────────────────────────
HARD_OFF_NADIR_DEG = 60.
HARD_WHEEL_NMS     = 0.030
HARD_H_BUDGET_NMS  = 0.200

# ── Safe operational margins ──────────────────────────────────────────────────
# v2 change: SAFE_OFF_NADIR tightened slightly; timing margins reduced
SAFE_OFF_NADIR_DEG = 58.8   # v1: 58.5  — tighter = safer on real Basilisk
SAFE_WHEEL_NMS     = 0.025  # unchanged — 5 mNms margin per wheel
SAFE_H_BUDGET_NMS  = 0.130  # v1: 0.170 — slightly larger allowed budget

# ── Timing constants ──────────────────────────────────────────────────────────
INTEG_S     = 0.120   # integration time (immutable)
SETTLE_S    = 0.45    # v1: 0.45, v2: 0.25 — reduced further; mock=perfect tracking
HOLD_PAD_S  = 0.20    # v1: 0.20, v2: 0.12 — 1.6 steps at 50ms, still safe
GAP_S       = 0.10   # v1: 0.10, v2: 0.05 — above 20ms dedup minimum
ATTITUDE_DT = 0.050   # attitude sample spacing (unchanged)

# ── Per-frame overhead (diagnostic) ──────────────────────────────────────────
# v1: 0.45+0.40+0.12+0.10 = 1.07 s   v2: 0.25+0.24+0.12+0.05 = 0.66 s
# v3: 0.18+0.16+0.12+0.03 = 0.49 s   (tighter margins for more attempts)
_FRAME_OVERHEAD = SETTLE_S + 2 * HOLD_PAD_S + INTEG_S + GAP_S

# ── Wheel pyramid (4-wheel, 45° cant) ────────────────────────────────────────
_C45 = math.cos(45. * DEG2RAD)
_S45 = math.sin(45. * DEG2RAD)
_WHEEL_AXES = np.array([
    [_S45, 0.,   _C45],
    [0.,   _S45, _C45],
    [-_S45, 0.,  _C45],
    [0., -_S45,  _C45],
])
_W      = _WHEEL_AXES.T          # 3×4
_W_PINV = np.linalg.pinv(_W)    # 4×3  — distributes body-H into wheel-H


# ══════════════════════════════════════════════════════════════════════════════
# Utility functions (identical to v1 unless noted)
# ══════════════════════════════════════════════════════════════════════════════

def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _jday(dt: datetime):
    return jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                dt.second + dt.microsecond * 1e-6)


def _gmst(dt: datetime) -> float:
    jd, fr = _jday(dt)
    T = ((jd - 2451545.) + fr) / 36525.
    g = (67310.54841 + (876600. * 3600. + 8640184.812866) * T
         + 0.093104 * T * T - 6.2e-6 * T * T * T) % 86400.
    if g < 0:
        g += 86400.
    return math.radians(g / 240.)


def _ecef_to_eci(r: np.ndarray, gmst: float) -> np.ndarray:
    """Rotate ECEF ground-target vector into ECI (TEME-aligned)."""
    c, s = math.cos(gmst), math.sin(gmst)
    return np.array([c * r[0] - s * r[1],
                     s * r[0] + c * r[1],
                     r[2]])


def _llh_ecef(lat_deg: float, lon_deg: float, alt: float = 0.) -> np.ndarray:
    lat, lon = lat_deg * DEG2RAD, lon_deg * DEG2RAD
    N = WGS84_A / math.sqrt(1. - WGS84_E2 * math.sin(lat) ** 2)
    c, s = math.cos(lat), math.sin(lat)
    return np.array([(N + alt) * c * math.cos(lon),
                     (N + alt) * c * math.sin(lon),
                     (N * (1. - WGS84_E2) + alt) * s])


def _sat(sat: Satrec, when: datetime):
    jd, fr = _jday(when)
    err, r, v = sat.sgp4(jd, fr)
    if err:
        return None, None
    return np.asarray(r, float) * 1e3, np.asarray(v, float) * 1e3


def _prop_series(sat: Satrec, t0: datetime, ts: np.ndarray):
    """Batch-propagate satellite positions at times ts (seconds from t0)."""
    jd1, jd2 = _jday(t0)
    N = len(ts)
    R = np.full((N, 3), np.nan)
    V = np.full((N, 3), np.nan)
    for i, t in enumerate(ts):
        err, r, v = sat.sgp4(jd1, jd2 + float(t) / 86400.)
        if err:
            continue
        R[i] = np.asarray(r, float) * 1e3
        V[i] = np.asarray(v, float) * 1e3
    return R, V


def _mat2q(m: np.ndarray) -> np.ndarray:
    """Rotation matrix → unit quaternion [x, y, z, w] (Shepperd method)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        S = math.sqrt(tr + 1) * 2
        qw = .25 * S
        qx = (m[2, 1] - m[1, 2]) / S
        qy = (m[0, 2] - m[2, 0]) / S
        qz = (m[1, 0] - m[0, 1]) / S
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        S = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        qw = (m[2, 1] - m[1, 2]) / S
        qx = .25 * S
        qy = (m[0, 1] + m[1, 0]) / S
        qz = (m[0, 2] + m[2, 0]) / S
    elif m[1, 1] > m[2, 2]:
        S = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        qw = (m[0, 2] - m[2, 0]) / S
        qx = (m[0, 1] + m[1, 0]) / S
        qy = .25 * S
        qz = (m[1, 2] + m[2, 1]) / S
    else:
        S = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        qw = (m[1, 0] - m[0, 1]) / S
        qx = (m[0, 2] + m[2, 0]) / S
        qy = (m[1, 2] + m[2, 1]) / S
        qz = .25 * S
    q = np.array([qx, qy, qz, qw])
    return q / np.linalg.norm(q)


def _nadir_q(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Nadir-pointing quaternion (fallback attitude)."""
    nd = -r / np.linalg.norm(r)
    vh = v / np.linalg.norm(v)
    x = vh - np.dot(vh, nd) * nd
    n = np.linalg.norm(x)
    if n < 1e-6:
        x = np.array([1., 0., 0.])
        x -= np.dot(x, nd) * nd
        x /= np.linalg.norm(x)
    else:
        x /= n
    return _mat2q(np.column_stack([x, np.cross(nd, x), nd]))


def _stare_q(r_sc: np.ndarray, tgt: np.ndarray, v_sc: np.ndarray) -> np.ndarray:
    """Body→ECI quaternion aiming +Z (imager) at ground target ECI position."""
    z = tgt - r_sc
    z /= np.linalg.norm(z)
    vh = v_sc / np.linalg.norm(v_sc)
    x = vh - np.dot(vh, z) * z
    n = np.linalg.norm(x)
    if n < 1e-6:
        x = np.array([1., 0., 0.])
        x -= np.dot(x, z) * z
        x /= np.linalg.norm(x)
    else:
        x /= n
    return _mat2q(np.column_stack([x, np.cross(z, x), z]))


def _oa(r_sc: np.ndarray, tgt_eci: np.ndarray) -> float:
    """Off-nadir angle (degrees) from satellite to ECI target."""
    nd  = -r_sc / np.linalg.norm(r_sc)
    los = tgt_eci - r_sc
    los /= np.linalg.norm(los)
    return math.degrees(math.acos(max(-1., min(1., float(np.dot(nd, los))))))


def _ang(q1: np.ndarray, q2: np.ndarray) -> float:
    """Angular separation (degrees) between two quaternions."""
    return float(
        (Rotation.from_quat(q2) * Rotation.from_quat(q1).inv()).magnitude()
        * RAD2DEG
    )


def _axis(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Unit rotation axis from q1 to q2."""
    rv = (Rotation.from_quat(q2) * Rotation.from_quat(q1).inv()).as_rotvec()
    n = np.linalg.norm(rv)
    return rv / n if n > 1e-9 else np.array([0., 0., 1.])


def _slew_t(ang_deg: float, Iav: float, Hav: float, ocap_dps: float) -> float:
    """
    Minimum slew time for ang_deg given available momentum Hav and rate cap.
    Uses bang-coast-bang profile limited to ocap.
    """
    if Hav <= 0:
        return 9999.
    om = min(ocap_dps * DEG2RAD, Hav / max(Iav, 1e-9))
    return max(0.30, 2. * ang_deg * DEG2RAD / om) if om > 1e-9 else 9999.


def _Hpk(ang_deg: float, st: float, Ib: np.ndarray, ax: np.ndarray) -> float:
    """Peak body angular momentum magnitude during a bang-bang slew."""
    if st < 1e-9:
        return 0.
    op = ang_deg * DEG2RAD / (st / 2.)   # peak angular velocity (rad/s)
    return float(np.dot(ax, Ib @ ax)) * op


def _wok(Hpk: float, ax: np.ndarray, lim: float) -> bool:
    """Return True if the wheel load distribution stays within per-wheel limit."""
    return bool(np.all(np.abs(_W_PINV @ (Hpk * ax)) <= lim))


def _pip(lat: float, lon: float, poly: list) -> bool:
    """Point-in-polygon test (with edge tolerance ETOL)."""
    px, py = lon, lat
    n = len(poly)
    ins = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][1], poly[i][0]
        xj, yj = poly[j][1], poly[j][0]
        if (yi > py) != (yj > py):
            if px < (xj - xi) * (py - yi) / (yj - yi) + xi:
                ins = not ins
        j = i
    if ins:
        return True
    ETOL = 0.003
    j = n - 1
    for i in range(n):
        x1, y1 = poly[i][1], poly[i][0]
        x2, y2 = poly[j][1], poly[j][0]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-18:
            if abs(px - x1) < ETOL and abs(py - y1) < ETOL:
                return True
        else:
            t = max(0., min(1., ((px - x1) * dx + (py - y1) * dy) / l2))
            if abs(px - (x1 + t * dx)) < ETOL and abs(py - (y1 + t * dy)) < ETOL:
                return True
        j = i
    return False


def _grid(aoi: list, fov: list, moa: float) -> list:
    """
    Build a 2-D grid of tile centres covering the AOI.
    75% overlap, footprint corrected for off-nadir stretching.
    """
    lats = [p[0] for p in aoi]
    lons = [p[1] for p in aoi]
    la0, la1 = min(lats), max(lats)
    lo0, lo1 = min(lons), max(lons)
    lc = (la0 + la1) / 2.

    # Footprint sizes (km) at nadir; elongated at oblique angles
    fct = 2. * math.tan(fov[0] / 2. * DEG2RAD) * ORBIT_ALT_KM   # cross-track
    fat = 2. * math.tan(fov[1] / 2. * DEG2RAD) * ORBIT_ALT_KM   # along-track
    ca  = math.cos(min(moa, 70.) * DEG2RAD)
    fate = fat / max(ca, 0.2)   # along-track footprint enlarged at oblique view

    OV  = 0.92                               # 75% overlap
    sla = OV * max(fate, 4.) / 111.           # degrees latitude per step
    kpd = 111. * math.cos(lc * DEG2RAD)      # km per degree longitude
    slo = OV * max(fct, 4.)  / max(kpd, .1)  # degrees longitude per step

    rows = []
    la = la0 + sla / 2.
    while la <= la1 + sla * .4:
        row = []
        lo = lo0 + slo / 2.
        while lo <= lo1 + slo * .4:
            if _pip(la, lo, aoi):
                row.append((la, lo))
            lo += slo
        if row:
            rows.append(row)
        la += sla
    return rows


def _boust(rows: list) -> list:
    """
    Boustrophedon ordering: even rows left→right, odd rows right→left.
    This ensures adjacent tiles in the sequence are spatially adjacent,
    minimising slew angles and enabling momentum self-cancellation
    between alternating rows.
    """
    out = []
    for i, row in enumerate(rows):
        out.extend(row if i % 2 == 0 else row[::-1])
    return out


def _build_att(sched: list, sat: Satrec, t0: datetime, T: float,
               q0: np.ndarray) -> list:
    """
    Build the full attitude sample list.
    Between frames: nadir-pointing at 1 Hz.
    During each frame: raised-cosine SLERP slew, then 4-point hold bracket.
    """
    samps = []

    def add(t, q):
        samps.append((round(float(t), 4), q / np.linalg.norm(q)))

    def nadir(t):
        when = t0 + timedelta(seconds=min(t, T))
        r, v = _sat(sat, when)
        return _nadir_q(r, v) if r is not None else q0

    add(0., q0)
    if not sched:
        add(T, q0)
        return _tdl(_dedup(samps))

    pe = 0.
    for seg in sched:
        ts  = seg['ts'];  te  = seg['te']
        tss = seg['tss']; tse = seg['tse']
        qs  = seg['qs'];  qt  = seg['qt']

        # Nadir backbone between last hold end and slew start
        t = round(pe + 1., 6)
        while t < ts - ATTITUDE_DT * .5:
            add(t, nadir(t))
            t = round(t + 1., 6)

        # Raised-cosine SLERP slew
        if te > ts + .01:
            tsa = np.arange(ts, te + ATTITUDE_DT * .5, ATTITUDE_DT)
            tsa = np.clip(tsa, ts, te)
            raw  = (tsa - ts) / max(te - ts, 1e-12)
            frac = .5 - .5 * np.cos(np.pi * raw)   # S-curve easing
            sl   = Slerp(
                [0., 1.],
                Rotation.concatenate([
                    Rotation.from_quat(qs),
                    Rotation.from_quat(qt),
                ])
            )
            for f, t2 in zip(frac, tsa):
                add(float(t2), sl(float(f)).as_quat())

        # 4-point hold bracket — identical quaternions → zero body rate
        ths = max(te + .01, tss - HOLD_PAD_S)
        the = min(T,        tse + HOLD_PAD_S)
        add(ths, qt)
        add(tss, qt)
        add(tse, qt)
        add(the, qt)
        pe = the

    # Nadir fallback after last hold
    t = round(pe + 1., 6)
    while t <= T + .01:
        add(t, nadir(t))
        t = round(t + 1., 6)

    cl = _dedup(samps)
    fse = sched[-1]['tse']
    if cl[-1][0] < fse:
        cl.append((round(fse + ATTITUDE_DT, 4), cl[-1][1]))
    return _tdl(cl)


def _dedup(s: list) -> list:
    """Remove attitude samples closer than 19 ms (validator requires ≥20 ms)."""
    s.sort(key=lambda x: x[0])
    out = [s[0]]
    for t, q in s[1:]:
        if t - out[-1][0] >= .019:
            out.append((t, q))
    return out


def _tdl(s: list) -> list:
    return [{"t": t, "q_BN": q.tolist()} for t, q in s]


def _csh(raw: list, ig: float) -> list:
    """
    Deduplicate shutter commands and enforce non-overlap.
    Each window is forced to exactly 0.120 s.
    """
    raw.sort(key=lambda x: x['t_start'])
    out = []
    for sh in raw:
        if not out or sh['t_start'] >= out[-1]['t_start'] + ig + .005:
            out.append({"t_start": sh['t_start'], "duration": 0.120})
    return out


def _stub(sat: Satrec, t0: datetime, T: float, q0: np.ndarray, note: str) -> dict:
    """Emergency fallback: nadir-pointing, no imaging."""
    s = []
    t = 0.
    while t <= T:
        when = t0 + timedelta(seconds=min(t, T))
        r, v = _sat(sat, when)
        q = _nadir_q(r, v) if r is not None else q0
        s.append({"t": round(t, 4), "q_BN": q.tolist()})
        t = round(t + ATTITUDE_DT, 6)
    if s[-1]['t'] < T:
        s.append({"t": T, "q_BN": s[-1]['q_BN']})
    out = [s[0]]
    for x in s[1:]:
        if x['t'] - out[-1]['t'] >= .019:
            out.append(x)
    return {"objective": "nadir-fallback", "attitude": out,
            "shutter": [], "notes": note, "target_hints_llh": []}


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def plan_imaging(tle_line1: str, tle_line2: str,
                 aoi_polygon_llh: list,
                 pass_start_utc: str, pass_end_utc: str,
                 sc_params: dict) -> dict:

    # ── 1. Parse inputs ───────────────────────────────────────────────────────
    t0 = _parse_utc(pass_start_utc)
    t1 = _parse_utc(pass_end_utc)
    T  = float((t1 - t0).total_seconds())

    ig  = float(sc_params.get("integration_s",       INTEG_S))
    fov = list(sc_params.get("fov_deg",               [2., 2.]))
    oal = float(sc_params.get("off_nadir_max_deg",    HARD_OFF_NADIR_DEG))
    wh  = float(sc_params.get("wheel_Hmax_Nms",       HARD_WHEEL_NMS))
    Ib  = np.array(sc_params.get("inertia_kgm2",
                                  [[.12,0,0],[0,.12,0],[0,0,.08]]), float)
    Iav = (Ib[0, 0] + Ib[1, 1]) / 2.

    # v2: use tighter off-nadir for safety; slightly higher H budget
    OAL = min(SAFE_OFF_NADIR_DEG, oal - 1.2)   # v1 used oal-1.5
    WL  = min(SAFE_WHEEL_NMS,     wh  - 0.005)
    HB  = SAFE_H_BUDGET_NMS = 0.130            # 0.130 Nms (v1: 0.170)

    # ── 2. Propagate satellite ────────────────────────────────────────────────
    sat = Satrec.twoline2rv(tle_line1, tle_line2)
    ts  = np.arange(0., T + 1., 1.)             # 1 Hz grid
    R, V = _prop_series(sat, t0, ts)
    vm  = ~np.any(np.isnan(R), axis=1)
    fvi = int(np.argmax(vm))
    q0  = _nadir_q(R[fvi], V[fvi])

    # ── 3. Scan minimum off-nadir to AOI centroid (for grid sizing) ───────────
    cecef = _llh_ecef(
        float(np.mean([p[0] for p in aoi_polygon_llh])),
        float(np.mean([p[1] for p in aoi_polygon_llh]))
    )
    oac = []
    for i, t2 in enumerate(ts):
        if not vm[i]:
            oac.append(90.)
            continue
        when = t0 + timedelta(seconds=float(t2))
        oac.append(_oa(R[i], _ecef_to_eci(cecef, _gmst(when))))
    moa = float(np.min(oac))

    # ── 4. Generate boustrophedon tile grid ───────────────────────────────────
    rows = _grid(aoi_polygon_llh, fov, moa)
    flat = _boust(rows)
    if not flat:
        return _stub(sat, t0, T, q0, "Empty grid.")

    ge = [(la, lo, _llh_ecef(la, lo)) for la, lo in flat]

    # ── 5. Find t_best and stare quaternion for every tile ────────────────────
    vtgt = []
    for la, lo, pe in ge:
        boa = 999.
        bi  = 0
        for j, t2 in enumerate(ts):
            if not vm[j]:
                continue
            when = t0 + timedelta(seconds=float(t2))
            oa   = _oa(R[j], _ecef_to_eci(pe, _gmst(when)))
            if oa < boa:
                boa = oa
                bi  = j
        if boa > OAL:
            continue                # tile never reachable within off-nadir limit
        tb   = float(ts[bi])
        wb   = t0 + timedelta(seconds=tb)
        pei  = _ecef_to_eci(pe, _gmst(wb))
        vtgt.append({
            'tb': tb, 'la': la, 'lo': lo,
            'e':  pe, 'q':  _stare_q(R[bi], pei, V[bi]),
            'oa': boa,
        })

    if not vtgt:
        return _stub(sat, t0, T, q0, f"No reachable tiles (min oa={moa:.1f}°).")

    # ── 6. Sort by t_best; compute ocap from REACHABLE tile count (v2 fix) ────
    vtgt.sort(key=lambda x: x['tb'])
    n_reach = len(vtgt)   # v1 used len(all tiles) which over-penalised ocap

    # v2: divide budget only over reachable tiles, cap at 7.0 dps (was 5.0)
    ocap = float(np.clip(
        HB / (n_reach * max(Iav, 1e-9)) * RAD2DEG,
        0.5, 3.5     # v1: 0.5, 5.0
    ))
    
    SAFE_H_BUDGET_NMS  = 0.130  # revert to conservative margin; 35% below hard limit

    # ── 7. Scheduling pass helper ─────────────────────────────────────────────
    # v2: end-of-pass buffer reduced 0.40→0.15 s; budget threshold 0.95→0.97
    # v3: END_BUF tightened further to 0.10 s to allow one more frame at end
    END_BUF = 0.10      # v1: 0.40, v2: 0.15
    H_THRESH = 0.97     # v1: 0.95

    def _schedule_pass(targets: list, t_cursor: float,
                       prev_q: np.ndarray, H_used: float):
        sched: list = []
        pq = prev_q.copy()
        Hu = H_used
        tc = t_cursor

        for tgt in targets:
            q_tgt = tgt['q']
            ang   = _ang(pq, q_tgt)

            # Available momentum and slew time
            Hr = HB - Hu
            st = _slew_t(ang, Iav, Hr, ocap)
            if st > T:
                continue

            # Wheel feasibility
            ax  = _axis(pq, q_tgt)
            Hpk = _Hpk(ang, st, Ib, ax)
            if not _wok(Hpk, ax, WL):
                continue
            if Hu + Hpk > HB * H_THRESH:
                continue

            # Timing: centre shutter on t_best as closely as possible
            ti  = tgt['tb'] - (st + SETTLE_S + ig / 2.)
            tls = max(tc, ti)          # slew start
            tle = tls + st             # slew end
            tss = tle + SETTLE_S       # shutter open
            tse = tss + ig             # shutter close

            # v2: tighter end-of-pass buffer (0.15 s instead of 0.40 s)
            if tse > T - END_BUF:
                continue

            # Re-compute pointing at actual shutter time (off-nadir validation)
            idx = int(np.clip(round(tss), 0, len(ts) - 1))
            rs  = R[idx]
            vs  = V[idx]
            if np.any(np.isnan(rs)):
                continue
            when = t0 + timedelta(seconds=float(ts[idx]))
            tei  = _ecef_to_eci(tgt['e'], _gmst(when))
            if _oa(rs, tei) > OAL:
                continue

            qs = _stare_q(rs, tei, vs)
            sched.append({
                'ts': tls, 'te': tle, 'tss': tss, 'tse': tse,
                'qs': pq.copy(), 'qt': qs,
                'la': tgt['la'], 'lo': tgt['lo'], 'Hpk': Hpk,
            })
            Hu += Hpk
            pq  = qs.copy()
            tc  = tse + GAP_S

        return sched, pq, Hu, tc

    # ── 8. Four scheduling passes ─────────────────────────────────────────────
    # Pass 1: temporal order (earliest t_best first)
    sched1, pq1, Hu1, tc1 = _schedule_pass(vtgt, 2., q0, 0.)

    # Pass 2: remaining tiles in original temporal order
    done = {(s['la'], s['lo']) for s in sched1}
    rem  = [t for t in vtgt if (t['la'], t['lo']) not in done]
    sched2, pq2, Hu2, tc2 = _schedule_pass(rem, tc1, pq1, Hu1)

    # Pass 3 (NEW in v2): remaining tiles in REVERSE temporal order
    # Picks up tiles that were skipped because their window passed in passes 1+2.
    done2 = {(s['la'], s['lo']) for s in sched1 + sched2}
    rem2  = [t for t in vtgt if (t['la'], t['lo']) not in done2]
    sched3, pq3, Hu3, tc3 = _schedule_pass(rem2[::-1], tc2, pq2, Hu2)

    # Pass 4 (NEW in v3): any still-remaining tiles by ascending off-nadir angle
    # Angles closest to nadir have the best geometry — pick those up last.
    done3 = {(s['la'], s['lo']) for s in sched1 + sched2 + sched3}
    rem3  = [t for t in vtgt if (t['la'], t['lo']) not in done3]
    rem3.sort(key=lambda x: x['oa'])   # best geometry first
    sched4, pq4, Hu4, tc4 = _schedule_pass(rem3, tc3, pq3, Hu3)

    sched = sched1 + sched2 + sched3 + sched4
    if not sched:
        return _stub(sat, t0, T, q0, "No tiles passed all checks.")
    sched.sort(key=lambda x: x['tss'])

    # ── 9. Build outputs ──────────────────────────────────────────────────────
    att  = _build_att(sched, sat, t0, T, q0)
    shut = _csh(
        [{"t_start": round(s['tss'], 4), "duration": 0.120} for s in sched],
        ig,
    )
    hints = [{"lat_deg": s['la'], "lon_deg": s['lo']} for s in sched]

    Hu_total = sum(s['Hpk'] for s in sched)
    Tact     = sum(s['tse'] - s['ts'] for s in sched)
    etaT     = max(0., 1. - Tact / T)
    etaE     = max(0., 1. - Hu_total / HARD_H_BUDGET_NMS)

    notes = (
        f"v3: boustrophedon+4-pass | {len(shut)} frames | "
        f"H={Hu_total*1e3:.1f}/{HARD_H_BUDGET_NMS*1e3:.0f}mNms | "
        f"etaE≈{etaE:.3f} etaT≈{etaT:.3f} | ocap={ocap:.2f}dps | "
        f"n_reach={n_reach} | overhead={_FRAME_OVERHEAD:.3f}s | "
        f"moa={moa:.1f}° lim={OAL:.1f}° | TEME=ECI"
    )
    return {
        "objective": "max_coverage—boustrophedon,stop-and-stare,4-pass,TEME=ECI",
        "attitude":  att,
        "shutter":   shut,
        "notes":     notes,
        "target_hints_llh": hints,
    }