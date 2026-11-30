"""Pose cleaning, transparent 2D features and open-end DTW comparison."""
import warnings
import numpy as np
from .pose import INDEX

FEATURES = ("left_elbow_deg", "right_elbow_deg", "left_knee_deg", "right_knee_deg", "left_arm_extension", "right_arm_extension", "left_leg_extension", "right_leg_extension", "hip_x", "hip_y", "left_wrist_x", "right_wrist_x", "hip_speed")

def clean(times, points, min_confidence=0.5, max_gap=0.3):
    p = points.copy().astype(float)
    if not 0 <= min_confidence <= 1 or max_gap < 0: raise ValueError("invalid confidence or gap")
    good = np.isfinite(p[:, :, :2]).all(axis=2) & np.isfinite(p[:, :, 2]) & (p[:, :, 2] >= min_confidence)
    p[:, :, :2][~good] = np.nan
    # Only fill bounded short gaps. Do not extrapolate at either end.
    filled = np.zeros_like(good)
    for j in range(p.shape[1]):
        idx = np.flatnonzero(good[:, j])
        for a, b in zip(idx[:-1], idx[1:]):
            if b > a + 1 and times[b] - times[a] <= max_gap:
                for k in (0, 1): p[a+1:b, j, k] = np.interp(times[a+1:b], times[[a,b]], p[[a,b], j, k])
                filled[a+1:b, j] = True
    return p[:, :, :2], {"detected_fraction": float(good.mean()), "interpolated_fraction": float(filled.mean())}

def angle(a,b,c):
    u, v = a-b, c-b
    denom = np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.degrees(np.arccos(np.clip(np.sum(u*v,axis=-1)/denom,-1,1)))

def extension(a,b,c):
    denominator = np.linalg.norm(a-b,axis=-1)+np.linalg.norm(b-c,axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(a-c,axis=-1)/denominator

def feature_series(times, xy):
    def p(n): return xy[:,INDEX[n],:]
    shoulders = (p("left_shoulder")+p("right_shoulder"))/2
    hips = (p("left_hip")+p("right_hip"))/2
    scales = np.linalg.norm(shoulders-hips,axis=1)
    valid = np.isfinite(scales) & (scales > 1e-6)
    if valid.sum() < max(3, len(times)//5): raise ValueError("Too few reliable shoulder/hip frames to normalize")
    scale = float(np.median(scales[valid]))
    valid_hip = np.flatnonzero(np.isfinite(hips).all(axis=1))
    origin = hips[valid_hip[0]]
    hip = (hips-origin)/scale
    out = {}
    for side in ("left", "right"):
        shoulder, elbow, wrist = (p(f"{side}_{x}") for x in ("shoulder","elbow","wrist"))
        h,k,a = (p(f"{side}_{x}") for x in ("hip","knee","ankle"))
        out[f"{side}_elbow_deg"] = angle(shoulder,elbow,wrist)
        out[f"{side}_knee_deg"] = angle(h,k,a)
        out[f"{side}_arm_extension"] = extension(shoulder,elbow,wrist)
        out[f"{side}_leg_extension"] = extension(h,k,a)
        out[f"{side}_wrist_x"] = (wrist[:,0]-hips[:,0])/scale
    out["hip_x"],out["hip_y"] = hip[:,0],hip[:,1]
    out["hip_speed"] = np.linalg.norm(np.gradient(hip,times,axis=0),axis=1)
    return np.column_stack([out[k] for k in FEATURES])

def resample(values, n=101):
    """Resample contiguous finite data only, preserving internal missing intervals."""
    a = np.asarray(values, dtype=float)
    if a.ndim == 1: a = a[:,None]
    old, new = np.linspace(0,1,len(a)), np.linspace(0,1,n)
    out = np.full((n,a.shape[1]),np.nan)
    for c in range(a.shape[1]):
        mask = np.isfinite(a[:,c]); edges = np.diff(np.r_[False,mask,False].astype(int))
        for start,end in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
            if end-start < 2: continue
            sel = (new>=old[start]) & (new<=old[end-1])
            out[sel,c] = np.interp(new[sel],old[start:end],a[start:end,c])
    return out

def dtw_open(target, reference, require_full=False):
    """Match target start to reference start, allow target to end early.

    Returns target/reference index pairs; no unobserved tail is manufactured.
    """
    target=np.asarray(target,float); reference=np.asarray(reference,float)
    n,m=len(target),len(reference)
    if n<2 or m<2: raise ValueError("Insufficient alignment data")
    # Robust scaling on reference, with a floor; ignore missing dimensions.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med=np.nanmedian(reference,axis=0); spread=np.nanmedian(np.abs(reference-med),axis=0)
    spread=np.where(np.isfinite(spread) & (spread>1e-4),spread,1.0)
    t=(target-med)/spread; r=(reference-med)/spread
    d=np.full((n+1,m+1),np.inf); d[0,0]=0
    prev=np.zeros((n+1,m+1),dtype=np.int8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            valid=np.isfinite(t[i-1]) & np.isfinite(r[j-1])
            if valid.sum()<2: continue
            cost=float(np.mean(np.minimum(np.abs(t[i-1,valid]-r[j-1,valid]),5)))
            candidates=(d[i-1,j-1],d[i-1,j]+0.15,d[i,j-1]+0.15)
            step=int(np.argmin(candidates)); d[i,j]=cost+candidates[step]; prev[i,j]=step
    if not np.isfinite(d[n,1:]).any(): raise ValueError("Alignment failed: too many missing landmark features")
    # Normalize cumulative cost by path length proxy to avoid favoring short endpoints.
    j = m if require_full else int(np.argmin(d[n,1:]/(n+np.arange(1,m+1))))+1
    if not np.isfinite(d[n,j]): raise ValueError("Alignment failed at the final frame")
    i=n; path=[]
    while i>0 and j>0:
        path.append((i-1,j-1)); step=prev[i,j]
        if step==0: i-=1; j-=1
        elif step==1: i-=1
        else: j-=1
    if i or j: raise ValueError("Alignment cannot connect to the start")
    return list(reversed(path))

def project(values, path, length=101):
    out=np.full((length,values.shape[1]),np.nan)
    for j in range(length):
        indices=[i for i,k in path if k==j]
        if indices:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[j]=np.nanmean(values[indices],axis=0)
    return out

def compare(reference, target, window=0.05, top_k=5):
    if not 0 < window <= 1 or top_k < 1: raise ValueError("window must be in (0,1] and top-k positive")
    refs=[resample(x) for x in reference]; tgts=[resample(x) for x in target]
    if not refs or not tgts: raise ValueError("Both groups require at least one usable attempt")
    # Choose a real reference medoid in normalized hip/wrist coordinates.
    align_cols=[FEATURES.index(x) for x in ("hip_x","hip_y","left_wrist_x","right_wrist_x")]
    def dist(a,b):
        v=np.abs(a[:,align_cols]-b[:,align_cols]); return float(np.nanmean(v)) if np.isfinite(v).any() else np.inf
    costs=[sum(dist(a,b) for b in refs) for a in refs]
    if not np.isfinite(min(costs)): raise ValueError("Insufficient data to choose a reference")
    medoid=int(np.argmin(costs)); template=refs[medoid]
    aligned_ref=[]; aligned_target=[]; paths=[]
    for group, destination, full in ((refs,aligned_ref,True),(tgts,aligned_target,False)):
        for item in group:
            path=dtw_open(item[:,align_cols],template[:,align_cols],require_full=full)
            destination.append(project(item,path)); paths.append(path)
    bins=max(1,round(window*100)); rows=[]
    for start in range(0,100,bins):
        end=min(100,start+bins); sl=slice(start,end+1)
        for c,name in enumerate(FEATURES):
            def averages(group):
                result=[]
                for v in group:
                    chunk=v[sl,c]; present=np.isfinite(chunk)
                    if present.sum()>=max(2,int(np.ceil(len(chunk)*0.5))): result.append(float(np.mean(chunk[present])))
                return np.array(result)
            a,b=averages(aligned_ref),averages(aligned_target)
            if not len(a) or not len(b): continue
            diff=float(np.mean(b)-np.mean(a))
            # Avoid calling a single pair an effect size. Absolute difference remains available.
            sd_a=float(np.std(a,ddof=1)) if len(a)>1 else None
            sd_b=float(np.std(b,ddof=1)) if len(b)>1 else None
            pooled=np.sqrt(((len(a)-1)*sd_a**2+(len(b)-1)*sd_b**2)/(len(a)+len(b)-2)) if sd_a is not None and sd_b is not None else None
            effect=diff/pooled if pooled is not None and pooled>1e-6 else None
            pairs=np.array([x-y for x in b for y in a]); consistency=float(max(np.mean(pairs>0),np.mean(pairs<0))) if np.any(pairs) else 0.0
            coverage=(len(a)/len(refs))*(len(b)/len(tgts))
            # Use bounded, unit-aware practical scales, rather than inventing effect sizes in small samples.
            scale=15 if name.endswith("_deg") else (0.2 if "extension" in name else 0.5)
            score=float(min(abs(diff)/scale,3)*consistency*coverage)
            rows.append(dict(start_percent=start,end_percent=end,feature=name,reference_mean=float(np.mean(a)),target_mean=float(np.mean(b)),difference=diff,reference_sd=sd_a,target_sd=sd_b,reference_n=len(a),target_n=len(b),standardized_difference=effect,consistency=consistency,coverage=coverage,score=score))
    rows.sort(key=lambda x:x["score"],reverse=True)
    return rows, paths, medoid
