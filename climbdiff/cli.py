"""Command line interface; CSV input also supports reproducible offline analysis."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from . import __version__
from .pose import extract, read_pose, write_pose
from .analysis import clean, feature_series, compare

CAUTION = ("Exploratory 2D reference–target differences, not proven causes of failure or correct technique. "
           "Use the same problem, similar camera angle and beta. Body proportions, occlusion and perspective remain confounders.")

def inputs(path):
    p=Path(path)
    if p.is_file(): return [p]
    if p.is_dir(): return sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in {'.mp4','.mov','.csv'})
    raise ValueError(f"Input not found: {p}")

def load(path, args):
    if path.suffix.lower()=='.csv': times,points=read_pose(path)
    elif path.suffix.lower() in ('.mp4','.mov'): times,points=extract(path,args.model,args.fps)
    else: raise ValueError(f"Unsupported input: {path}. Use MP4, MOV, or pose CSV")
    xy,quality=clean(times,points,args.min_confidence,args.max_gap)
    return times,points,feature_series(times,xy),quality

def csv_write(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def run(args):
    if args.command=='extract':
        times,points=extract(Path(args.video),args.model,args.fps)
        write_pose(args.output,times,points)
        print(f"Saved {len(times)} frames to {args.output}"); return
    refs,targets=inputs(args.reference),inputs(args.target)
    if not refs or not targets: raise ValueError('Both input groups need at least one MP4, MOV or pose CSV')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    groups=[]; details=[]
    for label,files in (("reference",refs),("target",targets)):
        values=[]
        for i,path in enumerate(files):
            times,points,features,quality=load(path,args)
            values.append(features)
            # Numbered group prefixes avoid duplicate stem collisions.
            pose_path=out/'poses'/f'{label}_{i+1:03d}.csv'
            write_pose(pose_path,times,points)
            details.append({'group':label,'input':str(path),'frames':len(times),'duration_s':float(times[-1]-times[0]),'pose_csv':str(pose_path.relative_to(out)),'quality':quality})
        groups.append(values)
    rows,paths,medoid=compare(*groups,window=args.window,top_k=args.top_k)
    if not rows: raise ValueError('No overlapping reliable feature windows; check visibility and alignment')
    alignment=[]
    for item,path in zip(details,paths):
        item['matched_reference_end_percent']=path[-1][1]
        for target_idx,ref_idx in path:
            alignment.append({'group':item['group'],'input':item['input'],'attempt_progress_percent':target_idx,'reference_progress_percent':ref_idx})
    csv_write(out/'comparison.csv',rows,list(rows[0]))
    csv_write(out/'alignment.csv',alignment,['group','input','attempt_progress_percent','reference_progress_percent'])
    config={'fps':args.fps,'min_confidence':args.min_confidence,'max_gap_s':args.max_gap,'window':args.window,'top_k':args.top_k,'model':str(args.model) if args.model else None}
    data={'version':__version__,'caution':CAUTION,'reference_count':len(refs),'target_count':len(targets),'reference_medoid':str(refs[medoid]),'inputs':details,'settings':config,'top_differences':rows[:args.top_k]}
    (out/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['ClimbDiff movement comparison',f'Reference: {len(refs)} | Target: {len(targets)}',f'Reference medoid: {refs[medoid]}', '',CAUTION, '']
    if min(len(refs),len(targets))<3: lines.append('Small sample: pairwise exploratory comparison; no statistical significance claim.\n')
    for i,r in enumerate(rows[:args.top_k],1):
        lines.append(f"{i}. {r['start_percent']}–{r['end_percent']}% | {r['feature']}: reference {r['reference_mean']:.3f} vs target {r['target_mean']:.3f} (difference {r['difference']:+.3f}; n={r['reference_n']}/{r['target_n']}, consistency={r['consistency']:.2f}, score={r['score']:.2f})")
    lines.extend(['','Feature units: angles degrees; hip/wrist positions in torso lengths; hip speed in torso lengths/second. Image y increases downward.', 'Progress refers to the selected reference; actual video timing is in each pose CSV.'])
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines)); print(f'\nSaved results to {out}')

def parser():
    p=argparse.ArgumentParser(prog='climbdiff',description='Compare 2D movement in climbing attempts; results are exploratory.')
    p.add_argument('--version',action='version',version=__version__)
    sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('extract',help='Extract a pose CSV from one video')
    e.add_argument('video'); e.add_argument('--output',required=True); e.add_argument('--model',required=True,help='Local MediaPipe Pose Landmarker .task file'); e.add_argument('--fps',type=float,default=10)
    for cmd in ('compare','analyze'):
        a=sub.add_parser(cmd,help='Compare one pair' if cmd=='compare' else 'Compare reference and target groups')
        a.add_argument('--reference',required=True,help='Video/pose CSV or directory'); a.add_argument('--target',required=True,help='Video/pose CSV or directory'); a.add_argument('--output',required=True)
        a.add_argument('--model',help='Local MediaPipe Pose Landmarker .task file, required for videos'); a.add_argument('--fps',type=float,default=10)
        a.add_argument('--min-confidence',type=float,default=.5); a.add_argument('--max-gap',type=float,default=.3,help='Maximum bounded gap duration in seconds'); a.add_argument('--window',type=float,default=.05); a.add_argument('--top-k',type=int,default=5)
    return p

def main():
    try: run(parser().parse_args())
    except (ValueError, OSError, ImportError) as e:
        print(f'climbdiff: {e}',file=sys.stderr); return 2
    return 0

if __name__=='__main__': sys.exit(main())
