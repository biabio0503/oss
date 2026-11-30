"""Generate artificial pose CSVs for an offline pipeline demo; not real climbers."""
from pathlib import Path
import numpy as np
from climbdiff.pose import INDEX, write_pose

def pose(n=80, offset=0., end=1.):
    t=np.linspace(0,end,n); xy=np.zeros((n,33,3)); xy[:,:,2]=1
    positions={'left_shoulder':(-.3,-1),'right_shoulder':(.3,-1),'left_hip':(-.2,0),'right_hip':(.2,0),'left_elbow':(-.6,-1.2),'right_elbow':(.6,-1.2),'left_wrist':(-.7,-1.6),'right_wrist':(.7,-1.6),'left_knee':(-.4,.65),'right_knee':(.4,.65),'left_ankle':(-.35,1.3),'right_ankle':(.35,1.3)}
    for name,(x,y) in positions.items():
        j=INDEX[name]; xy[:,j,0]=x + .5*t; xy[:,j,1]=y - 1.2*t
    xy[:,INDEX['right_wrist'],0] += .5*t + offset*np.sin(np.pi*t)**2
    return np.arange(n)/10,xy

def main():
    for folder,offset in [('reference',0),('target',.3)]:
        for i in range(2):
            times,points=pose(offset=offset+i*.01,end=1 if folder=='reference' else .7)
            write_pose(Path('examples/synthetic')/folder/f'{folder}_{i+1}.csv',times,points)
    print('Synthetic data written to examples/synthetic/')
if __name__=='__main__': main()
