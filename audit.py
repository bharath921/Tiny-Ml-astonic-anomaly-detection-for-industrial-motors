import sys,csv
sys.path.insert(0,'.checklibs')
import numpy as np
from pathlib import Path
from scipy.io import loadmat
from nptdms import TdmsFile
with open('sensor_audit.csv','w',newline='',encoding='utf-8-sig') as out:
 w=csv.writer(out)
 w.writerow(['file','channel','unit','samples','seconds','min','max','invalid'])
 for folder in ['current','mic','vibration']:
  for p in sorted(Path(folder).glob('*.*')):
   def check(x,i,u,t):
    w.writerow([p,i,u,len(x),round(len(x)*t,3),np.nanmin(x),np.nanmax(x),len(x)-np.isfinite(x).sum()])
   if folder=='current':
    with TdmsFile.open(p) as f:
     for c in f['Log'].channels():
      if c.dtype.kind=='V':w.writerow([p,c.name,'unreadable',len(c)])
      else:check(c[:],c.name,c.properties['unit_string'],c.properties.get('wf_increment',float('nan')))
   else:
    s=loadmat(p,simplify_cells=True)['Signal']
    for i,x in enumerate(np.atleast_2d(s['y_values']['values'].T)):check(x,i,s['y_values']['quantity']['label'],s['x_values']['increment'])
   out.flush()
