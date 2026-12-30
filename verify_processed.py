from pathlib import Path
from collections import Counter
import csv
import numpy as np

root=Path('processed')
with open('sensor_audit.csv',encoding='utf-8-sig') as f:
    expected={r['file'].replace(chr(92),'/'):int(float(r['seconds'])) for r in csv.DictReader(f) if r['seconds']}
for name in ['current','mic','vibration']:
    with (root/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    counts=Counter(r['recording'] for r in rows)
    assert counts=={k:v for k,v in expected.items() if k.startswith(name+'/')}
    assert len(set((r['recording'],r['window']) for r in rows))==len(rows)
    x=np.array([list(r.values())[6:] for r in rows],float)
    assert np.isfinite(x).all()
    if name=='current':
        assert all(bool(r['empty_channels'])==r['condition'].startswith('BPFO') for r in rows)
    if name=='mic':
        for k in counts:
            mel=np.load(root/(Path(k).stem+'_logmel.npy'))
            assert mel.shape==(60,98,64) and np.isfinite(mel).all()
            assert np.allclose(mel.mean(axis=1),x[[r['recording']==k for r in rows]])
    print(name,len(counts),x.shape,Counter(r['anomaly'] for r in rows))
