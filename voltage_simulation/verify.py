from pathlib import Path
from collections import Counter
import csv
import numpy as np

for ac in (False,True):
    base=Path(__file__).parent / ('synthetic_voltage_415V_AC' if ac else 'synthetic_voltage_12V_DC')
    cols=['ry','yb','br'] if ac else ['dc']
    with open(str(base)+'_1s.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==600
    print(base.name,Counter(r['condition'] for r in rows))
    with open(str(base)+'.csv') as f:
        reader=csv.reader(f)
        next(reader)
        for i,r in enumerate(rows):
            run,s=divmod(i,10)
            chunk=[next(reader) for _ in range(1000)]
            split='train' if run<36 else 'validation' if run<48 else 'test'
            meta=['synthetic',str(run+1),split]
            assert [r[k] for k in ('source','run_id','split','second')]==meta+[str(s)]
            expected=['normal','undervoltage','overvoltage','interruption','sag','imbalance' if ac else 'fluctuation'][run%6] if 2<=s<8 else 'normal'
            assert r['condition']==expected and int(r['anomaly'])==int(expected!='normal')
            assert all(a[:3]==meta and int(a[3])==s*1000+j and a[-2:]==[expected,r['anomaly']] for j,a in enumerate(chunk))
            x=np.array([a[4:-2] for a in chunk],float)
            rms=np.sqrt(np.mean(x*x,axis=0))
            assert np.isfinite(x).all()
            assert np.allclose(rms,[float(r[c+'_rms_V']) for c in cols],atol=1e-6,rtol=0)
            if ac:
                assert abs(x.sum(axis=1)).max()<1.1e-6
                if expected=='normal':
                    assert (abs(rms-415)<7).all()
                    assert abs(np.fft.rfft(x[:,0])).argmax()==50
            elif expected=='normal':
                assert abs(rms[0]-12)<.2
            if expected=='interruption':
                assert not x.any()
            if i<60 and s==2:
                print(expected,*rms.round(3))
        assert next(reader,None) is None
    print('PASS: 600000 samples, 600 windows, 60 runs')
