"""Run python preprocess.py from the project directory."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from baseline import features
sys.path.insert(0, str(Path(__file__).resolve().parent/'.checklibs'))
from nptdms import TdmsFile

out = Path('processed')
out.mkdir(exist_ok=True)

def stats(x,fs,prefix):
    rms=np.sqrt(np.mean(x*x,axis=1))
    y=x-x.mean(axis=1,keepdims=True)
    std=y.std(axis=1)
    peak=np.max(abs(y),axis=1)
    if np.any(std==0):
        raise ValueError('Flat signal '+prefix)
    f,p=periodogram(y,fs,window='hann',detrend=False,axis=1)
    values={'rms':rms,'std':std,'peak_ac':peak,'crest':peak/std,
            'kurtosis':np.mean(np.square(np.square(y)),axis=1)/std**4,
            'dominant_hz':f[1+p[:,1:].argmax(axis=1)]}
    for lo,hi in [(0,100),(100,500),(500,2000),(2000,12800)]:
        values[f'power_{lo}_{hi}']=p[:,(f>=lo)&(f<hi)].sum(axis=1)*fs/x.shape[1]
    return {prefix+'_'+k:v for k,v in values.items()}

def electrical(path):
    data={}
    with TdmsFile.open(path) as file:
        channels={c.name.split('Mod')[-1]:c for c in file['Log'].channels()}
        ref=channels['2/ai0']
        fs=1/ref.properties['wf_increment']
        n=round(len(ref)/fs)
        size=round(fs)
        assert abs(len(ref)-n*fs)<2
        for key,name in [('2/ai0','current_A'),('1/ai0','temp1_C'),('1/ai1','temp2_C')]:
            c=channels[key]
            assert c.properties['unit_string']==('A' if key.startswith('2') else '°C')
            assert len(c)==len(ref) and c.properties['wf_increment']==1/fs
            assert abs(c.properties['wf_start_time']-ref.properties['wf_start_time']) < np.timedelta64(1,'ms')
            edges=np.rint(np.arange(n+1,dtype=float)*len(c)/n).astype(int)
            size=np.diff(edges).min()
            cdata=c[:]
            x=np.stack([cdata[start:start+size] for start in edges[:-1]])
            if key.startswith('2'):
                data.update(stats(x,fs,name))
            else:
                data[name+'_mean']=x.mean(axis=1)
                data[name+'_range']=np.ptp(x,axis=1)
        missing=','.join(k for k,c in channels.items() if not len(c))
    return data,missing

def vibration(path):
    s=loadmat(path,simplify_cells=True)['Signal']
    fs=round(1/s['x_values']['increment'])
    x=s['y_values']['values']
    assert fs==25600 and x.shape[1]==4 and s['y_values']['quantity']['label']=='g'
    data={}
    for i in range(4):
        data.update(stats(x[:,i].reshape(-1,fs),fs,f'v{i+1}_g'))
    return data,''

def acoustic(path):
    m=features(path).astype('float32')
    np.save(out/(path.stem+'_logmel.npy'),m)
    return {f'mel_{i:02}':m[:,:,i].mean(axis=1) for i in range(64)},''

def process(folder,pattern,reader):
    rows=[]
    for path in sorted(Path(folder).glob(pattern)):
        data,missing=reader(path)
        load,condition=path.stem.split('_',1)
        values=np.column_stack(list(data.values()))
        assert np.isfinite(values).all(),path
        for i,row in enumerate(values):
            rows.append(dict(recording=path.as_posix(),load_Nm=int(load[:-2]),condition=condition,
                anomaly=int(condition!='Normal'),window=i,empty_channels=missing,
                **dict(zip(data,row))))
    with (out/(folder+'.csv')).open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(folder,len(rows),flush=True)

if __name__=='__main__':
    process('current','*.tdms',electrical)
    process('mic','*.mat',acoustic)
    process('vibration','*.mat',vibration)


