"""Check saved splits against the source tables, including the fitted scalers."""
from prepare_splits import ROOT,OUT,LOADS
import pandas as pd
import numpy as np
import json

def check(folder):
    name=folder.parent.name
    sim=name in ('12V_DC','415V_AC')
    file='current' if name=='temperature' else name
    src=pd.read_csv(ROOT/(f'voltage_simulation/synthetic_voltage_{file}_1s.csv' if sim else f'processed/{file}.csv'))
    m=pd.read_csv(folder/'manifest.csv')
    k='run_id' if sim else 'recording'
    pd.testing.assert_frame_equal(src[m.columns.drop('split')],m.drop(columns='split'))
    assert not m.duplicated([k,'second' if sim else 'window']).any()
    used=m[m.split!='excluded']
    if name=='mic':
        used=used[used.anomaly==1]
        assert list(m.loc[m.anomaly==0,'split'])==['train']*35+['validation']*15+['test']*10
    elif sim:
        assert src.split[used.index].equals(used.split)
    else:
        assert used.groupby('load_Nm').split.nunique().eq(1).all()
        assert set(used.load_Nm)==set(LOADS)
    assert used.groupby(k).split.nunique().eq(1).all()
    assert m.loc[m.split=='excluded','anomaly'].eq(1).all()
    s=json.loads((folder/'scaler.json').read_text())
    cols=s['features']
    assert set(cols).isdisjoint(m.columns) and 'empty_channels' not in cols
    raw=src[cols].to_numpy()
    train=raw[m.split=='train']
    np.testing.assert_allclose(train.mean(0),s['mean'],atol=1e-9)
    np.testing.assert_allclose(train.std(0),s['scale'],atol=1e-9)
    with np.load(folder/'data.npz') as data:
        for part in ['train','validation','test']:
            mask=m.split==part
            x,y=data['X_'+part],data['y_'+part]
            np.testing.assert_array_equal(y,m.anomaly[mask])
            assert set(y)==({0} if part=='train' else {0,1})
            z=(raw[mask]-s['mean'])/s['scale']
            assert np.isfinite(x).all()
            np.testing.assert_allclose(x,np.nan_to_num(z),atol=1e-5,rtol=1e-6)
            if part=='train':
                np.testing.assert_allclose(x.mean(0),0,atol=1e-5)
                np.testing.assert_allclose(x.std(0),1,atol=1e-5)
        print(name,folder.name,'max abs test z',round(float(abs(data['X_test']).max()),1))

if __name__=='__main__':
    folders=list(OUT.glob('*/*/manifest.csv'))
    assert len(folders)==12
    for path in folders:
        check(path.parent)
    print('All 12 split configurations passed.')
