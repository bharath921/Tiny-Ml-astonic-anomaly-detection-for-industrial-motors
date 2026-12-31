"""Run from the repository root with python eda.py."""
from pathlib import Path
import base64, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('eda')
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12})
page=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Motor monitoring | Exploratory analysis</title>
<style>body{background:#f2f6f7;color:#16334a;font:17px/1.55 system-ui;margin:4% auto;width:94%;max-width:1050px}section{background:white;padding:2% 4%;margin:24px 0;border-radius:14px}img{width:100%}h2{margin:8px 0}b{color:#08786e}td,th{text-align:left;padding:5px 14px;border-bottom:1px solid #ddd}table{font-size:14px;border-collapse:collapse}</style>
<b>INDUSTRIAL MOTOR MONITORING &nbsp; / &nbsp; EXPLORATORY ANALYSIS</b>
<h1>Which signals change with faults?</h1>
<p>Compare measurements at the same load. Vibration separates bearing faults more clearly than rotor imbalance in these recordings. Each observation covers one second. Nearby windows share a recording and are correlated.</p>
<section><h2>Data coverage</h2><table><tr><th>Source<th>Files or runs<th>Normal seconds<th>Fault seconds''']
stats=[]
frames={}
for k in ['mic','vibration','current','12V_DC','415V_AC']:
    sim=k.endswith(('DC','AC'))
    path=f'voltage_simulation/synthetic_voltage_{k}_1s.csv' if sim else f'processed/{k}.csv'
    d=pd.read_csv(path)
    ident='run_id' if sim else 'recording'
    features=d.columns[4:-2] if sim else d.columns[6:]
    assert not d.duplicated([ident,'second' if sim else 'window']).any()
    d['group']=d.condition.str.split('_').str[0].replace({'Unbalalnce':'Unbalance'})
    frames[k]=d
    label={'current':'Current and temperature','mic':'Sound','vibration':'Vibration'}.get(k,'Simulation '+k)
    page.append(f'<tr><td>{label}<td>{d[ident].nunique()}<td>{sum(d.anomaly==0)}<td>{sum(d.anomaly==1)}')
    keys=['group'] if sim else ['load_Nm','group']
    g=d.groupby(keys)
    summary=g[features].median()
    summary.insert(0,'windows',g.size())
    summary.insert(0,'sources',g[ident].nunique())
    summary.to_csv(out/f'{k}_medians.csv')
    d[features].corr().to_csv(out/f'{k}_correlations.csv')
    for col in features:
        x=d[col]
        q1,med,q3=x.quantile([.25,.5,.75])
        flags=(x<q1-1.5*(q3-q1))|(x>q3+1.5*(q3-q1))
        stats.append([k,col,x.count(),x.isna().sum(),x.min(),q1,med,q3,x.max(),flags.sum()])
pd.DataFrame(stats,columns='source feature count missing min q25 median q75 max outside_IQR_fences'.split()).to_csv(out/'feature_audit.csv',index=False)
page.append('''</table><p>Current and temperature share files. The other sources are independent tables. Nine BPFO files lack two current channels. Only the common current channel is analyzed. The vibration spelling Unbalalnce is grouped under Unbalance here.</p></section>''')
def show(fig,title,description):
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=135,bbox_inches='tight')
    plt.close(fig)
    page.append(f'<section><h2>{title}</h2><p>{description}</p><img alt="{title}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></section>')

m,v,c,dc,ac=frames.values()
fig,ax=plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
for name,y in m.groupby('condition'):
    ax[0].plot(y.filter(regex='^mel_').median().values,label=name)
ax[0].set(title='Median sound profile by recording',xlabel='Mel band',ylabel='Log power')
ax[0].legend(fontsize=8)
mel=np.load('processed/0Nm_Normal_logmel.npy')
im=ax[1].imshow(mel[0].T,origin='lower',aspect='auto',cmap='magma')
ax[1].set(title='Healthy recording · first second',xlabel='Frame',ylabel='Mel band')
fig.colorbar(im,ax=ax[1],label='Log power')
show(fig,'01  Sound','All five recordings are at 0 Nm. The four bearing fault profiles differ from the single healthy reference. New healthy recordings are needed to estimate false alarms independently.')
groups=['Normal','BPFI','BPFO','Misalign','Unbalance']
def compare(d,cols,title,detail):
    fig,axes=plt.subplots(len(cols),3,figsize=(11,2.8*len(cols)),squeeze=False,layout='constrained',sharey='row')
    for row,(col,unit) in enumerate(cols):
        for a,(load,t) in zip(axes[row],d.groupby('load_Nm')):
            boxes=a.boxplot([t.loc[t.group==grp,col] for grp in groups],patch_artist=True,medianprops={'color':'black'},flierprops={'markersize':2,'alpha':.3})
            for b,color in zip(boxes['boxes'],['#52c4b5']+['#ffb575']*4):b.set_facecolor(color)
            a.set_xticks(range(1,6),groups,rotation=25,ha='right')
            a.set_title(f'{load} Nm')
            a.grid(axis='y',alpha=.18)
        axes[row,0].set_ylabel(unit)
    show(fig,title,detail)
compare(v,[('v1_g_rms','Sensor 1 RMS (g)'),('v2_g_rms','Sensor 2 RMS (g)')],'02  Vibration','At 2 Nm, sensor 1 median RMS is 1.65 g for normal operation, 1.64 g for unbalance and 10.24 g for inner bearing faults (BPFI). RMS alone can miss unbalance. The largest centered peak is 161.70 g on sensor 2 in 4Nm_BPFI_03, window 55. Retain it for review. All four channels appear in the CSV summaries.')
compare(c,[('current_A_rms','Current RMS (A)')],'03  Current','Healthy median current rises from 2.20 A to 2.70 A between 0 and 4 Nm. That change exceeds the difference between normal and any fault-group median at the same load. Account for load before setting thresholds.')
compare(c,[('temp1_C_mean','Sensor 1 (°C)'),('temp2_C_mean','Sensor 2 (°C)')],'04  Temperature','At 2 Nm, sensor 1 medians are 28.20 °C for normal and 31.90 °C for misalignment. At 4 Nm, the outer bearing fault group (BPFO) is warmer than misalignment. Warm-up and recording order could affect these differences.')
fig,a=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for k,t in dc.groupby('condition'):
    a[0].scatter(t.mean_V,t.std_V,label=k,s=12,alpha=.65)
a[0].set(title='12 V DC · one point per second',xlabel='Mean (V)',ylabel='Standard deviation (V)')
a[0].legend(fontsize=8)
for col in ['ry_rms_V','yb_rms_V','br_rms_V']:
    a[1].plot(ac.query('run_id == 6').second,ac.query('run_id == 6')[col],marker='.',label=col[:2].upper())
a[1].set(title='415 V AC · simulated imbalance, run 6',xlabel='Second',ylabel='Line RMS (V)')
a[1].legend()
show(fig,'05  Voltage · simulations only','DC fluctuation has nearly the same median mean voltage as normal operation, but median within-second variation rises from 0.03 to 1.31 V. AC imbalance has 7.44% median maximum deviation. Deviation is undefined for 60 interruption windows. No voltage data was paired with motor recordings.')
page.append('''<section><h2>Before training</h2>Separate runs before scaling. Each load has only one normal vibration and current recording. Report within-run tests as exploratory. Keep time, source names, condition, missing-channel flags and split identifiers out of model inputs. Voltage charts include all synthetic splits for description only. Use new runs for an untouched final evaluation.<p>Boxes show the middle 50% of windows. Points beyond 1.5 interquartile ranges are retained. CSV summaries weight windows equally, so longer recordings contribute more. Correlations are Pearson coefficients pooled across conditions and loads. They do not establish causality.</p></section>''')
(out/'report.html').write_text('\n'.join(page),encoding='utf8')
print(len(stats),'features checked')
