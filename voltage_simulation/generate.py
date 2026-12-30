"""Generate two independent voltage simulations. Requires NumPy."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
FS, SECONDS = 1000, 10
T = np.arange(FS * SECONDS) / FS
ACTIVE = (T >= 2) & (T < 8)
CASES = ['normal', 'undervoltage', 'overvoltage', 'interruption', 'sag']

def simulate(rng, ac, case):
    # Slow supply drift shared by all three phases, or by the DC rail.
    gain = rng.uniform(.99,1.01) + .004*np.sin(2*np.pi*.3*T + rng.uniform(0,2*np.pi))
    if case == 'undervoltage':
        gain[ACTIVE] *= rng.uniform(.75,.88)
    elif case == 'overvoltage':
        gain[ACTIVE] *= rng.uniform(1.12,1.20)
    elif case == 'interruption':
        gain[ACTIVE] = 0
    elif case == 'sag':
        # A 200 ms dip in each affected second.
        gain[ACTIVE & ((np.arange(T.size) % FS) < 200)] *= rng.uniform(.45,.65)
    if not ac:
        if case == 'fluctuation':
            gain[ACTIVE] *= 1 + rng.uniform(.12,.2)*np.sin(2*np.pi*3*T[ACTIVE])
        dc = 12*gain + rng.normal(0,.025,T.size)
        dc[gain == 0] = 0
        return dc[:,None]

    # 415 V is line-to-line RMS. Use a virtual neutral for the three phases.
    angles = 2*np.pi*50*T[:,None] + rng.uniform(0,2*np.pi) + np.array([0,-2*np.pi/3,2*np.pi/3])
    phases = 415*np.sqrt(2/3)*gain[:,None]*np.sin(angles)
    if case == 'imbalance':
        phases[ACTIVE,rng.integers(3)] *= rng.uniform(.68,.82)
    phases += rng.normal(0,.25,phases.shape)
    phases[gain == 0] = 0
    return phases - np.roll(phases,-1,axis=1)

def generate(ac):
    rng = np.random.default_rng(416 if ac else 12)
    name = 'synthetic_voltage_' + ('415V_AC' if ac else '12V_DC')
    cols = ['ry','yb','br'] if ac else ['dc']
    cases = CASES + ['imbalance' if ac else 'fluctuation']
    with (ROOT/(name+'.csv')).open('w',newline='') as f, (ROOT/(name+'_1s.csv')).open('w',newline='') as g:
        raw, summary = csv.writer(f), csv.writer(g)
        common = ['source','run_id','split']
        labels = ['condition','anomaly']
        raw.writerow(common+['time_ms']+[c+'_V' for c in cols]+labels)
        metrics = [c+'_rms_V' for c in cols] + (['max_deviation_pct'] if ac else ['mean_V','std_V'])
        summary.writerow(common+['second']+metrics+labels)
        for repeat in range(10):
            for i,case in enumerate(cases):
                meta = ['synthetic', repeat*6+i+1, 'train' if repeat<6 else 'validation' if repeat<8 else 'test']
                x = simulate(rng,ac,case).round(6)
                for s,block in enumerate(x.reshape(SECONDS,FS,len(cols))):
                    label = case if 2<=s<8 else 'normal'
                    raw.writerows(meta+[s*FS+j]+row+[label,int(label!='normal')]
                                  for j,row in enumerate(block.tolist()))
                    rms = np.sqrt(np.mean(block**2,axis=0))
                    if ac:
                        avg = rms.mean()
                        extra = [round(100*max(abs(rms-avg))/avg,6) if avg else '']
                    else:
                        extra = [round(block.mean(),6),round(block.std(),6)]
                    summary.writerow(meta+[s]+list(rms.round(6))+extra+[label,int(label!='normal')])

if __name__ == '__main__':
    generate(False)
    generate(True)

