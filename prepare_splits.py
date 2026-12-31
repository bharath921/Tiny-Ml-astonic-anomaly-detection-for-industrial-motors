"""Build separate, healthy-standardized feature sets from the checked-in CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "normalized"
LOADS = [0, 2, 4]
PARTS = ["train", "validation", "test", "excluded"]


def prepare(name, frame, features, split, fold="main"):
    dest = OUT / name / fold
    dest.mkdir(parents=True, exist_ok=True)
    x = frame[features].astype(float).copy()
    meta = frame.drop(columns=features).copy()
    # Current and temperature use separate features from the same source rows.
    meta = meta[[c for c in ["recording","window","load_Nm","source","run_id","second",
                              "condition","anomaly"] if c in meta]]
    meta["split"] = split
    train = meta.split.eq("train")
    assert train.any() and meta.loc[train,"anomaly"].eq(0).all()
    assert meta.split.isin(PARTS).all()
    if name == "415V_AC":
        col = "max_deviation_pct"
        assert x[col].isna().equals(meta.condition.eq("interruption"))
        # Undefined percentage when all line voltages are zero. Neutral z-score.
        x[col] = x[col].fillna(x.loc[train,col].mean())
    assert np.isfinite(x).all().all()
    mean = x[train].mean()
    sd = x[train].std(ddof=0)
    keep = sd > 1e-10 * np.maximum(1, mean.abs())
    cols = sd.index[keep].tolist()
    z = ((x[cols] - mean[cols]) / sd[cols]).to_numpy(dtype=np.float32)
    assert np.isfinite(z).all()
    scaler = dict(features=cols, mean=mean[cols].tolist(), scale=sd[cols].tolist(),
                  dropped_constant=sd.index[~keep].tolist(),
                  fill_undefined_z={"max_deviation_pct":0} if name=="415V_AC" else {})
    (dest/"scaler.json").write_text(json.dumps(scaler,indent=2),encoding="utf8")
    meta.to_csv(dest/"manifest.csv",index=False)
    arrays = {}
    counts = dict(sensor=name,fold=fold,features=len(cols))
    for part in PARTS:
        mask = meta.split.eq(part)
        counts[part] = int(mask.sum())
        counts[part+"_fault"] = int(meta.loc[mask,"anomaly"].sum())
        if part != "excluded":
            arrays["X_"+part] = z[mask]
            arrays["y_"+part] = meta.loc[mask,"anomaly"].to_numpy(dtype=np.int8)
    np.savez_compressed(dest/"data.npz",**arrays)
    return counts


def main():
    rows = []
    for file, sensors in [("current",{"current":"current_", "temperature":"temp"}),
                          ("vibration",{"vibration":"v"})]:
        d = pd.read_csv(ROOT/"processed"/(file+".csv"))
        for i,load in enumerate(LOADS):
            split = np.select([d.load_Nm.eq(load) & d.anomaly.eq(0),
                               d.load_Nm.eq(LOADS[(i+1)%3]),d.load_Nm.eq(LOADS[(i+2)%3])],
                              ["train","validation","test"],default="excluded")
            for name,prefix in sensors.items():
                cols = [c for c in d.columns[6:] if c.startswith(prefix)]
                rows.append(prepare(name,d,cols,split,f"train_{load}Nm"))

    d = pd.read_csv(ROOT/"processed/mic.csv")
    # Preserve the PCA time blocks. Split fault files by suffix, never by window.
    normal = np.select([d.window<35,d.window<50],["train","validation"],default="test")
    faults = np.where(d.condition.str.endswith("_03"),"validation","test")
    rows.append(prepare("mic",d,list(d.columns[6:]),np.where(d.anomaly.eq(0),normal,faults)))
    for name in ["12V_DC","415V_AC"]:
        d = pd.read_csv(ROOT/"voltage_simulation"/f"synthetic_voltage_{name}_1s.csv")
        split = d.split.mask(d.split.eq("train") & d.anomaly.eq(1),"excluded")
        rows.append(prepare(name,d,list(d.columns[4:-2]),split))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"summary.csv",index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
