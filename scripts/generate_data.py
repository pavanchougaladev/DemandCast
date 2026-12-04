import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def generate(days=540, skus=30, stores=3, seed=42):
    rng=np.random.default_rng(seed)
    dates=pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    rows=[]
    for si in range(stores):
        store=f"STORE{si+1:02d}"
        store_factor=rng.uniform(.8,1.3)
        for ki in range(skus):
            sku=f"SKU{ki+1:04d}"
            cat=["beverages","snacks","personal_care","household"][ki%4]
            base=rng.uniform(8,55)*store_factor
            phase=rng.uniform(0,2*np.pi)
            price=rng.uniform(15,250)
            lead=int(rng.integers(2,15))
            for t,date in enumerate(dates):
                weekly=1+0.22*np.sin(2*np.pi*t/7+phase)
                yearly=1+0.18*np.sin(2*np.pi*t/365.25+phase)
                holiday=int(date.month in [10,11,12] and date.day in [1,15,25])
                promo=int(rng.random()<0.09)
                web=max(0, 50+20*np.sin(t/19+phase)+rng.normal(0,9))
                competitor=price*rng.uniform(.92,1.08)
                demand=max(0,base*weekly*yearly*(1+0.35*promo+0.12*holiday)
                           *(1+0.002*(web-50))+rng.normal(0,base*.12))
                sales=int(round(demand))
                inventory=max(0,int(base*lead*1.5 - t%17*base*.25 + rng.normal(0,base)))
                if rng.random()<0.003: sales=int(sales*rng.uniform(2.5,4.0))
                rows.append((date,store,sku,cat,round(price,2),promo,holiday,
                             round(web,2),round(competitor,2),sales,inventory,lead))
    return pd.DataFrame(rows,columns=["date","store_id","sku_id","category","price",
        "promotion","holiday","web_trend","competitor_price","sales","inventory","lead_time_days"])
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--days",type=int,default=540); ap.add_argument("--skus",type=int,default=30)
    ap.add_argument("--stores",type=int,default=3); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--out",default=str(ROOT/"data/raw/demand_history.csv"))
    a=ap.parse_args(); df=generate(a.days,a.skus,a.stores,a.seed)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
    print(f"Generated {len(df):,} rows -> {a.out}")
