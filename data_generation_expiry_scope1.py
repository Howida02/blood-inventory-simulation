"""Generate simulated operational inputs; never overwrite monthly training data.
Conditional multinomial allocation: independent equal-rate Poisson counts
conditioned on their monthly total. Equal daily probabilities and independent
supply/demand are simulation assumptions, not clinically validated patterns.
Expiry uses source shelf life and simulated collection date, except platelets.
Platelets remain in all outputs; their expiry is outside simulation scope.
Downstream expiry calculations must filter expiry_simulation_enabled == True.
Missing expiry does not mean unlimited shelf life.
"""
import argparse
import calendar
from pathlib import Path
from datetime import date, timedelta
import pandas as pd
import numpy as np


def generate(df, facility, seed=42):
    required = ['id','facility_id','year','month','blood_group','product_name',
                'units_collected_month','units_requested_month','shelf_life_days']
    if missing := set(required)-set(df.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df.loc[df.facility_id.astype(str)==facility].copy()
    if df.empty: raise ValueError('Facility not found')
    if df[required].isna().any().any(): raise ValueError('Missing required values')
    if df.id.duplicated().any(): raise ValueError('Duplicate source IDs')
    rng = np.random.default_rng(seed)
    batches, demands = [], []
    for r in df.sort_values(['year','month','id']).itertuples(index=False):
        # التحقق من الكميات ومدة التخزين قبل التوليد
        vals = [r.year,r.month,r.units_collected_month,r.units_requested_month,r.shelf_life_days]
        if any(not np.isfinite(float(v)) or float(v)!=int(v) for v in vals):
            raise ValueError(f'Invalid integer values in record {r.id}')
        y,m,supply,demand,life = map(int,vals)
        if min(supply,demand)<0 or life<=0: raise ValueError(f'Invalid quantities or shelf life: {r.id}')
        days=calendar.monthrange(y,m)[1]
        common=dict(source_record_id=r.id,facility_id=facility,year=y,month=m,
                    blood_group=r.blood_group,product_name=r.product_name,is_simulated=True)
        # افتراض المحاكاة: احتمالات متساوية للأيام، وليس بيانات يومية مرصودة.
        # Multinomial يحافظ على الإجمالي الشهري ويتيح تذبذب الكميات.
        probabilities = np.full(days, 1.0 / days)
        expiry_enabled = str(r.product_name).strip().lower() != 'platelet_concentrate'
        collected_daily = rng.multinomial(supply, probabilities)
        for i, qty in enumerate(collected_daily):
            if qty == 0:
                continue
            collected = date(y, m, i + 1)
            batches.append(dict(common, batch_id=len(batches)+1, quantity=int(qty),
                collection_date=collected, expiry_date=(collected+timedelta(days=life) if expiry_enabled else None),
                expiry_simulation_enabled=expiry_enabled,
                shelf_life_days=life, storage_temp_C=getattr(r,'storage_temp_C',None),
                cold_chain_maintained=getattr(r,'cold_chain_maintained',None)))
        # توليد الطلب بصورة مستقلة عن الجمع (افتراض قابل لاختبار الحساسية).
        daily = rng.multinomial(demand, probabilities)
        for i,qty in enumerate(daily):
            demands.append(dict(common,demand_date=date(y,m,i+1),daily_demand=int(qty)))
        assert sum(daily)==demand
    b=pd.DataFrame(batches,columns=['source_record_id','facility_id','year','month','blood_group','product_name','is_simulated','batch_id','quantity','collection_date','expiry_date','expiry_simulation_enabled','shelf_life_days','storage_temp_C','cold_chain_maintained'])
    d=pd.DataFrame(demands)
    for col,out,qty in [('units_collected_month',b,'quantity'),('units_requested_month',d,'daily_demand')]:
        expected=df.set_index('id')[col].astype(int).sort_index()
        actual=out.groupby('source_record_id')[qty].sum().reindex(expected.index,fill_value=0).astype(int)
        if not np.array_equal(expected.values,actual.values): raise AssertionError('Monthly totals mismatch')
    return df,b,d

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',help='Original dataset CSV')
    p.add_argument('--facility',required=True,help='Selected facility_id')
    p.add_argument('--out',default='generated_data')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    monthly,batches,demand=generate(pd.read_csv(a.csv),a.facility,a.seed)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    monthly.to_csv(out/'monthly_data.csv',index=False)
    batches.to_csv(out/'blood_batches.csv',index=False)
    demand.to_csv(out/'daily_demand.csv',index=False)
    print(f'Validated: {len(monthly)} monthly records, {len(batches)} batches, {len(demand)} daily demand rows')
