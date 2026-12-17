import argparse, json, os, time, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
import requests

p=argparse.ArgumentParser()
p.add_argument('--audit',action='store_true')
p.add_argument('--limit',type=int,default=500)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--delay',type=float,default=3)
a=p.parse_args()
root=Path('data'); cache=root/'cache'; cache.mkdir(parents=True,exist_ok=True)
base='https://api.coingecko.com/api/v3'; key=os.getenv('COINGECKO_API_KEY','')
s=requests.Session(); s.headers.update({'x-cg-demo-api-key':key} if key else {})
now=pd.Timestamp.now(tz='UTC').normalize(); lower=now-pd.Timedelta(days=364)
start=max(pd.Timestamp('2025-10-01',tz='UTC'),lower+pd.Timedelta(days=14))
end=min(pd.Timestamp('2026-10-31',tz='UTC'),now-pd.Timedelta(days=8))
# Freeze the retrieval interval across restarts on the same date.
def get(path,params=None):
    params=params or {}; f=cache/(hashlib.sha256(json.dumps([path,params],sort_keys=True).encode()).hexdigest()+'.json')
    if f.exists(): return json.loads(f.read_text(encoding='utf-8'))
    for i in range(4):
        time.sleep(a.delay)
        r=s.get(base+path,params=params,timeout=45)
        if r.status_code==429 or r.status_code>=500:
            time.sleep(min(120,max(10,int(r.headers.get('Retry-After','10')) if r.headers.get('Retry-After','10').isdigit() else 10)*(i+1))); continue
        r.raise_for_status(); result=r.json(); f.write_text(json.dumps(result),encoding='utf-8'); return result
    raise RuntimeError('Retry limit reached: '+path)

def chart(cid,lo=lower,hi=end+pd.Timedelta(days=8)):
    return get(f'/coins/{cid}/market_chart/range',{'vs_currency':'usd','from':int(lo.timestamp()),'to':int(hi.timestamp())})

def series(obj,k):
    vals=obj.get(k,[])
    if not vals: return pd.Series(dtype=float)
    df=pd.DataFrame(vals,columns=['ts','v']); df['date']=pd.to_datetime(df.ts,unit='ms',utc=True).dt.normalize()
    return pd.to_numeric(df.sort_values('ts').drop_duplicates('date').set_index('date').v,errors='coerce')

def audit():
    out=[]
    tests=[('ping',lambda:get('/ping')),('active_list',lambda:get('/coins/list',{'status':'active'})),('inactive_list',lambda:get('/coins/list',{'status':'inactive'})),('history_400_days',lambda:chart('bitcoin',now-pd.Timedelta(days=400),now-pd.Timedelta(days=390))),('history_accessible',lambda:chart('bitcoin')),('categories',lambda:get('/coins/categories/list'))]
    for label,fn in tests:
        try:
            x=fn(); rec={'test':label,'status':'ok','count':len(x)}
            if isinstance(x,dict) and 'prices' in x:
                for k in ['prices','market_caps','total_volumes']:
                    v=series(x,k); rec[k+'_count']=len(v); rec[k+'_first']=str(v.index.min()) if len(v) else None; rec[k+'_first_value']=float(v.iloc[0]) if len(v) and pd.notna(v.iloc[0]) else None
            out.append(rec)
        except Exception as e: out.append({'test':label,'status':'failed','error':str(e)})
    (root/'audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
    if not any(r['test']=='ping' and r['status']=='ok' for r in out): raise SystemExit('API unavailable; check key or internet.')
    # Small random active-coin pilot reports first observable price and same-day controls.
    active=get('/coins/list',{'status':'active'}); sample=pd.DataFrame(active).sample(min(12,len(active)),random_state=a.seed)
    pilot=[]
    for row in sample.itertuples():
        try:
            c=chart(row.id); price=series(c,'prices'); price=price[(price>0)&np.isfinite(price)]
            d=price.index.min() if len(price) else None
            pilot.append({'id':row.id,'name':row.name,'first_observed':str(d),'market_cap':series(c,'market_caps').get(d,np.nan),'volume':series(c,'total_volumes').get(d,np.nan),'eligible_start':bool(d is not None and start<=d<=end)})
        except Exception as e: pilot.append({'id':row.id,'error':str(e)})
    pd.DataFrame(pilot).to_csv(root/'audit_pilot.csv',index=False)

if a.audit:
    audit(); raise SystemExit
if start>=end: raise SystemExit('No accessible overlap with study dates.')
coins=pd.DataFrame(get('/coins/list',{'status':'active'})).sort_values('id'); coins.to_csv(root/'universe.csv',index=False)
# Current category membership, NOT historical membership. Collect all pages, or mark unavailable.
memes=set(); category_ok=True
try:
    for page in range(1,201):
        rows=get('/coins/markets',{'vs_currency':'usd','category':'meme-token','per_page':250,'page':page,'order':'id_asc'})
        memes.update(r['id'] for r in rows)
        if len(rows)<250: break
    else: category_ok=False
except Exception as e:
    category_ok=False; print('Category lookup failed:',e)
if not memes: category_ok=False
btc=series(chart('bitcoin'),'prices')
coins=coins.sample(min(a.limit,len(coins)),random_state=a.seed)
coins.to_csv(root/'sample.csv',index=False)
meta={'retrieval_date':str(now.date()),'lookback_start':str(lower.date()),'eligible_start':str(start.date()),'eligible_end':str(end.date()),'universe_size':len(pd.read_csv(root/'universe.csv')),'sample_size':len(coins),'seed':a.seed,'category_lookup_complete':category_ok}
(root/'collection_metadata.json').write_text(json.dumps(meta,indent=2))
pattern=re.compile(r'doge|shib|pepe|bonk|floki|wojak|meme|inu\b|\bcat\b|\bdog\b|\bfrog\b|moon|elon',re.I)
rows=[]; log=[]
for i,row in enumerate(coins.itertuples(),1):
    try:
        c=chart(row.id); price=series(c,'prices'); price=price[(price>0)&np.isfinite(price)]
        if price.empty: raise ValueError('no_positive_prices')
        d=price.index.min()
        if not start<=d<=end: raise ValueError('first_date_outside_window')
        dates=pd.date_range(d,periods=8,freq='D'); v=price.reindex(dates); b=btc.reindex(dates)
        if v.isna().any() or b.isna().any() or (b<=0).any(): raise ValueError('missing_or_invalid_week')
        cap=series(c,'market_caps').get(d,np.nan); vol=series(c,'total_volumes').get(d,np.nan)
        ret=np.log(v.iloc[-1]/v.iloc[0]); br=np.log(b.iloc[-1]/b.iloc[0]);
        rows.append({'id':row.id,'name':row.name,'symbol':row.symbol,'date':str(d.date()),'end_date':str(dates[-1].date()),'price0':v.iloc[0],'price7':v.iloc[-1],'market_cap':cap if cap>0 else np.nan,'volume':vol if vol>0 else np.nan,'log_return':ret,'btc_return':br,'adjusted_return':ret-br,'volatility':np.log(v).diff().dropna().std(ddof=1),'rule_meme':int(bool(pattern.search(str(row.name)))),'category_meme':int(row.id in memes) if category_ok else np.nan})
        status='included'
    except ValueError as e: status=str(e)
    except Exception as e: status='api_error: '+str(e)
    log.append({'id':row.id,'status':status})
    if i%20==0 or i==len(coins):
        pd.DataFrame(log).to_csv(root/'collection_log.csv',index=False); pd.DataFrame(rows).to_csv(root/'coins.csv',index=False); print(f'{i}/{len(coins)} examined, {len(rows)} eligible',flush=True)
print('Collection finished. See data/collection_log.csv and coins.csv.')
