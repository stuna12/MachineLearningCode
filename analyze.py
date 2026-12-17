import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(); p.add_argument('--data',default='data/coins.csv'); p.add_argument('--out',default='results'); p.add_argument('--labels',default='results/hand_labels.csv'); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.data); d=d.dropna(subset=['name','date','adjusted_return']).copy(); d['date']=pd.to_datetime(d.date); d=d.sort_values(['date','id']).reset_index(drop=True)
if len(d)<30: raise SystemExit('Need at least 30 eligible coins for exploratory modeling; preferably several hundred.')
d['name']=d.name.astype(str); d['length']=d.name.str.len(); d['digit_fraction']=d.name.map(lambda x:sum(c.isdigit() for c in x)/max(1,len(x))); d['vowel_fraction']=d.name.map(lambda x:sum(c.lower() in 'aeiou' for c in x)/max(1,sum(c.isalpha() for c in x)))
for col in ['market_cap','volume','price0']:
    d['log_'+col]=np.log(pd.to_numeric(d[col],errors='coerce').where(lambda x:x>0))
financial=['log_'+c for c in ['market_cap','volume','price0']]
textnum=['length','digit_fraction','vowel_fraction','rule_meme']
cut=d.date.iloc[int(.8*len(d))]; train=d[d.date<cut-pd.Timedelta(days=7)].copy(); test=d[d.date>=cut].copy()
if min(len(train),len(test))<10: raise SystemExit('Not enough observations after chronological split and seven-day gap.')
financial=[c for c in financial if train[c].notna().any()]
# Fixed regularization chosen before observing test outcomes. All transformations fitted on training only.
def model(kind):
    transforms=[]
    if kind in ('financial','combined') and financial: transforms.append(('financial',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),financial))
    if kind in ('name','combined'):
        transforms += [('ngrams',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=2000,sublinear_tf=True),'name'),('name_stats',StandardScaler(),textnum)]
    return Pipeline([('features',ColumnTransformer(transforms)),('ridge',Ridge(alpha=10,solver='lsqr'))])
metrics=[]; predictions=test[['id','name','date','adjusted_return','volatility','rule_meme','category_meme']].copy(); coefs=[]
for target in ['adjusted_return','volatility']:
    tr=train.dropna(subset=[target]); te=test.dropna(subset=[target]); y=te[target].to_numpy()
    if min(len(tr),len(te))<10: continue
    models={'median':None,'name':model('name')}
    if financial: models.update({'financial':model('financial'),'combined':model('combined')})
    for name,m in models.items():
        if m is None: pred=np.full(len(te),tr[target].median())
        else:
            m.fit(tr,tr[target]); pred=m.predict(te)
            names=m['features'].get_feature_names_out(); w=m['ridge'].coef_
            coefs.extend({'target':target,'model':name,'feature':n,'coefficient':v} for n,v in zip(names,w))
        predictions.loc[te.index,target+'_'+name]=pred
        for group,mask in [('all',np.ones(len(te),dtype=bool)),('rule_meme',te.rule_meme.eq(1).to_numpy()),('rule_non_meme',te.rule_meme.eq(0).to_numpy()),('category_meme',te.category_meme.eq(1).to_numpy()),('category_non_meme',te.category_meme.eq(0).to_numpy())]:
            if mask.sum()<2: continue
            metrics.append({'target':target,'model':name,'group':group,'n':int(mask.sum()),'mae':mean_absolute_error(y[mask],pred[mask]),'rmse':np.sqrt(mean_squared_error(y[mask],pred[mask])),'r2':r2_score(y[mask],pred[mask])})
m=pd.DataFrame(metrics); m.to_csv(out/'metrics.csv',index=False); predictions.to_csv(out/'predictions.csv',index=False)
c=pd.DataFrame(coefs); c['abs_coefficient']=c.coefficient.abs(); c.sort_values('abs_coefficient',ascending=False).to_csv(out/'coefficients.csv',index=False)
summary={'eligible_n':len(d),'train_n':len(train),'test_n':len(test),'gap_excluded':len(d)-len(train)-len(test),'test_start':str(cut.date()),'financial_features':financial,'missing_market_cap':int(d.market_cap.isna().sum()),'missing_volume':int(d.volume.isna().sum()),'name_length_mean':float(d.length.mean()),'rule_meme_n':int(d.rule_meme.sum()),'category_known_n':int(d.category_meme.notna().sum())}
(out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); print(m[m.group=='all'].to_string(index=False))
d[['id','name','date','price0','price7','market_cap','volume','adjusted_return','volatility']].head(5).to_csv(out/'examples.csv',index=False)
d.groupby('rule_meme')[['adjusted_return','volatility']].agg(['count','median','mean','std']).to_csv(out/'rule_group_summary.csv')
d.dropna(subset=['category_meme']).groupby('category_meme')[['adjusted_return','volatility']].agg(['count','median','mean','std']).to_csv(out/'category_group_summary.csv')
# Calendar-week cluster bootstrap for paired error differences, descriptive only with few weeks.
rng=np.random.default_rng(42); gains=[]
for target in ['adjusted_return','volatility']:
    for baseline,challenger in [('median','name'),('financial','combined')]:
        cols=[target,target+'_'+baseline,target+'_'+challenger]
        if not set(cols).issubset(predictions): continue
        t=predictions.dropna(subset=cols).copy(); t['week']=t.date.dt.to_period('W').astype(str)
        t['base']=(t[target]-t[cols[1]]).abs(); t['new']=(t[target]-t[cols[2]]).abs(); groups=[g[['base','new']].to_numpy() for _,g in t.groupby('week')]
        if not groups or t.base.mean()==0: continue
        gain=100*(1-t.new.mean()/t.base.mean()); boots=[]
        for _ in range(1000):
            z=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);
            if z[:,0].mean()>0: boots.append(100*(1-z[:,1].mean()/z[:,0].mean()))
        lo,hi=np.percentile(boots,[2.5,97.5]) if boots else (np.nan,np.nan)
        gains.append({'target':target,'baseline':baseline,'challenger':challenger,'gain_pct':gain,'ci_low':lo,'ci_high':hi,'weeks':len(groups),'meets_5pct':gain>=5})
pd.DataFrame(gains).to_csv(out/'improvement.csv',index=False)
for target in ['adjusted_return','volatility']:
    sub=m[(m.group=='all')&(m.target==target)];
    if sub.empty: continue
    fig,ax=plt.subplots(); ax.bar(sub.model,sub.mae); ax.set_ylabel('Mean absolute error (log units)'); ax.set_title('Holdout '+target.replace('_',' ')); fig.tight_layout(); fig.savefig(out/(target+'_mae.pdf')); plt.close(fig)
fig,ax=plt.subplots(); ax.hist(d.adjusted_return,bins=40); ax.set_xlabel('Bitcoin-adjusted seven-day log return'); ax.set_ylabel('Coin count'); fig.tight_layout(); fig.savefig(out/'return_distribution.pdf'); plt.close(fig)
# Stratify by rule, supplement from the other stratum when one is small. Blind sheet omits returns and rule/category labels.
parts=[g.sample(min(75,len(g)),random_state=42) for _,g in d.groupby('rule_meme')]; selected=pd.concat(parts)
if len(selected)<min(150,len(d)):
    rest=d[~d.id.isin(selected.id)]; selected=pd.concat([selected,rest.sample(min(150-len(selected),len(rest)),random_state=42)])
selected=selected.sample(frac=1,random_state=42); sheet=Path(a.labels)
if not sheet.exists():
    blank=selected[['id','name','symbol']].copy(); blank['human_meme']=''; blank['evidence_url']=''; blank['notes']=''; sheet.parent.mkdir(parents=True,exist_ok=True); blank.to_csv(sheet,index=False)
labels=pd.read_csv(sheet,dtype={'id':str}); labels['human_meme']=pd.to_numeric(labels.human_meme,errors='coerce'); labels=labels[labels.human_meme.isin([0,1])].drop_duplicates('id'); joined=d.merge(labels[['id','human_meme','notes']],on='id')
val={}
for col in ['rule_meme','category_meme']:
    j=joined.dropna(subset=[col]);
    if len(j): val[col]={'n':len(j),'confusion_matrix':confusion_matrix(j.human_meme,j[col],labels=[0,1]).tolist(),'classification_report':classification_report(j.human_meme,j[col],labels=[0,1],output_dict=True,zero_division=0)}
(out/'validation.json').write_text(json.dumps(val,indent=2)); joined.to_csv(out/'labeled_comparison.csv',index=False)
print('Outputs written to',out,'; human labels completed:',len(joined))
