import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date
ROOT=Path(__file__).resolve().parent
p=pd.read_csv(ROOT/'data/players.csv')
required='player team conference position GP MIN PTS FGM FGA 3PM FTM FTA OREB DREB AST STL BLK TOV PF'.split()
missing=set(required)-set(p.columns)
if missing: raise ValueError(f'Missing columns: {missing}')
for c in required[4:]: p[c]=pd.to_numeric(p[c],errors='coerce').where(lambda x:x>=0)
if p.duplicated(['player','team']).any(): raise ValueError('Duplicate player/team rows')
def div(a,b): return a/b.where(b>0)
p['MPG']=div(p.MIN,p.GP)
p['TS']=100*div(p.PTS,2*(p.FGA+.44*p.FTA))
p['eFG']=100*div(p.FGM+.5*p['3PM'],p.FGA)
p['FT']=100*div(p.FTM,p.FTA)
for c in ['PTS','STL','BLK','PF','AST','TOV','OREB','DREB']: p[c+'40']=40*div(p[c],p.MIN)
p['AST_TO']=div(p.AST,p.TOV+1)
p['TOVpct']=100*div(p.TOV,p.FGA+.44*p.FTA+p.TOV)
p['REB40']=p.OREB40+p.DREB40
major={'acc','atlantic coast','atlantic coast conference','big ten','big ten conference','big 10','b10','big 12','big 12 conference','b12','sec','southeastern','southeastern conference','big east','big east conference','be'}
p['group']=p.conference.map(lambda x:'Unknown' if pd.isna(x) or not str(x).strip() else ('Power 5' if str(x).strip().lower() in major else 'Non-Power 5'))
base=(p.GP>=8)&(p.MIN>=150)&(p.MPG>=15)
weights={'scoring':{'TS':.45,'eFG':.25,'PTS40':.2,'FT':.1},'defense':{'STL40':.45,'BLK40':.45,'PF40':.1},'playmaking':{'AST_TO':.4,'AST40':.35,'TOVpct':.25},'rebounding':{'OREB40':.4,'DREB40':.4,'REB40':.2}}
for cat,w in weights.items():
    valid=base&p[list(w)].notna().all(axis=1)
    if cat=='scoring': valid &= (p.FGA>=50)&(p.FTA>=10)
    score=pd.Series(np.nan,index=p.index)
    n=valid.sum()
    if n>=2:
        score.loc[valid]=0.
        for k,v in w.items(): score.loc[valid]+=v*100*(p.loc[valid,k].rank(ascending=k not in ['PF40','TOVpct'])-1)/(n-1)
    p[cat+'_score']=score
    p[cat+'_rank']=score.rank(ascending=False,method='min')
p.round(3).to_json(ROOT/'docs/rankings.json',orient='records')
print('Rows:',len(p),'Ranked:',{k:int(p[k+'_score'].notna().sum()) for k in weights})
