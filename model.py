import pandas as pd
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=pd.read_csv(ROOT/'data/players.csv').rename(columns={'Player':'player','Team':'team','Pos':'position','MIN':'MPG','TS%':'TS','FG%':'FG','FT%':'FT'})
# Ambiguous duplicate player/team records: retain for audit but do not rank.
p['duplicate']=p.duplicated(['player','team'],keep=False)
confs={'ACC':'BC CAL CLEM DUKE FSU GT LOU MIA NCSU ND PITT SMU STAN SYR UNC UVA VT WAKE','Big Ten':'ILL IND IU IOWA MD MICH MSU MINN NEB NU OSU ORE PSU PUR RUTG UCLA USC WASH WIS','Big 12':'ARIZ ASU BAY BYU CIN COLO HOU ISU KU KSU OKST TCU TTU UCF UTAH WVU','SEC':'ALA ARK AUB FLA UGA UK LSU MISS MSST MIZ OU SC TENN TEX TAM VAN','Big East':'BTLR CONN CREI DEP GTWN MARQ PROV HALL SJU VILL XAV'}
lookup={t:c for c,ts in confs.items() for t in ts.split()}
p['conference']=p.team.map(lookup).fillna('Other conference')
p['group']=np.where(p.team.isin(lookup),'Power 5','Non-Power 5')
for c in ['PTS','STL','BLK','AST','TOV','REB']: p[c+'40']=40*p[c]/p.MPG.where(p.MPG>0)
p['AST_TO']=p.AST*p.GP/(p.TOV*p.GP+1)
base=(p.GP>=8)&(p.MPG>=15)&(p.GP*p.MPG>=150)&~p.duplicate
weights={'scoring':{'TS':.60,'PTS40':.30,'FT':.10},'defense':{'STL40':.5,'BLK40':.5},'playmaking':{'AST_TO':.45,'AST40':.35,'TOV40':.20},'rebounding':{'REB40':1.}}
for cat,w in weights.items():
 valid=base&p[list(w)].notna().all(axis=1); n=valid.sum(); score=pd.Series(np.nan,index=p.index)
 if n>=2:
  score.loc[valid]=0.
  for k,v in w.items(): score.loc[valid]+=v*100*(p.loc[valid,k].rank(ascending=k!='TOV40')-1)/(n-1)
 p[cat+'_score']=score; p[cat+'_rank']=score.rank(ascending=False,method='min')
(ROOT/'docs').mkdir(exist_ok=True)
p.round(3).to_json(ROOT/'docs/rankings.json',orient='records')
print('Rows:',len(p),'Ranked:',{k:int(p[k+'_score'].notna().sum()) for k in weights});print(p.groupby('group').team.nunique())
