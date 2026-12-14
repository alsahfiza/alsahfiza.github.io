"""Read approved numeric extracts. Never transmits files or publishes changes."""
from pathlib import Path
import json,math,csv,sys,os
base=Path(__file__).resolve().parents[1]
target=base/'assets/bi/metrics.json'
data=json.loads(target.read_text())
def rows():
 for key,d in data.items():
  for s in d['series']:
   for pt in s['points']:
    yield (key,s['metric'],s['unit'],pt['category']),pt
if len(sys.argv)!=3 or sys.argv[1] not in ('export','update'):
 raise SystemExit('python _bi-tools/refresh.py export|update file.csv')
file=Path(sys.argv[2])
keys=['project','metric','unit','category','value']
if sys.argv[1]=='export':
 with file.open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(keys)
  for fields,pt in rows():w.writerow([*fields,pt['value']])
else:
 expected=dict(rows())
 with file.open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f)
  if r.fieldnames!=keys:raise ValueError('Unexpected columns')
  for row in r:
   if None in row:raise ValueError('Unexpected columns')
   k=tuple(row[col] for col in keys[:-1])
   if k not in expected:raise ValueError('Unexpected or duplicate key '+str(k))
   n=float(row['value'])
   if not math.isfinite(n) or n<0 or (k[2]=='%' and n>100) or (k[2] in ['records','students','units','roles','listings'] and not n.is_integer()):raise ValueError(k)
   expected.pop(k)['value']=int(n) if n.is_integer() else n
 if expected:raise ValueError('Incomplete extract')
 for share,total,female,male,est in zip(*[s['points'] for s in data['saudi-market']['series']]):
  if total['value']!=female['value']+male['value'] or est['value']!=int(total['value']*share['value']/100+0.5) or est['value']<=0:raise ValueError('Inconsistent market series')
 if not sum(p['value'] for p in data['enrollment']['series'][0]['points']):raise ValueError('Empty enrollment')
 temp=target.with_suffix('.tmp')
 temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
 os.replace(temp,target)
