"""Repack existing batch16 stores; preserve schedules, routes and numerical inputs."""
from pathlib import Path
import json,re,shutil,sys
src,dst=map(Path,sys.argv[1:]);dst.mkdir(exist_ok=True,parents=True)
for f in src.iterdir():
 if f.is_file():shutil.copy2(f,dst/f.name)
load=lambda n:json.loads((src/n).read_text())
smap=load('store_map.json');initial=load('initial_store.json');expected=load('expected_store.json');prog=load('prog.json')
newmap={};newinit={};maps={}
for pe,blocks in smap.items():
 off=0;nm={};ni=[];mapping=[]
 for name,(old,n) in sorted(blocks.items(),key=lambda kv:kv[1][0]):
  off=(off+1)//2*2;nm[name]=[off,n];mapping.append((old,n,off))
  ni.extend([0]*(off+n-len(ni)));ni[off:off+n]=initial[pe][old:old+n];off+=n
 newmap[pe]=nm;newinit[pe]=ni;maps[pe]=mapping
maxstore=max(map(len,newinit.values()))
def addr(pe,old):
 for a,n,b in maps[pe]:
  if a<=old<a+n:return b+old-a
 raise ValueError((pe,old))
fields={5:[2],6:[2],41:[2],43:[2],45:[2],44:[3],31:[1,2,3],33:[1,2,3],30:[1,2,3],32:[1,2,3],27:[],8:[],9:[]}
for pe,rows in prog.items():
 for row in rows:
  for i in fields[row[0]]:row[i]=addr(pe,row[i])
for pe,blocks in expected.items():
 for name,(off,v) in blocks.items():blocks[name]=[addr(pe,off),v]
layout=(src/'layout.csl').read_text()
class_sources={}
pat=r'@set_tile_code\((\d+), (\d+), "([^"]+)", (.*?)\);'
def tile(m):
 x,y,oldfile,params=m.groups();pe=y+','+x
 s=(src/oldfile).read_text()
 s=re.sub(r'mem\((\d+),',lambda q:'mem('+str(addr(pe,int(q[1])))+',',s)
 def sparse(q):return q[1]+'('+', '.join(str(addr(pe,int(q[i]))) for i in [2,3,4])+q[5]
 s=re.sub(r'(spm[mv]_(?:coo|csr))\((\d+), (\d+), (\d+)([,\)])',sparse,s)
 name=oldfile
 if name in class_sources:assert class_sources[name]==s, (pe,name)
 class_sources[name]=s;(dst/name).write_text(s)
 params=re.sub(r'\.store_words = \d+',f'.store_words = {maxstore}',params)
 return f'@set_tile_code({x}, {y}, "{name}", {params});'
layout,n=re.subn(pat,tile,layout);assert n==64
(dst/'layout.csl').write_text(layout)
s=(src/'run.py').read_text();s=re.sub(r'h, w, MAXSTORE = 8, 8, \d+',f'h, w, MAXSTORE = 8, 8, {maxstore}',s);(dst/'run.py').write_text(s)
for n,d in [('store_map.json',newmap),('initial_store.json',newinit),('expected_store.json',expected),('prog.json',prog)]:
 (dst/n).write_text(json.dumps(d))
(dst/'alignment_changes.json').write_text(json.dumps(dict(source=str(src),alignment_half_elements=2,new_maxstore=maxstore,old_maxstore=max(map(len,initial.values())),offset_maps=maps),indent=2))
print('ALIGNED',src.name,'maxstore',maxstore)
