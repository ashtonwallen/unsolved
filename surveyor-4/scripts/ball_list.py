"""Session 8: write the shortlist of small undatable fresh bright-halo craters near the ballistic estimate."""
import json
B=json.load(open('out/ball/cands_bright.json'))
L=[dict(id=f'c{i}',**{k:B['compact'][i][k] for k in ['lat','lon','dist_m','score']}) for i in [13,12,0,4,3,2,9]]
json.dump(L,open('out/ball/shortlist_small_fresh.json','w'),indent=1)
for x in L: print(x)
