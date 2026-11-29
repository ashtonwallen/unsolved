"""geodiff.py SRC STAG row x TGT TTAG trow tx -> lat/lon of the same ground point in both frames' index geometry"""
import sys, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
a=sys.argv[1:]; ma=json.load(open(f'../data/nac_soft/{a[0]}_{a[1]}.json')); mb=json.load(open(f'../data/nac_soft/{a[4]}_{a[5]}.json'))
la0,lo0=rawgeo(idx[a[0]],ma,int(a[2]),int(a[3])); la1,lo1=rawgeo(idx[a[4]],mb,int(a[6]),int(a[7]))
print(f'{a[0]} says {float(la0):.4f},{float(lo0):.4f}; {a[4]} says {float(la1):.4f},{float(lo1):.4f}; tgt-src dN {(float(la1)-float(la0))*30.32:+.2f} km dE {(float(lo1)-float(lo0))*30.32:+.2f} km')
