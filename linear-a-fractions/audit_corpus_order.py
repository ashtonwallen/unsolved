"""Locate fraction runs in the raw glyph transcription, not assigned values.

Corpus layer: Robert Hogan's lineara.xyz, retaining damage markers and each
record's chronological label. A mechanically detected run is NOT automatically
an epigraphically sound numerical phrase. Results require manual review.
"""
from inspect_corpus import corpus, ROOT
from constraint_audit import CORE, Q
import json
import unicodedata as ud
from collections import Counter

SINGLE=['A','B','D','E','F','H','J','K','L','L2','L3','L4','L6','W','X','Y','OMEGA']
EXPANSIONS={chr(0x10740+i):[s] for i,s in enumerate(SINGLE)}
EXPANSIONS.update({chr(0x10751):['A','B','B'],chr(0x10752):['B','B'],
                  chr(0x10753):['D','D'],chr(0x10754):['E','Y','Y','Y'],
                  chr(0x10755):['J','E']})
VALUES={**CORE,'H':Q(1,16),'A':Q(1,24)}

def runs(text):
    current=[];start=0
    for i,char in enumerate(text+' '):
        if char in EXPANSIONS:
            if not current:start=i
            current.extend(EXPANSIONS[char])
        elif current:
            yield start,i,current
            current=[]

def main():
    records=[];counts=Counter();bad=[]
    for key,entry in corpus.items():
        text=entry.get('transcription','')
        for start,end,run in runs(text):
            if len(run)<2:continue
            row={'tablet':key,'period':entry.get('context',''),
                 'line':text[:start].count('\n')+1,'signs':run,
                 'near_damage':'𐝫' in text[max(0,start-1):end+1],
                 'single_compound_glyph':end-start==1,
                 'image_paths':entry.get('facsimileImages',[])}
            violations=[]
            for x,y in zip(run,run[1:]):
                if x!=y:
                    counts[x+'>'+y]+=1
                    if x in VALUES and y in VALUES and VALUES[x]<=VALUES[y]:
                        violations.append(x+'>'+y)
            row['preferred_order_violations']=violations
            records.append(row)
            if violations:bad.append(row)
    report={'corpus_records':len(corpus),'multi_sign_runs':len(records),
            'adjacent_distinct_pair_counts':dict(counts),
            'preferred_order_violations':bad,'runs':records,
            'warning':'Mechanical glyph adjacency only; damage, ligatures, chronology and phrase boundaries need epigraphic review.'}
    (ROOT/'output/corpus_order.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Records:',len(corpus),'multi-sign runs:',len(records))
    print('Pair counts:',dict(counts))
    print('Potential violations:',json.dumps(bad,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
