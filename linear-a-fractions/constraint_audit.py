"""Exact, conditional consistency audit of Linear A fraction hypotheses.

Not a decipherment. All arithmetic uses fractions.Fraction. The domain and
combinations below are transcribed from Corazza et al. (2021), sections 2.1,
2.4 and Table 1. The main test fixes the paper's ten preferred values, rather
than reimplementing its ranking algorithm or its full constraint solver.
"""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
DOMAIN_TEXT='5/6 2/3 1/3 1/5 1/6 3/20 1/7 1/9 1/10 1/12 1/15 1/16 1/20 1/24 1/30 1/32 1/36 1/40 1/48 1/50 1/60 1/64 1/70 1/72 1/80 1/84 1/90 1/96 1/108 1/100 1/120 1/160 1/200 1/240 1/300 1/320'
DOMAIN=tuple(map(Q,DOMAIN_TEXT.split()))
CORE={k:Q(v) for k,v in dict(J='1/2',E='1/4',F='1/8',B='1/5',D='1/6',K='1/10',L2='1/20',L3='1/30',L4='1/40',L6='1/60').items()}
# HHH and LL2 were excluded in the paper's second simulation; YY/Y are
# outside its 12-sign system. L3 L3 is the attested ligature in Table 1.
COMBINATIONS=[tuple(s.split()) for s in 'J E;D D;B B;E F;K L2;E L2;J B;J E L2;J L2;A A;D D D D;E B;E L4;E L6;F K;J A;J E B;J F;J H;J K;L2 L4;L3 L3'.split(';')]
ORDER=[('J','E'),('E','F'),('F','K'),('K','L2'),('L2','L4'),('J','A'),('J','H'),('E','B')]

def violations(v, hk=False, ledger=False, unique=True, combos=COMBINATIONS):
    out=[]
    if not all(0<x<1 for x in v.values()):out.append('values outside (0,1)')
    if v['J']!=Q(1,2) or v['E']!=Q(1,4) or v['F']!=Q(1,8):out.append('anchor')
    for a,b in ORDER+([('H','K')] if hk else []):
        if v[a]<=v[b]:out.append('order '+a+'>'+b)
    if not(v['L2']*2==v['L3']*3==v['L4']*4==v['L6']*6):out.append('L ratios')
    # Even the relaxed model keeps distinct values for distinct single signs.
    # `unique=False` relaxes only single-sign / attested-combination collisions.
    if len(set(v.values()))!=len(v):out.append('duplicate single signs')
    for combo in combos+([('H','K')] if hk else []):
        total=sum((v[k] for k in combo),Q(0))
        label='+'.join(combo)
        if total>=1:out.append(label+'>=1')
        if unique:
            for sign,value in v.items():
                if total==value:out.append(label+'='+sign)
    if ledger:
        # HT123a, *308 column, conditional on the published A reading,
        # complete list, ordinary addition, and no ancient/misreading error:
        # (8+E)+(8+J+E)+(4+A)+(4+E) = 25+H.
        lhs=Q(24)+v['J']+3*v['E']+v['A']
        rhs=Q(25)+v['H']
        if lhs!=rhs:out.append('HT123 ledger residual '+str(lhs-rhs))
    return out

def enumerate_ah(core=CORE, hk=False, ledger=False, unique=True, domain=DOMAIN):
    found=[]
    for a,h in product(domain,repeat=2):
        v={**core,'A':a,'H':h}
        if not violations(v,hk=hk,ledger=ledger,unique=unique):found.append(v)
    return found

def compact(solutions):
    return {'count':len(solutions),'H_values':sorted({str(v['H']) for v in solutions}),
            'A_values':sorted({str(v['A']) for v in solutions}),
            'assignments':[{k:str(v[k]) for k in ['A','H']} for v in solutions]}

def main():
    preferred={**CORE,'H':Q(1,16),'A':Q(1,24)}
    assert not violations(preferred)
    assert 'order H>K' in violations(preferred,hk=True)
    baseline=enumerate_ah()
    hk=enumerate_ah(hk=True)
    assert {v['H'] for v in hk}=={Q(1,7),Q(1,9)}
    for h in [Q(1,7),Q(1,9)]:
        assert not violations({**CORE,'H':h,'A':Q(1,24)},hk=True)
    ledger=enumerate_ah(ledger=True)
    both=enumerate_ah(hk=True,ledger=True)
    assert not ledger and not both
    relaxed=enumerate_ah(hk=True,ledger=True,unique=False)
    assert {(v['H'],v['A']) for v in relaxed}=={(Q(1,3),Q(1,12))}
    # Vary one of the seven non-anchor core values at a time, retaining all
    # other core values and both tablet conditions. Candidate changes to the
    # L series must still satisfy its divisive relations.
    repairs={}
    for key in ['B','D','K','L2','L3','L4','L6']:
        found=[]
        for value in DOMAIN:
            if value==CORE[key]:continue
            # The ledger and domain force H=1/3 and A=1/12; enumerate these
            # equations directly first to avoid needless 36^3 searches.
            for a,h in product(DOMAIN,repeat=2):
                if h!=a+Q(1,4):continue
                v={**CORE,key:value,'A':a,'H':h}
                if not violations(v,hk=True,ledger=True):
                    found.append({'changed_value':str(value),'A':str(a),'H':str(h)})
        if found:repairs[key]=found
    assert set(repairs)=={'D'}
    for value in [Q(1,7),Q(1,9)]:
        assert not violations({**CORE,'D':value,'H':Q(1,3),'A':Q(1,12)},hk=True,ledger=True)
    # Removing the typological domain restriction leaves a continuum, not
    # two deciphered values. This exact rational witness is outside DOMAIN.
    outside={**CORE,'H':Q(2,17),'A':Q(1,24)}
    assert outside['H'] not in DOMAIN
    assert not violations(outside,hk=True)
    outside_ledger={**CORE,'H':Q(7,24),'A':Q(1,24)}
    assert outside_ledger['H'] not in DOMAIN
    assert not violations(outside_ledger,hk=True,ledger=True)
    report={'status':'conditional consistency results; not a decipherment',
            'domain_size':len(DOMAIN),'core':{k:str(v) for k,v in CORE.items()},
            'preferred_HT34_failures':violations(preferred,hk=True),
            'preferred_HT123_failures':violations(preferred,ledger=True),
            'baseline':compact(baseline),'HT34':compact(hk),'HT123':compact(ledger),
            'both_tablets':compact(both),'both_without_single_compound_uniqueness':compact(relaxed),
            'one_core_value_repairs':repairs,
            'outside_domain_HT34_witness':{k:str(v) for k,v in outside.items()},
            'outside_domain_both_tablets_witness':{k:str(v) for k,v in outside_ledger.items()},
            'all_exact_checks_passed':True}
    (ROOT/'output/constraint_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for key,val in report.items():
        if isinstance(val,dict) and 'assignments' in val:val={k:v for k,v in val.items() if k!='assignments'}
        print(key,':',val)

if __name__=='__main__':main()
