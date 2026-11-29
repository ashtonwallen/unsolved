"""Exact affine certificate for infinitely many conditional fraction systems.

For every rational t in [1/25,1/24], set A=t and H=t+1/4, keeping CORE fixed.
All constraints other than the finite candidate-value list are affine strict
inequalities, non-equalities, or identities. Checking both endpoints certifies
each throughout this interval; no floating-point or sampling inference is used.
"""
from constraint_audit import CORE, ORDER, COMBINATIONS, Q, ROOT, violations
import json

def main():
    endpoints=[Q(1,25),Q(1,24)]
    systems=[{**CORE,'A':t,'H':t+Q(1,4)} for t in endpoints]
    assert all(not violations(v,hk=True,ledger=True) for v in systems)
    conditions={}
    def positive(label,fun):
        values=[fun(v) for v in systems]
        assert min(values)>0,(label,values)
        conditions[label]=[str(x) for x in values]
    def nonzero(label,fun):
        values=[fun(v) for v in systems]
        assert values[0]*values[1]>0,(label,values)
        conditions[label]=[str(x) for x in values]
    for k in systems[0]:
        positive(k+'>0',lambda v,k=k:v[k])
        positive(k+'<1',lambda v,k=k:1-v[k])
    for a,b in ORDER+[('H','K')]:
        positive(a+'>'+b,lambda v,a=a,b=b:v[a]-v[b])
    keys=list(systems[0])
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            nonzero(a+'!='+b,lambda v,a=a,b=b:v[a]-v[b])
    for combo in COMBINATIONS+[('H','K')]:
        total=lambda v,c=combo:sum((v[k] for k in c),Q(0))
        positive('+'.join(combo)+'<1',lambda v,total=total:1-total(v))
        for k in keys:
            nonzero('+'.join(combo)+'!='+k,lambda v,total=total,k=k:total(v)-v[k])
    # The ledger is identically: 24+1/2+3/4+t = 25+(t+1/4).
    # L-series equalities are constant because the series values are fixed.
    report={'status':'exact certificate passed','A_interval':[str(t) for t in endpoints],
            'H_interval':[str(t+Q(1,4)) for t in endpoints],
            'relation':'H=A+1/4','affine_conditions_certified':len(conditions),
            'scope':'Constraints in constraint_audit.py, including HK and HT123, excluding finite value domain. Does not validate the archaeological premises.',
            'endpoint_values':conditions}
    (ROOT/'output/interval_certificate.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k!='endpoint_values'})

if __name__=='__main__':main()
