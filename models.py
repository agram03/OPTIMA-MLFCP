from pathlib import Path
import numpy as np
import pandas as pd
import pulp
DATA=Path(__file__).parent/'data'
df=pd.read_excel(DATA/'MLFCP deterministic (V5).xlsx',sheet_name='MLFCP',header=None)
coeff=df.iloc[4,1:32].astype(float).to_numpy()
initial=df.iloc[3,1:32].astype(float).to_numpy()
A=df.iloc[6:68,1:32].apply(pd.to_numeric,errors='coerce').fillna(0).to_numpy()
rhs=df.iloc[6:68,34].astype(float).to_numpy()
names=df.iloc[6:68,0].astype(str).tolist()
relations=df.iloc[6:68,33].astype(str).str.strip().replace({'≤':'<=','≥':'>=','=':'=='}).tolist()
products=[f'P{i}' for i in range(1,13)]
def solve(resource=None, factor=1., cm=1., fc=1.):
    c=coeff.copy(); c[:12]*=cm; c[12:]*=fc
    b=rhs.copy()
    if resource is not None: b[resource]*=factor
    m=pulp.LpProblem('MLFCP',pulp.LpMaximize)
    v=[pulp.LpVariable(f'v{i}',lowBound=0,cat='Continuous' if i<12 else 'Binary') for i in range(31)]
    m+=pulp.lpSum(c[i]*v[i] for i in range(31))
    for i,rel in enumerate(relations):
        lhs=pulp.lpSum(A[i,j]*v[j] for j in range(31))
        m+= {'<=':lambda:lhs<=b[i],'>=':lambda:lhs>=b[i],'==':lambda:lhs==b[i]}[rel]()
    m.solve(pulp.HiGHS(msg=False,timeLimit=60,threads=1))
    if m.sol_status!=pulp.LpSolutionOptimal: raise RuntimeError('Solver belum membuktikan optimalitas: '+pulp.LpStatus[m.status])
    x=np.array([pulp.value(t) for t in v]); lhs=A@x
    slack=np.array([b[i]-lhs[i] if r=='<=' else lhs[i]-b[i] if r=='>=' else -abs(lhs[i]-b[i]) for i,r in enumerate(relations)])
    return dict(x=x,z=float(c@x),cm=float(c[:12]@x[:12]),fc=[float(-c[a:b]@x[a:b]) for a,b in [(12,24),(24,29),(29,31)]],validation=pd.DataFrame({'Kendala':names,'LHS':lhs,'Relasi':relations,'RHS':b,'Slack':slack,'Feasible':slack>=-1e-5}))
