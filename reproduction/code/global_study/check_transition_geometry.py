"""Independent SOCP audit of the fixed-prior one-facet transition.

The analytic comparison is checked against separately solved finite-vertex
enclosing balls and convex minimax problems on each response prism.
"""
from pathlib import Path
from itertools import product
import json
import argparse
import math

import cvxpy as cp
import numpy as np

HERE=Path(__file__).resolve().parent
SETTINGS=dict(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10,max_iter=400)


def analytic(beta,s,eta,r=1.):
    nuisance=float(np.sum(np.square(eta)))
    if s<=-1:return r*r+nuisance,r*r+nuisance
    if s>=1:return beta*r*r+nuisance,beta*r*r+nuisance
    c=math.sqrt(beta);a=r*c*(1+s);b=r*(1-s)
    diameter2=a*a+b*b+2*c*a*b
    denom=max(a,b)+c*min(a,b)
    return diameter2/4+nuisance,diameter2*diameter2/(4*denom*denom)+nuisance


def independent_socp(beta,s,eta,r=1.):
    c=math.sqrt(beta);normal=math.sqrt(1-beta)
    knots=sorted(set([-1.,1.,max(-1.,min(1.,s))]))
    base=np.array([[r*c*t,max(r*normal*t,r*normal*s),0.,0.,0.] for t in knots])
    E=np.zeros((5,3));E[2:,:]=np.diag(eta)
    nuisance=np.asarray(list(product([-1.,1.],repeat=3)))@E.T
    vertices=np.vstack([v+nuisance for v in base])
    x=cp.Variable(5);rho=cp.Variable()
    problem=cp.Problem(cp.Minimize(rho),[cp.sum_squares(x-y)<=rho for y in vertices])
    problem.solve(**SETTINGS)
    assert problem.status in ['optimal','optimal_inaccurate']
    mixed=float(problem.value)
    proper=[]
    for left,right in zip(base[:-1],base[1:]):
        lam=cp.Variable();u=cp.Variable(3);radius=cp.Variable()
        center=left+lam*(right-left)+E@u
        problem=cp.Problem(cp.Minimize(radius),[lam>=0,lam<=1,u>=-1,u<=1,
            *[cp.sum_squares(center-y)<=radius for y in vertices]])
        problem.solve(**SETTINGS)
        assert problem.status in ['optimal','optimal_inaccurate']
        proper.append(float(problem.value))
    return mixed,min(proper)


def main():
    rows=[]
    for beta in [.04,1/9,1/3,.81]:
        c=math.sqrt(beta);balanced=(1-c)/(1+c)
        for eta in [(0.,0.,0.),(.08,.10,.12)]:
            for s in [-1.2,-1.,-.5,0.,balanced,.95,1.,1.2]:
                R,P=analytic(beta,s,eta)
                Rnum,Pnum=independent_socp(beta,s,eta)
                error=max(abs(R-Rnum),abs(P-Pnum))
                assert error<2e-7,(beta,s,eta,R,P,Rnum,Pnum)
                rows.append(dict(beta=beta,s=s,eta=list(eta),analytic_R=R,analytic_P=P,
                    independent_R=Rnum,independent_P=Pnum,maximum_error=error))
            left=np.linspace(-1,balanced,401);right=np.linspace(balanced,1,401)
            for samples,increasing in [(left,True),(right,False)]:
                values=np.array([analytic(beta,s,eta) for s in samples])
                gap=values[:,1]-values[:,0];excess=values[:,1]/values[:,0]-1
                sign=1 if increasing else -1
                assert np.min(sign*np.diff(gap))>-1e-12
                assert np.min(sign*np.diff(excess))>-1e-12
    c=(math.sqrt(17)-3)/2
    tradeoff=lambda a:(a-1)*(2-a)**2/a
    alpha=2/(1+c)
    exact_gap=2*c*c*(1-c)/(1+c)**2
    assert abs(tradeoff(alpha)-exact_gap)<1e-14
    result=dict(passed=True,independent_socp_cases=len(rows),
        maximum_absolute_risk_error=max(r['maximum_error'] for r in rows),
        offset_unimodality_checks=16,balanced_maximum_relative_price_without_nuisance=alpha,
        maximum_absolute_gap_over_angle_at_unit_r=exact_gap,
        best_angle_cosine_magnitude=c,
        scope='Independent numerical verification; analytic monotonicity still requires the written proof.',rows=rows)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output is not None:
        if args.output.exists():raise FileExistsError('Preserve prior check reports; select a fresh output path.')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
