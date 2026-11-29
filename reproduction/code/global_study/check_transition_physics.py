"""Independent original-physical-objective and whole-prior phase checks."""
from pathlib import Path
from itertools import product
import importlib.util
import json
import argparse

import cvxpy as cp
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('constructed_phase',HERE/'constraint_transition.py')
design=importlib.util.module_from_spec(spec)
spec.loader.exec_module(design)
SETTINGS=dict(solver='CLARABEL',tol_gap_abs=1e-11,tol_gap_rel=1e-11,tol_feas=1e-11,max_iter=500)


def minimax_on_prisms(vertices,base,E):
    z=cp.Variable(8);rho=cp.Variable()
    problem=cp.Problem(cp.Minimize(rho),[cp.sum_squares(z-y)<=rho for y in vertices])
    problem.solve(**SETTINGS)
    mixed=float(problem.value)
    values=[]
    for left,right in zip(base[:-1],base[1:]):
        lam=cp.Variable();v=cp.Variable(3);t=cp.Variable()
        center=left+lam*(right-left)+E@v
        problem=cp.Problem(cp.Minimize(t),[lam>=0,lam<=1,v>=-1,v<=1,
            *[cp.sum_squares(center-y)<=t for y in vertices]])
        problem.solve(**SETTINGS)
        assert problem.status in ['optimal','optimal_inaccurate']
        values.append(float(problem.value))
    return mixed,min(values)


def main():
    rows=[];base_instance=None;max_qp_error=0.;max_risk_error=0.;probes=0
    for offset in design.OFFSETS:
        instance,g=design.construct(offset)
        Q=np.asarray(instance['Q']);W=np.asarray(instance['W']);G=np.asarray(instance['G'])
        if base_instance is None:base_instance=instance
        for key in ['Q','G','c','source_A','source_b','source_c','source_observation',
                    'target_tariff_usd_per_kwh','load_kw','reserve_map']:
            assert np.array_equal(np.asarray(instance[key]),np.asarray(base_instance[key])),key
        dt=3.;L=np.tril(np.ones((8,8)));load=np.asarray(instance['load_kw'])
        lower=-np.minimum(4.,load);upper=np.minimum(4.,5-load)
        elo=np.full(8,4.);elo[-1]=g['terminal_min_kwh']
        A=np.vstack([-np.eye(8),np.eye(8),-dt*L,dt*L])
        b=np.r_[-lower,upper,16-elo,np.full(8,16.)]
        assert np.max(np.abs(A-instance['physical_A']))<1e-14
        assert np.max(np.abs(b-instance['physical_b']))<1e-13
        expected_Q=.04*np.eye(8)+.005*dt**2*L.T@L
        assert np.max(np.abs(Q-expected_Q))<1e-14
        assert np.max(np.abs(Q-W.T@W))<1e-14
        assert np.max(np.abs(W.T@G-.005*dt*L.T@instance['reserve_map']))<1e-14
        width=np.sum(np.abs(instance['reserve_map']),axis=1)
        assert np.min(16-width)>=4 and np.max(16+width)<=32
        src=np.full(8,-.5)
        source_margin=float(np.min(Q@src+dt*1.2-np.sum(np.abs(W.T@G),axis=1)))
        assert source_margin>0
        assert np.max(np.abs(np.linalg.svd(G,compute_uv=False)-[.5,.08,.08,.08]))<1e-13
        times=sorted(set([-1.,1.,max(-1.,min(1.,offset))]))
        base=[];vertices=[]
        h=np.sqrt(1-1/9)*.5*offset;n=g['normal'];d=(1/3)*g['tangent']+np.sqrt(1-1/9)*n
        E=.08*g['nuisance']
        u=cp.Variable(8)
        reserve=cp.Parameter(8)
        objective=.04/2*cp.sum_squares(u)+dt*instance['target_tariff_usd_per_kwh']@u+.005/2*cp.sum_squares(16+dt*L@u-reserve)
        problem=cp.Problem(cp.Minimize(objective),[A@u<=b])
        worst_error=0.
        for t in times:
            y0=instance['c']+.5*t*d+max(0.,h-.5*t*(n@d))*n
            base.append(y0)
            for signs in product([-1.,1.],repeat=3):
                v=np.r_[t,signs]
                expected=y0+E@np.asarray(signs)
                reserve.value=16+instance['reserve_map']@v
                problem.solve(**SETTINGS)
                assert problem.status in ['optimal','optimal_inaccurate']
                error=float(np.linalg.norm(W@u.value-expected,np.inf))
                assert error<3e-6,(offset,v,error)
                worst_error=max(worst_error,error);vertices.append(expected);probes+=1
        base=np.asarray(base);vertices=np.asarray(vertices)
        support=np.max((A@np.linalg.inv(W))@base.T,axis=1)+np.sum(np.abs((A@np.linalg.inv(W))@E),axis=1)
        slacks=b-support
        assert np.min(np.delete(slacks,23))>0 and slacks[23]>=-1e-12
        # This SOCP uses the actual 8-dimensional physical embedding, not the
        # design's analytic branch formula or its segment minimax function.
        R,P=minimax_on_prisms(vertices,base,E)
        analytic=design.exact_geometry(instance,g)
        risk_error=max(abs(R-analytic['mixed_risk']),abs(P-analytic['proper_risk']))
        assert risk_error<2e-8
        max_qp_error=max(max_qp_error,worst_error);max_risk_error=max(max_risk_error,risk_error)
        rows.append(dict(offset_ratio=offset,terminal_min_kwh=g['terminal_min_kwh'],
            independent_R=R,independent_P=P,independent_penalty=P-R,
            independent_excess_percent=100*(P/R-1),physical_qp_error=worst_error,
            risk_error=risk_error,minimum_other_raw_row_slack=float(np.min(np.delete(slacks,23))),
            source_fit_margin=source_margin,preferred_reserve_min=float(np.min(16-width)),
            preferred_reserve_max=float(np.max(16+width))))
    result=dict(passed=True,cases=len(rows),original_physical_objective_qp_probes=probes,
        maximum_physical_qp_error=max_qp_error,maximum_independent_risk_error=max_risk_error,
        fixed_prior_metric_context_verified=True,whole_prior_source_compatibility_verified=True,
        preferred_reserve_range_physically_bounded=True,all_other_constraint_support_checks_passed=True,
        scope='Independent physical-objective QPs and 8-dimensional prism SOCPs; floating-point validation, not interval proof.',rows=rows)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output is not None:
        if args.output.exists():raise FileExistsError('Preserve prior check reports; select a fresh output path.')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
