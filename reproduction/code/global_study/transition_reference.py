"""Independent global reference-risk intervals for a battery transition.

This helper performs reference calculations without using the analytic phase
formula. Its reference-center certificate is a calibration quantity, not the
runtime or output of a deployment algorithm. Install requirements-global.txt
to make the optional global solver available.
"""
from pathlib import Path
from itertools import product
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
from application_battery import checks,physical_schedule,serializable
from battery_minimax_reference import solve_restricted_witness_minimax
from global_upper_gurobi import derive_projection_bounds,solve_global_upper
from src.multidimensional_certification import Projector,sampled_ball,distance_checks


def reporting_bands(mixed_lower,mixed_upper,proper_lower,proper_upper,guard=1e-6):
    """Widen every raw endpoint uniformly while retaining the raw solver data."""
    guard=float(guard)
    if not np.isfinite(guard) or guard<0:raise ValueError('The reporting guard must be finite and nonnegative.')
    rlo=max(0.,float(mixed_lower)-guard);rhi=float(mixed_upper)+guard
    plo=max(0.,float(proper_lower)-guard);phi=float(proper_upper)+guard
    if rlo>rhi or plo>phi:raise RuntimeError('Reporting guard does not cover the raw numerical interval inversion.')
    ratios=([max(1.,plo/rhi),max(1.,phi/rlo)] if rlo>0 else None)
    return dict(mixed_risk_interval=[rlo,rhi],proper_risk_interval=[plo,phi],
        ratio_interval=ratios,
        excess_percent_interval=([100*(value-1) for value in ratios] if ratios is not None else None),
        absolute_penalty_interval=[max(0.,plo-rhi),max(0.,phi-rlo)],
        uniform_reporting_guard=guard,
        raw_mixed_interval_inversion=max(0.,float(mixed_lower)-float(mixed_upper)),
        raw_proper_interval_inversion=max(0.,float(proper_lower)-float(proper_upper)))


def run_reference(instance,output,label,time_limit=3.,iterations=5,*,reporting_guard=1e-6):
    """Compute mixed/proper risk intervals using genuine finite witnesses.

    ``output`` must not already contain this label's solver logs. All raw
    risk endpoints and solver records are returned unchanged; the additional
    ``reporting_bands`` field applies an explicit common outward guard.
    """
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if not label or Path(label).name!=label:raise ValueError('Use a simple, nonempty case label.')
    if time_limit<=0 or int(iterations)<1:raise ValueError('Use a positive solve budget and iteration count.')
    iterations=int(iterations)
    stem=output/label
    planned=[Path(str(stem)+f'_mixed_{i}.log') for i in range(iterations)]
    planned.extend([Path(str(stem)+'_proper_min.log'),Path(str(stem)+'_proper_max.log')])
    if any(path.exists() for path in planned):raise FileExistsError('Choose a fresh case label or output directory.')
    start=time.perf_counter()
    verified=checks(instance)
    A,b,c,G=[instance[key] for key in ['A','b','c','G']]
    geometry=derive_projection_bounds(A,b,c,G)
    projector=Projector(A,b,len(c))
    parameters=np.asarray(list(product([-1.,1.],repeat=instance['latent_dimension'])))
    points=[];multipliers=[]
    for parameter in parameters:
        response,lam=projector(c+G@parameter);points.append(response);multipliers.append(lam)
    warm=dict(parameters=parameters,responses=np.asarray(points),multipliers=np.asarray(multipliers),seconds=0.)
    Rlo=0.;Rhi=float('inf');best=None;history=[]
    for iteration in range(iterations):
        ball=sampled_ball(warm['responses'])
        oracle=solve_global_upper(A,b,c,G,ball['anchor'],geometry=geometry,warm_data=warm,
            time_limit=time_limit,complementarity='indicator',objective_form='stationarity',
            relative_gap=1e-7,absolute_gap=1e-8,target_upper=None,
            log_path=str(stem)+f'_mixed_{iteration}.log')
        Rlo=max(Rlo,float(ball['variance']))
        if oracle['upper']<Rhi:Rhi=float(oracle['upper']);best=ball
        history.append(dict(iteration=iteration,mixed_lower=Rlo,mixed_upper=Rhi,oracle=oracle))
        if Rhi-Rlo<=2e-6:break
        parameter=np.asarray(oracle['parameter']);response,lam=projector(c+G@parameter)
        if np.min(np.sum((warm['responses']-response)**2,axis=1))<1e-18:break
        warm['parameters']=np.vstack([warm['parameters'],parameter])
        warm['responses']=np.vstack([warm['responses'],response])
        warm['multipliers']=np.vstack([warm['multipliers'],lam])
    assert best is not None and Rlo<=Rhi+2e-6
    proper,ref_warm=solve_restricted_witness_minimax(A,b,c,G,warm['parameters'],warm['responses'],
        geometry=geometry,time_limit=time_limit,log_path=str(stem)+'_proper_min.log')
    worst=solve_global_upper(A,b,c,G,np.asarray(proper['response']),geometry=geometry,warm_data=ref_warm,
        time_limit=time_limit,complementarity='indicator',objective_form='stationarity',
        relative_gap=1e-7,absolute_gap=1e-8,log_path=str(stem)+'_proper_max.log')
    Plo=float(proper['lower']);Phi=float(worst['upper'])
    assert Plo<=Phi+2e-6
    distances=distance_checks(G,c,A,b,best['anchor'])
    reference_center_certificate=max(0.,float(best['variance'])+distances['adaptive_distance']**2-Rhi)
    schedules={name:serializable(physical_schedule(instance,response)) for name,response in
               [('mixed',best['anchor']),('single',np.asarray(proper['response']))]}
    violations={name:float(np.max(instance['physical_A']@np.asarray(schedule['power_kw'])-instance['physical_b']))
                for name,schedule in schedules.items()}
    assert max(violations.values())<2e-6
    report=dict(passed=True,terminal_min_kwh=instance['terminal_minimum_kwh'],
        source_fit_margin=instance['source_fit_margin'],physical_and_whitening_checks=verified,
        instance=serializable(instance),mixed_lower=Rlo,mixed_upper=Rhi,
        proper_lower=Plo,proper_upper=Phi,ratio_interval=[Plo/Rhi,Phi/Rlo],
        excess_percent_interval=[100*(Plo/Rhi-1),100*(Phi/Rlo-1)],
        penalty_interval=[max(0.,Plo-Rhi),max(0.,Phi-Rlo)],
        mixed_interval_width=Rhi-Rlo,proper_interval_width=Phi-Plo,
        reference_center_certificate=reference_center_certificate,
        schedules=schedules,maximum_physical_violations=violations,
        mixed_history=history,proper_min=proper,proper_max=worst,
        total_seconds=time.perf_counter()-start,
        scope='Floating-point global reference bounds. Certificate uses a computed reference center; no deployment-algorithm timing claim.')
    report['reporting_bands']=reporting_bands(Rlo,Rhi,Plo,Phi,guard=reporting_guard)
    return report
