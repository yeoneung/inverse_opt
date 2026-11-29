"""Reproduce the complete fixed-prior battery constraint-transition study.

Install requirements-global.txt, then run with a fresh --output directory.
The default grid has 36 conditions. --powers and --offsets select a small
smoke test without changing the preserved original measurement records.
"""
from pathlib import Path
from itertools import product
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings

for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))

import numpy as np
from application_battery import serializable
from constraint_transition import OFFSETS,construct,exact_geometry
from transition_reference import run_reference
from exchange_pilot import run_exchange
from validate_research_results import validate_case,validate_source
from global_upper_gurobi import derive_projection_bounds,solve_global_upper
from projection_audit import GurobiAuditProjector
from src.multidimensional_certification import Projector,sampled_ball,distance_checks


def capture_interval(certificate,reference):
    if not reference.get('passed'):return None,None
    guard=1e-6
    lower=max(0.,reference['proper_lower']-reference['mixed_upper']-2*guard)
    upper=max(0.,reference['proper_upper']-reference['mixed_lower']+2*guard)
    if certificate>upper+2e-6:raise RuntimeError('Certificate exceeds the independent reference penalty interval.')
    capture=([certificate/upper,certificate/lower] if lower>0 else
             [certificate/upper,None] if upper>0 else None)
    return [lower,upper],capture


def localization_diagnostics(instance,geometry,reference):
    exact=exact_geometry(instance,geometry,require_localization=False)
    parameters=[np.asarray(v) for v in product([-1.,1.],repeat=instance['G'].shape[1])]
    if reference.get('passed'):
        parameters.extend(np.asarray(row['oracle']['parameter']) for row in reference['mixed_history'])
        parameters.extend(np.asarray(reference[key]['parameter']) for key in ['proper_min','proper_max'])
    projector=Projector(instance['A'],instance['b'],len(instance['c']))
    rows=set();maximum=0
    for parameter in parameters:
        response,_=projector(instance['c']+instance['G']@parameter)
        active=set(map(int,np.flatnonzero(np.abs(instance['b']-instance['A']@response)<1e-7)))-{23}
        rows.update(active);maximum=max(maximum,len(active))
    return dict(halfspace_formula_applies=exact['applies'],
        halfspace_localization_minimum_other_slack=exact['minimum_other_constraint_slack'],
        halfspace_localization_minimum_other_normalized_slack=exact['minimum_other_normalized_slack'],
        additional_active_row_indices=sorted(rows),maximum_additional_rows_active_at_one_response=maximum,
        sampled_parameters=len(parameters),maximum_forward_kkt_residual=projector.maximum_kkt_residual,
        halfspace_geometry=serializable(exact))


def deployment_case(instance,label,output,reference,*,time_limit=3.,iterations=10):
    A,b,c,G=[instance[key] for key in ['A','b','c','G']]
    source_margin=validate_source(instance)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        started=time.perf_counter()
        deployment=run_exchange(A,b,c,G,label=label,time_limit=time_limit,iterations=iterations,log_directory=output)
        deployment_done=time.perf_counter()
        checked=validate_case(deployment,A,b,c,G)
        complete=time.perf_counter()-started
    certificate=float(checked['validated_certificate'])
    interval,capture=capture_interval(certificate,reference)
    physical=np.linalg.solve(instance['W'],np.asarray(checked['validated_anchor']))
    violation=float(np.max(instance['physical_A']@physical-instance['physical_b']))
    if violation>=2e-6:raise RuntimeError('Deployment center failed physical feasibility.')
    return dict(passed=True,source_fit_margin=source_margin,deployment=deployment,
        independent_validation=checked,validated_certificate=certificate,detected=checked['detected'],
        capture_fraction_interval=capture,reference_penalty_interval=interval,
        initial_corner_queries=deployment['initial_queries'],global_calls=len(deployment['history']),
        deployment_outer_seconds=deployment_done-started,
        independent_validation_outer_seconds=complete-(deployment_done-started),
        complete_measured_seconds=complete,
        complete_stage_seconds={key:deployment[key] for key in ['geometry_seconds','initial_query_seconds',
            'anchor_seconds','distance_seconds','oracle_seconds','validation_seconds']},
        maximum_validated_anchor_physical_violation=violation,
        warning_messages=[str(value.message) for value in captured])


def refinement_case(instance,baseline,label,output,reference,*,time_limit=3.):
    if not baseline.get('passed'):raise RuntimeError('The original deployment did not pass validation.')
    A,b,c,G=[instance[key] for key in ['A','b','c','G']]
    recorded=np.asarray(baseline['independent_validation']['validated_anchor'])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        started=time.perf_counter()
        bounds=derive_projection_bounds(A,b,c,G)
        parameters=np.asarray(list(product([-1.,1.],repeat=G.shape[1])))
        for entry in baseline['deployment']['history'][:-1]:
            parameters=np.vstack([parameters,np.asarray(entry['oracle']['parameter'])])
        projector=GurobiAuditProjector(A,b)
        responses=[];multipliers=[]
        for parameter in parameters:
            response,lam=projector(c+G@parameter);responses.append(response);multipliers.append(lam)
        warm=dict(parameters=parameters,responses=np.asarray(responses),multipliers=np.asarray(multipliers),seconds=0.)
        fresh=sampled_ball(warm['responses'])
        shift=float(np.linalg.norm(fresh['anchor']-recorded))
        if shift>=2e-6:raise RuntimeError('Reconstructed deployment center changed beyond tolerance.')
        oracle=solve_global_upper(A,b,c,G,recorded,geometry=bounds,warm_data=warm,
            time_limit=time_limit,complementarity='bigm',objective_form='stationarity',
            relative_gap=1e-7,absolute_gap=1e-8,target_upper=None,
            log_path=output/(label+'_refinement.log'))
        old_upper=float(baseline['independent_validation']['transferred_global_upper'])
        upper=min(old_upper,float(oracle['upper']))
        transferred=float((np.sqrt(upper)+shift)**2)
        conic=distance_checks(G,c,A,b,fresh['anchor'])
        if conic['maximum_dual_residual']>=2e-7 or conic['maximum_distance_gap']>=2e-6:
            raise RuntimeError('Refinement conic check failed.')
        certificate=max(0.,float(fresh['variance'])+conic['adaptive_distance']**2-transferred)
        best=max(float(baseline['validated_certificate']),certificate)
        residual=float(projector.maximum_kkt_residual)
        projector.close()
        elapsed=time.perf_counter()-started
    interval,capture=capture_interval(best,reference)
    return dict(passed=True,default_detected=baseline['detected'],detected=best>1e-6,
        default_validated_certificate=baseline['validated_certificate'],new_refined_certificate=certificate,
        best_validated_certificate=best,default_capture_fraction_interval=baseline['capture_fraction_interval'],
        refined_capture_fraction_interval=capture,reference_penalty_interval=interval,
        actual_algorithm_anchor=recorded.tolist(),fresh_reconstruction_anchor=fresh['anchor'].tolist(),
        independent_reconstruction_shift=shift,extra_projection_qps=len(parameters),
        fresh_variance=float(fresh['variance']),fresh_distance=conic['adaptive_distance'],
        transferred_global_upper=transferred,extra_global_oracle=oracle,
        maximum_independent_projection_kkt_residual=residual,
        default_complete_seconds=baseline['complete_measured_seconds'],extra_complete_seconds=elapsed,
        complete_default_plus_refinement_seconds=baseline['complete_measured_seconds']+elapsed,
        initial_prior_queries=baseline['initial_corner_queries'],default_global_calls=baseline['global_calls'],
        total_global_calls=baseline['global_calls']+1,warning_messages=[str(value.message) for value in captured])


def write_json(path,value):
    path.write_text(json.dumps(serializable(value),indent=2),encoding='utf-8')


def finalize_records(output):
    """Remove machine paths from LogFile headers only, retaining hash evidence."""
    replacements=[]
    for path in sorted(output.rglob('*.log')):
        before=path.read_bytes();lines=[];count=0
        for line in before.splitlines(keepends=True):
            if line.startswith(b'Set parameter LogFile to value '):
                ending=b'\r\n' if line.endswith(b'\r\n') else b'\n' if line.endswith(b'\n') else b''
                replacement=('Set parameter LogFile to value "'+path.name+'"').encode()+ending
                if replacement!=line:count+=1;line=replacement
            lines.append(line)
        after=b''.join(lines)
        if count:
            path.write_bytes(after)
            replacements.append(dict(path=path.relative_to(output).as_posix(),lines=count,
                before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(after).hexdigest()))
    write_json(output/'log_path_redactions.json',dict(rule='Only machine-local LogFile header arguments are replaced by filenames.',files=replacements))
    files={path.relative_to(output).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
           for path in sorted(output.rglob('*')) if path.is_file() and path.name!='manifest.json'}
    write_json(output/'manifest.json',dict(files=files))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--powers',type=float,nargs='+',default=[4.,.5,1.,2.])
    parser.add_argument('--offsets',type=float,nargs='+',default=OFFSETS)
    parser.add_argument('--time-limit',type=float,default=3.)
    parser.add_argument('--reference-iterations',type=int,default=5)
    parser.add_argument('--exchange-iterations',type=int,default=10)
    args=parser.parse_args()
    if (len(set(args.powers))!=len(args.powers) or len(set(args.offsets))!=len(args.offsets) or
        not all(np.isfinite(x) and x>0 for x in args.powers) or
        not all(np.isfinite(x) for x in args.offsets) or args.time_limit<=0 or
        args.reference_iterations<1 or args.exchange_iterations<1):
        parser.error('Use unique finite conditions and positive solve budgets.')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    for name in ['reference','deployment','refinement']:(output/name).mkdir()
    protocol=dict(powers_kw=args.powers,offsets=args.offsets,conditions=len(args.powers)*len(args.offsets),
        time_limit_per_global_call_seconds=args.time_limit,reference_mixed_iterations=args.reference_iterations,
        maximum_deployment_iterations=args.exchange_iterations,initial_prior_corner_queries=16,
        uniform_extra_global_bound_calls=1,all_outcomes_retained=True,new_measured_run=True,
        scope='Reference computations and deployment costs are separate. Default deployment starts from 16 corners; uniform refinement uses only its validated anchor. All timings include the stated independent validation, excluding instance construction and file input/output.')
    write_json(output/'protocol.json',protocol)
    references=[];deployments=[];refinements=[]
    for power in args.powers:
        for offset in args.offsets:
            family='single_facet' if power==4. else 'power_stress'
            label=f'{family}_P{power:g}_s{offset:g}'.replace('-','m').replace('.','p')
            meta=dict(label=label,family=family,power_limit_kw=power,offset_ratio=offset)
            try:
                instance,geometry=construct(offset,power_limit=power)
            except Exception as exc:
                error=dict(meta,passed=False,error_type=type(exc).__name__,error=str(exc))
                references.append(error);deployments.append(error);refinements.append(error)
                write_json(output/'reference'/(label+'.json'),error)
                write_json(output/'deployment'/(label+'.json'),error)
                write_json(output/'refinement'/(label+'.json'),error)
                print(json.dumps(error),flush=True);continue
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always')
                    reference=run_reference(instance,output/'reference',label,
                        time_limit=args.time_limit,iterations=args.reference_iterations)
                reference.update(meta,geometry=serializable(geometry),
                    reference_warning_messages=[str(value.message) for value in captured])
                reference['localization_diagnostics']=localization_diagnostics(instance,geometry,reference)
            except Exception as exc:
                reference=dict(meta,passed=False,error_type=type(exc).__name__,error=str(exc))
            references.append(reference);write_json(output/'reference'/(label+'.json'),reference)
            try:
                deployment=deployment_case(instance,label,output/'deployment',reference,
                    time_limit=args.time_limit,iterations=args.exchange_iterations)
                deployment.update(meta,terminal_min_kwh=geometry['terminal_min_kwh'],reference_passed=reference['passed'])
            except Exception as exc:
                deployment=dict(meta,passed=False,error_type=type(exc).__name__,error=str(exc))
            deployments.append(deployment);write_json(output/'deployment'/(label+'.json'),deployment)
            try:
                refinement=refinement_case(instance,deployment,label,output/'refinement',reference,time_limit=args.time_limit)
                refinement.update(meta,default_passed=deployment['passed'])
            except Exception as exc:
                refinement=dict(meta,passed=False,error_type=type(exc).__name__,error=str(exc))
            refinements.append(refinement);write_json(output/'refinement'/(label+'.json'),refinement)
            print(json.dumps(dict(label=label,reference_passed=reference['passed'],
                deployment_passed=deployment['passed'],refinement_passed=refinement['passed'],
                detected=refinement.get('detected'),certificate=refinement.get('best_validated_certificate'))),flush=True)
    for name,rows in [('references',references),('deployment',deployments),('refinement',refinements)]:
        write_json(output/(name+'.json'),dict(protocol=protocol,rows=rows,
            summary=dict(conditions=len(rows),passed=sum(row['passed'] for row in rows))))
    finalize_records(output)
    print(json.dumps(dict(output=str(output),conditions=len(references),
        references_passed=sum(row['passed'] for row in references),
        deployment_passed=sum(row['passed'] for row in deployments),
        refinement_passed=sum(row['passed'] for row in refinements)),indent=2),flush=True)


if __name__=='__main__':main()
