"""Read-only verification of the complete fixed-prior constraint study.

Only NumPy and the standard library are used. No optimization solver is
imported, no recorded computation is retimed, and no canonical file is edited.
The recorded solver bounds use floating-point backoffs, not interval proofs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'code/global_study/constraint_transition_results'
POWERS=[.5,1.,2.,4.]
OFFSETS=[-1.5,-1.,-.5,0.,.25,.5,.75,1.,1.5]
GUARD=1e-6
TOL=2e-6


def close(a,b,tolerance=1e-10):
    assert np.allclose(np.asarray(a,float),np.asarray(b,float),rtol=0.,atol=tolerance),(a,b)


def index_rows(records):
    rows={}
    for row in records['rows']:
        key=(float(row['power_limit_kw']),float(row['offset_ratio']))
        assert key not in rows and row['passed'],key
        rows[key]=row
    assert set(rows)=={(power,offset) for power in POWERS for offset in OFFSETS}
    return rows


def bands(row):
    rlo=max(0.,row['mixed_lower']-GUARD);rhi=row['mixed_upper']+GUARD
    plo=max(0.,row['proper_lower']-GUARD);phi=row['proper_upper']+GUARD
    assert 0<rlo<=rhi and 0<=plo<=phi
    return dict(mixed=[rlo,rhi],single=[plo,phi],
        absolute=[max(0.,plo-rhi),max(0.,phi-rlo)],
        relative_percent=[max(0.,100*(plo/rhi-1)),max(0.,100*(phi/rlo-1))])


def capture(certificate,reference):
    interval=bands(reference)['absolute'];lower,upper=interval
    assert certificate<=upper+TOL
    if upper==0:return interval,None
    return interval,[certificate/upper,certificate/lower if lower>0 else None]


def close_optional_interval(actual,expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None and len(actual)==len(expected)
    for a,b in zip(actual,expected):
        if b is None:assert a is None
        else:close(a,b)


def feasible(instance,response):
    A=np.asarray(instance['A']);b=np.asarray(instance['b'])
    response=np.asarray(response,float)
    assert response.shape==(8,) and np.max(A@response-b)<=TOL


def oracle_checks(oracle,instance,anchor=None):
    parameter=np.asarray(oracle['parameter'],float)
    assert parameter.shape==(4,) and np.max(np.abs(parameter))<=1+2e-7
    feasible(instance,oracle['response'])
    assert oracle['maximum_kkt_residual']<=TOL
    assert oracle['independent_projection_residual']<=TOL
    assert oracle['upper']>=oracle['lower']-TOL and oracle['upper']>=0
    assert oracle['total_seconds']>=0 and oracle['threads']==1
    if anchor is not None:
        risk=float(np.sum((np.asarray(oracle['response'])-anchor)**2))
        close(risk,oracle['lower'],TOL)


def model_checks(row,baseline):
    instance=row['instance'];power=row['power_limit_kw'];offset=row['offset_ratio']
    for key in ['Q','W','G','c','physical_A','A','source_A','source_b','source_c',
                'source_observation','source_power_observation','target_tariff_usd_per_kwh',
                'source_tariff_usd_per_kwh','load_kw','reserve_map','reserve_base','preferred_linear']:
        assert np.array_equal(np.asarray(instance[key]),np.asarray(baseline[key])),key
    Q=np.asarray(instance['Q']);W=np.asarray(instance['W']);G=np.asarray(instance['G'])
    L=np.tril(np.ones((8,8)));mean=np.full(8,-1/6);load=np.asarray(instance['load_kw'])
    close(Q,.04*np.eye(8)+.005*9*L.T@L,1e-13)
    close(W.T@W,Q,1e-13)
    assert np.min(np.linalg.eigvalsh(Q))>0
    assert G.shape==(8,4) and np.linalg.matrix_rank(G)==4
    close(np.linalg.svd(G,compute_uv=False),[.5,.08,.08,.08],1e-12)
    close(instance['c'],W@mean,1e-13)
    close(instance['target_tariff_usd_per_kwh'],-Q@mean/3,1e-13)
    close(instance['target_b0'],Q@mean,1e-13)
    close(instance['preferred_linear'],W.T@G,1e-13)
    close(.005*3*L.T@np.asarray(instance['reserve_map']),W.T@G,1e-13)
    width=np.sum(np.abs(instance['reserve_map']),axis=1)
    assert np.min(16-width)>=4 and np.max(16+width)<=32
    source=np.full(8,-.5)
    margin=float(np.min(Q@source+3*np.asarray(instance['source_tariff_usd_per_kwh'])-np.sum(np.abs(W.T@G),axis=1)))
    assert margin>0
    close(margin,instance['source_fit_margin'],1e-12)
    close(margin,row['source_fit_margin'],1e-12)
    close(instance['source_observation'],W@source,1e-13)
    close(instance['source_tariff_usd_per_kwh'],np.full(8,1.2),1e-13)
    close(instance['source_c'],np.linalg.solve(W.T,-3*np.full(8,1.2)),1e-13)
    physical_rows=np.vstack([-np.eye(8),np.eye(8),-3*L,3*L])
    close(np.asarray(instance['source_A'])@W,physical_rows,1e-12)
    close(np.asarray(instance['source_b'])[:8],-source,1e-13)
    source_lower=-np.minimum(.5,load);source_upper=np.minimum(.5,5-load)
    close(instance['source_b'],np.r_[-source_lower,source_upper,np.full(8,12.),np.full(8,16.)],1e-13)
    assert np.max(np.asarray(instance['source_A'])@(W@source)-instance['source_b'])<=1e-12
    normal=3*np.linalg.solve(W.T,np.ones(8));length=np.linalg.norm(normal);normal/=length
    expected_terminal=12+length*np.sqrt(8/9)*.5*offset
    close(row['terminal_min_kwh'],expected_terminal,1e-12)
    close(instance['terminal_minimum_kwh'],expected_terminal,1e-12)
    lower=-np.minimum(power,load);upper=np.minimum(power,5-load)
    energy_lower=np.full(8,4.);energy_lower[-1]=expected_terminal
    A=np.vstack([-np.eye(8),np.eye(8),-3*L,3*L])
    b=np.r_[-lower,upper,16-energy_lower,np.full(8,16.)]
    close(instance['physical_A'],A,1e-13);close(instance['physical_b'],b,1e-12)
    close(instance['A'],A@np.linalg.inv(W),1e-12);close(instance['b'],b,1e-12)
    physical=row['physical_and_whitening_checks']
    assert physical['passed'] and physical['maximum_source_response_error']<2e-6
    assert physical['maximum_independent_whitening_error']<2e-5
    assert physical['maximum_physical_feasibility_residual']<2e-7
    for name,schedule in row['schedules'].items():
        u=np.asarray(schedule['power_kw']);assert u.shape==(8,)
        close(schedule['soc_kwh'],16+3*np.cumsum(u),1e-12)
        close(schedule['grid_import_kw'],load+u,1e-12)
        violation=float(np.max(A@u-b))
        assert violation<TOL
        close(row['maximum_physical_violations'][name],violation,1e-12)
        if name=='single':close(W@u,row['proper_min']['response'],1e-12)
    return margin,float(np.min(16-width)),float(np.max(16+width))


def reference_checks(row):
    instance=row['instance']
    assert np.all(np.isfinite([row[key] for key in ['mixed_lower','mixed_upper','proper_lower','proper_upper']]))
    assert row['mixed_history'] and row['mixed_lower']<=row['mixed_upper']+TOL
    assert row['proper_lower']<=row['proper_upper']+TOL
    close(row['mixed_lower'],max(h['mixed_lower'] for h in row['mixed_history']))
    close(row['mixed_upper'],min(h['oracle']['upper'] for h in row['mixed_history']))
    for i,entry in enumerate(row['mixed_history']):
        assert entry['iteration']==i
        oracle_checks(entry['oracle'],instance)
        assert entry['mixed_lower']<=entry['mixed_upper']+TOL
        if i:
            assert entry['mixed_lower']>=row['mixed_history'][i-1]['mixed_lower']-1e-12
            assert entry['mixed_upper']<=row['mixed_history'][i-1]['mixed_upper']+1e-12
    mixed_center=np.asarray(instance['W'])@np.asarray(row['schedules']['mixed']['power_kw'])
    best=min(row['mixed_history'],key=lambda entry:entry['oracle']['upper'])
    oracle_checks(best['oracle'],instance,mixed_center)
    proper=row['proper_min'];worst=row['proper_max']
    close(row['proper_lower'],proper['lower']);close(row['proper_upper'],worst['upper'])
    assert np.max(np.abs(proper['parameter']))<=1+2e-7
    feasible(instance,proper['response'])
    assert proper['maximum_kkt_residual']<=TOL and proper['projection_difference']<=TOL
    assert proper['lower']<=proper['validated_finite_risk']+TOL
    oracle_checks(worst,instance,np.asarray(proper['response']))
    close(row['mixed_interval_width'],row['mixed_upper']-row['mixed_lower'])
    close(row['proper_interval_width'],row['proper_upper']-row['proper_lower'])
    close(row['ratio_interval'],[row['proper_lower']/row['mixed_upper'],row['proper_upper']/row['mixed_lower']])
    close(row['excess_percent_interval'],100*(np.asarray(row['ratio_interval'])-1))
    close(row['penalty_interval'],[max(0.,row['proper_lower']-row['mixed_upper']),max(0.,row['proper_upper']-row['mixed_lower'])])
    return bands(row)


def halfspace_checks(row):
    instance=row['instance'];g=row['geometry'];s=row['offset_ratio']
    n=np.asarray(g['normal']);e=np.asarray(g['tangent']);E=np.asarray(g['nuisance'])
    frame=np.column_stack([e,n,E]);close(frame.T@frame,np.eye(5),1e-12)
    close(instance['G'],np.column_stack([.5*(e/3+np.sqrt(8/9)*n),.08*E]),1e-12)
    times=[-.5,.5]
    if -1<s<1:times.insert(1,.5*s)
    h=np.sqrt(8/9)*.5*s;c=np.asarray(instance['c']);d=e/3+np.sqrt(8/9)*n
    vertices=np.asarray([c+t*d+max(0.,h-n@(t*d))*n for t in times])
    A=np.asarray(instance['A']);b=np.asarray(instance['b'])
    support=np.max(A@vertices.T,axis=1)+np.sum(np.abs(A@(.08*E)),axis=1)
    slacks=b-support;other=np.delete(slacks,23)
    applies=bool(np.min(other)>1e-7 and slacks[23]>=-1e-10)
    diagnostics=row['localization_diagnostics']
    assert diagnostics['halfspace_formula_applies']==applies
    close(diagnostics['halfspace_localization_minimum_other_slack'],np.min(other),1e-12)
    if row['power_limit_kw']==4.:
        assert applies
        noise=3*.08**2
        if s<=-1:R=P=.25+noise
        elif s>=1:R=P=.25/9+noise
        else:
            a=.5*(1-s);bb=.5/3*(1+s)
            D2=a*a+bb*bb+2/3*a*bb;M=max(a,bb)+min(a,bb)/3
            R=D2/4+noise;P=D2**2/(4*M*M)+noise
        expected=row['exact_halfspace_product']
        close(expected['mixed_risk'],R,1e-12);close(expected['proper_risk'],P,1e-12)
        close(expected['penalty'],P-R,1e-12)
        assert row['mixed_lower']-TOL<=R<=row['mixed_upper']+TOL
        assert row['proper_lower']-TOL<=P<=row['proper_upper']+TOL
    return applies,float(np.min(other))


def deployment_checks(row,reference):
    instance=reference['instance'];raw=row['deployment'];validation=row['independent_validation']
    assert row['reference_passed'] and validation['passed']
    assert raw['p']==4 and raw['q']==8
    assert row['initial_corner_queries']==raw['initial_queries']==16
    assert row['global_calls']==len(raw['history']) and 1<=row['global_calls']<=10
    assert len(validation['anchors'])==len(raw['history'])
    for i,(entry,checked) in enumerate(zip(raw['history'],validation['anchors'])):
        assert entry['iteration']==checked['iteration']==i
        oracle_checks(entry['oracle'],instance,np.asarray(entry['anchor']))
        computed=max(0.,entry['variance']+entry['adaptive_distance']**2-entry['oracle']['upper'])
        close(entry['certificate'],computed);close(checked['recomputed_certificate'],computed,3e-6)
        close(checked['reported_variance'],entry['variance'])
        assert entry['variance']<=entry['sample_upper']+TOL
        assert checked['maximum_dual_residual']<2e-7 and checked['maximum_distance_gap']<2e-6
        assert checked['prior_violation']<2e-7 and checked['stored_response_vs_independent_QP']<2e-6
        if checked['original_anchor_has_exact_contact_representation']:
            assert checked['contact_mean_residual']<2e-7
    expected_upper=(np.sqrt(raw['history'][-1]['oracle']['upper'])+validation['anchor_shift'])**2
    close(validation['transferred_global_upper'],expected_upper)
    value=max(0.,validation['validated_variance']+validation['validated_distance']**2-expected_upper)
    close(validation['validated_certificate'],value);close(row['validated_certificate'],value)
    assert row['detected']==validation['detected']==(value>1e-6)
    feasible(instance,validation['validated_anchor'])
    u=np.linalg.solve(np.asarray(instance['W']),np.asarray(validation['validated_anchor']))
    violation=float(np.max(np.asarray(instance['physical_A'])@u-instance['physical_b']))
    assert violation<TOL;close(violation,row['maximum_validated_anchor_physical_violation'])
    interval,ratio=capture(value,reference)
    close(row['reference_penalty_interval'],interval)
    close_optional_interval(row['capture_fraction_interval'],ratio)
    close(row['deployment_outer_seconds']+row['independent_validation_outer_seconds'],row['complete_measured_seconds'],1e-12)
    close(validation['original_pipeline_seconds'],raw['total_seconds'],1e-12)
    close(validation['pipeline_and_repair_seconds'],raw['total_seconds']+validation['independent_repair_seconds'],1e-12)
    for key,value in row['complete_stage_seconds'].items():
        assert value>=0
        close(value,raw[key],1e-12)
    assert sum(row['complete_stage_seconds'].values())<=raw['total_seconds']+1e-8
    assert raw['total_seconds']<=row['deployment_outer_seconds']+1e-8
    assert row['complete_measured_seconds']>0
    return value


def refinement_checks(row,baseline,reference):
    instance=reference['instance']
    assert row['default_passed'] and row['default_detected']==baseline['detected']
    close(row['actual_algorithm_anchor'],baseline['independent_validation']['validated_anchor'],1e-13)
    shift=float(np.linalg.norm(np.asarray(row['fresh_reconstruction_anchor'])-row['actual_algorithm_anchor']))
    close(row['independent_reconstruction_shift'],shift,1e-13);assert shift<2e-6
    assert row['extra_projection_qps']==16+baseline['global_calls']-1
    oracle_checks(row['extra_global_oracle'],instance,np.asarray(row['actual_algorithm_anchor']))
    upper=min(baseline['independent_validation']['transferred_global_upper'],row['extra_global_oracle']['upper'])
    transferred=(np.sqrt(upper)+shift)**2
    close(row['transferred_global_upper'],transferred)
    new=max(0.,row['fresh_variance']+row['fresh_distance']**2-transferred)
    close(row['new_refined_certificate'],new)
    close(row['default_validated_certificate'],baseline['validated_certificate'])
    best=max(new,baseline['validated_certificate']);close(row['best_validated_certificate'],best)
    assert row['detected']==(best>1e-6)
    assert row['maximum_independent_projection_kkt_residual']<2e-6
    assert row['initial_prior_queries']==16
    assert row['default_global_calls']==baseline['global_calls']
    assert row['total_global_calls']==baseline['global_calls']+1
    close(row['default_complete_seconds'],baseline['complete_measured_seconds'],1e-12)
    close(row['complete_default_plus_refinement_seconds'],row['default_complete_seconds']+row['extra_complete_seconds'],1e-12)
    assert row['extra_complete_seconds']>=row['extra_global_oracle']['total_seconds']-1e-8
    assert row['default_complete_seconds']>0 and row['extra_complete_seconds']>0
    interval,ratio=capture(best,reference)
    close(row['reference_penalty_interval'],interval)
    close_optional_interval(row['refined_capture_fraction_interval'],ratio)
    close_optional_interval(row['default_capture_fraction_interval'],baseline['capture_fraction_interval'])
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert manifest['conditions']==36 and not manifest['canonical_measurements_retimed']
    assert manifest['original_measured_records'] and not manifest['scientific_values_modified']
    assert len(manifest['files'])==304
    expected=set(manifest['files'])|{'manifest.json'}
    actual={path.relative_to(DATA).as_posix() for path in DATA.rglob('*') if path.is_file()}
    assert actual==expected
    for name,digest in manifest['files'].items():
        path=(DATA/name).resolve();assert path.is_relative_to(DATA.resolve())
        data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==digest,name
        if path.suffix in ['.json','.jsonl','.txt','.log']:
            assert not re.search(rb'\b[A-Za-z]:[\\/]Users[\\/]',data),name
    refs_raw=json.loads((DATA/'references.json').read_text())
    default_raw=json.loads((DATA/'deployment.json').read_text())
    refined_raw=json.loads((DATA/'refinement.json').read_text())
    refs=index_rows(refs_raw);defaults=index_rows(default_raw);refined=index_rows(refined_raw)
    assert refs_raw['protocol']['all_conditions_retained']
    assert default_raw['protocol']['initial_queries']==16 and default_raw['protocol']['references_are_read_only']
    assert default_raw['protocol']['maximum_iterations']==10
    assert refined_raw['protocol']['extra_global_calls']==1 and refined_raw['protocol']['target_upper'] is None
    assert refined_raw['protocol']['all_conditions_retained'] and refined_raw['protocol']['no_new_algorithm_claim']
    baseline=refs[(4.,0.)]['instance'];local_count=0
    localization_by_power={power:[] for power in POWERS}
    for key,row in refs.items():
        family='single_facet' if key[0]==4. else 'power_stress'
        tag=lambda value:f'{value:g}'.replace('-','m').replace('.','p')
        label=f'{family}_P{tag(key[0])}_s{tag(key[1])}'
        assert row['family']==defaults[key]['family']==refined[key]['family']==family
        assert defaults[key]['label']==refined[key]['label']==label
        for category,aggregate in [('deployment',defaults[key]),('refinement',refined[key])]:
            assert json.loads((DATA/category/(label+'.json')).read_text())==aggregate
        reference_path=(DATA/'reference/exact'/f'offset_{tag(key[1])}.json' if key[0]==4. else
                        DATA/'reference/stress'/f'power_{tag(key[0])}_offset_{tag(key[1])}.json')
        individual=json.loads(reference_path.read_text())
        assert all(name in row and row[name]==value for name,value in individual.items())
        model_checks(row,baseline);reference_checks(row)
        applies,_=halfspace_checks(row);local_count+=applies
        if applies:localization_by_power[key[0]].append(key[1])
        deployment_checks(defaults[key],row);refinement_checks(refined[key],defaults[key],row)
    warnings_default=sum(len(row['warning_messages']) for row in defaults.values())
    warnings_refined=sum(len(row['warning_messages']) for row in refined.values())
    assert warnings_default==22 and warnings_refined==10
    assert sum(row['detected'] for row in defaults.values())==default_raw['summary']['detected']==22
    assert sum(row['detected'] for row in refined.values())==refined_raw['summary']['refined_detections']==22
    assert localization_by_power=={.5:[],1.:[],2.:[s for s in OFFSETS if s!=1.5],4.:OFFSETS}
    threshold=1e-6
    reference_positive={key for key,row in refs.items() if bands(row)['absolute'][0]>threshold}
    default_positive={key for key,row in defaults.items() if row['detected']}
    refined_positive={key for key,row in refined.items() if row['detected']}
    assert len(reference_positive)==22 and reference_positive==default_positive==refined_positive
    for offset in OFFSETS:
        displayed={f"{np.mean(bands(refs[(power,offset)])['relative_percent']):.2f}" for power in [1.,2.,4.]}
        assert len(displayed)==1,offset
    primary=refs[(.5,.5)];primary_refined=refined[(.5,.5)];primary_bands=bands(primary)
    diagnostic=primary['localization_diagnostics']
    assert not diagnostic['halfspace_formula_applies']
    assert diagnostic['halfspace_localization_minimum_other_slack']<0
    assert len(diagnostic['additional_active_row_indices'])>=2
    assert diagnostic['maximum_additional_rows_active_at_one_response']>=2
    certificate=primary_refined['best_validated_certificate']
    capture_band=[certificate/primary_bands['absolute'][1],certificate/primary_bands['absolute'][0]]
    relative_certificate=100*certificate/primary_refined['transferred_global_upper']
    close(np.mean(primary_bands['relative_percent']),25.02,.01)
    close(np.mean(primary_bands['absolute']),.01442,5e-6)
    close(np.mean(capture_band),.6121,.0005)
    close(relative_certificate,15.319,.003)
    close(primary_refined['complete_default_plus_refinement_seconds'],.9977204997558147,1e-12)
    report=dict(passed=True,conditions=36,hashed_artifacts=304,
        fixed_source_prior_and_known_metric_verified=True,full_latent_rank=4,
        individual_reference_and_deployment_records_match_aggregates=True,
        source_whole_box_optimality_verified=True,preferred_reserve_bounds_verified=True,
        all_reference_physical_schedules_feasible=True,
        endpoint_reporting_guard=GUARD,single_facet_exact_formula_cases=9,
        whole_prior_localization_cases=local_count,default_detections=22,refined_detections=22,
        localization_offsets_by_power={f'{power:g}':offsets for power,offsets in localization_by_power.items()},
        reference_lower_bound_positive_conditions=len(reference_positive),
        detection_threshold=threshold,all_reference_lower_bound_positive_conditions_detected=True,
        one_two_four_kw_displayed_relative_excesses_agree=True,
        uniform_extra_global_calls_per_condition=1,actual_algorithm_anchors_used_in_all_refinements=True,
        corner_initialization_queries=16,no_supplied_reference_center_in_recorded_protocol=True,
        warnings_retained=dict(default=warnings_default,refinement=warnings_refined),
        primary=dict(power_kw=.5,offset=.5,terminal_kwh=primary['terminal_min_kwh'],
            halfspace_formula_applies=False,maximum_additional_simultaneously_active_rows=diagnostic['maximum_additional_rows_active_at_one_response'],
            relative_excess_percent_interval=primary_bands['relative_percent'],absolute_penalty_interval=primary_bands['absolute'],
            refined_capture_fraction_interval=capture_band,certified_relative_excess_lower_percent=relative_certificate,
            complete_default_plus_refinement_seconds=primary_refined['complete_default_plus_refinement_seconds'],
            total_global_calls=primary_refined['total_global_calls']),
        solver_imported=False,canonical_files_edited=False,recorded_measurements_retimed=False,
        scope='Saved records, exact support/formula checks, bound arithmetic and timing integrity; floating-point solver bounds, not interval proofs.')
    if args.output:
        destination=args.output.resolve()
        assert not destination.is_relative_to(DATA.resolve()),'Keep canonical result files read-only.'
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
