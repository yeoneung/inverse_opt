"""Fixed-prior battery constraint transitions and their localization test.

The reserve prior is constructed to expose a single-facet mechanism. It is a
synthetic stress test, not a calibrated tariff model. The optional power-limit
stress cases deliberately leave the regime where the closed form is exact.
"""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
from application_battery import battery_instance

BETA=1/9
RADIUS=.5
ETA=.08
OFFSETS=[-1.5,-1.,-.5,0.,.25,.5,.75,1.,1.5]


def construct(offset,power_limit=4.):
    """Return the physical/whitened instance and fixed-prior geometry.

    Across offsets only the final energy requirement changes. Across power
    stress cases only the target converter bounds change as well. Source
    data, Q, G, preferred mean, tariff, load and parameter box remain fixed.
    """
    offset=float(offset);power_limit=float(power_limit)
    if not np.isfinite(offset) or not np.isfinite(power_limit) or power_limit<=0:
        raise ValueError('Use a finite offset and a positive finite power limit.')
    instance=battery_instance(4,horizon=8,reserve_basis='cosine',
        target_power_kw=4.,reserve_amplitude_kwh=8.,terminal_min_kwh=4.)
    W=instance['W'];Q=instance['Q'];step=instance['step_hours']
    cumulative=np.tril(np.ones((8,8)))
    normal=step*np.linalg.solve(W.T,np.ones(8))
    normal_length=np.linalg.norm(normal);normal/=normal_length
    physical_timing=np.r_[np.ones(4),-np.ones(4)]
    tangent=W@physical_timing
    tangent-=normal*(normal@tangent);tangent/=np.linalg.norm(tangent)
    candidate=instance['G'][:,:3]
    candidate=candidate-normal[:,None]*(normal@candidate)[None,:]-tangent[:,None]*(tangent@candidate)[None,:]
    nuisance=np.linalg.qr(candidate)[0][:,:3]
    assert np.max(np.abs(nuisance.T@np.column_stack([normal,tangent])))<1e-12
    assert np.max(np.abs(nuisance.T@nuisance-np.eye(3)))<1e-12
    dominant=np.sqrt(BETA)*tangent+np.sqrt(1-BETA)*normal
    G=np.column_stack([RADIUS*dominant,ETA*nuisance])
    mean_power=np.full(8,-1/6)
    mean_white=W@mean_power
    tariff=-Q@mean_power/step
    preferred_linear=W.T@G
    reserve_map=np.linalg.solve(.005*step*cumulative.T,preferred_linear)
    reserve_width=np.sum(np.abs(reserve_map),axis=1)
    assert np.min(16-reserve_width)>=4 and np.max(16+reserve_width)<=32
    terminal=12+normal_length*np.sqrt(1-BETA)*RADIUS*offset
    if not 4<=terminal<=32:
        raise ValueError('This offset puts the final requirement outside 4--32 kWh.')
    instance['physical_b'][23]=16-terminal
    instance.update(c=mean_white,G=G,b=instance['physical_b'].copy(),
        target_b0=Q@mean_power,target_tariff_usd_per_kwh=tariff,
        reserve_map=reserve_map,preferred_linear=preferred_linear,
        reserve_basis='correlated_terminal_level_and_orthogonal_timing',
        reserve_parameter_basis=reserve_map.copy(),terminal_minimum_kwh=terminal)
    instance['source_gradient_radius']=np.sum(np.abs(preferred_linear),axis=1)
    instance['source_fit_margin']=float(np.min(instance['source_gradient_center']-instance['source_gradient_radius']))
    assert instance['source_fit_margin']>0
    geometry=dict(beta=BETA,radius=RADIUS,noise_width=ETA,
        offset_ratio=offset,terminal_min_kwh=terminal,mean_power=mean_power,
        mean_white=mean_white,normal=normal,tangent=tangent,nuisance=nuisance,
        normal_length=normal_length,reserve_width_kwh=reserve_width,
        latent_singular_values=np.linalg.svd(G,compute_uv=False))
    if power_limit!=4.:
        lower=-np.minimum(power_limit,instance['load_kw'])
        upper=np.minimum(power_limit,instance['grid_import_cap_kw']-instance['load_kw'])
        instance['physical_b'][:8]=-lower;instance['physical_b'][8:16]=upper
        instance.update(b=instance['physical_b'].copy(),power_lower=lower,
                        power_upper=upper,target_converter_kw=power_limit)
        # For smaller converters, the original four-kW whitened box remains a
        # conservative outer bound. Retain it to preserve the recorded cases.
        if power_limit>4.:
            positive=np.maximum(W,0.);negative=np.minimum(W,0.)
            instance['white_action_lower']=positive@lower+negative@upper
            instance['white_action_upper']=positive@upper+negative@lower
    return instance,geometry


def base_vertices(g):
    """Vertices of the counterfactual halfspace-only base response."""
    beta=g['beta'];radius=g['radius'];offset=g['offset_ratio']
    n=g['normal'];e=g['tangent'];c=g['mean_white']
    d=np.sqrt(beta)*e+np.sqrt(1-beta)*n
    h=np.sqrt(1-beta)*radius*offset
    times=[-radius,radius]
    if -1<offset<1:times.insert(1,radius*offset)
    return np.asarray([c+t*d+max(0.,h-n@(t*d))*n for t in times])


def segment_minimax(vertices,a,b):
    """Exact finite-candidate minimax on one response segment."""
    d=b-a;squared=float(d@d)
    if squared<1e-24:return float(np.max(np.sum((vertices-a)**2,axis=1))),0.
    slopes=2*(a-vertices)@d
    constants=np.sum((a-vertices)**2,axis=1)
    candidates=[0.,1.]
    candidates.extend(np.clip(-slopes/(2*squared),0.,1.))
    for i in range(len(vertices)):
        for j in range(i):
            if abs(slopes[i]-slopes[j])>1e-15:
                t=(constants[j]-constants[i])/(slopes[i]-slopes[j])
                if 0<=t<=1:candidates.append(float(t))
    values=[float(np.max(np.sum((vertices-(a+t*d))**2,axis=1))) for t in candidates]
    index=int(np.argmin(values));return values[index],float(candidates[index])


def exact_geometry(instance,g,require_localization=True):
    """Test localization over the whole parameter box, then give exact risks.

    If localization fails, the halfspace predictions remain diagnostic only.
    Actual mixed/proper risk fields are None unless ``applies`` is true.
    Raw row slacks have the units of their inequalities; normalized slacks
    divide by row norms before a geometric distance interpretation.
    """
    vertices=base_vertices(g)
    center=(vertices[0]+vertices[-1])/2
    Rline=float(np.sum((vertices[-1]-vertices[0])**2)/4)
    assert np.max(np.sum((vertices-center)**2,axis=1))<=Rline+1e-12
    branch_values=[segment_minimax(vertices,a,b) for a,b in zip(vertices[:-1],vertices[1:])]
    Pline=min(value[0] for value in branch_values)
    noise=g['nuisance'].shape[1]*g['noise_width']**2
    nuisance=g['noise_width']*g['nuisance']
    support=np.max(instance['A']@vertices.T,axis=1)+np.sum(np.abs(instance['A']@nuisance),axis=1)
    slacks=instance['b']-support
    other=np.delete(slacks,23)
    normalized=slacks/np.linalg.norm(instance['A'],axis=1)
    applies=bool(np.min(other)>1e-7 and slacks[23]>=-1e-10)
    if require_localization and not applies:
        raise ValueError('Halfspace localization fails: additional target constraints cut its response image.')
    prediction=dict(mixed_risk=Rline+noise,proper_risk=Pline+noise,
        penalty=Pline-Rline,excess_percent=100*(Pline-Rline)/(Rline+noise),
        mixed_center=center)
    return dict(applies=applies,halfspace_formula_applies=applies,
        mixed_risk=prediction['mixed_risk'] if applies else None,
        proper_risk=prediction['proper_risk'] if applies else None,
        penalty=prediction['penalty'] if applies else None,
        excess_percent=prediction['excess_percent'] if applies else None,
        mixed_center=center if applies else None,
        counterfactual_halfspace_risks=prediction,noise_energy=noise,
        minimum_other_constraint_slack=float(np.min(other)),
        minimum_other_normalized_slack=float(np.min(np.delete(normalized,23))),
        terminal_slack_min=float(slacks[23]),support_values=support,row_slacks=slacks,
        normalized_row_slacks=normalized,base_response_vertices=vertices,
        branch_minimax_values=branch_values)
