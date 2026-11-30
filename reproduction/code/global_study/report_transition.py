"""Render the fixed-prior constraint comparison from all recorded conditions.

This reads data only. It does not solve optimization problems or select a
subset based on effect size. Time measurements remain the recorded runs.
"""
from pathlib import Path
import json

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(__file__).with_name('constraint_transition_results')
POWERS=[.5,1.,2.,4.]


def read_records():
    references=json.loads((DATA/'references.json').read_text())
    deployment=json.loads((DATA/'deployment.json').read_text())
    refinement=json.loads((DATA/'refinement.json').read_text())
    refs={(float(r['power_limit_kw']),float(r['offset_ratio'])):r for r in references['rows']}
    assert len(refs)==36 and all(r['passed'] for r in refs.values())
    return refs,deployment,refinement


def reporting_bands(row):
    guard=1e-6
    rlo=max(0.,float(row['mixed_lower'])-guard);rhi=float(row['mixed_upper'])+guard
    plo=max(0.,float(row['proper_lower'])-guard);phi=float(row['proper_upper'])+guard
    assert 0<rlo<=rhi and plo<=phi
    return dict(mixed=[rlo,rhi],single=[plo,phi],
        absolute=[max(0.,plo-rhi),max(0.,phi-rlo)],
        relative_percent=[max(0.,100*(plo/rhi-1)),max(0.,100*(phi/rlo-1))],
        additional_endpoint_guard=guard)


def summary():
    refs,default,refined=read_records()
    rows=[]
    for key,row in sorted(refs.items()):
        bands=reporting_bands(row)
        rows.append(dict(power_kw=key[0],offset=key[1],terminal_kwh=row['terminal_min_kwh'],**bands))
    primary=refs[(.5,.5)]
    refined_row=next(r for r in refined['rows'] if r['power_limit_kw']==.5 and r['offset_ratio']==.5)
    bands=reporting_bands(primary)
    lower=refined_row['best_validated_certificate']
    return dict(conditions=36,all_reference_computations_passed=True,rows=rows,
        primary=dict(power_kw=.5,offset=.5,terminal_kwh=primary['terminal_min_kwh'],**bands,
            certificate=lower,capture_interval=[lower/bands['absolute'][1],lower/bands['absolute'][0]],
            certified_relative_excess_lower_percent=100*lower/refined_row['transferred_global_upper'],
            default_seconds=refined_row['default_complete_seconds'],
            refined_seconds=refined_row['complete_default_plus_refinement_seconds'],
            total_global_calls=refined_row['total_global_calls']),
        default_detections=sum(r.get('detected',False) for r in default['rows']),
        refined_detections=sum(r.get('detected',False) for r in refined['rows']),
        warnings_default=sum(len(r.get('warning_messages',[])) for r in default['rows']),
        warnings_refinement=sum(len(r.get('warning_messages',[])) for r in refined['rows']),
        maximum_refined_seconds=max(r['complete_default_plus_refinement_seconds'] for r in refined['rows']))


def render_table():
    refs,_,_=read_records()
    offsets=sorted({key[1] for key in refs})
    rows=[]
    for offset in offsets:
        terminal=refs[(4.,offset)]['terminal_min_kwh']
        cells=[f'{np.mean(reporting_bands(refs[(power,offset)])['relative_percent']):.2f}' for power in POWERS]
        rows.append(f'{offset:g} & {terminal:.3f} & '+' & '.join(cells)+r'\\')
    return r'''\begin{table}[htbp]\centering\small
\caption{Relative consistency excesses (\%) in all 36 fixed-prior battery
conditions. Columns identify converter power limits. Entries are midpoints
of independent global risk-ratio intervals, rounded to two decimals;
zero means below displayed precision. The $4$-kW column also has the exact
prediction of Corollary~\ref{cor:constraint-change}.}
\label{tab:transition-grid}
\begin{tabular}{rrrrrr}\toprule
$s$ & Terminal (kWh) & 0.5 kW & 1 kW & 2 kW & 4 kW\\\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''


def battery_figure():
    import matplotlib.pyplot as plt
    refs,_,_=read_records()
    fig,axes=plt.subplots(2,2,figsize=(119/25.4,5.1),layout='constrained')
    axes=axes.ravel()
    offsets=sorted({key[1] for key in refs})
    styles=[('#2166ac','o','-'),('#b35806','^','--'),('#287550','D','-.'),('#333333','s',':')]
    plotted=[]
    for power,(color,marker,style) in zip(POWERS,styles):
        records=[refs[(power,s)] for s in offsets]
        x=np.array([r['terminal_min_kwh'] for r in records])
        bands=[reporting_bands(r) for r in records]
        relative=np.array([b['relative_percent'] for b in bands])
        absolute=np.array([b['absolute'] for b in bands])
        for ax,values in [(axes[0],relative),(axes[1],absolute)]:
            line,=ax.plot(x,values.mean(axis=1),color=color,marker=marker,linestyle=style,
                          markersize=3,linewidth=1.2,label=f'{power:g} kW',markerfacecolor='white')
            assert np.array_equal(line.get_xdata(),x)
            assert np.array_equal(line.get_ydata(),values.mean(axis=1))
            ax.fill_between(x,values[:,0],values[:,1],color=color,alpha=.10)
        plotted.append(dict(power_kw=power,terminal_kwh=x,relative_percent=relative,absolute_penalty=absolute))
    peak=refs[(4.,.5)]['terminal_min_kwh']
    for ax in axes[:2]:
        ax.axvline(peak,color='#777777',linestyle=':',linewidth=.8)
        ax.set_xlabel('Terminal minimum (kWh)')
        ax.set_xticks([4,12,20]);ax.grid(alpha=.15)
    axes[0].set_ylabel('Relative consistency cost (%)');axes[0].set_ylim(-1,38)
    axes[1].set_ylabel('Absolute penalty');axes[1].set_ylim(-.0005,.023)
    axes[1].ticklabel_format(axis='y',style='plain',useOffset=False)
    primary=refs[(.5,.5)]
    schedules=primary['schedules'];hours=np.arange(9)*3
    for name,color,style,label in [('mixed','#2166ac','-','Mixed'),('single','#b35806','--','One objective')]:
        power=np.asarray(schedules[name]['power_kw'])
        energy=np.r_[16.,schedules[name]['soc_kwh']]
        stairs=axes[2].stairs(power,hours,color=color,linestyle=style,linewidth=1.5,label=label)
        assert np.array_equal(stairs.get_data().values,power)
        line,=axes[3].plot(hours,energy,color=color,linestyle=style,linewidth=1.5)
        assert np.array_equal(line.get_ydata(),energy)
    axes[2].set(xlabel='Hour',ylabel='Power (kW)',ylim=(-.6,.85))
    axes[2].set_yticks([-.5,0,.5]);axes[2].legend(frameon=False,fontsize=8.5,loc='upper left',handlelength=1.4)
    axes[3].set(xlabel='Hour',ylabel='Stored energy (kWh)')
    for ax in axes[2:]:ax.set_xticks([0,12,24]);ax.grid(alpha=.15)
    for ax,label in zip(axes,'abcd'):
        ax.text(0,1.02,f'({label})',transform=ax.transAxes,fontsize=10,ha='left',va='bottom')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False,fontsize=9,
               columnspacing=.7,handlelength=1.3,handletextpad=.3)
    return fig,dict(panel_mapping={'a':'relative excess across all conditions','b':'absolute penalty across all conditions',
        'c':'physical schedules at the multiple-active condition','d':'stored energy at that condition'},
        sources=['transition_references','transition_refinement'],
        data=dict(curves=plotted,predicted_peak_terminal_kwh=peak,physical_power_kw=.5,
            physical_terminal_kwh=primary['terminal_min_kwh'],reference_schedules=schedules),
        value_alignment='Every curve point and all physical schedule values are copied from the complete recorded reference grid; no selected-condition omission.')


def main():
    table=ROOT/'sections/transition_results_table.tex';table.parent.mkdir(parents=True,exist_ok=True)
    table.write_text(render_table(),encoding='utf-8')
    checks=ROOT/'verification/transition_table_values.json';checks.parent.mkdir(parents=True,exist_ok=True)
    checks.write_text(json.dumps(summary(),indent=2),encoding='utf-8')
    print('Rendered the full 36-condition transition table and metrics from recorded data.')


if __name__=='__main__':main()
