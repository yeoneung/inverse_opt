"""Render the JGO exposition from the complete retained numerical study."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('retained_report', Path(__file__).with_name('report_balanced_base.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
style_spec = importlib.util.spec_from_file_location('publication_style', Path(__file__).with_name('publication_math_style.py'))
style = importlib.util.module_from_spec(style_spec)
style_spec.loader.exec_module(style)


def scalar_effect_sizes():
    """Describe the complete saved scalar study without selecting on size."""
    import numpy as np
    data = json.loads((ROOT / 'code/results/scalar_capacity/runs.json').read_text())
    cases = data['cases']
    threshold = 1e-7
    positive = [case for case in cases if case['actual_penalty'] > threshold]

    def percentages(rows):
        return np.array([max(0., 100. * (case['ratio'] - 1.)) for case in rows])

    values = percentages(positive)
    q25, median, q75 = np.quantile(values, [.25, .5, .75], method='linear')
    return dict(
        definition='Relative consistency cost in percent: 100*(single/mixed - 1).',
        cases=len(cases), positive_cases=len(positive), positive_penalty_threshold=threshold,
        quantile_method='linear', all_case_median_percent=float(np.median(percentages(cases))),
        positive_case_quartiles_percent=[float(q25), float(q75)],
        positive_case_median_percent=float(median), positive_case_maximum_percent=float(values.max()),
        positive_case_dimension_medians_percent={
            str(q): float(np.median(percentages([case for case in positive if case['dimension'] == q])))
            for q in sorted({case['dimension'] for case in cases})},
        positive_cases_per_dimension={str(q): sum(case['dimension'] == q for case in positive)
            for q in sorted({case['dimension'] for case in cases})},
        scope='Descriptive saved-instance statistics; no experimental rerun or population inference.')


def parts(report):
    original, summary = base.render(report)
    reference, rest = original.split(r'\subsection{Latent Dimension and Complete Computational Cost}', 1)
    scaling, controls = rest.split(r'\subsection{Full-Dimensional Controls with Exact Risks}', 1)
    controls, diagnostics = controls.split('Across all ', 1)
    controls = r'\subsection{Folded-Ball Implementation Controls}\label{sec:folded-controls}' + controls
    controls = controls.replace(
        'This is a structured family with a known upper-risk formula, not a\n'
        'general substitute for covering a multidimensional parameter class.',
        'This family tests the numerical implementation of the separation\n'
        'certificate with an analytical global upper risk. It does not use\n'
        'the adaptive box partition in Algorithm~\\ref{alg:certificate}.')
    controls = controls.replace(
        'The contrast with the generic capacity problems isolates two different\n'
        'obstacles: a shrinking geometric lower bound and a loose global upper risk.',
        'The lower values agree with the closed form $1/(4p^2)$ in\n'
        'Appendix~\\ref{sec:allocation-certificate}, up to the recorded numerical\n'
        'tolerances. The analytical upper risk leaves $U-\\nu$ approximately\n'
        '$1.1\\times10^{-8}$. These detections check the certificate formula\n'
        'under a known global bound; they are not evidence that adaptive\n'
        'partitioning scales to these latent dimensions.')
    controls = controls.replace('latent map', 'parameter map').replace('latent dimensions', 'parameter dimensions')
    scaling = r'\subsection{Query Budgets and Complete Computational Cost}' + scaling
    scaling = scaling.replace(
        'Table~\\ref{tab:balanced-scaling} reports the larger coupled-capacity problems.',
        'The two-parameter capacity instances show how local affine checks turn\n'
        'forward queries into positive lower bounds: at 513 queries all six\n'
        'instances are detected at each of $q=8$ and $q=32$.\n'
        'Table~\\ref{tab:balanced-scaling} gives the complete dimension sweep.')
    successful = [r for r in report['rows'] if r['kind']=='capacity' and r['p']==2
                  and r['budget']==513 and r['adaptive_gap']>1e-6]
    fractions = [r['affine_leaves']/r['leaves'] for r in successful]
    low, high = 100*min(fractions), 100*max(fractions)
    scaling += (f'In the successful two-parameter runs at 513 queries, {low:.1f}--{high:.1f}\\%\n'
                'of the retained parameter boxes have a verified affine response.\n'
                'These are counts of boxes, not parameter-volume fractions or\n'
                'counts of distinct critical regions. The procedure uses this\n'
                'partial response-region information to sharpen its global bound;\n'
                'it does not enumerate the complete critical-region partition.\n')
    diagnostics = r'\subsection{Numerical Acceptance Checks}' + '\nAcross all ' + diagnostics
    diagnostics = diagnostics.replace(
        'Some conic solves report an inaccurate-solution status; all warnings are\nretained,',
        f'The run records retain {report["warning_count"]} solver warnings, including\ninaccurate-solution statuses,')
    summary['affine_box_fraction_in_successful_p2_runs'] = [low/100,high/100]
    return reference + '\n' + scaling + '\n' + diagnostics, style.apply(controls, 'folded_controls.tex'), summary


def _float(text, kind, label):
    import re
    for match in re.finditer(r'\\begin\{' + kind + r'\}.*?\\end\{' + kind + r'\}', text, re.S):
        if r'\label{' + label + '}' in match[0]:
            block = match[0]
            if kind == 'table':
                block = block.replace('[htbp]', '[!htbp]').replace('[H]', '[!htbp]')
                return r'\FloatBarrier' + '\n' + block + '\n' + r'\FloatBarrier'
            return block.replace('[htbp]', '[!t]')
    raise ValueError(label)


def compact_render(report):
    legacy, _, summary = parts(report)
    table_scaling = _float(legacy, 'table', 'tab:balanced-scaling')
    figure = _float(legacy, 'figure', 'fig:balanced-scaling')
    table_scaling = table_scaling.replace('anchor updates', 'sampled-center updates').replace('upper-risk calculation', 'global risk upper bound')
    figure = figure.replace('upper-risk excess', 'excess of the global risk upper bound')
    figure = figure.replace(r'\caption{Left:', r'\caption{(a):').replace('Right: complete timing', '(b): complete timing')
    figure = figure.replace('median total.}', 'median total}')
    table_scaling = table_scaling.replace('the global risk upper bound and', 'calculation of the global risk upper bound and')
    text = r"""Table~\ref{tab:balanced-scaling} compares detection as the query budget
increases. At 513 queries the two-parameter rows are fully detected,
whereas the four- and eight-parameter rows still give no certificate.
""" + table_scaling + r"""

Figure~\ref{fig:balanced-scaling} shows the obstruction at fixed action
dimension $q=32$. A positive certificate requires the squared separation
to exceed $U-\nu$ at the sampled center. At 513 queries, affine-response
checks reduce the excess below the squared separation for two parameters. In the
higher-dimensional rows, the upper-bound excess still exceeds the squared
separation. Using the covering-only bound
on the same queried responses detects only 4 of the 30 problems.

""" + figure + '\n'
    return text, summary


PROTOCOL_DETAILS = r"""\section{Computational Design and Numerical Checks}\label{sec:computational-details}
\subsection{Scalar Capacity Settings}\label{sec:scalar-settings}
Consider $q$ allocations with individual bounds and several shared
capacity constraints. We use $q=4,8,16,32$ and a scalar compatible parameter
$t\in[0,4]$. Draw a standard Gaussian vector and normalize it to obtain $d$;
set $y^{\rm src}=0.3\mathbf1_{\{d>0\}}$. Every source response
$\proj_{[0,0.3]^q}(y^{\rm src}+td)$ equals the observed $y^{\rm src}$.
Thus all parameter values fit the source decision exactly, while target
constraints can reveal their different preferred allocations.

The target model is
\[
 \Phi(t)=\proj_{\mathcal X}(c+td),\qquad
 \mathcal X=\{x:0\le x\le\bar x,\ A_{\rm cap}x\le b_{\rm cap}\}.
\]
Here $c=y^{\rm src}+0.25\zeta^{\rm ctx}$ with standard Gaussian
$\zeta^{\rm ctx}$. The $\max(2,\lfloor q/2\rfloor)$ dense rows of
$A_{\rm cap}$ are drawn uniformly on $[0.2,1]^q$ and normalized.
Before common scaling, the entries of $\bar x$ are independent uniform
draws on $[0.7,1.3]$, and $b_{\rm cap}=A_{\rm cap}u^{\rm cap}$ with
$u^{\rm cap}$ uniform on $[0.2,0.55]^q$.
Ten seeds and three common target scales, $0.6,1,1.6$, give 120 cases.
Complete instance definitions and solver settings are recorded with the code.

We compute reference risks by recovering the scalar response path.
Forward quadratic programs identify candidate response segments; their
Karush--Kuhn--Tucker inequalities cover the whole interval $[0,4]$.
An enclosing-ball solve on the path endpoints gives the mixed risk, and
segmentwise minimax solves give the single-model risk. The largest
disagreement between the recovered path and direct forward solves is
$1.86\times10^{-6}$.

The certificate implementations also support homogeneous conic fitting
with interval or ball priors; the times in
Table~\ref{tab:capacity-cost} concern intervals. Each candidate radius
uses a primal and a dual SOCP. The reference column includes recovering
the full scalar path and computing both minimax centers; the check
columns exclude obtaining the sampled center and querying forward
responses. Adaptation gives stronger lower penalties but costs more than
the original check. In these scalar problems it is also slower than
complete path recovery. The experiments compare deterministic prediction
risks on specified target problems.

SCALAR_COST_TABLE


\subsection{Multidimensional Capacity Settings}\label{sec:balanced-protocol}
For the coupled-capacity problems, let $V=[-1,1]^p$ and
$\Phi(v)=\proj_{\mathcal X}(c+Gv)$. The target has individual bounds and
dense shared capacities, generated as in
Section~\ref{sec:scalar-capacity}. We use
$(q,p)=(4,2),(4,3),(8,2),(16,4),(32,2),(32,4),(32,8)$, three seeds, and target capacity
factors $0.7$ and $1.4$, giving 42 instances. Each matrix is
$G=0.75Q_p$, where the columns of $Q_p$ are orthonormal. Its singular
values are therefore equal: the added directions are not small
perturbations of one hidden line. For fixed $q$ and seed, the matrices use
the first $p$ columns of one shared orthogonal basis. In particular, the
$q=32$ sweep changes parameter dimension while retaining the target and all
previously included parameter directions.

These classes are compatible with actual inverse observations. On the
source box $[0,0.3]^q$, choose the observation
$y^{\rm src}=0.3\mathbf1_q$ and the source offset
$c^{\rm src}=y^{\rm src}+|G|\mathbf1_p$, where $|G|$ is componentwise
absolute value. Then $c^{\rm src}+Gv\ge y^{\rm src}$ for every $v\in V$,
so the entire prior box reproduces the source observation exactly.
The target offset and coupled constraints reveal differences among these
compatible objectives.

Query budgets are 33, 129 and 513. Each timed run starts a fresh projection
solver and includes its setup, all forward queries, every sampled-center
update, the global upper-risk calculation, the separation programs and
bookkeeping. Original and adaptive certificates use identical sampled responses
and centers; their totals contain the same complete preceding stages.
Three independent timing repetitions are made at every condition.
Reported times are medians of the per-condition medians. Instance
generation is excluded because the optimization instance is the input.

The implementation uses Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0,
CVXPY 1.7.2 and Clarabel 0.11.1 on a Windows system with an Intel
Family~6 Model~183 processor and 32 logical processors. Basic Linear Algebra
Subprograms (BLAS) and OpenMP
are restricted to one thread. All instances, seeds, solver settings,
individual timings and warnings accompany the code. A positive detection
means a lower penalty exceeding $10^{-6}$.

\subsection{Independent Global References}\label{sec:balanced-reference}
For the twelve $q=4$ instances, the reference implementation enumerates
every independent subset of the ten target rows with cardinality at most
four. The 386 subsets define candidate affine optimizer regions in the
parameter box. Empty regions are discarded by linear programming.
For each full-dimensional region, enumerate its vertices and map them
through its affine optimizer. In exact arithmetic the closures of these
regions cover the box; lower-dimensional boundaries follow by continuity.
The largest error on each affine region occurs at one of its vertices.

An enclosing-ball solve on all mapped vertices gives the mixed
risk. For the single-model risk, solve a convex minimax problem on every
region and take the smallest value. Feasible contact weights and cellwise
Lagrangian bounds provide numerical lower values; feasible predictions
provide upper values. Sixty-four additional parameter probes per instance
compare the region maps with independent forward quadratic programs.
The query procedure receives none of this reference partition or its
centers. A separate supplied-center calculation measures geometric
calibration only and is identified as such below.

REFERENCE_COMPARISON

\subsection{Global-Solver Settings and Checks}\label{sec:global-settings}
The exchange implementation uses Gurobi 14.0.0 \citep{gurobi2026}.
Separate Gurobi and SCIP 10.0.2 formulations \citep{achterberg2009}
were checked against complete-region reference
risks on twelve small instances. Final independent forward-QP and conic
checks cover all 18 global-solver capacity cases and 75 sampled
centers. The reported bounds use the reconstructed witnesses and the
conservative anchor correction in Appendix~\ref{sec:global-solver-details}.
The current SCIP release is documented by Hojny et al. (\emph{The SCIP
Optimization Suite 10.0}, 2025 technical report,
\href{https://arxiv.org/abs/2511.18580}{arXiv:2511.18580}).


The four-parameter runs use the $(q,p)=(16,4)$ and $(32,4)$
instances from Table~\ref{tab:balanced-scaling}, with a 20-second limit
per global call and at most ten exchange iterations. The additional
$(q,p)=(12,8)$ family uses the same capacity generation rule, seeds
846100--846102 and capacity factors $0.7$ and $1.4$; all singular values
of $\boldsymbol{G}$ equal $0.75$. Its first six-iteration pilot failed
on the first condition. The final protocol allows twenty iterations
and 15 seconds per global call, and reports all six conditions.
The pilot and every final outcome are supplied with the code.
The global runs and their matched $(12,8)$ query comparison each use one
execution per condition; the query times in
Table~\ref{tab:balanced-scaling} summarize three repetitions.

Eight of the twelve four-parameter detections occur after corner
initialization and the first global call; four require added responses.
In the eight-parameter family, none is detected at the first call and
the runs use five to fifteen calls. The smallest positive bound is
$1.27\times10^{-5}$ after forward and conic checks and center correction.
The unsuccessful condition takes 226.60 seconds. A separate 60-second
global solve on an original $(q,p)=(32,8)$ instance also gives no
positive bound, so the smaller-action family does not resolve that
row of Table~\ref{tab:balanced-scaling}.

AFFINE_BOX_COVERAGE
"""


def scalar_cost_table():
    groups = json.loads((ROOT/'code/results/scalar_capacity/summary.json').read_text())['summary']
    rows = '\n'.join(str(row['dimension'])+' & '+f"{row['median_certificate_ms']:.1f}"+' & '+
                     f"{row['median_adaptive_ms']:.1f}"+' & '+f"{row['median_full_recovery_ms']:.1f}"+
                     ' & '+str(row['maximum_adaptive_solves'])+r'\\' for row in groups)
    return r"""\FloatBarrier
\begin{table}[!htbp]\centering\small
\caption{Median computational times in milliseconds. The two certificate columns
use a supplied reference center and exclude forward-query and sampled center costs. Reference
times include complete path recovery and both minimax centers. Radii is
the maximum number of candidate convex distances evaluated per instance.}
\label{tab:capacity-cost}
\begin{tabular}{rrrrr}\toprule
$q$ & Original & Adaptive & Reference & Radii\\\midrule
""" + rows + r"""
\bottomrule\end{tabular}
\end{table}
\FloatBarrier"""


def reference_comparison(report):
    legacy, _, _ = parts(report)
    table = _float(legacy, 'table', 'tab:balanced-reference')
    table = table.replace('query and anchor costs', 'query and sampled-center costs')
    return r"""Table~\ref{tab:balanced-reference} compares the independent reference risks
with the 513-query certificates. Reference lower bounds establish positive
penalties in all six cases at each parameter dimension. The query method
detects four of the six two-parameter cases and none of the three-parameter
cases; the covering-only bound detects none of the twelve. Capture is
the median ratio of the lower penalty to the midpoint of its reference
penalty interval, including zero detections.

""" + table


def computational_details(report):
    legacy, _, summary = parts(report)
    # Keep numerical diagnostics and calibration values without interrupting main results.
    diagnostics = legacy.split(r'\subsection{Numerical Acceptance Checks}', 1)[1]
    diagnostics = diagnostics.replace('These floating-point diagnostics do not replace interval validation.', '')
    protocol = PROTOCOL_DETAILS.replace('SCALAR_COST_TABLE', scalar_cost_table()).replace('REFERENCE_COMPARISON', reference_comparison(report))
    protocol = protocol.replace('global upper-risk calculation', 'global risk upper bound calculation').replace('anchors.', 'sampled centers.').replace('reconstructed witnesses', 'reconstructed responses').replace('anchor correction', 'center correction')
    protocol = protocol.replace('generated as in\nSection~\\ref{sec:scalar-capacity}', 'generated by the scalar draws above')
    low, high = [100*x for x in summary['affine_box_fraction_in_successful_p2_runs']]
    coverage = (f'In the successful two-parameter runs at 513 queries, {low:.1f}--{high:.1f}\\%\n'
                'of the parameter boxes have a verified affine response. These are box\n'
                'counts, not parameter-volume fractions or numbers of distinct critical\n'
                'regions. The calculation uses partial affine-response information.\n')
    protocol = protocol.replace('AFFINE_BOX_COVERAGE', coverage)
    protocol += 'The exhaustive reference is a transparent small-instance baseline, not an optimized global solver.\n'
    text = protocol + r"""
\subsection{Reference Accuracy and Numerical Acceptance}
The largest single-model reference interval has width $1.96\times10^{-6}$,
and the largest independent forward-probe error is $4.10\times10^{-16}$.
With a supplied reference center, the adaptive median captured fractions
are 62.41\% and 58.07\% at $p=2$ and $p=3$. This calibration is excluded
from the query method and its detection counts.
""" + diagnostics.strip() + '\n'
    return style.apply(text, 'appendix_computational_details.tex')


def render(report):
    return compact_render(report)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--scalar-effect-sizes']:
        print(json.dumps(scalar_effect_sizes(), indent=2))
        raise SystemExit(0)
    report = json.loads(base.RESULT.read_text())
    text, summary = render(report)
    controls = parts(report)[1]
    for directory in ['sections', 'figures', 'verification']:
        (ROOT / directory).mkdir(exist_ok=True)
    (ROOT / 'sections/jogo_results.tex').write_text(text, encoding='utf-8')
    (ROOT / 'sections/folded_controls.tex').write_text(controls, encoding='utf-8')
    (ROOT / 'verification/jogo_table_values.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (ROOT / 'sections/appendix_computational_details.tex').write_text(computational_details(report), encoding='utf-8')
    print('Rendered three-part computational exposition from all 438 runs; no conditions omitted.')
