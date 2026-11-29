Fixed-prior battery constraint-transition study

This folder preserves the ORIGINAL measured runs. Copying and organizing
these records did not rerun the experiment or replace any timing value.
portable_smoke_checks.json describes a separate fresh one-condition check;
it does not retime the canonical records.

AGGREGATE FILES
references.json: all 36 independently bounded mixed/single-objective risks,
physical schedules, complete instances and localization diagnostics.
deployment.json: all 36 actual Algorithm 2 runs and independent validations.
refinement.json: all 36 uniformly refined deployment records.

Every row has family, power_limit_kw and offset_ratio. The four power
limits are 0.5, 1, 2, 4 kW, with nine offsets at each. The 4-kW family has an
exact localized halfspace-product interpretation. Additional physical
faces cut this image in part of the lower-power sweep. Formula validity
is tested explicitly; failed localization does not justify using the
counterfactual halfspace formula as an actual risk.

REFERENCE AND COMPUTATIONAL SCOPE
The prior has four unknown coefficients in [-1,1]^4. Its known metric,
reserve map, target tariff/load and complete source context stay fixed
throughout. Only target terminal-energy and power limits change.
Source optimality is verified over the entire box. Preferred reserves
remain within 6.9567--25.0433 kWh, and all actual physical limits are checked.
The construction deliberately realizes a theoretical mechanism; it is not
a calibrated market-data validation. The earlier synthetic application
and its modest effect are separate evidence.

Reference solves receive 3 seconds per global call and at most five mixed
iterations. They use finite feasible witnesses and global solver bounds.
The analytic phase formula is not used as a free upper-bound oracle.
Raw numerical endpoints remain unchanged. A common extra 1e-6 guard is
used when comparing capture with the independent reference penalty.
These are floating-point bounds, not interval-arithmetic proofs.

Actual deployment starts from all 16 prior-box corners and supplies no
true/reference center. It permits ten exchanges with 3 seconds per global
call. All 36 cases passed independent witness/anchor/SOCP validation;
22 produced positive bounds. The default's early bound-based stopping
can leave a weak captured fraction even when detection succeeds.

The refinement rule is identical for EVERY condition, including zeros:
one additional 3-second global upper-bound solve at the actual validated
deployment anchor, with no detection stopping threshold. Geometry setup,
repeated independent forward QPs, conic checks and bound transfer are
included in the extra measured cost. Original deployment/validation cost
is added to that stage. Independent reference solves and instance
construction are excluded and reported separately. Refinement is standard
bound tightening, not a new global-optimization algorithm.

At power 0.5 kW and offset 0.5, the relative risk increase is approximately
25.02%, with absolute penalty approximately 0.01442. Default capture is
approximately 2.58%; the uniform extra call raises it to 61.21--61.23%.
The measured complete default-plus-refinement cost is 0.9977205 seconds
with two global calls. No equal-runtime speed advantage is claimed.
At the localized 4-kW condition, the theoretical increase is 34.23% and
the absolute penalty is 0.0208333; the refined captured fraction is about
66.67%. All conditions, including zero effects, remain in these files.

ORIGINAL RECORDS AND PATH SANITIZATION
reference/exact/ and reference/stress/ preserve every source reference
record, solver log and source protocol. deployment/ and refinement/
preserve all actual pipeline records, timings and recorded warnings.
There are 22 recorded default warnings and 10 refinement warnings. No
condition is omitted because of its outcome.
record_provenance.json gives the original and public hashes. Only 36
machine-local LogFile header arguments were replaced by relative file
names. Numerical lines and all scientific JSON values were preserved.
manifest.json hashes all supplied data files except itself.

FRESH REPRODUCTION
Install the parent code requirements and global_study/requirements-global.txt.
From the reproduction root, choose a fresh directory:
  python -I code/global_study/transition_study.py --output NEW_TRANSITION
One primary smoke condition:
  python -I code/global_study/transition_study.py --output NEW_SMOKE --powers 0.5 --offsets 0.5
The driver refuses an existing output directory. It preserves every fresh
outcome and records all warnings. Search paths, elapsed times and early
stopping certificates can vary between fresh runs. Canonical saved
measurements are never overwritten.

Historical protocol fields such as manuscript_modified=false describe the
original measurement stage; they do not describe a later edited article.
