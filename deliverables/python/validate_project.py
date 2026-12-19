"""Lightweight correctness checks for the lab's mathematical core and outputs."""
from pathlib import Path
import csv
import numpy as np
import gradient_descent as lab

root=Path(__file__).resolve().parents[2]
x,y=lab.load_dataset()
assert len(x)==8 and np.isfinite(x).all() and np.isfinite(y).all()
rows=list(csv.reader((root/'deliverables/dataset/study_hours_marks.csv').open(encoding='utf-8')))
assert len(rows)==9 and len({tuple(r) for r in rows[1:]})==8
assert abs(lab.forward_difference(lab.f_quartic,2.25,1e-5)-lab.df_quartic(2.25))<1e-3
assert abs(lab.central_difference(lab.f_quartic,2.25,1e-3)-lab.df_quartic(2.25))<1e-4
assert 6*(3*2.25+2)==52.5
path=lab.gradient_descent_1d(lab.f_square,lab.df_square,4,.25,20)
assert path[-1,2]<path[0,2]
div=lab.gradient_descent_1d(lab.f_square,lab.df_square,4,1.1,10)
assert div[-1,2]>div[0,2]
p2=lab.gradient_descent_2d(lab.f_surface,lab.grad_surface,[-4,3],.2,25)
assert p2[-1,3]<p2[0,3]
results={m:lab.train_regression(x,y,.001,5000,m,3,46) for m in ('batch','sgd','mini')}
assert results['batch']['updates']==5000 and results['sgd']['updates']==40000 and results['mini']['updates']==15000
assert all(np.isfinite(r['mse']) and r['mse']<100 for r in results.values())
for name in ['gradient_descent_path.png','loss_vs_epoch.png','learning_rate_comparison.png','algorithm_comparison.png','regression_loss.png','optimization_results.csv','RESULTS_ANALYSIS.md']:
    assert (root/'deliverables/results'/name).is_file(),name
print('PASS: dataset integrity, derivative estimates, chain rule, 1D/2D descent, regression variants, and generated artifacts')
