"""Gradient Descent Lab: reproducible NumPy experiments and artifact generator."""
from __future__ import annotations
import csv, math, json, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables'
DATA = OUT / 'dataset' / 'study_hours_marks.csv'
RESULTS = OUT / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'#fbfbfe','axes.edgecolor':'#e1e4ed','axes.grid':True,'grid.color':'#e8eaf1','font.size':9})

def f_square(x): return x**2
def df_square(x): return 2*x
def f_shifted(x): return (x-3)**2 + 2
def df_shifted(x): return 2*(x-3)
def f_quartic(x): return x**4 - 4*x**2 + x
def df_quartic(x): return 4*x**3 - 8*x + 1
def f_surface(x,y): return x*x+y*y
def grad_surface(x,y): return np.array([2*x,2*y],dtype=float)
def f_wavy(x,y): return x*x+y*y+5*np.sin(x)*np.sin(y)
def grad_wavy(x,y): return np.array([2*x+5*np.cos(x)*np.sin(y),2*y+5*np.sin(x)*np.cos(y)])
def forward_difference(f,x,h): return (f(x+h)-f(x))/h
def central_difference(f,x,h): return (f(x+h)-f(x-h))/(2*h)

def gradient_descent_1d(f,df,x0,lr,steps):
    x=float(x0); path=[]
    for i in range(steps+1):
        loss=float(f(x)); path.append((i,x,loss,float(df(x))))
        if not np.isfinite(loss) or abs(x)>1e8: break
        x-=lr*float(df(x))
    return np.array(path,dtype=float)

def gradient_descent_2d(f,grad,start,lr,steps):
    point=np.array(start,dtype=float); path=[]
    for i in range(steps+1):
        loss=float(f(*point)); g=np.asarray(grad(*point),dtype=float)
        path.append((i,point[0],point[1],loss,g[0],g[1]))
        if not np.isfinite(loss) or not np.all(np.isfinite(point)) or np.linalg.norm(point)>1e8: break
        point-=lr*g
    return np.array(path,dtype=float)

def load_dataset():
    # NumPy arrays keep the core implementation independent of pandas; pandas is optional for inspection.
    with DATA.open(newline='',encoding='utf-8') as file:
        rows=list(csv.DictReader(file))
    x=np.array([float(r['Study Hours']) for r in rows]); y=np.array([float(r['Marks']) for r in rows])
    return x,y

def mse(x,y,w,b): return float(np.mean((y-(w*x+b))**2))

def train_regression(x,y,lr=.001,epochs=500,method='batch',batch_size=3,seed=46):
    """Full-batch, shuffled single-example SGD, or shuffled mini-batch updates."""
    w=0.; b=0.; rng=np.random.default_rng(seed); losses=[]; updates=0
    for _ in range(epochs):
        if method=='batch': groups=[np.arange(len(x))]
        else:
            order=rng.permutation(len(x))
            size=1 if method=='sgd' else batch_size
            groups=[order[i:i+size] for i in range(0,len(x),size)]
        for ix in groups:
            err=w*x[ix]+b-y[ix]
            gw=float(np.mean(2*x[ix]*err)); gb=float(np.mean(2*err))
            w-=lr*gw; b-=lr*gb; updates+=1
        losses.append(mse(x,y,w,b))
    return {'w':w,'b':b,'mse':mse(x,y,w,b),'losses':np.asarray(losses),'updates':updates}

def save_csv(path,headers,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(headers); writer.writerows(rows)

def generate():
    x,y=load_dataset()
    # Derivative comparison and chain rule values are generated from formulas.
    xx=2.25; h=1e-3
    deriv={'x':xx,'step_h':h,'analytical':df_quartic(xx),'forward':forward_difference(f_quartic,xx,h),'central':central_difference(f_quartic,xx,h)}
    u=3*xx+2; chain={'x':xx,'u':u,'f':u*u,'df_du':2*u,'du_dx':3.,'df_dx':6*u}
    # Learning-rate test on f(x)=x^2; alpha 1.1 exceeds the quadratic stability limit 1.
    lrpaths={name:gradient_descent_1d(f_square,df_square,4.,rate,35) for name,rate in [('Slow (0.03)',.03),('Moderate (0.25)',.25),('Divergent (1.10)',1.10)]}
    path2=gradient_descent_2d(f_surface,grad_surface,[-4.,3.],.2,25)
    # The raw hour feature is unscaled; 5,000 epochs let full-batch descent
    # approach its optimum at this conservative step size.
    alg={name:train_regression(x,y,.001,5000,method,3,46) for name,method in [('Batch','batch'),('Stochastic','sgd'),('Mini-batch','mini')]}
    save_csv(RESULTS/'optimization_results.csv',['experiment','method','learning_rate','epochs','updates','weight_or_x','bias_or_y','final_mse_or_loss'],[
      ['learning_rate','gradient descent',rate,len(lrpaths[name])-1, len(lrpaths[name])-1,lrpaths[name][-1,1],0,lrpaths[name][-1,2]] for name,rate in [('Slow (0.03)',.03),('Moderate (0.25)',.25),('Divergent (1.10)',1.10)]]+
      [['regression',name,.001,5000,r['updates'],r['w'],r['b'],r['mse']] for name,r in alg.items()])
    # Plot 1: contour with actual 2D path.
    grid=np.linspace(-5,5,180); X,Y=np.meshgrid(grid,grid); Z=X**2+Y**2
    fig,ax=plt.subplots(figsize=(7.2,4.5)); cs=ax.contour(X,Y,Z,levels=18,cmap='Purples'); ax.clabel(cs,inline=True,fontsize=7); ax.plot(path2[:,1],path2[:,2],'-o',color='#d97743',markersize=3,label='Gradient descent path'); ax.scatter([0],[0],marker='*',s=100,color='#5c63cf',label='Minimum'); ax.set(xlabel='x',ylabel='y',title='Gradient descent on f(x, y) = x² + y²'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'gradient_descent_path.png',dpi=170); plt.close(fig)
    # Plot 2: loss trajectories across rates.
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for name,p in lrpaths.items(): ax.semilogy(p[:,0],np.maximum(p[:,2],1e-12),label=name)
    ax.set(xlabel='Iteration',ylabel='Loss (log scale)',title='Learning rate changes convergence'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'loss_vs_epoch.png',dpi=170); fig.savefig(RESULTS/'learning_rate_comparison.png',dpi=170); plt.close(fig)
    # Plot 3: regression fit with all actual points and learned lines.
    fig,ax=plt.subplots(figsize=(7.2,4.2)); ax.scatter(x,y,color='#626bd4',label='Observed data',zorder=4); line_x=np.linspace(0,9,100)
    for name,r in alg.items(): ax.plot(line_x,r['w']*line_x+r['b'],label=f"{name} (MSE {r['mse']:.2f})")
    ax.set(xlabel='Study hours',ylabel='Marks',title='Regression fits (5,000 epochs)'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'algorithm_comparison.png',dpi=170); plt.close(fig)
    # Plot 4: individual loss traces.
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for name,r in alg.items(): ax.plot(np.arange(1,len(r['losses'])+1),r['losses'],label=name)
    ax.set(xlabel='Epoch',ylabel='MSE',title='Regression training loss'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'regression_loss.png',dpi=170); plt.close(fig)
    batch=alg['Batch']; conclusions=(f"For f(x)=x² starting at 4, α=0.03 ended at loss {lrpaths['Slow (0.03)'][-1,2]:.6g}; α=0.25 ended at {lrpaths['Moderate (0.25)'][-1,2]:.6g}; α=1.10 ended at {lrpaths['Divergent (1.10)'][-1,2]:.6g}. The large rate diverges because it exceeds the stability limit for this quadratic.\n\n"
      f"On the supplied eight-row dataset, batch gradient descent reached w={batch['w']:.4f}, b={batch['b']:.4f}, MSE={batch['mse']:.4f}. After 5,000 epochs at α=0.001, the algorithm comparison results are: " + '; '.join(f"{name}: MSE={r['mse']:.4f}, updates={r['updates']}" for name,r in alg.items()) + ". The stochastic and mini-batch trajectories are noisier because the updates use subsets, but their final values depend on the chosen learning rate, epoch count, seed, and batch size.\n\n"
      f"The quartic derivative check at x={xx} gave analytical {deriv['analytical']:.8f}, forward {deriv['forward']:.8f}, and central {deriv['central']:.8f}; central difference is closer at h={h}. The chain rule calculation yields u={u:.2f} and f′(x)={chain['df_dx']:.2f}.")
    (RESULTS/'RESULTS_ANALYSIS.md').write_text('# Results analysis\n\nAll figures and metrics below are generated by `python/gradient_descent.py` using the included CSV dataset and NumPy calculations.\n\n'+conclusions+'\n',encoding='utf-8')
    # Four-page academic report, with actual generated result figures and table.
    pdf=OUT/'report'/'Gradient_Descent_Lab_Report.pdf'; pdf.parent.mkdir(parents=True,exist_ok=True)
    with PdfPages(pdf) as doc:
        fig=plt.figure(figsize=(8.27,11.69)); fig.text(.5,.83,'GRADIENT DESCENT LAB',ha='center',fontsize=25,weight='bold',color='#4c55bf'); fig.text(.5,.77,'Project 8 · MCA First Year',ha='center',fontsize=16); fig.text(.5,.72,'Mathematical Foundations with Python',ha='center',fontsize=13); fig.text(.5,.64,'Roll Number Range: 46–53',ha='center',fontsize=13); fig.text(.5,.53,'Student name(s): __________________________________',ha='center',fontsize=12); fig.text(.5,.48,'Individual roll number(s): __________________________',ha='center',fontsize=12); fig.text(.5,.28,'An interactive study of derivatives, optimization, and learning rates',ha='center',fontsize=12,color='#666'); fig.text(.5,.10,'Academic Mini Project',ha='center',fontsize=11); doc.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(8.27,11.69)); txt=fig.add_subplot(111); txt.axis('off'); report_text=("INTRODUCTION AND PROBLEM STATEMENT\nTraining a machine learning model is an optimization problem. Gradient descent is important, but its repeated updates can be abstract to new learners. This project makes the process observable through function graphs, derivatives, parameter updates, and a linear regression experiment.\n\nPROJECT OBJECTIVES\nUnderstand analytical and numerical derivatives, partial derivatives, the chain rule, convexity, learning rates, convergence, and batch, stochastic, and mini-batch updates. Implement these methods with NumPy and analyze their results.\n\nMATHEMATICAL BACKGROUND\nThe derivative f′(x) is the instantaneous rate of change. Partial derivatives measure change in one coordinate while holding others fixed. The gradient ∇f collects these partial derivatives and points toward steepest increase. The chain rule gives d f/d x = (df/du)(du/dx). For f(x)=(3x+2)², f′(x)=6(3x+2). Mean squared error is MSE=(1/n)Σ(yᵢ−ŷᵢ)². Gradient descent updates parameters θ ← θ−α∇J(θ), where α is the learning rate. A sufficiently small step may converge; an excessive step can oscillate or diverge. Batch updates use all rows, stochastic updates use one row, and mini-batch updates use a subset per step.\n\nSYSTEM DESIGN AND IMPLEMENTATION\nThe frontend is a client-side React, TypeScript, and Vite application. Its modules calculate functions, numerical differences, optimization paths, regression fits, and algorithm comparisons directly in the browser. Recharts renders interactive plots. The separate Python script uses NumPy arrays for derivatives, gradient descent, regression, and reproducible outputs; Matplotlib generates the figures and report. No backend is required."); txt.text(.04,.96,report_text,va='top',fontsize=10.5,linespacing=1.5,wrap=True); doc.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(8.27,11.69)); fig.text(.06,.96,'DATASET, RESULTS AND OBSERVATIONS',fontsize=16,weight='bold',color='#4c55bf'); fig.text(.06,.92,'Dataset: eight study-hour and marks observations (hours 1–8; marks 35–85). The source CSV has no missing values or duplicate rows. It is a small teaching example and does not support causal claims.',fontsize=10,wrap=True)
        img=plt.imread(RESULTS/'gradient_descent_path.png'); a=fig.add_axes([.06,.57,.86,.27]); a.imshow(img); a.axis('off'); img=plt.imread(RESULTS/'loss_vs_epoch.png'); a=fig.add_axes([.06,.29,.86,.25]); a.imshow(img); a.axis('off')
        fig.text(.07,.235,'Algorithm results at α=0.001, 5,000 epochs',fontsize=10,weight='bold'); rows=[[m,f"{r['w']:.4f}",f"{r['b']:.4f}",f"{r['mse']:.4f}",str(r['updates'])] for m,r in alg.items()]; table=fig.add_axes([.07,.11,.86,.10]); table.axis('off'); tab=table.table(cellText=rows,colLabels=['Method','w','b','MSE','Updates'],loc='center',cellLoc='center'); tab.auto_set_font_size(False); tab.set_fontsize(9); tab.scale(1,1.5); doc.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(8.27,11.69)); fig.text(.06,.975,'RESULTS, LIMITATIONS AND CONCLUSION',fontsize=16,weight='bold',color='#4c55bf')
        top="For f(x)=x² starting at 4, α=0.03 ended at loss %.5g; α=0.25 ended at %.5g; α=1.10 ended at %.5g. The large rate diverges because it exceeds the stability limit for this quadratic."%(lrpaths['Slow (0.03)'][-1,2],lrpaths['Moderate (0.25)'][-1,2],lrpaths['Divergent (1.10)'][-1,2])
        fig.text(.07,.91,textwrap.fill(top,100),va='top',fontsize=10.2,linespacing=1.35)
        img=plt.imread(RESULTS/'algorithm_comparison.png'); a=fig.add_axes([.08,.55,.84,.25]); a.imshow(img); a.axis('off')
        conclusion=(f"On the regression dataset, batch reached MSE {alg['Batch']['mse']:.3f} after 5,000 updates; stochastic reached {alg['Stochastic']['mse']:.3f} after 40,000 updates; mini-batch reached {alg['Mini-batch']['mse']:.3f} after 15,000 updates. This is an equal-epoch comparison, not an equal-update comparison, so stochastic methods receive more updates per epoch. The step size and raw feature scale also affect convergence.")
        fig.text(.07,.52,textwrap.fill(conclusion,100),va='top',fontsize=9.7,linespacing=1.35)
        limits="This is a small teaching dataset with only eight observations. Gradient descent is sensitive to feature scale, initialization, and learning rate. A stationary point may not be a global minimum on a non-convex function."
        future="The experiments connect derivatives to parameter updates and show how learning rate affects convergence. Batch, stochastic, and mini-batch methods trade update count against gradient noise. Future work can add feature normalization, adaptive optimizers, larger datasets, and experiment export."
        fig.text(.07,.385,'LIMITATIONS',fontsize=10.5,weight='bold',color='#4c55bf'); fig.text(.07,.36,textwrap.fill(limits,100),va='top',fontsize=9.5,linespacing=1.35)
        fig.text(.07,.26,'CONCLUSION AND FUTURE SCOPE',fontsize=10.5,weight='bold',color='#4c55bf'); fig.text(.07,.235,textwrap.fill(future,100),va='top',fontsize=9.5,linespacing=1.35); doc.savefig(fig); plt.close(fig)
    print('Generated artifacts in',RESULTS)
    print('Derivative check:',json.dumps(deriv))
    print('Regression:',json.dumps({k:{'w':v['w'],'b':v['b'],'mse':v['mse'],'updates':v['updates']} for k,v in alg.items()}))

if __name__=='__main__': generate()
