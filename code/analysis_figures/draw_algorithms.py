import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import re
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none'})
algorithms=[
('Gene perturbations: PMF retrieval','gene_agent',r"""Require: Training targets $T$, RNA responses $Y$, channels $C$, query $q$
for each reference set $S$ and query $u$ in a target-wise split do
    $p_0(u;S)\leftarrow |S|^{-1}\sum_{i\in S}Y_i$
    for each applicable channel $c\in C$ do
        $N\leftarrow$ up to 16 targets in $S$ with highest positive similarity $s_c(u,i)$
        if $N$ is empty then
            $p_c(u;S)\leftarrow p_0(u;S)$
        else
            $p_c(u;S)\leftarrow \sum_{i\in N}s_c(u,i)^2Y_i\,/\,\sum_{i\in N}s_c(u,i)^2$
        end if
    end for
    $P(u;S)\leftarrow [p_0,p_1,\ldots,p_{|C|}]$
end for
Fit nonnegative, unit-sum weights $w$ on out-of-fold predictions in $T$
return $P(q;T)w$   (predicted RNA response)"""),
('Gene perturbations: Post and Full','gene_fusion',r"""Require: Training targets $T$, frozen gene and context features $X$, query $q$
for each held-out target fold $F\subset T$ do
    $S\leftarrow T\setminus F$
    $A_F\leftarrow$ fit PMF on $S$ with inner calibration, then predict $F$
    Select ridge penalty $\lambda$ by cross-validation within $S$
    $P_F\leftarrow$ fit standardized ridge on $(X_S,Y_S)$, then predict $F$
end for
Stack held-out predictions into $A$ and $P$ in training-target order
$\alpha\leftarrow\arg\min_{0\leq a\leq 1}\|Y_T-aA-(1-a)P\|_F^2$
Refit PMF and the cross-validated ridge model on $T$
$A_q\leftarrow\mathrm{PMF}(q)$,   $P_q\leftarrow\mathrm{Ridge}(X_q)$
return $A_q$,  $P_q$,  $\alpha A_q+(1-\alpha)P_q$   (Agent, Post, Full)"""),
('Regulatory elements: three prediction routes','region_routes',r"""Require: Locus-disjoint training, validation and test pairs $T,V,Q$
Use distance and available chromatin signals as channels $C$
for each channel $c\in C$ do
    Fit 25-neighbour regression on the channel values of training pairs
    Generate out-of-fold predictions by holding out whole locus groups
end for
Learn nonnegative, unit-sum channel weights from training folds
$A\leftarrow$ combine refitted channel predictions using learned weights
$X_{rg}\leftarrow[\mathrm{3mer}(r),\,\mathrm{FrozenEmbedding}(g)]$
$P\leftarrow$ fit standardized ridge on $(X_T,y_T)$ with penalty $100$
$\alpha\leftarrow\arg\min_{0\leq a\leq 1}\|y_V-aA_V-(1-a)P_V\|_2^2$
$H_Q\leftarrow\alpha A_Q+(1-\alpha)P_Q$
return $A_Q$,  $P_Q$,  $H_Q$   (signed expression changes)"""),
('Enhancer candidates: signal completion','enhancer',r"""Require: Training pairs $T$, query pairs $Q$, distance $d$, five regional signals
for each pair $(r,g)\in T\cup Q$ do
    Match signals by cell background and exact regional coordinates
    Fill missing values only from unambiguous, concordant records
    $t\leftarrow\log(1+|d_{rg}|)/10$,   $b\leftarrow$ signal availability mask
    $m\leftarrow\log(1+\mathrm{signals})$ with missing entries set to zero
    $X_{rg}\leftarrow[t,t^2,\exp(-3t),m,tm,b]$
end for
$f\leftarrow$ fit standardized ridge on $(X_T,y_T)$ with penalty $100$
for each candidate gene $g$ do
    $T_g\leftarrow\{i\in T:\mathrm{gene}(i)=g\}$
    $\delta_g\leftarrow\sum_{i\in T_g}(y_i-f(X_i))/(|T_g|+30)$
end for
return $\hat y_{rg}=f(X_{rg})+\delta_g$ for $(r,g)\in Q$"""),
('Evaluation of perturbation responses','evaluation',r"""Require: Held-out responses, predictions and measured candidate sets
for each perturbed gene $u$ do
    $D\leftarrow$ first 20 experimentally ranked differential genes
    $D\leftarrow D\setminus\{u\}$ without replacement
    $\mathrm{nMSE}_u\leftarrow\sum_{g\in D}(\hat Y_{ug}-Y_{ug})^2/\sum_{g\in D}Y_{ug}^2$ if defined
end for
for each regulatory element $r$ with common candidates $G_r$ do
    for $K\in\{1,3,5,20\}$ with $K<|G_r|$ do
        $O\leftarrow$ top $K$ genes by absolute observed change
        $M\leftarrow$ top $K$ genes by predicted magnitude
        $B\leftarrow$ nearest $K$ genes by transcription start site distance
        Report $|M\cap O|/K$,  $|B\cap O|/K$ and detectable hits in $M\cap O$
    end for
end for
return Target-level errors and region-level overlaps by cell background""")]
with PdfPages('PerturbMAGE_algorithms.pdf') as pdf:
    for i,(title,name,body) in enumerate(algorithms,1):
        lines=body.splitlines()
        height=1.04+.37*len(lines)
        fig=plt.figure(figsize=(9,height))
        def rule(y,w):
            fig.add_artist(plt.Line2D([.025,.975],[1-y/height]*2,color='black',lw=w,transform=fig.transFigure))
        rule(.09,1.8)
        rule(.62,.85)
        rule(height-.12,1.2)
        fig.text(.033,1-.355/height,f'Algorithm {i}',fontsize=21,weight='bold',va='center')
        fig.text(.216,1-.355/height,title,fontsize=20,va='center')
        for j,line in enumerate(lines):
            x=.034+.042*((len(line)-len(line.lstrip()))//4)
            v=line.strip()
            v=re.sub(r'^(Require:|for|return|end for|end if|if|else)(?= |$)',lambda m:r'$\mathbf{'+m[0].replace(' ',r'\ ')+r'}$',v)
            v=re.sub(r' (do|then)$',lambda m:r' $\mathbf{'+m[1]+r'}$',v)
            fig.text(x,1-(.90+.37*j)/height,v,fontsize=16,va='center')
        fig.canvas.draw()
        for t in fig.texts:
            assert t.get_window_extent().x1 < fig.bbox.width*.98,t.get_text()
        pdf.savefig(fig)
        for ext in ('png','pdf','svg'):
            fig.savefig(f'{i:02d}_{name}.{ext}',dpi=300)
        if i==1: fig.savefig('sample.png',dpi=85)
        plt.close(fig)
