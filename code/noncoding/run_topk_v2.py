from pathlib import Path
from time import perf_counter
import hashlib
from itertools import product
r = Path('/cluster3/labData/rchen/ePerturb/data')
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

started = perf_counter()
root = Path(__file__).resolve().parent
out = root / "topk_v2_20261212"
prior = root / "repeated_routes_20261212"
cells = ["K562", "WTC11"]
coords = ["chrom_hg38","start0_hg38","end0_hg38"]
marks = ["DHS.RPM","H3K27ac.RPM","CTCF.RPM","H3K27me3.RPM","H3K4me1.RPM"]
region_key = ["cell_background"] + coords
def read(path):
    return pd.read_csv(path,sep="\t",low_memory=False)

base = pd.concat([read(root/f"regression_inputs_v1_20261212/{c}_input.tsv.gz")
                  for c in cells],ignore_index=True)
dc = read(root/"audit_final_20261211/dc_pairs.tsv.gz").set_index("pair_id").loc[base.record_id]
assert base.record_id.is_unique and not base.duplicated(region_key+["gene_id_standard"]).any()
assert base.effect_scale.eq("author_log2_fold_change").all()
assert np.allclose(base.target_effect,dc.log_2_FC_effect_size)
assert base.groupby(region_key).locus_group.nunique().max()==1
for col in ["design_file_type","element_location","element_category"]:
    base[col] = dc[col].to_numpy()
# Exclusive pair-level reporting hierarchy. Raw annotations are retained.
base["element_class"] = np.select(
    [base.design_file_type.eq("DE"),base.element_location.eq("promoter"),
     base.element_category.eq("CTCF element"),base.element_category.eq("H3K27me3 element"),
     base.element_category.isin(["H3K27ac","High H3K27ac"]),base.element_category.eq("No H3K27ac")],
    ["DE_control","promoter","CTCF","H3K27me3","H3K27ac_candidate","no_H3K27ac"],
    default="other")
v1 = read(root/"three_routes_formal_v1/model_rows.tsv.gz").set_index("record_id")
base["v1"] = base.record_id.isin(v1.index)
src_v1 = read(root/"three_routes_v1/aligned_inputs.tsv.gz").set_index("record_id")
ref = read(root/"audit_final_20261211/benchmark_pairs.tsv.gz")
lookup = ["CellType","measuredGeneEnsemblId"]+coords
ref = ref[lookup+marks].drop_duplicates()
conflicts = pd.MultiIndex.from_frame(ref.loc[ref.duplicated(lookup,keep=False),lookup].drop_duplicates())
unique = ref.drop_duplicates(lookup,keep=False).set_index(lookup)
region_ref = pd.MultiIndex.from_frame(ref[["CellType"]+coords].drop_duplicates())
keys = base[coords].assign(CellType=base.cell_background,measuredGeneEnsemblId=base.gene_id_standard)
alt = dc[["resized_merged_targeting_"+k+"_hg38" for k in ["chr","start","end"]]].copy()
alt.columns = coords
alt.index = base.index
alt = alt.assign(CellType=base.cell_background,measuredGeneEnsemblId=base.gene_id_standard)
ex, re = [unique.reindex(pd.MultiIndex.from_frame(k[lookup])).reset_index(drop=True)
          for k in (keys,alt)]
ex, re = [a.where(np.isfinite(a)&a.ge(0)) for a in (ex,re)]
# Preserve v1 profile for aligned IDs. Else choose the exact profile if observed,
# or the author-resized profile if exact supplies no finite channel.
xmarks = ex.where(ex.notna().any(axis=1),re)
known = base.record_id.isin(src_v1.index)
xmarks.loc[known,marks] = src_v1.reindex(base.loc[known,"record_id"])[marks].to_numpy()
raw_keys = pd.MultiIndex.from_frame(keys[lookup])
alt_keys = pd.MultiIndex.from_frame(alt[lookup])
has_region = (pd.MultiIndex.from_frame(keys[["CellType"]+coords]).isin(region_ref) |
              pd.MultiIndex.from_frame(alt[["CellType"]+coords]).isin(region_ref))
base["mark_status"] = np.select(
    [known,xmarks.notna().all(axis=1),xmarks.notna().any(axis=1),
     raw_keys.isin(conflicts)|alt_keys.isin(conflicts),
     raw_keys.isin(unique.index)|alt_keys.isin(unique.index),has_region],
    ["v1_aligned","additional_finite_profile","partial_profile","conflicting_pair_profiles",
     "matched_pair_without_finite_values","region_present_gene_pair_unmatched"],
    default="no_exact_or_resized_region_in_table")
base["mark_source"] = np.select([known,ex.notna().any(axis=1),re.notna().any(axis=1)],
                               ["v1","exact","author_resized"],default="none")
# Use the established v1 indexed reference extraction and optimizer with all candidate intervals.
src = base
v1_text = (root/"run_three_routes_formal_v1.py").read_text()
exec(compile(v1_text[v1_text.index("embfile="):v1_text.index("metrics=[];coverage=[]")],
             "run_three_routes_formal_v1.py","exec"))
gp = base.gene_id_standard.astype(str).str.split(".").str[0]
seq_av = np.array([k in cache for k in base[coords].itertuples(index=False,name=None)])
gene_av = gp.isin(em).to_numpy()
seq = np.stack([cache.get(k,np.full(64,np.nan)) for k in base[coords].itertuples(index=False,name=None)])
gene_dim = len(next(iter(em.values())))
gene = np.stack([em.get(k,np.full(gene_dim,np.nan)) for k in gp])
z = np.column_stack([seq,gene])
base["sequence_available"] = seq_av
base["embedding_available"] = gene_av
base["distance_available"] = np.isfinite(base.distance_bp)
for mark in marks:
    base["has_"+mark] = xmarks[mark].notna()
base["measured_genes"] = base.groupby(region_key).record_id.transform("size")
for c in cells:
    assert base.loc[base.cell_background.eq(c),"distance_available"].all()
x = np.log1p(np.abs(np.column_stack([base.distance_bp,xmarks])))
masks = (np.isfinite(x)*2**np.arange(6)).sum(axis=1)
base["agent_mask"] = masks
base.to_csv(out/"feature_inventory.tsv.gz",sep="\t",index=False)
# For a new split, keep all prior group assignments. Deterministically extend
# the split to groups absent from the complete-case v1 cohort.
assignments = {}
for f in sorted(prior.glob("splits_*.tsv.gz")):
    name = f.name.split("_")[1].split(".")[0]
    old = read(f)
    old_map = old[["locus_group","split"]].drop_duplicates().set_index("locus_group").split
    assert old_map.index.is_unique
    if name=="reference":
        assignment = base.split.copy()
    else:
        all_groups = base.locus_group.unique()
        group_map = old_map.to_dict()
        for g in all_groups:
            if g not in group_map:
                u = int(hashlib.sha256(f"{name}|{g}".encode()).hexdigest()[:12],16)/2**48
                group_map[g] = "train" if u<.70 else "validation" if u<.85 else "test"
        assignment = base.locus_group.map(group_map)
    assert base.assign(s=assignment).groupby("locus_group").s.nunique().max()==1
    assert (assignment.loc[base.record_id.isin(old.record_id)].to_numpy() ==
        base.loc[base.record_id.isin(old.record_id),"record_id"].map(old.set_index("record_id").split).to_numpy()).all()
    assignments[name] = assignment
pd.DataFrame(assignments).assign(record_id=base.record_id,locus_group=base.locus_group).to_csv(
    out/"extended_splits.tsv.gz",sep="\t",index=False)
preparation = perf_counter()-started
y = base.target_effect.to_numpy()
group = base.locus_group.to_numpy()
def ridge(data, train, target, alpha):
    pred = np.full(len(base),np.nan)
    fit = train[np.isfinite(data[train]).all(axis=1)]
    valid = target[np.isfinite(data[target]).all(axis=1)]
    if len(fit) and len(valid):
        pred[valid] = make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(
            data[fit],y[fit]).predict(data[valid])
    return pred

def score_top(y_true, score, k):
    true = np.abs(y_true)
    cutoff = np.sort(true)[-k]
    hits = true>=cutoff
    if hits.sum()!=k:
        return None
    edge = np.sort(score)[-k]
    above, tied = score>edge, score==edge
    pick = above + tied*((k-above.sum())/tied.sum())
    return pick*hits

def design(df):
    classes = df.element_class.unique()
    return classes[0] if len(classes)==1 else "mixed"

def validation_rank(frame, values):
    scores = []
    for _,panel in frame.groupby(coords):
        if len(panel)>1:
            a = score_top(panel.target_effect.to_numpy(),np.abs(values[panel.index]),1)
            if a is not None:
                scores.append(a.sum())
    return len(scores), float(np.mean(scores)) if scores else np.nan

def fit_cell(tr,va,te):
    eval_idx = np.r_[va,te]
    complete_tr = tr[base.v1.iloc[tr]]
    complete_eval = eval_idx[base.v1.iloc[eval_idx]]
    assert len(complete_tr)>=25 and len(complete_eval)
    gkf = list(GroupKFold(5).split(complete_tr,groups=group[complete_tr]))
    oof = np.empty((len(complete_tr),6))
    channel_pred = np.full((len(base),6),np.nan)
    for j in range(6):
        col=x[:,j:j+1]
        for a,b in gkf:
            fit=KNeighborsRegressor(n_neighbors=25).fit(col[complete_tr[a]],y[complete_tr[a]])
            oof[b,j]=fit.predict(col[complete_tr[b]])
        available=eval_idx[np.isfinite(col[eval_idx,0])]
        fit=KNeighborsRegressor(n_neighbors=25).fit(col[complete_tr],y[complete_tr])
        channel_pred[available,j]=fit.predict(col[available])
    w_full=fit_mix(oof,y[complete_tr])
    post_full=ridge(z,complete_tr,complete_eval,100)
    agent_full=channel_pred@w_full
    cv=va[base.v1.iloc[va]]
    blend=fit_mix(np.column_stack([agent_full[cv],post_full[cv]]),y[cv])
    full=agent_full*blend[0]+post_full*blend[1]
    full[~base.v1.to_numpy()]=np.nan
    post=ridge(z,tr,eval_idx,100)
    gene_only=ridge(gene,tr,eval_idx,100)
    distance=ridge(x[:,:1],tr,eval_idx,1)
    vals={"Full":full,"Post":post,"Post_gene":gene_only,"Distance_Ridge":distance}
    route=np.full(len(base),"",dtype=object)
    columns={}
    for mask in sorted(set(masks[eval_idx])-{1}):
        ix=np.flatnonzero(mask & (2**np.arange(6)))
        w_mask=fit_mix(oof[:,ix],y[complete_tr])
        key=f"Agent_{mask}"
        vals[key]=channel_pred[:,ix]@w_mask
        columns[key]=[ (["distance"]+marks)[i] for i in ix]
    for i in eval_idx:
        route[i] = ("Full" if np.isfinite(full[i]) else "Post" if np.isfinite(post[i])
                    else "Post_gene" if np.isfinite(gene_only[i]) else
                    f"Agent_{masks[i]}" if masks[i]>1 else "Distance_Ridge")
    raw=np.full(len(base),np.nan)
    scaled=np.full(len(base),np.nan)
    calibration=[]
    for name in sorted(set(route[eval_idx])):
        ix=eval_idx[route[eval_idx]==name]
        raw[ix]=vals[name][ix]
        # Simulate taking the indicated fallback on complete validation rows.
        s=vals[name][cv]
        rv=np.isfinite(s)
        count=int(rv.sum())
        scale=1.0
        if count>=30 and len(set(group[cv[rv]]))>=10 and (s[rv]@s[rv])>0:
            scale=float(np.clip(s[rv]@y[cv[rv]]/(s[rv]@s[rv]),.25,4))
        if name=="Full":
            scale=1.0
        scaled[ix]=raw[ix]*scale
        calibration.append(dict(route=name,simulated_rows=count,scale=scale,
                                simulated_mean_abs=float(np.mean(abs(s[rv]))) if count else np.nan,
                                full_mean_abs=float(np.mean(abs(full[cv[rv]]))) if count else np.nan))
    n,raw_rank=validation_rank(base.iloc[va],raw)
    _,cal_rank=validation_rank(base.iloc[va],scaled)
    use_scale=n>=10 and cal_rank>raw_rank
    results={"Distance_rank":-np.abs(base.distance_bp.to_numpy()),
             "Uniform_gene":gene_only,"Mixed_raw":raw,"Mixed_scaled":scaled,
             "Mixed_selected":scaled if use_scale else raw}
    assert np.isfinite(results["Mixed_selected"][eval_idx]).all()
    for item in calibration:
        item.update(validation_panels=n,validation_raw_top1=raw_rank,
                    validation_scaled_top1=cal_rank,selected_scaled=bool(use_scale))
    cols={"Full":["distance"]+marks+["sequence","embedding"],"Post":["sequence","embedding"],
          "Post_gene":["embedding"],"Distance_Ridge":["distance"],**columns}
    return results,route,calibration,cols,full

predictions, decisions, rankings, region_stats, coverage = [],[],[],[],[]
time_rows=[]
for split_name in ["reference"]+sorted(set(assignments)-{"reference"}):
    tic=perf_counter()
    for cell in cells:
        assignment=assignments[split_name]
        tr,va,te=[np.flatnonzero(base.cell_background.eq(cell)&assignment.eq(s))
                  for s in ["train","validation","test"]]
        results,route,cal,cols,full=fit_cell(tr,va,te)
        old=read(prior/f"predictions_{split_name}.tsv.gz")
        old=old[old.cell_background.eq(cell)&old.model.eq("Full")].set_index("record_id")
        frozen=te[base.v1.iloc[te]]
        assert abs(full[frozen]-old.loc[base.record_id.iloc[frozen],"prediction"].to_numpy()).max()<1e-5
        results["V1_Full"]=full
        decisions.extend(dict(split=split_name,cell=cell,**item) for item in cal)
        for method,values in results.items():
            ii=te[np.isfinite(values[te])]
            if method=="Uniform_gene":
                complete_gene=base.iloc[te].assign(ok=np.isfinite(values[te])).groupby(coords).ok.transform("all")
                ii=te[complete_gene]
            detail=base.iloc[ii][["record_id","gene_id_standard","locus_group","element_class"]+region_key+["target_effect"]]
            rr=route[ii] if method.startswith("Mixed") else (
                "Post_gene" if method=="Uniform_gene" else "Full" if method=="V1_Full" else "Distance_rank")
            used=[",".join(cols.get(k,["distance"])) for k in np.broadcast_to(rr,(len(ii),))]
            predictions.append(detail.assign(split=split_name,model=method,route=rr,features=used,
                               prediction=np.nan if method=="Distance_rank" else values[ii],score=(
                               values[ii] if method=="Distance_rank" else np.abs(values[ii]))))
        for _,panel in base.iloc[te].groupby(coords):
            ix=panel.index.to_numpy()
            klass=design(panel)
            covered=panel.v1.to_numpy()
            meta=dict(split=split_name,cell=cell,region=":".join(map(str,panel[coords].iloc[0])),
                      element_class=klass, locus_group=panel.locus_group.iloc[0])
            y_full=np.abs(y[ix])
            for k in (1,3,5):
                defined=len(ix)>k and (np.sort(y_full)[-k]>np.sort(y_full)[-k-1])
                truth_missed=int(((y_full>=np.sort(y_full)[-k])&~covered).sum()) if defined else np.nan
                coverage.append(dict(**meta,k=k,measured=len(ix),v1=int(covered.sum()),
                                     v2=len(ix),v1_truth_top_missing=truth_missed,
                                     v2_truth_top_missing=0 if defined else np.nan,
                                     gene_full_panel=bool(gene_av[ix].all())))
            for scope,jj in [("v1_matched",ix[covered]),("expanded",ix)]:
                if len(jj)<2:
                    continue
                for method,values in results.items():
                    if not np.isfinite(values[jj]).all() or (method=="Uniform_gene" and not gene_av[ix].all()):
                        continue
                    score=values[jj] if method=="Distance_rank" else np.abs(values[jj])
                    true_rank=pd.Series(-abs(y[jj])).rank(method="min").to_numpy()
                    pred_rank=pd.Series(-score).rank(method="min").to_numpy()
                    rankings.append(base.iloc[jj][["record_id","gene_id_standard"]].assign(
                        **meta,scope=scope,model=method,true_rank=true_rank,predicted_rank=pred_rank))
                    for k in (1,3,5):
                        if len(jj)<=k:
                            continue
                        hit=score_top(y[jj],score,k)
                        if hit is not None:
                            direction=(np.sign(values[jj])==np.sign(y[jj]))&(y[jj]!=0)
                            region_stats.append(dict(**meta,scope=scope,model=method,k=k,
                                candidates=len(jj),fraction=hit.sum()/k,random=k/len(jj),
                                direction_hits=float(hit@direction) if method!="Distance_rank" else np.nan,
                                direction_total=float(hit@(y[jj]!=0)) if method!="Distance_rank" else np.nan))
    time_rows.append(dict(split=split_name,seconds=perf_counter()-tic))
    print(time_rows[-1],flush=True)
stats=pd.DataFrame(region_stats)
stats=pd.concat([stats,stats.assign(element_class="ALL")],ignore_index=True)
def summarize(frame,keys):
    ans=frame.groupby(keys).agg(regions=("fraction","size"),candidates=("candidates","sum"),
        overlap=("fraction","mean"),random=("random","mean"),direction_hits=("direction_hits","sum"),
        direction_total=("direction_total","sum")).reset_index()
    ans["direction_accuracy"]=ans.direction_hits/ans.direction_total.replace(0,np.nan)
    return ans
metrics=summarize(stats,["split","cell","element_class","scope","model","k"])
repeats=metrics[metrics.split.ne("reference")].groupby(["cell","element_class","scope","model","k"]).agg(
    splits=("split","nunique"),regions_per_split=("regions","mean"),
    mean_overlap=("overlap","mean"),sd_overlap=("overlap","std"),
    mean_random=("random","mean")).reset_index()
for name,data in [
    ("predictions.tsv.gz",pd.concat(predictions)),("calibration.tsv",pd.DataFrame(decisions)),
    ("rankings.tsv.gz",pd.concat(rankings)),("region_coverage.tsv.gz",pd.DataFrame(coverage)),
    ("region_scores.tsv.gz",stats[stats.element_class.ne("ALL")]),("metrics.tsv",metrics),
    ("repeated_summary.tsv",repeats),("timing.tsv",pd.DataFrame(time_rows))]:
    data.to_csv(out/name,sep="\t",index=False)
(out/"config.json").write_text(json.dumps(dict(preparation_seconds=preparation,
    split_extension="SHA256(seed|locus_group) for groups absent from existing v1 split",
    route_order=["v1 Full","Post","Post_gene","masked Agent","distance Ridge"],
    calibration="positive least-squares scale clipped to [0.25, 4] on simulated complete validation rows; select by actual validation Top-1",
    tie_rule="exclude truth boundary ties; fractional expected predicted tie overlap",
    element_class_hierarchy=["DE","promoter","CTCF","H3K27me3","H3K27ac","no H3K27ac","other"],
    mixed_region_rule="mixed if candidate pair classes differ"),indent=2))
print("Preparation",preparation,flush=True)
