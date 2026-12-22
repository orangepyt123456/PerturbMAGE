from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "topk_v1_20261212"
prior = root / "repeated_routes_20261212"
cells = ["K562", "WTC11"]
keys = ["cell_background", "chrom_hg38", "start0_hg38", "end0_hg38"]
methods = ["distance", "Agent", "Post", "Post_gene", "Full"]
ks = [1, 3, 5]
def read(path):
    return pd.read_csv(path, sep="\t")

base = pd.concat([read(root / f"regression_inputs_v1_20261212/{c}_input.tsv.gz")
                  for c in cells], ignore_index=True)
assert not base.duplicated(keys + ["gene_id_standard"]).any()
assert base.effect_scale.eq("author_log2_fold_change").all()
assert np.isfinite(base[["target_effect","distance_bp"]]).all().all()
assert base.groupby(keys).locus_group.nunique().max()==1
all_counts = base.groupby(keys).size()
sizes, denominators, rows, ranks = [], [], [], []
for split_file in sorted(prior.glob("splits_*.tsv.gz")):
    name = split_file.name.removeprefix("splits_").split(".")[0]
    members = read(split_file)
    assert members.groupby("locus_group").split.nunique().max()==1
    test_ids = members.loc[members.split.eq("test"),"record_id"]
    test = base[base.record_id.isin(test_ids)]
    assert len(test)==len(test_ids) and test.record_id.is_unique
    if name == "reference":
        assert test.split.eq("test").all()
        scope = base[base.split.eq("test")]
        counts = scope.groupby(keys).size().rename("measured_genes").to_frame()
    else:
        counts = all_counts.reindex(test.groupby(keys).size().index).rename("measured_genes").to_frame()
    counts["scored_genes"] = test.groupby(keys).size().reindex(counts.index,fill_value=0)
    counts = counts.reset_index().assign(split=name)
    assert (counts.scored_genes<=counts.measured_genes).all()
    sizes.append(counts)
    pred = read(prior / f"predictions_{name}.tsv.gz")
    pred = pred[pred.model.isin(methods[1:])]
    p = pred.pivot(index="record_id",columns="model",values="prediction")
    assert set(p.index)==set(test_ids) and np.isfinite(p).all().all()
    test = test.join(p,on="record_id").assign(distance=-test.distance_bp.abs())
    for region, d in test.groupby(keys):
        if len(d)<2:
            continue
        y = d.target_effect.to_numpy()
        truth = np.abs(y)
        record = dict(zip(keys,region), split=name, n=len(d))
        for model in methods:
            score = d[model].to_numpy()
            if model!="distance":
                score = np.abs(score)
            ranks.append(d[["record_id","gene_id_standard","target_effect","locus_group"]]
                         .assign(**record,model=model,score=score,
                                 prediction=d[model] if model!="distance" else np.nan,
                                 true_rank=pd.Series(-truth).rank(method="min").to_numpy(),
                                 predicted_rank=pd.Series(-score).rank(method="min").to_numpy()))
            for k in ks:
                if len(d)<=k:
                    continue
                tb = np.sort(truth)[-k]
                if np.count_nonzero(truth>=tb)!=k:
                    continue
                actual = truth>=tb
                pb = np.sort(score)[-k]
                above, tied = score>pb, score==pb
                selected = above.astype(float) + tied*((k-above.sum())/tied.sum())
                matched = selected*actual
                direction = (np.sign(y)==np.sign(d[model].to_numpy())) & (y!=0)
                rows.append(dict(**record,k=k,model=model,overlap=matched.sum(),
                                 fraction=matched.sum()/k, random_fraction=k/len(d),
                                 direction_matches=(matched*direction).sum() if model!="distance" else np.nan,
                                 direction_total=(matched*(y!=0)).sum() if model!="distance" else np.nan))
    results = pd.DataFrame(rows)
    for cell,g in counts.groupby("cell_background"):
        for k in ks:
            size_ok = g.scored_genes>k
            eligible = results[(results.split==name)&(results.cell_background==cell)&
                               (results.model=="Full")&(results.k==k)]
            denominators.append(dict(split=name,cell_background=cell,k=k,regions=len(g),
                                     measured_enough=int((g.measured_genes>k).sum()),
                                     scored_enough=int(size_ok.sum()), evaluated=len(eligible),
                                     truth_boundary_ties=int(size_ok.sum())-len(eligible),
                                     full_panel=int((size_ok&(g.measured_genes==g.scored_genes)).sum())))
results = pd.DataFrame(rows)
denom = pd.DataFrame(denominators)
summary = results.groupby(["split","cell_background","k","model"]).agg(
    regions=("fraction","size"), topk_fraction=("fraction","mean"),
    random_fraction=("random_fraction","mean"), direction_matches=("direction_matches","sum"),
    direction_total=("direction_total","sum")).reset_index()
summary["direction_accuracy"] = summary.direction_matches / summary.direction_total.replace(0,np.nan)
assert summary.groupby(["split","cell_background","k"]).regions.nunique().max()==1
for name, df in [("region_coverage.tsv.gz",pd.concat(sizes)),("eligibility.tsv",denom),
                 ("region_scores.tsv.gz",results),("rankings.tsv.gz",pd.concat(ranks)),
                 ("metrics.tsv",summary)]:
    df.to_csv(out/name,sep="\t",index=False)
mean = summary[summary.split.ne("reference")].groupby(["cell_background","k","model"]).agg(
    splits=("split","nunique"), regions_per_split=("regions","mean"),
    mean_overlap_fraction=("topk_fraction","mean"), sd=("topk_fraction","std"),
    mean_random_fraction=("random_fraction","mean")).reset_index()
mean.to_csv(out/"repeated_summary.tsv",sep="\t",index=False)
(out/"config.json").write_text(json.dumps(dict(
    primary_split="reference", sensitivity="five pre-existing test splits",
    region_key=keys, ks=ks, eligibility="candidate count > k; no truth tie at K boundary",
    ranking="absolute measured and predicted log2FC; distance ascending",
    predicted_ties="expected overlap under random tie breaks",
    direction="conditional on overlapping candidates with nonzero measured effect",
    baseline="uniform random expected overlap fraction K/N",
    candidate_universe="measured and scored pairs only; report full measured coverage"),
    indent=2))
print(denom.to_string(index=False))
print(summary[summary.split.eq("reference")].round(4).to_string(index=False))
print(mean.round(4).to_string(index=False))
