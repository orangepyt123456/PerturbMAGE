from pathlib import Path
from time import perf_counter
import sys
from threadpoolctl import threadpool_limits

prep_started = perf_counter()
root = Path(__file__).resolve().parent
out = root / "repeated_routes_20261212"
seeds = [20261213, 20261214, 20261215, 20261216, 20261217]
# Reuse the v1 feature extraction and simplex optimizer without executing its training loop.
v1 = (root / "run_three_routes_formal_v1.py").read_text()
exec(compile(v1.split("metrics=[];coverage=[]")[0], "run_three_routes_formal_v1.py", "exec"))
rows = pd.read_csv(root / "three_routes_formal_v1/model_rows.tsv.gz", sep="\t")
keys = ["record_id", "cell_background"]
assert not rows.duplicated(keys).any()
coord = ["chrom_hg38", "start0_hg38", "end0_hg38"]
rows = rows.merge(src[keys + coord + ["gene_id_standard"]], on=keys,
                  validate="one_to_one", how="left")
assert rows.groupby("locus_group").split.nunique().max() == 1
assert rows.locus_group.notna().all()
region = np.stack([cache[k] for k in rows[coord].itertuples(index=False, name=None)])
gene = np.stack([em[g] for g in rows.gene_id_standard.astype(str).str.split(".").str[0]])
channels = ["distance_bp"] + marks
x = np.log1p(rows[channels].abs().to_numpy())
assert all(np.isfinite(a).all() for a in [region, gene, x, rows.target_effect])
seqgene = np.column_stack([region, gene])
groups = rows.locus_group.unique()
config = dict(seeds=seeds, fractions=[0.70, 0.15, 0.15], neighbors=25, folds=5,
              ridge_alpha=1, post_alpha=100, channels=channels,
              group_assignment="One assignment shared across both cell backgrounds",
              missing="Use frozen v1 complete subset; no imputation",
              full_comparator="Lower validation MSE among Agent and Post")
(out / "config.json").write_text(json.dumps(config, indent=2))
prep = perf_counter() - prep_started
print(f"Preparation: {prep:.3f}s", flush=True)

def run(seed):
    begin = perf_counter()
    run_id = "reference" if seed is None else str(seed)
    if seed is None:
        split = rows.split.copy()
    else:
        shuffled = np.random.default_rng(seed).permutation(groups)
        cut = [round(len(groups)*0.70), round(len(groups)*0.85)]
        assignment = {g: name for name, block in zip(
            ["train", "validation", "test"], np.split(shuffled, cut)) for g in block}
        split = rows.locus_group.map(assignment)
    membership = rows[keys + ["locus_group"]].assign(split=split)
    assert membership.groupby("locus_group").split.nunique().max() == 1
    membership.to_csv(out / f"splits_{run_id}.tsv.gz", sep="\t", index=False)
    metrics, weights, predictions, contrasts, times = [], [], [], [], []
    y = rows.target_effect.to_numpy()
    for cell in ["K562", "WTC11"]:
        cell_start = perf_counter()
        tr, va, te = [np.flatnonzero(rows.cell_background.eq(cell) & split.eq(s))
                      for s in ("train", "validation", "test")]
        folds = list(GroupKFold(5).split(tr, groups=rows.locus_group.iloc[tr]))
        assert min(len(a) for a, b in folds) >= 25
        oof = np.empty((len(tr), 6))
        av = np.empty((len(va), 6))
        at = np.empty((len(te), 6))
        for j in range(6):
            col = x[:, j:j+1]
            for a, b in folds:
                estimator = KNeighborsRegressor(n_neighbors=25).fit(col[tr[a]], y[tr[a]])
                oof[b,j] = estimator.predict(col[tr[b]])
            estimator = KNeighborsRegressor(n_neighbors=25).fit(col[tr], y[tr])
            av[:,j], at[:,j] = estimator.predict(col[va]), estimator.predict(col[te])
        models = {}
        def agent(name, cols, learned):
            coeff = fit_mix(oof[:,cols], y[tr]) if learned else np.full(len(cols), 1/len(cols))
            models[name] = av[:,cols] @ coeff, at[:,cols] @ coeff
            weights.extend(dict(cell=cell, model=name, channel=channels[j], weight=c)
                           for j,c in zip(cols, coeff))
        agent("Agent_distance", [0], False)
        agent("Agent_equal", list(range(6)), False)
        agent("Agent", list(range(6)), True)
        for j in range(1,6):
            agent("Agent_without_" + channels[j], [i for i in range(6) if i != j], True)
        for name, data, alpha in [("Post", seqgene, 100), ("Post_sequence", region, 100),
                                  ("Post_gene", gene, 100), ("distance_Ridge", x[:,:1], 1),
                                  ("multifeature_Ridge", x, 1)]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(data[tr], y[tr])
            models[name] = model.predict(data[va]), model.predict(data[te])
        full_val, full_test = (np.column_stack([models[n][k] for n in ("Agent","Post")])
                               for k in (0,1))
        blend = fit_mix(full_val, y[va])
        models["Full"] = full_val @ blend, full_test @ blend
        weights.extend(dict(cell=cell, model="Full", channel=n, weight=c)
                       for n,c in zip(("Agent","Post"), blend))
        models["zero"] = np.zeros(len(va)), np.zeros(len(te))
        models["train_mean"] = np.full(len(va), y[tr].mean()), np.full(len(te), y[tr].mean())
        mse = {}
        val = {}
        for name, (vp, tp) in models.items():
            val[name] = np.mean((vp-y[va])**2)
            mse[name] = np.mean((tp-y[te])**2)
            metrics.append(dict(cell=cell, model=name, n=len(te),
                                loci=rows.locus_group.iloc[te].nunique(), validation_MSE=val[name],
                                MSE=mse[name], MAE=np.mean(abs(tp-y[te])),
                                nMSE=mse[name]/np.mean(y[te]**2)))
            predictions.append(rows.iloc[te][keys+["locus_group","target_effect"]]
                               .assign(model=name,prediction=tp))
        winner = min(("Agent","Post"), key=val.get)
        for name in models:
            reference = (winner if name == "Full" else "Agent" if name.startswith("Agent_")
                         else "Post" if name.startswith("Post_") else None)
            if reference:
                contrasts.append(dict(cell=cell, model=name, comparator=reference,
                                      delta_MSE=mse[name]-mse[reference]))
        times.append(dict(cell=cell, seconds=perf_counter()-cell_start))
    p = pd.concat(predictions)
    for (cell,model), d in p.groupby(["cell_background","model"]):
        expected = next(m["MSE"] for m in metrics if m["cell"]==cell and m["model"]==model)
        assert np.isclose(np.mean((d.prediction-d.target_effect)**2), expected)
        assert set(d.record_id)==set(membership.loc[
            membership.cell_background.eq(cell)&membership.split.eq("test"),"record_id"])
    for name, data in [("metrics",metrics),("weights",weights),("contrasts",contrasts)]:
        pd.DataFrame(data).to_csv(out / f"{name}_{run_id}.tsv",sep="\t",index=False)
    p.to_csv(out / f"predictions_{run_id}.tsv.gz",sep="\t",index=False)
    elapsed = perf_counter()-begin
    (out/f"timing_{run_id}.json").write_text(json.dumps(dict(
        preparation_seconds=prep, split_seconds=elapsed, cells=times),indent=2))
    print(f"{run_id}: {elapsed:.3f}s",flush=True)

with threadpool_limits(limits=1):
    if sys.argv[1] == "first":
        run(seeds[0])
    else:
        assert (out / f"timing_{seeds[0]}.json").exists()
        for seed in [*seeds[1:], None]:
            run(seed)
