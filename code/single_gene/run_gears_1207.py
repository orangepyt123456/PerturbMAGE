"""Native GEARS, development RNA only, prediction-before-unsealing protocol."""
import sys, random, hashlib
from native_common_1207 import *
from gears import GEARS, PertData
from gears.utils import GeneSimNetwork, get_similarity_network, create_cell_graph_dataset_for_prediction
from gears.data_utils import get_DE_genes
from torch_geometric.loader import DataLoader
import torch


def save_unscored(path, pred, genes):
    np.savez_compressed(path, conditions=np.array(list(pred), dtype=str),
        mean_logrna=np.stack(list(pred.values())) if pred else np.empty((0, len(genes))),
        gene_names=np.asarray(genes, dtype=str))


def run(name, split_seed, seed):
    assert name in ['k562','rpe1','hepg2'] and split_seed in [120701,120702,120703] and seed in [1,2,3]
    out = B / 'results' / name / str(split_seed) / str(seed) / 'GEARS'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'blind_predictions_completed.json').exists():
        return
    from native_exact_speed_v13 import verify_and_install
    from gears_setup_exact_v13 import install, dropout, slim_graph_metadata
    verify_and_install('GEARS', out / 'loss_equivalence.json')
    install(out / 'setup_equivalence.json')
    fastdrop = dropout(out / 'dropout_equivalence.json')
    torch.set_num_threads(2)
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    a, roles, truth_dev, degs_dev, genes = load(name, split_seed, seed)
    assert not (set(truth_dev) & set(roles['test']))
    z = train_cells(a, roles)
    del a
    assert set(z.obs.role.astype(str)) <= {'train', 'val'}
    assert not set(z.obs.condition.astype(str)) & set(roles['test'])
    # Native DE rank references and prediction controls must not mix in val controls.
    keep = (z.obs.condition.astype(str) != 'ctrl') | (z.obs.role.astype(str) == 'train')
    z = z[keep].copy()
    data = PertData(str(R / 'data/raw/paper_benchmark_v14'),
        gene_set_path=str(devpath(name,split_seed) / 'metadata_pert_genes.pkl'))
    supported = lambda c: all(g in data.gene2go for g in c.split('+') if g != 'ctrl')
    excluded = sorted(c for c in z.obs.condition.astype(str).unique() if not supported(c))
    if excluded:
        (out / 'unexpected_GO_exclusions.json').write_text(json.dumps(excluded, indent=2))
        assert not set(excluded) & (set(roles['train']) | set(roles['val'])), 'Prepared common development roles include unsupported GO targets'
        z = z[~z.obs.condition.astype(str).isin(excluded)].copy()
    assert (z.obs.role.astype(str) == 'train').any() and (z.obs.role.astype(str) == 'val').any()
    z.obs['cell_type'] = pd.Categorical([{'k562':'K562','rpe1':'RPE1','hepg2':'HepG2'}[name]] * z.n_obs)
    z.obs['condition_name'] = z.obs.condition.astype(str)
    z = fastdrop(get_DE_genes(z, False))
    role = z.obs.role.astype(str).to_numpy()
    data.adata = z; data.dataset_name = name + '_' + str(split_seed) + '_' + str(seed)
    data.dataset_path = str(out); data.data_path = str(out)
    data.split = 'no_test'; data.seed = seed; data.train_gene_set_size = 1.; data.subgroup = None
    data.set_pert_genes()
    for split in ['train', 'val', 'test']:
        missing = [c for c in roles[split] if any(g not in data.node_map_pert for g in c.split('+') if g != 'ctrl')]
        assert not missing, f'Prepared common {split} roles missing GEARS perturbation nodes: {missing}'
    data.ctrl_adata = z[(z.obs.condition.astype(str) == 'ctrl') & (role == 'train')].copy()
    assert data.ctrl_adata.n_obs > 0 and set(data.ctrl_adata.obs.role.astype(str)) == {'train'}
    data.gene_names = z.var.gene_name
    data.node_map = {n: i for i, n in enumerate(data.gene_names)}
    data.set2conditions = {k: z.obs.condition[role == k].astype(str).unique().tolist() for k in ['train', 'val']}
    graph_input = slim_graph_metadata(data, z, out / 'graph_input_equivalence.json')
    loaders = {}
    for split in ['train', 'val']:
        zz = graph_input[role == split]
        graphs = []
        for c in zz.obs.condition.astype(str).unique():
            graphs.extend(data.create_cell_graph_dataset(zz, c))
        loaders[split + '_loader'] = DataLoader(graphs, batch_size=32,
            shuffle=split == 'train', drop_last=split == 'train')
    data.dataloader = loaders
    print('GEARS_GRAPHS_DONE', name, seed, flush=True)
    (out / data.dataset_name).mkdir(exist_ok=True)
    co = get_similarity_network('co-express', z[role == 'train'], .4, 20,
        str(out), data.dataset_name, 'no_test', seed, 1., data.set2conditions)
    cn = GeneSimNetwork(co, genes.tolist(), data.node_map)
    import run_gears_v13 as helper
    helper.B = B / 'gears_resources' / name / str(split_seed) / str(seed); helper.B.mkdir(parents=True,exist_ok=True)
    ge, gw = helper.go_edges(data.pert_names.tolist(), data.gene2go)
    model = GEARS(data, device='cuda:0')
    model.model_initialize(hidden_size=64, G_go=torch.tensor(ge), G_go_weight=torch.tensor(gw),
        G_coexpress=cn.edge_index, G_coexpress_weight=cn.edge_weight)
    from gears_indices_exact_v14 import install as install_indices
    rng = torch.get_rng_state(); crng = torch.cuda.get_rng_state_all()
    sample = next(iter(loaders['train_loader'])).to('cuda:0')
    install_indices(model.model, sample, out / 'index_equivalence.json')
    torch.set_rng_state(rng); torch.cuda.set_rng_state_all(crng)
    if (out / 'saved/model.pt').exists():
        model.load_pretrained(str(out / 'saved'))
    else:
        model.train(epochs=15); model.save_model(str(out / 'saved'))
    model.best_model.eval()

    def predict(conditions):
        pred = {}; unsupported = []
        for c in conditions:
            if c == 'ctrl':
                continue
            perts = [g for g in c.split('+') if g != 'ctrl']
            if not all(g in data.node_map_pert for g in perts):
                unsupported.append(c); continue
            # Fixed inference-control sampling independent of training random seed.
            np.random.seed(24); random.seed(24); torch.manual_seed(24); torch.cuda.manual_seed_all(24)
            gs = create_cell_graph_dataset_for_prediction(perts, data.ctrl_adata,
                data.pert_names, 'cuda:0', num_samples=300)
            pp = []
            with torch.no_grad():
                for batch in DataLoader(gs, batch_size=32, shuffle=False):
                    pp.append(model.best_model(batch.to('cuda:0')).cpu().numpy())
            pred[c] = np.concatenate(pp).mean(0)
        return pred, unsupported

    val_pred, unsupported_val = predict(roles['val'])
    assert not unsupported_val and set(val_pred) == set(roles['val']) - {'ctrl'}
    save_unscored(out / 'validation_predictions.npz', val_pred, genes)
    blind_pred, unsupported = predict(roles['test'])
    assert not unsupported and set(blind_pred) == set(roles['test']) - {'ctrl'}
    save_unscored(out / 'blind_predictions.npz', blind_pred, genes)
    extra = dict(training_cells=int((role == 'train').sum()), validation_cells=int((role == 'val').sum()),
        test_fit_cells=0, test_RNA_read=False, test_scored=False, training_seed=seed,
        unsupported_GO=unsupported, unsupported_validation_GO=unsupported_val,
        excluded_development_GO=excluded, epochs_budget=15, hidden_size=64, batch_size=32,
        checkpoint=str(out / 'saved/model.pt'), prediction_controls=300,
        prediction_control_role='train only', graph_fit='Training RNA coexpression; fixed external GO',
        native_equivalence_proofs=['loss_equivalence.json', 'setup_equivalence.json', 'dropout_equivalence.json', 'index_equivalence.json'])
    finish(name, split_seed, seed, 'GEARS', blind_pred, extra)
    extra.update(status='passed', checkpoint_sha256=hashlib.sha256((out / 'saved/model.pt').read_bytes()).hexdigest(),
        n_blind_predictions=len(blind_pred))
    (out / 'blind_predictions_completed.json').write_text(json.dumps(extra, indent=2))



if __name__=='__main__':locked_run(run,'GEARS')
