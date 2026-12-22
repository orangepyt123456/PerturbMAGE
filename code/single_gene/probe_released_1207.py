"""Metadata-only released checkpoint/environment probe; no RNA matrix values."""
import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import zipfile
import numpy as np


def file_info(p):
    p=Path(p)
    return dict(path=str(p),exists=p.exists(),bytes=p.stat().st_size if p.is_file() else None)


def array_headers(path):
    result={}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.npy'):continue
            with z.open(name) as f:
                version=np.lib.format.read_magic(f)
                shape,order,dtype=np.lib.format._read_array_header(f,version)
            result[name]=dict(shape=list(shape),dtype=str(dtype),fortran_order=order)
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--project-root',default='/cluster3/labData/rchen/ePerturb');a.add_argument('--output',required=True);args=a.parse_args();r=Path(args.project_root)
    out=dict(metadata_only=True,rna_values_read=False,weight_tensors_loaded=False,gpu_modules_imported=False,scgpt={},state={},celloracle={},environments=[])
    for name in ['scgpt-replogle-base-ft','scGPT-norman-ft']:
        p=r/'models/gene_paper_v14'/name;entry=dict(files={n:file_info(p/n) for n in ['download_manifest.json','args.json','vocab.json','best_model.pt']})
        for n in ['download_manifest.json','args.json']:
            if (p/n).exists():entry[n]=json.loads((p/n).read_text())
        if (p/'vocab.json').exists():
            v=json.loads((p/'vocab.json').read_text());entry['vocab']=dict(n=len(v),first_labels=list(v)[:15])
        out['scgpt'][name]=entry
    out['scgpt']['native_source']=file_info(r/'models/scGPT_repo/scgpt/model/generation_model.py')
    for ck in sorted((r/'models/state_gene_v13').rglob('best.ckpt')) if (r/'models/state_gene_v13').exists() else []:
        p=ck.parent.parent;entry={'files':{n:file_info(p/n) for n in ['var_dims.pkl','batch_onehot_map.pkl','pert_onehot_map.pt','checkpoints/best.ckpt']}}
        for filename in ['var_dims.pkl','batch_onehot_map.pkl']:
            f=p/filename
            if not f.exists():continue
            try:
                data=pickle.load(open(f,'rb'))
                if filename=='var_dims.pkl':
                    entry['var_dims_keys']=list(data);entry['native_gene_names']=list(map(str,data.get('gene_names',[])))
                    entry['var_dims_summary']={str(k):str(v)[:200] for k,v in data.items() if k!='gene_names'}
                else:entry['batch_map']={str(k):dict(shape=list(np.asarray(v).shape),index=int(np.asarray(v).argmax())) for k,v in data.items()}
            except Exception as e:entry[filename+'_error']=str(e)
        out['state'][str(p)]=entry
    out['state']['control_caches']={}
    for name in ['replogle_k562_essential','replogle_rpe1_essential','hepg2']:
        p=r/'data/processed/benchmarks/gene_v1_4/state_full_raw'/name;entry={'cache':file_info(p/'controls.npz')}
        for filename in ['input_proof.json','normalization_probe.json','strict_loading.json']:
            if (p/filename).exists():entry[filename]=json.loads((p/filename).read_text())
        if (p/'controls.npz').exists():entry['array_headers_only']=array_headers(p/'controls.npz')
        out['state']['control_caches'][name]=entry
    prior=r/'repos/gene_benchmark/CellOracle/celloracle/data/promoter_base_GRN/hg38_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet'
    out['celloracle']['official_prior']=file_info(prior)
    try:
        spec=importlib.util.find_spec('celloracle');out['celloracle']['current_interpreter_spec']=None if spec is None else dict(origin=spec.origin,search_locations=list(spec.submodule_search_locations or []))
    except Exception as e:out['celloracle']['current_interpreter_spec_error']=str(e)
    envroots=[r/'envs',r.parent/'envs',Path.home()/'miniconda3/envs',Path.home()/'anaconda3/envs']
    for parent in envroots:
        if not parent.is_dir():continue
        for env in sorted(parent.iterdir()):
            if not env.is_dir():continue
            sites=list(env.glob('lib/python*/site-packages'))+[env/'Lib/site-packages']
            packages=[]
            for site in sites:
                if site.is_dir():packages += [p.name for p in site.iterdir() if any(p.name.lower().startswith(x) for x in ['celloracle','scgpt','state','scvi','torch','transformers','numpy'])]
            out['environments'].append(dict(path=str(env),python=file_info(env/'bin/python'),relevant_packages=sorted(packages)))
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(str(output),flush=True)


if __name__=='__main__':main()
