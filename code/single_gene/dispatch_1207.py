"""Restartable isolated experiment queues. Scores never control queued choices."""
import os,sys,json,time,subprocess,threading,queue,fcntl
from pathlib import Path
R=Path('/cluster3/labData/rchen/ePerturb');B=R/'data/processed/benchmarks/gene_1207';O=R/'reports/gene_1207';L=O/'logs';L.mkdir(parents=True,exist_ok=True)
MODE=sys.argv[1];J=queue.Queue();LOCK=threading.Lock();STATUS={}
def write():
 p=O/(MODE+'_queue.json.tmp');p.write_text(json.dumps(STATUS,indent=2));p.replace(O/(MODE+'_queue.json'))
def call(script,name,split,seed,device):
 key=f'{script}/{name}/{split}/{seed}';env=os.environ.copy();env.update(LD_PRELOAD=str(R/'envs/epc/lib/libstdc++.so.6'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=str(device),PYTHONUNBUFFERED='1')
 for k in ['NUMBA_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME']:env[k]=str(R/'data/cache'/k.lower())
 python=R/'envs'/('biolord_v13' if script=='run_biolord_1207.py' else 'gene_baselines_v13' if script in ['run_gears_1207.py','run_scouter_1207.py'] else 'epc')/'bin/python'
 with LOCK:STATUS[key]=dict(status='running',started=time.time(),device=device);write()
 with open(L/(key.replace('/','_')+'.log'),'a') as log:
  result=subprocess.run([str(python),'-u',str(R/'scripts'/script),name,str(split),str(seed)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
 with LOCK:STATUS[key].update(status='passed' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());write()
 return result.returncode
def worker(device):
 while True:
  try:job=J.get_nowait()
  except queue.Empty:return
  script,name,split,seed=job
  if MODE=='native':
   ready=B/'datasets'/name/'development'/str(split)/'completed.json';waitstart=time.time()
   while not ready.exists():
    if time.time()-waitstart>3600:
     with LOCK:STATUS['/'.join(map(str,job))]=dict(status='blocked_missing_dev_input');write()
     break
    time.sleep(15)
   if not ready.exists():J.task_done();continue
  call(*job,device);J.task_done()
def main():
 assert MODE in ['own','native','ablation','frozen']
 scripts={'own':['run_own_1207.py'],'native':['run_gears_1207.py','run_scouter_1207.py','run_biolord_1207.py'],'ablation':['run_ablation_1207.py'],'frozen':['run_frozen_heads_1207.py']}[MODE]
 # First cover each context before processing all repetitions.
 for split in [120701,120702,120703]:
  for seed in [1,2,3]:
   for name in ['hepg2','k562','rpe1']:
    for script in scripts:J.put((script,name,split,seed))
 if (O/(MODE+'_queue.json')).exists():STATUS.update(json.load(open(O/(MODE+'_queue.json'))))
 with open(O/(MODE+'_queue.lock'),'a') as h:
  fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
  workers=[threading.Thread(target=worker,args=(d,)) for d in ([0,1] if MODE=='native' else [-1,-1])]
  for w in workers:w.start()
  for w in workers:w.join()
 print('QUEUE_FINISHED',MODE,flush=True)
if __name__=='__main__':main()
