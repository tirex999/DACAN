"""Private CT200 MTP acceptance harness. Runs only during the authorised test window."""
import hashlib,json,os,pathlib,queue,subprocess,sys,threading,time,traceback

ROOT=pathlib.Path('/root/codex_dacan_mtp_20261108')
SOURCE=pathlib.Path('/root/codex_dacan_multi_20261107/src')
sys.path.insert(0,str(SOURCE/'tools'))
import batch_test

PROMPTS=[
 'Write a concise Python function for binary search.',
 'Give a compact explanation of photosynthesis.',
 'Describe a rainy city street in a few sentences.',
 'List practical steps for sorting a folder of photographs.',
]

def save(phase,**kw):
 d={'time':time.time(),'phase':phase,**kw};p=ROOT/'native-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));os.replace(t,p)

def cmd(args,timeout=150):
 p=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
 return {'rc':p.returncode,'out':p.stdout[-6000:],'err':p.stderr[-2000:]}

class Native:
 def __init__(self,cfg,label,mtp):
  self.q=queue.Queue();self.log_path=ROOT/f'native-{label}.log';self.log=self.log_path.open('w')
  env=dict(os.environ,**cfg.get('env',{}));env.update(CUDA_VISIBLE_DEVICES='1,0',DACAN_NUMA_ARENA_FIRST='1',DACAN_BATCH_DIRECT_COPY='1',DACAN_BATCH_MTP=str(int(mtp)),DACAN_BATCH_PIPE_MTP=str(int(mtp)),DACAN_BATCH_PIPE_PREFILL='0',DACAN_IQ_MT_MIN='1')
  env['LD_LIBRARY_PATH']=':'.join(cfg.get('lib_dirs',[])+[env.get('LD_LIBRARY_PATH','')])
  args=list(cfg['args'])+['--layer-split','22','--batch-groups','2','--prompt-cache','0','--conversation-cache-mib','0','--adapt-swaps','0','--pcie-frac','0','--expert-profile',str(ROOT/'fixed-profile.bin'),'--prefill','512']
  self.p=subprocess.Popen([cfg['exe'],'--serve',*args],cwd=cfg['cwd'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env)
  def read():
   for line in self.p.stdout:self.q.put(line.rstrip())
   self.q.put(None)
  threading.Thread(target=read,daemon=True).start()
  try:
   while not self.line(900).startswith('READY'):pass
  except BaseException:
   self.close(force=True);raise
 def line(self,timeout=180):
  try:v=self.q.get(timeout=timeout)
  except queue.Empty:raise RuntimeError('Native timeout; see '+str(self.log_path))
  if v is None:raise RuntimeError('Native exited '+str(self.p.poll())+'; '+self.log_path.read_text(errors='replace')[-1800:])
  if v.startswith(('ERR','FATAL')):raise RuntimeError(v)
  return v
 def send(self,line):
  self.p.stdin.write(line+'\n');self.p.stdin.flush()
 def close(self,force=False):
  if self.p.poll() is None:
   if not force:
    try:self.send('QUIT');self.p.wait(timeout=60)
    except Exception:force=True
   if force:
    self.p.terminate()
    try:self.p.wait(timeout=30)
    except subprocess.TimeoutExpired:self.p.kill();self.p.wait(timeout=15)
  self.log.close()

def key(temp,seed=117):return f'temperature={temp} top_p=0.95 top_k=20 seed={seed}'

def solo(eng,ids,temp,n=64):
 eng.send(f'GEN {n} {key(temp)} '+','.join(map(str,ids)))
 got=[]
 while True:
  line=eng.line()
  if line.startswith('T '):got.append(int(line.split()[1]))
  if line.startswith('DONE '):return got

def batch(eng,prompts,temp,caps=None,seeds=None,cancel=False):
 caps=caps or [64]*len(prompts);seeds=seeds or [117]*len(prompts)
 got={i:[] for i in range(len(prompts))};done={};admit={};started=time.monotonic();cancel_sent=False
 for i,(ids,cap,seed) in enumerate(zip(prompts,caps,seeds)):
  # Queue admissions together: no scheduler-dependent gap between BADM and the next BGEN.
  eng.send(f'BGEN {i} {cap} {key(temp,seed)} '+','.join(map(str,ids)))
 while len(done)<len(prompts) or len(admit)<len(prompts):
  line=eng.line();parts=line.split()
  if not parts:continue
  if parts[0]=='T':
   # Before BADM, T belongs to the next sequential admission.
   i=len(admit);got[i].append(int(parts[1]))
  elif parts[0]=='BT':got[int(parts[1])].append(int(parts[2]))
  elif parts[0]=='BADM':
   i=int(parts[1]);admit[i]=int(parts[2])
   if not admit[i]:done[i]='admission_done'
  elif parts[0]=='BDONE':done[int(parts[1])]=line
  if cancel and len(admit)==len(prompts) and not cancel_sent and sum(map(len,got.values()))>=16:
   for i in got:eng.send(f'BSTOP {i}')
   cancel_sent=True
 result={'tokens':[got[i] for i in got],'done':done,'admit':admit,'wall_s':time.monotonic()-started,'cancel_sent':cancel_sent}
 if not cancel:
  assert all(len(got[i])==caps[i] for i in got),result
 return result

def run_arm(cfg,label,mtp,prompts):
 save('loading',arm=label)
 eng=Native(cfg,label,mtp);out={'label':label,'mtp':mtp,'cases':{}}
 try:
  for temp in [0,.7]:
   save('checking',arm=label,temperature=temp)
   ref=[solo(eng,ids,temp) for ids in prompts]
   b1=batch(eng,prompts,temp);b2=batch(eng,prompts,temp)
   out['cases'][str(temp)]={'solo':ref,'batch1':b1,'batch2':b2,'repeat_equal':b1['tokens']==b2['tokens'],'solo_equal':ref==b1['tokens']}
   (ROOT/f'native-{label}.json').write_text(json.dumps(out,indent=2))
  out['mixed']=batch(eng,prompts,.7,caps=[1,2,3,17],seeds=[117,118,119,120])
  out['cancel']=batch(eng,prompts,.7,caps=[256]*4,cancel=True)
  out['after_cancel']=batch(eng,prompts,0,caps=[8]*4)
  out['ok']=all(c['repeat_equal'] and c['solo_equal'] for c in out['cases'].values()) and out['cancel']['cancel_sent']
 finally:eng.close()
 (ROOT/f'native-{label}.json').write_text(json.dumps(out,indent=2))
 return out

def main():
 cfg=json.loads((ROOT/'baseline/config.json').read_text())
 tok=batch_test.tokenizer(cfg['tokenizer'])
 prompts=[tok.encode(f'<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',parse_special=True) for p in PROMPTS]
 results={};stopped=False
 try:
  assert hashlib.sha256(pathlib.Path(cfg['exe']).read_bytes()).hexdigest()=='37f6aec0d09598d3349f15d700465e22f65b3f8ebf8dfce7188476d7414c3abf'
  save('stopping_production');r=cmd(['systemctl','stop','dacan.service']);assert r['rc']==0,r;stopped=True
  for label,mtp in [('plain',False),('mtp',True)]:results[label]=run_arm(cfg,label,mtp,prompts)
  comparisons={str(t):results['plain']['cases'][str(t)]['batch1']['tokens']==results['mtp']['cases'][str(t)]['batch1']['tokens'] for t in [0,.7]}
  (ROOT/'native-summary.json').write_text(json.dumps({'arms':{k:v['ok'] for k,v in results.items()},'plain_mtp_equal':comparisons},indent=2))
  save('native_complete',comparisons=comparisons)
 except BaseException as e:
  (ROOT/'native-error.txt').write_text(traceback.format_exc());save('error',error=str(e))
 finally:
  if stopped:
   save('restoring_production');r=cmd(['systemctl','start','dacan.service']);save('production_started',restore=r)

if __name__=='__main__':main()
