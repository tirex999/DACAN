"""Matched HTTP workload on the production profile; no configuration changes to production."""
import concurrent.futures,hashlib,json,os,pathlib,statistics,subprocess,threading,time,traceback,urllib.request
ROOT=pathlib.Path('/root/codex_dacan_mtp_20261108');UNIT='codex-dacan-mtp-api.service';URL='http://127.0.0.1:18000'
PCIE_FRAC=.36
PROMPTS=[
 'Write a complete Python implementation of an LRU cache with a short usage example.',
 'Explain how a database transaction preserves consistency when two users update the same account.',
 'Describe a rainy city street as a short story with a clear beginning and ending.',
 'Give a practical plan for sorting and deduplicating a large folder of family photographs.',
]
def cmd(a,timeout=150):
 p=subprocess.run(a,capture_output=True,text=True,timeout=timeout);return {'rc':p.returncode,'out':p.stdout[-2500:],'err':p.stderr[-2500:]}
def save(phase,**kw):
 d={'time':time.time(),'phase':phase,**kw};p=ROOT/'api-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));os.replace(t,p)
def get(path,url=URL):
 with urllib.request.urlopen(url+path,timeout=5) as r:return json.load(r)
def ready(url=URL,unit=UNIT):
 for i in range(360):
  try:
   d=get('/health',url)
   if d.get('loaded'):return d
  except Exception:pass
  if i>2 and cmd(['systemctl','is-active',unit],10)['out'].strip() not in {'active','activating'}:raise RuntimeError('Stopped during load '+str(cmd(['journalctl','-u',unit,'-n','15','--no-pager'])))
  time.sleep(3)
 raise RuntimeError('Loading did not complete; inspect phase log')
def ask(model,prompt,temp,cap=256,seed=117,barrier=None,cancel=False):
 body={'model':model,'messages':[{'role':'user','content':prompt}],'max_tokens':cap,'temperature':temp,'top_p':.95,'top_k':20,'seed':seed,'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},'stream':True,'stream_options':{'include_usage':True}}
 body['dacan_tune']={'pcie_frac':PCIE_FRAC};body['seed']=9
 if barrier:barrier.wait(timeout=20)
 start=time.monotonic();out={'text':'','events':[],'usage':None}
 try:
  req=urllib.request.Request(URL+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=240) as r:
   for line in r:
    if not line.startswith(b'data: '):continue
    raw=line[6:].strip()
    if raw==b'[DONE]':break
    ev=json.loads(raw)
    if ev.get('error'):raise RuntimeError(str(ev['error']))
    if ev.get('usage'):out['usage']=ev['usage']
    for c in ev.get('choices',[]):
     delta=c.get('delta',{});text=delta.get('content') or delta.get('reasoning_content') or ''
     if text:out['text']+=text;out['events'].append(time.monotonic()-start)
     if c.get('finish_reason'):out['finish']=c['finish_reason']
    if cancel and len(out['events'])>=5:out['cancelled']=True;break
 except Exception as e:out['error']=str(e)
 out['wall_s']=time.monotonic()-start;out['sha256']=hashlib.sha256(out['text'].encode()).hexdigest()
 if out['events']:out['ttft_s']=out['events'][0]
 return out
def wave(model,prompts,temp,caps=None,cancel=False):
 gate=threading.Barrier(len(prompts));started=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
  jobs=[pool.submit(ask,model,p,temp,(caps or [256]*len(prompts))[i],117+i,gate,cancel) for i,p in enumerate(prompts)]
  rows=[j.result() for j in jobs]
 wall=time.monotonic()-started;total=sum((r.get('usage') or {}).get('completion_tokens',0) for r in rows)
 return {'rows':rows,'wall_s':wall,'tokens':total,'aggregate_tps':total/wall,'ok':all(not r.get('error') and r['text'] and (cancel or (r.get('usage') or {}).get('completion_tokens',0)>0) for r in rows)}
def idle():
 for i in range(90):
  live=get('/metrics').get('live',{})
  if not any(live.get(k,0) for k in ['running','queued','waiting','admitting']):return live
  time.sleep(.5)
 raise RuntimeError('Requests did not drain after cancellation')
def run_arm(cfg,label,mtp):
 cfg=dict(cfg,host='127.0.0.1',port=18000,log=str(ROOT/f'api-{label}-engine.log'))
 cp=ROOT/f'api-{label}-config.json';cp.write_text(json.dumps(cfg,indent=2))
 save('loading',arm=label)
 env={'DACAN_NUMA_ARENA_FIRST':'1','DACAN_BATCH_DIRECT_COPY':'1','DACAN_BATCH_MTP':str(int(mtp)),'DACAN_BATCH_PIPE_MTP':str(int(mtp)),'DACAN_BATCH_PIPE_PREFILL':'0','DACAN_ENGINE_READY_S':'7200'}
 r=cmd(['systemd-run','--unit=codex-dacan-mtp-api','--collect','--property=WorkingDirectory=/root/dacan2s','--property=KillMode=control-group','--property=TimeoutStopSec=120',*[f'--setenv={k}={v}' for k,v in env.items()],'/root/strata/.venv/bin/python','-u','/root/dacan2s/serve/server.py','--engine','dacan','--config',str(cp),'--host','127.0.0.1','--port','18000']);assert r['rc']==0,r
 out={'label':label,'mtp':mtp,'cases':{}}
 try:
  model=ready()['model']
  cases=[('greedy', [f'Client {i}: output integers from 1 to 5000 in order separated by commas. Begin with 1. No explanation.' for i in range(4)],0,[256]*4),('sampled',PROMPTS,.7,[256]*4),('hot',PROMPTS,.9,[128]*4)]
  for name,prompts,temp,caps in cases:
   save('checking',arm=label,case=name);out['cases'][name]=wave(model,prompts,temp,caps)
   (ROOT/f'api-{label}.json').write_text(json.dumps(out,indent=2))
  out['limits']=wave(model,['Count from 1 to 5000 separated by commas.']*4,.7,[1,2,3,17])
  assert [(r.get('usage') or {}).get('completion_tokens') for r in out['limits']['rows']]==[1,2,3,17],out['limits']
  out['cancel']=wave(model,PROMPTS,.7,[512]*4,cancel=True);out['idle']=idle()
  out['post_cancel']=ask(model,'Return only the integer 7341.',0,16)
  text='The secret answer is 7341.\n'+''.join(f'Record {i:05d}: alpha beta gamma delta epsilon zeta eta theta.\n' for i in range(400))+'Return only the secret answer.'
  out['cache_first']=ask(model,text,0,16);out['cache_second']=ask(model,text,0,16)
  out['ok']=all(v['ok'] for v in out['cases'].values()) and out['post_cancel']['text'].strip()=='7341' and out['cache_second']['text'].strip()=='7341' and (out['cache_second'].get('usage') or {}).get('prompt_tokens_details',{}).get('cached_tokens',0)>0 and out['cancel']['ok']
  (ROOT/f'api-{label}.json').write_text(json.dumps(out,indent=2))
 finally:
  cmd(['systemctl','stop',UNIT])
 return out
def main():
 results={};stopped=False
 try:
  cfg=json.loads((ROOT/'baseline/config.json').read_text())
  assert hashlib.sha256(pathlib.Path(cfg['exe']).read_bytes()).hexdigest()=='37f6aec0d09598d3349f15d700465e22f65b3f8ebf8dfce7188476d7414c3abf'
  assert cmd(['systemctl','is-active','codex-dacan-mtp-native.service'])['rc']!=0,'Native test still active'
  save('stopping_production');r=cmd(['systemctl','stop','dacan.service']);assert r['rc']==0,r;stopped=True
  for label,mtp in [('plain1',False),('mtp',True),('plain2',False)]:results[label]=run_arm(cfg,label,mtp)
  summary={'arms':{k:v['ok'] for k,v in results.items()},'cases':{k:{c:{'wall_s':w['wall_s'],'tokens':w['tokens'],'aggregate_tps':w['aggregate_tps']} for c,w in v['cases'].items()} for k,v in results.items()}}
  (ROOT/'api-summary.json').write_text(json.dumps(summary,indent=2));save('compared',summary=summary)
 except BaseException as e:
  (ROOT/'api-error.txt').write_text(traceback.format_exc());save('error',error=str(e))
 finally:
  cmd(['systemctl','stop',UNIT])
  if stopped:
   save('restoring_production');r=cmd(['systemctl','start','dacan.service']);ready('http://127.0.0.1:8000','dacan.service');save('production_ready',restore=r)
if __name__=='__main__':main()
