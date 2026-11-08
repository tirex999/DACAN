import hashlib,json,os,pathlib,shutil,time,traceback
import api_tune as A
ROOT=A.ROOT;TARGET=pathlib.Path('/root/dacan2s/dacan2_flash_odin.json')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(phase,**kw):
 p=ROOT/'cpu-accept-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'time':time.time(),'phase':phase,**kw},indent=2));os.replace(t,p)
A.save=save
def atomic(data):
 p=TARGET.with_name(TARGET.name+'.codex-cpu-incoming');p.write_bytes(data);os.chmod(p,0o644);os.replace(p,TARGET)
def main():
 stopped=False;changed=False;modified=None;original=None;out={'waves':{}}
 try:
  assert json.loads((ROOT/'pcie-state.json').read_text())['phase']=='production_ready'
  assert A.cmd(['systemctl','is-active','codex-dacan-pcie-check.service'])['rc']!=0
  assert digest(TARGET)=='d8c5b6f37ae9fafdae0aaf17950d1fce09c63f73e438efef53f8d2488befd9e9'
  original=TARGET.read_bytes();(ROOT/'baseline/config.before-pcie.json').write_bytes(original)
  cfg=json.loads(original);assert '--pcie-frac' not in cfg['args'];cfg['args']+=['--pcie-frac','0']
  modified=(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n').encode()
  testcfg=dict(cfg,host='127.0.0.1',port=18000,log=str(ROOT/'cpu-accept-engine.log'))
  cp=ROOT/'cpu-accept-config.json';cp.write_text(json.dumps(testcfg,ensure_ascii=False,indent=2))
  save('stopping_production');r=A.cmd(['systemctl','stop','dacan.service']);assert r['rc']==0,r;stopped=True
  env={'DACAN_NUMA_ARENA_FIRST':'1','DACAN_BATCH_DIRECT_COPY':'1','DACAN_BATCH_MTP':'1','DACAN_BATCH_PIPE_MTP':'1','DACAN_BATCH_PIPE_PREFILL':'0','DACAN_ENGINE_READY_S':'7200'}
  save('loading_test')
  r=A.cmd(['systemd-run','--unit=codex-dacan-mtp-api','--collect','--property=WorkingDirectory=/root/dacan2s','--property=KillMode=control-group','--property=TimeoutStopSec=120',*[f'--setenv={k}={v}' for k,v in env.items()],'/root/strata/.venv/bin/python','-u','/root/dacan2s/serve/server.py','--engine','dacan','--config',str(cp),'--host','127.0.0.1','--port','18000']);assert r['rc']==0,r
  model=A.ready()['model'];A.PCIE_FRAC=0
  prompts=['Напиши подробную реализацию LRU-кеша на Python, объясни устройство, сложность операций и примеры использования. Отвечай развёрнуто, не менее1200слов.','Подробно объясни работу транзакций базы данных при одновременном изменении банковского счёта несколькими пользователями. Разбери уровни изоляции и примеры. Не менее1200слов.','Напиши развёрнутый рассказ о дождливом городе, работе небольшого кафе и неожиданной встрече старых друзей. Не менее1200слов.','Разработай подробный практический план сортировки и дедупликации большого семейного фотоархива. Объясни каждый этап, форматы, резервные копии и проверку. Не менее1200слов.']
  for label in ['russian512_a','russian512_b']:
   save('checking',case=label);out['waves'][label]=A.wave(model,prompts,.9,[512]*4)
   (ROOT/'cpu-accept-results.json').write_text(json.dumps(out,indent=2))
  save('checking',case='solo512');out['solo512']=A.ask(model,prompts[0],.9,512)
  out['cancel']=A.wave(model,prompts,.9,[512]*4,cancel=True);out['idle']=A.idle()
  out['limits']=A.wave(model,['Count from1 to9999 separated by commas.']*4,0,[1,2,3,17])
  text='The secret answer is7341.\n'+''.join(f'Record{i:05d}: alpha beta gamma delta epsilon zeta eta theta.\n' for i in range(400))+'Return only the secret answer.'
  out['cache_first']=A.ask(model,text,0,16);out['cache_second']=A.ask(model,text,0,16)
  out['ok']=all(v['ok'] for v in out['waves'].values()) and not out['solo512'].get('error') and out['cancel']['ok'] and out['cache_second']['text'].strip()=='7341' and (out['cache_second'].get('usage') or {}).get('prompt_tokens_details',{}).get('cached_tokens',0)>0 and [(r.get('usage') or {}).get('completion_tokens') for r in out['limits']['rows']]==[1,2,3,17]
  out['target_met']=out['ok'] and min(v['aggregate_tps'] for v in out['waves'].values())>=70
  (ROOT/'cpu-accept-results.json').write_text(json.dumps(out,indent=2))
  if out['target_met']:
   assert TARGET.read_bytes()==original,'Configuration changed during test'
   atomic(modified);changed=True
   (ROOT/'cpu-selected-config.json').write_bytes(modified)
   save('selected',tps={k:v['aggregate_tps'] for k,v in out['waves'].items()},config_sha256=hashlib.sha256(modified).hexdigest())
  else:save('not_selected',ok=out['ok'],tps={k:v['aggregate_tps'] for k,v in out['waves'].items()})
 except BaseException as e:
  (ROOT/'cpu-accept-error.txt').write_text(traceback.format_exc());save('error',error=str(e))
 finally:
  A.cmd(['systemctl','stop',A.UNIT])
  if stopped:
   try:
    save('restoring_production',selected=changed);r=A.cmd(['systemctl','start','dacan.service']);health=A.ready('http://127.0.0.1:8000','dacan.service')
    assert health.get('max_context')==1048576,health
    save('production_ready',selected=changed,config_sha256=digest(TARGET),health=health,restore=r)
   except BaseException:
    if changed and TARGET.read_bytes()==modified:
     A.cmd(['systemctl','stop','dacan.service']);atomic(original);A.cmd(['systemctl','start','dacan.service']);health=A.ready('http://127.0.0.1:8000','dacan.service');save('rolled_back',health=health)
    raise
if __name__=='__main__':main()
