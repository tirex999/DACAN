import json,os,pathlib,subprocess,time,traceback
import api_tune as A
ROOT=A.ROOT;UNIT=A.UNIT
def save(phase,**kw):
 p=ROOT/'pcie-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'time':time.time(),'phase':phase,**kw},indent=2));os.replace(t,p)
A.save=save
def main():
 stopped=False;out={'waves':{}}
 try:
  assert json.loads((ROOT/'deploy-state.json').read_text())['phase']=='ready'
  cfg=json.loads((ROOT/'baseline/config.json').read_text());cfg['args']+=['--pcie-frac','0']
  cfg.update(host='127.0.0.1',port=18000,log=str(ROOT/'pcie-engine.log'))
  cp=ROOT/'pcie-config.json';cp.write_text(json.dumps(cfg,indent=2))
  save('stopping_production');r=A.cmd(['systemctl','stop','dacan.service']);assert r['rc']==0,r;stopped=True
  env={'DACAN_NUMA_ARENA_FIRST':'1','DACAN_BATCH_DIRECT_COPY':'1','DACAN_BATCH_MTP':'1','DACAN_BATCH_PIPE_MTP':'1','DACAN_BATCH_PIPE_PREFILL':'0','DACAN_ENGINE_READY_S':'7200'}
  save('loading')
  r=A.cmd(['systemd-run','--unit=codex-dacan-mtp-api','--collect','--property=WorkingDirectory=/root/dacan2s','--property=KillMode=control-group','--property=TimeoutStopSec=120',*[f'--setenv={k}={v}' for k,v in env.items()],'/root/strata/.venv/bin/python','-u','/root/dacan2s/serve/server.py','--engine','dacan','--config',str(cp),'--host','127.0.0.1','--port','18000']);assert r['rc']==0,r
  model=A.ready()['model']
  A.PCIE_FRAC=.36;out['warmup']=A.wave(model,A.PROMPTS,.9,[64]*4)
  for label,frac in [('pcie36_a',.36),('cpu0_a',0),('pcie36_b',.36),('cpu0_b',0)]:
   save('checking',case=label,pcie_frac=frac);A.PCIE_FRAC=frac
   out['waves'][label]=A.wave(model,A.PROMPTS,.9,[256]*4)
   (ROOT/'pcie-results.json').write_text(json.dumps(out,indent=2))
  A.PCIE_FRAC=0
  ru=['Напиши на Python реализацию LRU-кеша с примером использования.','Объясни, как транзакции базы данных защищают счёт при одновременном обновлении двумя пользователями.','Напиши небольшой рассказ о дождливом городе, с началом и концовкой.','Составь практический план сортировки большой семейной коллекции фотографий и удаления дубликатов.']
  save('checking',case='cpu0_russian');out['waves']['cpu0_russian']=A.wave(model,ru,.9,[256]*4)
  out['limits']=A.wave(model,['Count from 1 to 9999, comma separated.']*4,0,[1,2,3,17])
  out['ok']=all(v['ok'] for v in out['waves'].values()) and [(r.get('usage') or {}).get('completion_tokens') for r in out['limits']['rows']]==[1,2,3,17]
  (ROOT/'pcie-results.json').write_text(json.dumps(out,indent=2))
  save('compared',ok=out['ok'],tps={k:v['aggregate_tps'] for k,v in out['waves'].items()})
 except BaseException as e:
  (ROOT/'pcie-error.txt').write_text(traceback.format_exc());save('error',error=str(e))
 finally:
  A.cmd(['systemctl','stop',UNIT])
  if stopped:
   save('restoring_production');r=A.cmd(['systemctl','start','dacan.service']);A.ready('http://127.0.0.1:8000','dacan.service');save('production_ready',restore=r)
if __name__=='__main__':main()
