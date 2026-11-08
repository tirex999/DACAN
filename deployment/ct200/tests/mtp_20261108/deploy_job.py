import hashlib,json,os,pathlib,subprocess,time,traceback,urllib.request
ROOT=pathlib.Path('/root/codex_dacan_mtp_20261108')
DROP=pathlib.Path('/etc/systemd/system/dacan.service.d/zz-codex-multiuser-20261107.conf')
def cmd(a,timeout=150):
 p=subprocess.run(a,capture_output=True,text=True,timeout=timeout)
 return {'rc':p.returncode,'out':p.stdout[-4000:],'err':p.stderr[-2000:]}
def save(phase,**kw):
 p=ROOT/'deploy-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'time':time.time(),'phase':phase,**kw},indent=2));os.replace(t,p)
def ready():
 for i in range(360):
  try:
   with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3) as r:d=json.load(r)
   if d.get('loaded'):return d
  except Exception:pass
  if i>2 and cmd(['systemctl','is-active','dacan.service'],10)['out'].strip() not in {'active','activating'}:raise RuntimeError('Service stopped during loading')
  time.sleep(3)
 raise RuntimeError('Readiness failed; inspect loading phase')
def atomic(data):
 t=DROP.with_name(DROP.name+'.codex-incoming');t.write_bytes(data);os.chmod(t,0o644);os.replace(t,DROP)
def main():
 original=None;modified=None;changed=False;stopped=False
 try:
  selection=json.loads((ROOT/'selected.json').read_text());assert selection['validated'] and selection['enable_mtp']
  assert json.loads((ROOT/'api-state.json').read_text())['phase']=='production_ready'
  assert cmd(['systemctl','is-active','codex-dacan-mtp-api-job.service'])['rc']!=0
  original=(ROOT/'baseline/multiuser.conf').read_bytes();assert DROP.read_bytes()==original,'Drop-in changed since baseline'
  for p,want in [('/root/dacan2s/build/dacan_odin','37f6aec0d09598d3349f15d700465e22f65b3f8ebf8dfce7188476d7414c3abf'),('/root/dacan2s/serve/server.py','27a36f0313b1d7137f7521c85a180ab78e06aee4dad822eff5a5394b193ef4aa'),('/root/dacan2s/dacan2_flash_odin.json','d8c5b6f37ae9fafdae0aaf17950d1fce09c63f73e438efef53f8d2488befd9e9')]:
   assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==want,p+' changed'
  modified=original
  for k in ['DACAN_BATCH_MTP','DACAN_BATCH_PIPE_MTP']:
   old=(k+'=0').encode();assert modified.count(old)==1;modified=modified.replace(old,(k+'=1').encode())
  save('stopping_production');r=cmd(['systemctl','stop','dacan.service']);assert r['rc']==0,r;stopped=True
  assert DROP.read_bytes()==original,'Drop-in changed during stop'
  atomic(modified);changed=True
  r=cmd(['systemctl','daemon-reload'],30);assert r['rc']==0,r
  save('loading_mtp');r=cmd(['systemctl','start','dacan.service']);assert r['rc']==0,r
  health=ready();assert health['max_context']==1048576,health
  unit=cmd(['systemctl','show','dacan.service','-p','Environment','-p','MainPID'])
  assert 'DACAN_BATCH_MTP=1' in unit['out'] and 'DACAN_BATCH_PIPE_MTP=1' in unit['out'],unit
  assert hashlib.sha256(pathlib.Path('/root/dacan2s/dacan2_flash_odin.json').read_bytes()).hexdigest()=='d8c5b6f37ae9fafdae0aaf17950d1fce09c63f73e438efef53f8d2488befd9e9'
  save('ready',health=health,unit=unit,drop_sha256=hashlib.sha256(modified).hexdigest(),selection=selection)
 except BaseException as e:
  (ROOT/'deploy-error.txt').write_text(traceback.format_exc());save('error',error=str(e))
  if changed and DROP.read_bytes()==modified:
   cmd(['systemctl','stop','dacan.service']);atomic(original);cmd(['systemctl','daemon-reload'],30);cmd(['systemctl','start','dacan.service']);health=ready();save('rolled_back',error=str(e),health=health)
  elif stopped:
   cmd(['systemctl','start','dacan.service'])
  raise
if __name__=='__main__':main()
