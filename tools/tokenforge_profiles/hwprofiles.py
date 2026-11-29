"""Профили оборудования DACAN. Выбор физических карт, аргументов движка и бюджета KV."""
from pathlib import Path
import csv
import json
import os
import subprocess
import sys

MODES = {'4090': '4090', '5080': '5080', 'pair': '2', '2': '2',
         'six': '6', '6': '6', 'cmp4': 'cmp4',
         '6-attention': '6-attention', '6-throughput': '6-throughput', '6-decode': '6-decode'}

def inventory():
    report = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,pci.bus_id,uuid,name,memory.total',
        '--format=csv,noheader,nounits'], text=True, timeout=20)
    cards = []
    for idx, bus, uid, name, mib in csv.reader(report.splitlines(), skipinitialspace=True):
        role = next((k for k, text in [('4090','RTX 4090'),('5080','RTX 5080'),('cmp','CMP 90HX')]
                     if text in name), None)
        cards.append(dict(index=int(idx), pci=bus.rsplit(':',2)[-2]+':'+bus.rsplit(':',1)[-1],
                          uuid=uid, name=name, role=role, mib=int(mib)))
    return cards

def select_cards(layout, cards):
    roles = {}
    for role in ('4090','5080','cmp'):
        matches = sorted((c for c in cards if c['role']==role),key=lambda c:(-c['mib'],c['pci']))
        roles[role] = matches
    ranked = list(roles['cmp'])
    by_pci = {c['pci']:c for c in ranked}
    order = [by_pci[p] for p in layout.get('cmp_order',[]) if p in by_pci]
    order += [c for c in ranked if c not in order]
    out = []
    for role in layout['roles']:
        if role.startswith('cmp'):
            pool = order
            position = int(role[3:])
        else:
            pool = roles[role]
            position = 0
        if position>=len(pool):
            raise ValueError('Для профиля недоступна карта '+role)
        out.append(pool[position])
    if len({c['uuid'] for c in out})!=len(out):
        raise ValueError('Профиль повторяет одну физическую карту')
    return out

def strip_flags(args, valued, switches):
    result = []
    source = iter(args)
    for token in source:
        if token in valued:
            next(source)
        elif token not in switches:
            result.append(token)
    return result

def render(manager, release, layout, cards):
    cfg = dict(manager)
    if cfg.get('model_name')!='qwen3.8-flash-next-dacan-nvfp4-q8':
        return cfg
    boards = select_cards(layout,cards)
    cfg['exe'] = str(release/'dacan')
    cfg['gpu'] = [c['index'] for c in boards]
    cfg['gpu_order'] = 'as_given'
    split = layout.get('split')
    # Older TokenForge servers accept auto or numeric cuts in JSON. The native
    # executable receives measured explicitly in its argument list below.
    cfg['layer_split'] = split if split and split != 'measured' else 'auto'
    vals = {'--max-context','--layer-split','--split-device','--split-device-count','--pipeline-windows',
            '--adapt-async','--spec','--spec-min-p','--pcie-frac','--conversation-cache-reserve-mib'}
    args = strip_flags(cfg['args'],vals,{'--trim-stage-weights'})
    args += ['--max-context',str(layout['context']),'--spec',str(layout['spec']),
             '--spec-min-p',str(layout['floor']),'--pipeline-windows',str(layout['windows']),
             '--conversation-cache-reserve-mib','1024']
    if layout.get('pcie') is not None:
        args += ['--pcie-frac',str(layout['pcie'])]
    optional_buffers = {'kv_resident':'--kv-resident', 'later_reserve_mib':'--vram-reserve-later-mib',
                        'chunk':'--prefill'}
    for key,flag in optional_buffers.items():
        if key in layout:
            args = strip_flags(args,{flag},set())
            args += [flag,str(layout[key])]
    if split:
        args += ['--layer-split',split,'--trim-stage-weights']
        if split=='measured':
            args += ['--split-device-count',str(len(boards))]
    if layout.get('async_adapt'):
        args += ['--adapt-async','1']
    cfg['args'] = args
    cfg['env'] = dict(cfg.get('env') or {}, DACAN_PREFILL_STAGE_ROWS='0',DACAN_SPLIT_LINK_RESIDENCY='1',
                      DACAN_SPLIT_OWN_CHUNK='1',DACAN_SPLIT_FULL_RESIDENT='1' if layout.get('full') else '0')
    if layout.get('trace_residency'):
        cfg['env']['DACAN_TRACE_EXPERT_RESIDENCY']='1'
    return cfg

def prepare(release):
    manager = json.loads((Path.home()/'.config/tokenforge-worker/dacan-manager.json').read_text())
    key = (release/'active-gpus').read_text().strip()
    presets = json.loads((release/'hardware-profiles.json').read_text())
    cfg = render(manager,release,presets[MODES[key]],inventory())
    tmp = release/'active.next.json'
    with open(tmp,'w',opener=lambda p,f:os.open(p,f,0o600)) as dest:
        json.dump(cfg,dest,indent=2)
    os.replace(tmp,release/'active.json')

if __name__=='__main__':
    prepare(Path(__file__).resolve().parent)
