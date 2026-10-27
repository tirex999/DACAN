#!/usr/bin/env python3
# 27.10.2026, вкладка 180b (Вадим «карты не нагружены, цпу на 50 загружен только»): живой замер узла .105 во время
# запроса - полоса ОЗУ по сокетам из счётчиков контроллеров памяти (uncore_imc_*, cas_count_read/write x 64 байта,
# perf_event_open через ctypes - perf на узле не стоит), загрузка ЦП по узлам NUMA (/proc/stat) и карт (nvidia-smi).
# Только чтение.  python3 polosa_ozu_2710.py <секунд> [шаг 0.5]
import ctypes
import glob
import os
import struct
import subprocess
import sys
import time

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
STEP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
libc = ctypes.CDLL(None, use_errno=True)
NR_PERF_EVENT_OPEN = 298


def cfg(dev, name):   # "event=0x04,umask=0x0f" -> config по полям format/
    s = open(dev + "/events/" + name).read().strip()
    c = 0
    for kv in s.split(","):
        k, v = kv.split("=")
        f = open(dev + "/format/" + k).read().strip()          # "config:0-7"
        lo = int(f.split(":")[1].split("-")[0])
        c |= int(v, 0) << lo
    return c


def cpus(s):
    out = []
    for part in s.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


fds = []   # (сокет, fd)
for dev in sorted(glob.glob("/sys/bus/event_source/devices/uncore_imc_*")):
    typ = int(open(dev + "/type").read())
    cm = cpus(open(dev + "/cpumask").read())
    for name in ("cas_count_read", "cas_count_write"):
        if not os.path.exists(dev + "/events/" + name):
            continue
        conf = cfg(dev, name)
        for sock, cpu in enumerate(cm):
            attr = bytearray(128)
            struct.pack_into("<IIQ", attr, 0, typ, 128, conf)
            buf = ctypes.create_string_buffer(bytes(attr), 128)
            fd = libc.syscall(NR_PERF_EVENT_OPEN, buf, -1, cpu, -1, 0)
            if fd < 0:
                print("не открыл %s %s cpu %d: errno %d" % (dev, name, cpu, ctypes.get_errno()))
                continue
            fds.append((sock, fd))
print("счётчиков открыто: %d" % len(fds), flush=True)


def read_all():
    v = {}
    for sock, fd in fds:
        b = os.read(fd, 8)
        v[sock] = v.get(sock, 0) + struct.unpack("<Q", b)[0]
    return v


def node_of_cpu():
    m = {}
    for nd in glob.glob("/sys/devices/system/node/node*"):
        n = int(nd.rsplit("node", 1)[1])
        for c in cpus(open(nd + "/cpulist").read()):
            m[c] = n
    return m


NODE = node_of_cpu()


def stat():
    busy, tot = {}, {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            p = line.split()
            c = int(p[0][3:])
            f = [int(x) for x in p[1:]]
            idle = f[3] + f[4]
            n = NODE.get(c, 0)
            busy[n] = busy.get(n, 0) + sum(f) - idle
            tot[n] = tot.get(n, 0) + sum(f)
    return busy, tot


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return " ".join("%s%%/%sW" % tuple(x.strip() for x in l.split(",")) for l in r)
    except Exception:
        return "-"


c0, s0, t0 = read_all(), stat(), time.time()
end = t0 + DUR
while time.time() < end:
    time.sleep(STEP)
    c1, s1, t1 = read_all(), stat(), time.time()
    dt = t1 - t0
    gb = {k: (c1[k] - c0.get(k, 0)) * 64 / dt / 1e9 for k in c1}
    cpu = {n: 100.0 * (s1[0][n] - s0[0][n]) / max(1, s1[1][n] - s0[1][n]) for n in s1[0]}
    print("%6.1f  ОЗУ сокет0 %6.1f сокет1 %6.1f всего %6.1f ГБ/с | ЦП узел0 %5.1f%% узел1 %5.1f%% | карты %s" % (
        t1 - (end - DUR), gb.get(0, 0), gb.get(1, 0), sum(gb.values()), cpu.get(0, 0), cpu.get(1, 0), gpu()), flush=True)
    c0, s0, t0 = c1, s1, t1
print("== ГОТОВО-ПОЛОСА")
