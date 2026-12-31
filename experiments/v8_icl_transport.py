"""Optional client for the ICL-NUIM server input. Only official HTTPS ranges are held in memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import json
import re
import shlex
import subprocess
import threading
import time
from urllib.request import Request,urlopen


SOURCE="https://www.doc.ic.ac.uk/~ahanda/"


def fragment(name,start,end,total):
    url=SOURCE+name
    req=Request(url,headers={"Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity"})
    for j in range(6):
        try:
            with urlopen(req,timeout=65)as response:
                if response.status!=206 or response.geturl()!=url:
                    raise ValueError("source response changed")
                assert response.headers["Content-Range"]==f"bytes {start}-{end-1}/{total}"
                data=response.read(end-start+1)
                if len(data)!=end-start:
                    raise OSError("short official range")
                return data
        except (OSError,EOFError):
            if j==5:
                raise
            time.sleep(1.+2*j)


def relay(server,repo):
    cmd="cd "+shlex.quote(repo)+" && source experiments/v8_env.sh && python -B -m experiments.v8_icl_source --stream"
    lock=threading.Lock()
    args=["ssh","-T","-o","BatchMode=yes","-o","ServerAliveInterval=25",server,cmd]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE)as child:
        items=json.loads(child.stdout.readline())
        print("reserved",len(items),sum(n-start for start,n in items.values()),flush=True)
        def forward(name):
            assert re.fullmatch(r"living_room_traj[0-3]n?_frei_png[.]tar[.]gz",name)
            start,total=items[name]
            assert 0<=start<=total<10**9
            while start<total:
                end=min(total,start+8*1024**2)
                data=fragment(name,start,end,total)
                packet=json.dumps([name,start,len(data),sha256(data).hexdigest()]).encode()+b"\n"
                with lock:
                    child.stdin.write(packet)
                    child.stdin.write(data)
                    child.stdin.flush()
                    assert int(child.stdout.readline())==end
                    if end==total or end//(128*1024**2)>start//(128*1024**2):
                        print(name,end,total,flush=True)
                start=end
        # Acquire the two shortest paired recordings first. A concurrent server-side
        # queue holds the same per-file locks and can resume at a verified byte boundary.
        with ThreadPoolExecutor(4)as pool:
            jobs=[pool.submit(forward,name) for name in sorted(items,key=lambda k:items[k][1])]
            for job in as_completed(jobs):
                job.result()
        child.stdin.close()
        assert child.wait()==0


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument("repo")
    a=p.parse_args()
    relay(a.server,a.repo)
