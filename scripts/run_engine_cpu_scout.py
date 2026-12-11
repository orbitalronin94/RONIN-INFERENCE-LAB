#!/usr/bin/env python3
import argparse, hashlib, json, os, pathlib, subprocess, time, urllib.request, urllib.error
from datetime import datetime, timezone

def req(url, payload=None, timeout=1200):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type":"application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response

def wait_ready(proc, base, log, timeout=120):
    # llama-server can be fully listening even when its health response body
    # differs between revisions. The documented readiness contract is HTTP 200;
    # 503 means the model is still loading. Do not require a particular JSON body.
    start=time.monotonic()
    last_error="no response yet"
    while time.monotonic()-start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}: {log.read_text(errors='replace')[-8000:]}")
        for endpoint in ("/health", "/v1/health"):
            try:
                with req(base+endpoint, timeout=3) as response:
                    status=getattr(response, "status", 200)
                    body=response.read().decode(errors="replace")[:500]
                    if status == 200:
                        print(f"Server ready: GET {endpoint} -> HTTP 200; body={body!r}", flush=True)
                        return
                    last_error=f"{endpoint}: HTTP {status} {body}"
            except urllib.error.HTTPError as error:
                body=error.read().decode(errors="replace")[:500]
                last_error=f"{endpoint}: HTTP {error.code} {body}"
            except Exception as error:
                last_error=f"{endpoint}: {type(error).__name__}: {error}"
        time.sleep(1)
    raise TimeoutError(f"server health timeout after {timeout}s; last probe: {last_error}; server log: {log.read_text(errors='replace')[-8000:]}")

def run_one(base, row, max_tokens):
    payload={"model":"ronin-local","messages":[{"role":"user","content":row["prompt"]}],"temperature":0,"seed":424242,"max_tokens":max_tokens,"stream":True}
    start=time.perf_counter(); first=None; chunks=[]
    with req(base+"/v1/chat/completions",payload) as response:
        for raw in response:
            line=raw.decode(errors="replace").strip()
            if not line.startswith("data:"): continue
            data=line[5:].strip()
            if data=="[DONE]": break
            try: obj=json.loads(data)
            except Exception: continue
            for choice in obj.get("choices",[]):
                piece=(choice.get("delta") or {}).get("content","")
                if isinstance(piece,str) and piece:
                    if first is None: first=time.perf_counter()-start
                    chunks.append(piece)
    wall=time.perf_counter()-start
    return {"id":row["id"],"text":"".join(chunks).strip(),"ttft_seconds":first,"wall_seconds":wall,"decode_tokens_per_second":None}

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True); p.add_argument("--holdout",required=True)
    p.add_argument("--output",required=True); p.add_argument("--max-tokens",type=int,default=64)
    p.add_argument("--threads",type=int,default=4); p.add_argument("--port",type=int,default=8080)
    p.add_argument("--engine",choices=["llama","strata"],required=True)
    p.add_argument("--llama-server"); p.add_argument("--strata-bin")
    a=p.parse_args(); out=pathlib.Path(a.output); out.mkdir(parents=True,exist_ok=True)
    model=pathlib.Path(a.model); rows=[json.loads(x) for x in pathlib.Path(a.holdout).read_text().splitlines() if x.strip()]
    base=f"http://127.0.0.1:{a.port}"
    if a.engine=="llama":
        cmd=[a.llama_server,"-m",str(model),"--host","127.0.0.1","--port",str(a.port),"-t",str(a.threads),"-tb","1","--ctx-size","2048","--parallel","1","--alias","ronin-local","--reasoning","off"]
    else:
        cmd=[a.strata_bin,"serve","--model",str(model),"--fast-cpu","--threads",str(a.threads),"--addr",f"127.0.0.1:{a.port}"]
    log=out/"server.log"
    with log.open("w") as stream:
        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        try:
            wait_ready(proc,base,log)
            results=[]
            for row in rows:
                results.append(run_one(base,row,a.max_tokens))
            (out/"responses.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
        finally:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    walls=[x["wall_seconds"] for x in results]
    ttfts=[x["ttft_seconds"] for x in results if x["ttft_seconds"] is not None]
    summary={"engine":a.engine,"model_sha256":sha(model),"model_bytes":model.stat().st_size,"threads":a.threads,"prompt_count":len(rows),"successful_prompts":len(results),"failed_prompts":0,"median_wall_seconds":sorted(walls)[len(walls)//2],"median_ttft_seconds":sorted(ttfts)[len(ttfts)//2] if ttfts else None,"median_decode_tokens_per_second":None,"exact_text_sha256":hashlib.sha256("\n".join(x["text"] for x in results).encode()).hexdigest(),"timestamp_utc":datetime.now(timezone.utc).isoformat()}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
