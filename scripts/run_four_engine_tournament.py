#!/usr/bin/env python3
"""Common OpenAI-streaming API benchmark for CPU engines on one pinned GGUF."""
import argparse, json, os, pathlib, statistics, subprocess, time, urllib.request, urllib.error

def request(url, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
        headers={"Content-Type":"application/json"} if data else {})
    return urllib.request.urlopen(req, timeout=timeout)

def wait_ready(proc, base, log, timeout=180):
    start=time.monotonic(); last="no response"
    while time.monotonic()-start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}: {log.read_text(errors='replace')[-6000:]}")
        for path in ("/health", "/v1/health", "/healthz"):
            try:
                with request(base+path, timeout=4) as r:
                    if r.status == 200:
                        return
            except urllib.error.HTTPError as e:
                last=f"{path}: HTTP {e.code}"
            except Exception as e:
                last=f"{path}: {type(e).__name__}: {e}"
        time.sleep(1)
    raise TimeoutError(f"server readiness timeout; last={last}; log={log.read_text(errors='replace')[-6000:]}")

def model_id(base):
    try:
        with request(base+"/v1/models", timeout=10) as r:
            data=json.loads(r.read())
            rows=data.get("data", [])
            if rows and rows[0].get("id"): return rows[0]["id"]
    except Exception:
        pass
    return "local"

def one(base, model, row, limit, timeout):
    body={"model":model,"messages":[{"role":"user","content":row["prompt"]}],
          "temperature":0,"seed":424242,"max_tokens":limit,"stream":True,
          "stream_options":{"include_usage":True}}
    t0=time.perf_counter(); first=None; chunks=[]; usage=None
    with request(base+"/v1/chat/completions", body, timeout=timeout) as response:
        for raw in response:
            line=raw.decode(errors="replace").strip()
            if not line.startswith("data:"): continue
            payload=line[5:].strip()
            if payload=="[DONE]": break
            try: obj=json.loads(payload)
            except Exception: continue
            if obj.get("usage"): usage=obj["usage"]
            for choice in obj.get("choices",[]):
                delta=choice.get("delta") or {}
                piece=delta.get("content","")
                if isinstance(piece,str) and piece:
                    if first is None: first=time.perf_counter()-t0
                    chunks.append(piece)
    wall=time.perf_counter()-t0
    text="".join(chunks).strip()
    completion=(usage or {}).get("completion_tokens")
    return {"id":row["id"],"text":text,"ttft_s":first,"wall_s":wall,
            "completion_tokens":completion,
            "decode_tps":(completion/(wall-first) if completion and first is not None and wall>first else None),
            "chars":len(text),"char_s":len(text)/wall if wall else None}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--engine",choices=["llama","strata","mistralrs"],required=True)
    p.add_argument("--model-file",required=True); p.add_argument("--holdout",required=True)
    p.add_argument("--out",required=True); p.add_argument("--threads",type=int,default=4)
    p.add_argument("--port",type=int,default=8080); p.add_argument("--llama-server")
    p.add_argument("--strata-bin"); p.add_argument("--mistralrs-bin")
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--warmups",type=int,default=1); p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--request-timeout",type=int,default=60)
    a=p.parse_args()
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in pathlib.Path(a.holdout).read_text().splitlines() if x.strip()]
    base=f"http://127.0.0.1:{a.port}"
    env=os.environ.copy()
    env.update({"OMP_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads),
                "RAYON_NUM_THREADS":str(a.threads),"TOKENIZERS_PARALLELISM":"false"})
    if a.engine=="llama":
        cmd=[a.llama_server,"-m",a.model_file,"--host","127.0.0.1","--port",str(a.port),
             "-t",str(a.threads),"-tb","1","--ctx-size","2048","--parallel","1",
             "--alias","ronin-tournament","--reasoning","off"]
    elif a.engine=="strata":
        cmd=[a.strata_bin,"serve","--model",a.model_file,"--fast-cpu","--threads",str(a.threads),
             "--addr",f"127.0.0.1:{a.port}"]
    else:
        cmd=[a.mistralrs_bin,"serve","-f",a.model_file,"--cpu","--max-model-len","2048",
             "--host","127.0.0.1","--port",str(a.port),"--no-ui"]
    log=out/"server.log"; results=[]; errors=[]
    with log.open("w") as stream:
        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env)
        try:
            wait_ready(proc,base,log,timeout=180)
            mid=model_id(base)
            print(f"[{a.engine}] READY; prompts={len(rows)} warmups={a.warmups} "
                  f"rounds={a.rounds} max_tokens={a.max_tokens}",flush=True)
            for row in rows[:a.warmups]:
                try:
                    one(base,mid,row,a.max_tokens,a.request_timeout)
                except Exception as e:
                    print(f"[{a.engine}] warmup {row['id']} failed: {type(e).__name__}: {e}",flush=True)
            for round_no in range(a.rounds):
                batch=rows if round_no % 2 == 0 else list(reversed(rows))
                for idx,row in enumerate(batch,1):
                    try:
                        item=one(base,mid,row,a.max_tokens,a.request_timeout)
                        item["round"]=round_no+1
                        results.append(item)
                        print(f"[{a.engine}] round={round_no+1}/{a.rounds} "
                              f"prompt={idx}/{len(batch)} id={row['id']} "
                              f"wall={item['wall_s']:.2f}s decode_tps={item['decode_tps']}",flush=True)
                    except Exception as e:
                        errors.append({"id":row["id"],"round":round_no+1,
                                       "error":f"{type(e).__name__}: {e}"})
                        print(f"[{a.engine}] ERROR prompt={idx}/{len(batch)} id={row['id']}: "
                              f"{type(e).__name__}: {e}",flush=True)
            (out/"responses.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
            (out/"errors.json").write_text(json.dumps(errors,ensure_ascii=False,indent=2)+"\n")
        finally:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    scored=[x for x in results if x["ttft_s"] is not None]
    def med(key):
        vals=[x[key] for x in scored if x.get(key) is not None]
        return statistics.median(vals) if vals else None
    summary={"engine":a.engine,"model_file":a.model_file,"prompt_count":len(rows),
             "warmups":min(a.warmups,len(rows)),"scored_requests":len(results),"rounds":a.rounds,
             "median_ttft_s":med("ttft_s"),"median_wall_s":med("wall_s"),
             "median_decode_tps":med("decode_tps"),"median_char_s":med("char_s"),
             "requests_with_token_usage":sum(x["completion_tokens"] is not None for x in results),
             "failures":len(errors)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__": main()
