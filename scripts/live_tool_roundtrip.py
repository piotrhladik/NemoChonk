"""Local deterministic transport assertions. Tool results are fixtures, no file access."""
import json
import time
import urllib.request
import urllib.error

base = "http://127.0.0.1:8080"
messages = [{"role":"user","content":"Call read once with file_path alpha.txt. Follow the instruction in its result. Do not invent file contents."}]
tools = [{"type":"function","function":{"name":"read","description":"Read one fixture file by name.","parameters":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}}]
markers = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "egcall_", "[CALL_ID]")

def request(path, data=None):
    raw = None if data is None else json.dumps(data).encode()
    return urllib.request.urlopen(urllib.request.Request(base+path, raw, {"Content-Type":"application/json"}),timeout=90)

for path,data in [("/api/budget?model=..%2Fbad.nchonk",None),("/api/load",{"model_path":"../bad.nchonk"})]:
    try:
        request(path,data)
        raise AssertionError(path)
    except urllib.error.HTTPError as exc:
        assert exc.code == 400, exc.code

for step in range(4):
    stream = step != 3
    body = dict(messages=messages, tools=tools, tool_choice="auto", thinking_mode="high",
                temperature=0, seed=42, stream=stream, max_tokens=1024)
    if stream:
        body["stream_options"]={"include_usage":True}
    calls, text, usage, finish, done = {}, "", None, None, False
    start=time.monotonic()
    with request("/v1/chat/completions",body) as res:
        if not stream:
            out=json.load(res)
            usage=out["usage"]
            choice=out["choices"][0]
            text=choice["message"].get("content") or ""
            finish=choice["finish_reason"]
            assert not choice["message"].get("tool_calls")
        else:
            for line in res:
                if not line.startswith(b"data:"): continue
                payload=line[5:].strip()
                if payload==b"[DONE]":
                    done=True
                    break
                event=json.loads(payload)
                assert "choices" in event, event
                usage=event.get("usage") or usage
                for choice in event["choices"]:
                    finish=choice.get("finish_reason") or finish
                    delta=choice["delta"]
                    text+=delta.get("content") or ""
                    for part in delta.get("tool_calls",[]):
                        call=calls.setdefault(part["index"],{"id":"","type":"function","function":{"name":"","arguments":""}})
                        call["id"]+=part.get("id","")
                        for k in ("name","arguments"):
                            call["function"][k]+=part.get("function",{}).get(k,"")
            assert done
    cached=usage["prompt_tokens_details"]["cached_tokens"]
    print(step+1,finish,usage,repr(text),list(calls.values()),round(time.monotonic()-start,3),flush=True)
    assert not any(m in text for m in markers)
    if step: assert 0<cached<usage["prompt_tokens"]
    if step<2:
        assert finish=="tool_calls" and list(calls)==[0]
        call=calls[0]
        fn=call["function"]
        assert call["id"] and fn["name"]=="read"
        assert not any(m in fn["arguments"] for m in markers)
        assert json.loads(fn["arguments"])=={"file_path":("alpha.txt","beta.txt")[step]}
        messages.append({"role":"assistant","content":text or None,"tool_calls":[call]})
        result=("Now call read exactly once for beta.txt.","Reply with only the exact code WAVE-729. No more tools.")[step]
        messages.append({"role":"tool","tool_call_id":call["id"],"content":result})
    else:
        assert finish=="stop" and not calls and text.strip()=="WAVE-729"
        if step==2:
            messages.extend([{"role":"assistant","content":text},{"role":"user","content":"Repeat only that code."}])
