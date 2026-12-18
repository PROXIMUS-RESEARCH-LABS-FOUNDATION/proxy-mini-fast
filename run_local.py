"""Run the public evaluation against a loopback-only, OpenAI-compatible endpoint."""
import argparse
import json
import time
import urllib.request

from evaluate import blind_panel, prompts


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Redirects disabled')


def run(port,model):
    if not 1 <= port <= 65535:
        raise ValueError('Invalid local port')
    url=f'http://127.0.0.1:{port}/v1/chat/completions'
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}),LocalOnly())
    for item in prompts(blind_panel()):
        body=dict(model=model, messages=[dict(role='user',content=item['prompt'])],
                  temperature=0,max_tokens=32,stream=False)
        req=urllib.request.Request(url,data=json.dumps(body).encode(),
                                   headers={'Content-Type':'application/json'})
        start=time.monotonic()
        with client.open(req,timeout=300) as response:
            result=json.load(response)
        elapsed=(time.monotonic()-start)*1000
        answer=result['choices'][0]['message']['content']
        yield dict(id=item['id'],answer=answer if isinstance(answer,str) else '',ms=round(elapsed,3))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--port',type=int,default=8080)
    args.add_argument('--model',required=True)
    options=args.parse_args()
    for response in run(options.port,options.model):
        print(json.dumps(response),flush=True)
