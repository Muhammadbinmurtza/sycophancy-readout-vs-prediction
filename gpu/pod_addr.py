import json,os,sys,urllib.request
k=open(os.path.expanduser('~/.runpod_api_key')).read().strip()
r=urllib.request.Request('https://api.runpod.io/graphql',json.dumps({'query':'{ myself { clientBalance pods { id desiredStatus costPerHr runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort } } } } }'}).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+k,'User-Agent':'curl/8'})
m=json.load(urllib.request.urlopen(r,timeout=30))['data']['myself']
for p in m['pods']:
    a=[(x['ip'],x['publicPort']) for x in ((p['runtime'] or {}).get('ports') or []) if x['isIpPublic'] and x['privatePort']==22]
    print(p['id'],p['desiredStatus'],p['costPerHr'],*(a[0] if a else ('starting','')))
print('balance',round(m['clientBalance'],2))
