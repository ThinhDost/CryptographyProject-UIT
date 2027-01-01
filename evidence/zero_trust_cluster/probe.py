"""Thu ket noi vao gateway tu mang benh vien. In KET QUA cho tung truong hop."""
import socket,ssl,sys,json,http.client
def ctx(ca,cert=None,maxv=None):
    c=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); c.load_verify_locations(ca)
    if cert: c.load_cert_chain(cert+'/svid.pem',cert+'/svid.key')
    if maxv: c.maximum_version=maxv
    return c
def h2(host,port,c):
    c.set_alpn_protocols(['h2'])
    with socket.create_connection((host,port),5) as s, c.wrap_socket(s,server_hostname=host) as t:
        t.settimeout(5); t.sendall(b'PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n'+b'\0\0\0\4\0\0\0\0\0')
        d=t.recv(64)
        if not d: raise ConnectionError('server dong ket noi')
        return f'{t.version()} {t.cipher()[0]}'
def get(host,port,c,path='/release.json'):
    k=http.client.HTTPSConnection(host,port,timeout=5,context=c); k.request('GET',path); r=k.getresponse(); b=r.read()
    return f'HTTP {r.status} {len(b)} byte'
CA='/ca/trust_bundle.pem'; G='envoy-gateway'
T=[('chung thu Bach Mai -> 8443',True,lambda:h2(G,8443,ctx(CA,'/good'))),
('chung thu Bach Mai -> 8444',True,lambda:get(G,8444,ctx(CA,'/good'))),
('khong co chung thu -> 8443',False,lambda:h2(G,8443,ctx(CA))),
('khong co chung thu -> 8444',False,lambda:get(G,8444,ctx(CA))),
('CA gia, ten Bach Mai -> 8443',False,lambda:h2(G,8443,ctx(CA,'/rogue/clients/bachmai'))),
('CA gia, ten Bach Mai -> 8444',False,lambda:get(G,8444,ctx(CA,'/rogue/clients/bachmai'))),
('CA that, sai vai tro (srv/release) -> 8443',False,lambda:h2(G,8443,ctx(CA,'/wrong'))),
('CA that, sai vai tro (srv/release) -> 8444',False,lambda:get(G,8444,ctx(CA,'/wrong'))),
('TLS 1.2 voi chung thu dung -> 8443',False,lambda:h2(G,8443,ctx(CA,'/good',ssl.TLSVersion.TLSv1_2))),
('di thang flower-server:8080, bo qua gateway',False,lambda:h2('flower-server',8080,ctx(CA,'/good'))),
('di thang release-server:8081, bo qua gateway',False,lambda:get('release-server',8081,ctx(CA,'/good')))]
bad=0; out=[]
for n,ok,f in T:
    try: r,got=f(),True
    except Exception as e: r,got=f'{type(e).__name__}: {e}',False
    p=got==ok; bad+=not p; out.append(dict(test=n,expected='cho qua' if ok else 'chan',passed=p,detail=r))
    print('DAT ' if p else 'HONG',n,'|',r)
json.dump(out,open('/out/'+sys.argv[1],'w'),ensure_ascii=False,indent=1); sys.exit(bad)
