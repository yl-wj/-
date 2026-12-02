"""Start/status the project-local model and customer-service processes on Windows."""
from pathlib import Path
import argparse,json,os,subprocess,time,urllib.request,socket,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];LOG=HERE/'logs'
def get(url):
    try:
        with urllib.request.urlopen(url,timeout=3) as r:return json.load(r)
    except Exception:return None
def listening(port):
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=1):return True
    except OSError:return False
def spawn(name,args,env=None):
    LOG.mkdir(exist_ok=True)
    env=dict(os.environ) if env is None else dict(env)
    env['PYTHONUTF8']='1'
    with (LOG/f'{name}.stdout.log').open('ab') as out,(LOG/f'{name}.stderr.log').open('ab') as err:
        p=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP,close_fds=True)
    (LOG/f'{name}.pid').write_text(str(p.pid))
    return p
def wait(url,process,seconds):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        health=get(url)
        if health:return health
        if process.poll() is not None:raise RuntimeError(f'Process exited. Check {LOG}')
        time.sleep(2)
    raise RuntimeError(f'Startup timed out. Check {LOG}')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['start','status'],nargs='?',default='start');args=parser.parse_args()
    model=get('http://127.0.0.1:8765/health');app=get('http://127.0.0.1:5005/deployment/health')
    if args.action=='status':
        print(json.dumps({'model':model,'application':app,'neo4j_port_open':listening(7687)},ensure_ascii=False,indent=2));return
    if os.name!='nt':raise RuntimeError('Run this launcher with the Windows project .venv Python')
    meta=json.loads((ROOT/'finetune/artifacts/models/command-4b-v3-20261201/验收结果.json').read_text(encoding='utf-8'))
    adapter=ROOT/'finetune/artifacts/models/command-4b-v3-20261201/adapter/adapter_model.safetensors'
    if hashlib.sha256(adapter.read_bytes()).hexdigest()!=meta['adapter_sha256']:raise RuntimeError('Model integrity check failed')
    prompt=ROOT/'wj_ai/dialogue_understanding/generator/templates/command_prompt.jinja2'
    if hashlib.sha256(prompt.read_bytes()).hexdigest()!=meta['prompt_sha256']:raise RuntimeError('The active prompt does not match the verified model package')
    if not listening(3306):raise RuntimeError('The existing MySQL service is not running on port 3306')
    if model and (model.get('model')!='customer-command-4b-v3-20261201' or model.get('adapter_sha256')!=meta['adapter_sha256']):raise RuntimeError('Port 8765 is running a different model')
    if not model:
        if listening(8765):raise RuntimeError('Port 8765 is occupied; no process was stopped')
        linux='/mnt/'+ROOT.drive[0].lower()+ROOT.as_posix()[2:]+'/deployment/local_model/server.py'
        p=spawn('model',['wsl.exe','-d','Ubuntu-24.04','--','/home/wangjie/qwen-finetune/.venv/bin/python','-u',linux]);model=wait('http://127.0.0.1:8765/health',p,300)
    if not listening(7687):
        java=HERE/'runtime/java21';neo=Path('D:/neo4j/neo4j-community-5.26.9/bin/neo4j.bat')
        if not (java/'conf/security/java.security').is_file():raise RuntimeError('Project Java 21 runtime is missing')
        env=dict(os.environ);env['JAVA_HOME']=str(java)
        p=spawn('neo4j',[os.environ['COMSPEC'],'/d','/c',str(neo),'console'],env)
        deadline=time.monotonic()+90
        while not listening(7687):
            if p.poll() is not None or time.monotonic()>deadline:raise RuntimeError(f'Neo4j failed to start. Check {LOG}')
            time.sleep(2)
    if app and app.get('profile')!='local-command-4b-v3-20261201':raise RuntimeError('Application profile differs')
    if not app:
        if listening(5005):raise RuntimeError('Port 5005 is occupied by another application; no process was stopped')
        p=spawn('app',[str(ROOT/'.venv/Scripts/python.exe'),'-B','-u',str(HERE/'app.py')]);app=wait('http://127.0.0.1:5005/deployment/health',p,180)
    print('Ready: http://127.0.0.1:5005/inspect')
if __name__=='__main__':main()
