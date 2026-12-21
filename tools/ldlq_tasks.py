"""Greedy answers with deterministic extraction and isolated HumanEval grading."""
from decimal import Decimal
import json
import re
import subprocess
import time
import uuid
import numpy as np
from eval28 import digest, save
from ldlq_runtime import RUN, read

IMAGE = 'python@sha256:3ed2b2d6f92e4b4fce1ae0ea0e6759f05799626387ec288962e947565ab7d3dc'
WRAPPER = """
import json,subprocess,sys
program = json.load(sys.stdin)
try:
    compile(program,'candidate','exec')
except (SyntaxError,ValueError):
    sys.exit(11)
try:
    status = subprocess.run([sys.executable,'-ISB','-c',program], stdin=subprocess.DEVNULL,
                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5).returncode
except subprocess.TimeoutExpired:
    sys.exit(12)
sys.exit(13 if status else 0)
"""


def isolate(program):
    # No bind mounts, inherited secrets, downloads or networking. The generated
    # program and the tests enter the disposable container only over stdin.
    name = 'ldlq-'+uuid.uuid4().hex
    cmd = ['docker','--context','desktop-linux','run','--rm','--pull=never','--name',name,
           '--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
           '--user=65534:65534','--cpus=1','--memory=256m','--memory-swap=256m','--pids-limit=16',
           '--ulimit','nofile=64:64','--ulimit','cpu=6:7','--ulimit','core=0:0','--ipc=none',
           '-i',IMAGE,'python','-ISB','-c',WRAPPER]
    try:
        p = subprocess.run(cmd,input=json.dumps(program).encode(),capture_output=True,timeout=35)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','--context','desktop-linux','rm','-f',name],capture_output=True,timeout=20)
        return 'pending'
    return {0:'pass',11:'syntax',12:'timeout',13:'failed'}.get(p.returncode,'pending')


def code(text):
    blocks = re.findall(r'~~~(?:python|py)?\s*\n(.*?)~~~',text.replace(chr(96)*3,'~~~'),re.S|re.I)
    return (blocks[0] if blocks else text).strip()


def number(text):
    match = re.search(r'(?:^|\n)\s*####\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$',text)
    return Decimal(match[1].replace(',','')) if match else None


def grade(task,answer):
    case = task['case']
    if task['id'].startswith('GSM'):
        expected = number(case['answer'])
        if expected is None:
            raise ValueError('Unparseable official answer')
        predicted = number(answer)
        return 'invalid' if predicted is None else 'pass' if expected==predicted else 'failed'
    if not answer.strip():
        return 'invalid'
    program = code(answer)+'\n\n'+case['test']+'\ncheck('+case['entry_point']+')\n'
    return isolate(program)


def generate(engine, tok, task):
    start = time.monotonic()
    engine.observer = None
    engine.reset()
    prompt = task['tokens']
    for j,t in enumerate(prompt):
        scores = engine.step(t,head=j==len(prompt)-1)
    ids = []
    for j in range(task['limit']):
        token = int(np.argmax(scores))
        ids.append(token)
        if token==tok.eos or j+1==task['limit']:
            break
        scores = engine.step(token)
    response = tok.parse(ids,prompt=prompt)
    return dict(ids=ids,answer=response.final,truncated=ids[-1]!=tok.eos,finished=response.finished,
                seconds=time.monotonic()-start)


def cases(engine,mode,tok,tasks,config):
    dest = RUN/'answers'/mode
    dest.mkdir(parents=True,exist_ok=True)
    records = []
    for j,task in enumerate(tasks):
        key = digest([mode,task,config])
        path = dest/(task['id']+'.json')
        if path.exists():
            row = read(path)
            if row.pop('checksum')!=digest(row) or row['binding']!=key:
                raise ValueError(path)
        else:
            row = dict(id=task['id'],binding=key,**generate(engine,tok,task),result='pending')
            save(path,dict(row,checksum=digest(row)))
        if row['result']=='pending':
            row['result'] = grade(task,row['answer'])
            save(path,dict(row,checksum=digest(row)))
        records.append(dict(id=row['id'],result=row['result'],truncated=row['truncated']))
        if (j+1)%5==0 or j+1==len(tasks):
            print('Tasks',mode,j+1,'/',len(tasks),flush=True)
    save(RUN/'answers'/f'{mode}.json',records)
    return records
