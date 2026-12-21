"""Production 28/28 Vulkan path. Only the exact validated pilot format is accepted."""
import json
from contextlib import ExitStack
import hashlib

from capture28 import ROOT, MOE, Engine, sha
from eval28 import digest

RUN = ROOT/'results/runs/ldlq4096-x4-v1'
LAB = ROOT/'results/lab7/ldlq4096-x4.json'
RECORD = 1769472
TABLE = 'ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f'
PILOT = 'cee90af303ce4df6651dffd809241cbe3ea22ac8f31e4c77d41162f31e8f8c18'


def read(path):
    return json.loads(path.read_bytes())


def load_banks(stack, directory):
    model = read(directory/'model.json')
    config = read(directory/'freeze.json')['config']
    pilot = read(LAB)
    row = pilot['results'][1]
    if (model['config'] != config or sha(LAB) != config['pilot'] or config['pilot'] != PILOT
            or config['recipe'] != row['recipe'] or model['table'] != TABLE
            or config['layers'] != list(MOE) or [b['layer'] for b in model['banks']] != list(MOE)):
        raise ValueError('Unverified LDLQ model')
    records = {}
    for entry in model['banks']:
        i = entry['layer']
        folder = directory/f'layer{i}'
        identity = pilot['input_identity'] if i==7 else digest(dict(layer=i,config=config))
        path = folder/'experts.bin'
        meta = read(folder/'manifest.json')
        if (entry['identity'] != identity or meta['identity'] != identity or meta['recipe'] != row['recipe']
                or meta['seeds'] != [[0,0]]*512 or meta['basis'] or meta['count'] != 512
                or meta['shapes'] != [[4096,768],[768,4096]] or meta['format'] != 'lab7-p7-v2'
                or entry['manifest'] != sha(folder/'manifest.json') or meta['tables'] != TABLE
                or sha(folder/'tables.bin') != TABLE or meta['bank'] != entry['sha256']
                or path.stat().st_size != RECORD*512 or (i==7 and entry['manifest']!=row['manifest'])):
            raise ValueError(f'Bad LDLQ metadata for {i}')
        f = stack.enter_context(path.open('rb',buffering=0))
        if hashlib.file_digest(f,'sha256').hexdigest() != meta['bank']:
            raise ValueError(f'Bad LDLQ weights for {i}')
        records[i] = f, RECORD//4, 0, 0, 0
    return records


class LDLQEngine(Engine):
    def __init__(self, model, gpu, capacity, *, directory=RUN, debug=False):
        self.directory = directory
        super().__init__(model,gpu,capacity,debug=debug)
        self.run = self.dispatch

    def plan(self, model, rtr):
        super().plan(model,rtr)
        with ExitStack() as stack:
            records = load_banks(stack,self.directory)
            self.enter_context(stack.pop_all())
        self.overlay.update(records)
        self.q2_layers.update(MOE)
        self.q2_h64 = True
        self.table_base = self.words
        self.words += 4096
        # The arena also contains the recurrent state. Upload the table after
        # the initial constants, outside the range cleared by Engine.reset.

    def dispatch(self, shader, x, y, *args):
        if shader == 'engine_q2':
            self.dev.run('engine_ldlq',x,y,*args,self.table_base,0)
        else:
            self.dev.run(shader,x,y,*args)

    def step(self,*args,**kwargs):
        if not getattr(self,'table_loaded',False):
            table = (self.directory/'layer7/tables.bin').read_bytes()
            if hashlib.sha256(table).hexdigest()!=TABLE:
                raise ValueError('LDLQ table mismatch')
            self.dev.up[:len(table)] = table
            self.dev.send(self.table_base,len(table))
            self.dev.flush()
            self.table_loaded = True
        if self.q2_layers != set(MOE) or set(self.overlay) != self.q2_layers:
            raise ValueError('LDLQ must cover every MoE layer')
        return super().step(*args,**kwargs)
