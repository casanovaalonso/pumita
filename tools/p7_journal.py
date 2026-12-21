"""Atomic P7 work records. Never deserialize executable Python objects."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import struct
import time

from eval28 import digest, save


def store(path, key, info, payload):
    header = json.dumps([key, info], allow_nan=False).encode()
    body = struct.pack('<I', len(header)) + header + payload
    tmp = path.with_suffix('.partial')
    tmp.write_bytes(hashlib.sha256(body).digest() + body)
    tmp.replace(path)


def load(path, key):
    raw = path.read_bytes()
    body = raw[32:]
    if len(body)<4 or hashlib.sha256(body).digest()!=raw[:32]:
        raise ValueError(f'Corrupt work record {path.name}')
    end = 4 + struct.unpack_from('<I',body)[0]
    binding,info = json.loads(body[4:end])
    if key!=binding:
        raise ValueError(f'Wrong work record {path.name}')
    return info,body[end:]


class Journal:
    """Bind all work to inputs, including prepared rotations and tables."""
    def __init__(self, path, binding, widths):
        self.path = Path(path)
        self.path.mkdir(exist_ok=True,parents=True)
        self.widths = widths
        self.key = digest(binding)
        self.reused = 0
        self.previous_seconds = 0.
        stamp = self.path/'binding.json'
        if stamp.exists():
            if json.loads(stamp.read_bytes())!=self.key:
                raise ValueError('Work directory belongs to another run')
        else:
            save(stamp,self.key)

    def location(self,i):
        return self.path/f'e{i}.rec'

    def get(self,i):
        info,raw=load(self.location(i),[self.key,i])
        if len(raw)!=sum(self.widths):
            raise ValueError('Wrong expert record length')
        return info,(raw[:self.widths[0]],raw[self.widths[0]:])

    def ensure(self,i,create):
        if self.location(i).exists():
            info,blobs=self.get(i)
            self.reused+=1
            self.previous_seconds+=info['seconds']
        else:
            start=time.perf_counter()
            blobs,audit=create()
            if list(map(len,blobs))!=self.widths:
                raise ValueError('Wrong encoded lengths')
            info=dict(audit=audit,seconds=time.perf_counter()-start)
            store(self.location(i),[self.key,i],info,b''.join(blobs))
        return blobs,info['audit']

    def __getitem__(self,i):
        return self.get(i)[1]

    def proposal(self,i,step,parts,generate):
        # A previous sweep or rollback can change the proposals of later experts.
        h=hashlib.sha256()
        for part in parts:
            h.update(part)
        binding=[self.key,i,step,h.hexdigest()]
        path=self.path/f'p{i}-{step}.rec'
        if not path.exists():
            store(path,binding,None,generate())
        return (path,binding),load(path,binding)[1]


@contextmanager
def exclusive(root):
    """An OS lock expires on process termination, including a forced stop."""
    import os
    with (root/'runner.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Cannot acquire P7 lock in {root}') from exc
        yield
