"""Post-hoc Spanish and diagnostic controls. Restore all methods from portable patches."""
import hashlib,zlib,math
from .audit import xor
from .evaluate import Bank,reset,loss,Tekken,Engine,MODEL,OUT,save
from .report import METHODS,load,paired
import numpy as np

TEXTS={
 'instruccion':'Resume el siguiente informe en tres frases breves. Conserva las cifras originales, explica las causas de los retrasos y termina con una recomendación concreta.',
 'prosa':'Al amanecer, la plaza del pueblo todavía estaba vacía. Una mujer abrió las ventanas de la panadería y dejó salir el olor del pan recién hecho.',
 'transporte':'El tren de la mañana circula todos los días excepto los domingos. Para viajar con bicicleta es necesario reservar una plaza antes de subir al vagón.',
 'documentacion':'Esta función devuelve una lista nueva y deja intacta la anterior. Si la entrada está vacía, el resultado también será una lista vacía.',
 'error':'Traceback (most recent call last):\n  File "main.py", line 14, in <module>\n    total = sum(values)\nTypeError: unsupported operand type(s) for +: int and str',
 'diagnostico':'El compilador indica que falta un punto y coma al final de la declaración. Revisa primero la línea anterior al error y comprueba los paréntesis.',
}


def restore(source,patch,digest):
    blob=xor(source,zlib.decompress(patch))
    if hashlib.sha256(blob).hexdigest()!=digest: raise ValueError('mismatched patch or source')
    return blob


def attach(engine,method):
    of,words,*meta=engine.overlay[5]
    file=of.file if isinstance(of,Bank) else of
    records={}
    for i in load('selection')['pilots']:
        file.seek(i*4*words)
        key=f'{method}-{i}'
        records[i]=restore(file.read(4*words),(OUT/'patches'/(key+'.xor.z')).read_bytes(),load('audit')[key]['sha256'])
    bank=Bank(file,4*words,records)
    engine.overlay[5]=(bank,words,*meta)
    return bank


def main():
    tok=Tekken(MODEL)
    results={v:[] for v in METHODS}
    rng=np.random.default_rng(42)
    with Engine(MODEL,'AMD Radeon RX 9070 XT',512,'all') as e:
        for name,text in TEXTS.items():
            tokens=tok.encode(text)
            if len(tokens)<24: raise ValueError(name)
            routes=[]
            for v in rng.permutation(METHODS).tolist():
                reset(e)
                bank=attach(e,v)
                out=loss(e,dict(tokens=tokens,repo=name,lang='en' if name=='error' else 'es',domain='supplement'))
                routes.append(bank.ids)
                results[v].append(dict(id=name,nll=out['nll'],hits=sum(i in bank.overrides for i in bank.ids)))
            if any(r!=routes[0] for r in routes): raise ValueError('route drift')
            print(name,flush=True)
    values={v:[d['nll'] for d in rows] for v,rows in results.items()}
    save(OUT/'supplement.json',dict(rows=results,means={v:sum(a)/len(a) for v,a in values.items()},
                                   paired=paired(values['Cg'],values['Gg'])))


if __name__=='__main__': main()
