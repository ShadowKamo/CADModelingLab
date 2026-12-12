"""Declarative CAD feature runner for decorative industrial/game assets.
Recipe operations are bounded CAD primitives and feature edits; no code execution.
"""
import argparse,json,re
from pathlib import Path
import cadquery as cq
from cad_toolkit import TEMPLATES,build,box,round_plate

def evaluate(recipe):
    if recipe.get('units')!='mm':raise ValueError('recipe units must be mm')
    steps=recipe['steps']
    if not 1<=len(steps)<=80:raise ValueError('1-80 steps required')
    shapes={}
    for s in steps:
        name=s['id']; op=s['op']
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}',name) or name in shapes:raise ValueError('invalid or duplicate feature id')
        if op=='box':
            x,y,z=map(float,s['size']); result=box(x,y,z,float(s.get('vertical_fillet',0)))
        elif op=='cylinder':
            result=round_plate(float(s['radius']),float(s['height']))
        elif op=='translate':
            result=shapes[s['source']].translate(tuple(map(float,s['offset'])))
        elif op=='rotate':
            axis=tuple(map(float,s['axis'])); result=shapes[s['source']].rotate((0,0,0),axis,float(s['degrees']))
        elif op in ('union','cut','intersect'):
            result=getattr(shapes[s['left']],op)(shapes[s['right']])
        elif op in ('fillet','chamfer'):
            selector=s.get('edges','|Z')
            if selector not in ('|X','|Y','|Z','>Z','<Z','>X','<X','>Y','<Y'):raise ValueError('unsupported edge selector')
            result=getattr(shapes[s['source']].edges(selector),op)(float(s['radius']))
        else:raise ValueError('unsupported op: '+op)
        obj=result.val()
        if not obj.isValid() or obj.Volume()<=0:raise ValueError('invalid geometry at '+name)
        shapes[name]=result
    outputs=recipe['outputs']
    if not 1<=len(outputs)<=16:raise ValueError('1-16 output parts')
    for key in outputs:
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}',key):raise ValueError('invalid output name')
    return {k:shapes[v] for k,v in outputs.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('recipe',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--tolerance',type=float,default=.1);p.add_argument('--angle',type=float,default=.15);a=p.parse_args()
    recipe=json.loads(a.recipe.read_text(encoding='utf-8-sig'))
    TEMPLATES['recipe']=lambda _:evaluate(recipe)
    result=build('recipe',1,a.tolerance,a.angle,a.out)
    (a.out/'recipe.json').write_text(json.dumps(recipe,indent=2))
    print(json.dumps({'pass':result['pass'],'parts':len(result['parts']),'elapsed_s':result['elapsed_s']}))
    return 0 if result['pass'] else 1
if __name__=='__main__':raise SystemExit(main())
