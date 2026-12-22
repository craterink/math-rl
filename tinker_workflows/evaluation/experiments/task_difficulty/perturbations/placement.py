"""Length-matched content and sentence placement controls from the follow-up."""

import json
import random
import re

from .panel import ROOT
facts={
496:'The complex variable has a real and an imaginary part',
111:'The order of the chosen students does not matter',
420:'The projection is parallel to the given direction vector',
483:'The angles in a triangle sum to a straight angle',
464:'The arguments of the real logarithms must be positive',
283:'The two factors have the same positive integer exponent',
342:'Both inequalities must hold for the same integer',
128:'The walks are spaced three days apart in February',
486:'The sphere must fit entirely inside the original cube',
6:'The three integers follow each other in consecutive order',
439:'The divisor is a polynomial of degree one',
471:'Every student contributes one score to the class average',
339:'The axis of reflection is a horizontal line',
304:'The variable is restricted to positive real values',
61:'The three roots of the cubic are all positive',
393:'The applied forces on the two balls are equal',
416:'Both powers involve the sine of the same angle',
360:'The given direction vector is parallel to the line',
351:'Each factor is a cosine of an angle in radians',
180:'Each factor must divide both of the given integers',
19:'All roots of the polynomial must be real numbers',
90:'The multiplication must have the same result as division',
338:'Changing the base preserves the value of the number',
389:'The two acute angles of the right triangle are complementary',
396:'The area of the square is measured in square inches'}
math=['Every prime greater than two is an odd number','The sum of two even integers is always even','The sum of two odd integers is always even','The product of two even integers is always even','A prime number has exactly two distinct positive divisors','The sum of three even integers must be even']
prose=[r['insert'][:-1] for r in json.loads((ROOT / 'intervention.json').read_text()) if r['arm']=='noise']
def boundary(tok, tokens):
    # Prefer the closest full sentence ending in the 50 tokens preceding the cut.
    for j in range(100,49,-1):
        x=tok.decode(tokens[:j])
        if re.search(r'[.!?]\s+$',x) or (x.endswith(('.','!','?')) and j<100 and tok.decode(tokens[j:]).startswith((' ','\n'))):return j

def conditions(tok, i):
    rng=random.Random(i)
    enc=lambda s:tok.encode('\n'+s+'.\n',add_special_tokens=False)
    def options(texts):
        pool={}
        for lead in ['', 'Note that ', 'Here, ', 'Recall that ', 'It is true that ', 'In particular, ']:
            for t in texts:
                s=lead+(t[:1].lower()+t[1:] if lead else t)
                pool.setdefault(len(enc(s)),[]).append(s)
        return pool
    pool=[options([facts[i]]),options(math if i!=180 else ['The sum of the angles of a triangle is a straight angle']),options(prose)]
    valid=set.intersection(*(set(x) for x in pool))
    for n in sorted(valid,key=lambda x:abs(x-15)):
        a,b,c=[rng.choice(x[n]) for x in pool]
        words=c.split()
        for _ in range(50):
            rng.shuffle(words)
            d=' '.join(words)
            if len(enc(d))==n and d!=c:break
        else:continue
        for _ in range(500):
            e=''.join(rng.choices('qxjzvf!@#%*&^',k=rng.randrange(n-2,2*n)))
            if len(enc(e))==n:break
        else:continue
        inserts=[enc(s) for s in (a,b,c,d,e)]
        assert all(len(v)==n for v in inserts)
        return dict(clean=(100,[]),**{k:(100,v) for k,v in zip(['related','math','prose','shuffle','gibberish'],inserts)})
    raise ValueError(i)
