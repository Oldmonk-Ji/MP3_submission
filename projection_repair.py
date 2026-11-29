"""Ground projection repairs in public column labels and the tool-provided schema."""
import sqlglot
from sqlglot import exp

def projection_variants(sql,example,schema):
    try:t=sqlglot.parse_one(sql,read='sqlite')
    except Exception:return []
    if not isinstance(t,exp.Select):return []
    db={x['name'].lower():x for x in schema};bindings={tb.alias_or_name:db[tb.name.lower()] for tb in t.find_all(exp.Table) if tb.name.lower() in db}
    projected=[]
    for label in example['columns']:
        same=[e for e in t.expressions if e.alias_or_name.lower()==label.lower()]
        if len(same)==1:projected.append(same[0].copy());continue
        choices=[(alias,c['name']) for alias,tb in bindings.items() for c in tb['columns'] if c['name'].lower()==label.lower()]
        if len(choices)==1:
            alias,col=choices[0];projected.append(exp.column(col,table=alias));continue
        try:e=sqlglot.parse_one(label,read='sqlite')
        except Exception:return []
        # Public labels can describe an aggregate, but arbitrary text is never executed.
        if not isinstance(e,(exp.Count,exp.Sum,exp.Avg,exp.Min,exp.Max)):return []
        for c in e.find_all(exp.Column):
            options=[(alias,x['name']) for alias,tb in bindings.items() for x in tb['columns'] if x['name'].lower()==c.name.lower()]
            if len(options)!=1:return []
            alias,name=options[0];c.set('this',exp.to_identifier(name));c.set('table',exp.to_identifier(alias))
        projected.append(e)
    if not projected:return []
    v=t.copy();v.set('expressions',projected);out=[v.sql(dialect='sqlite')]
    if not any(e.find(exp.AggFunc) or isinstance(e,exp.AggFunc) for e in projected):
        v.set('distinct',exp.Distinct());out.append(v.sql(dialect='sqlite'))
    return list(dict.fromkeys(out))
