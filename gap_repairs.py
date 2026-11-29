"""TRAIN-fit motivated, runtime-only structural repair candidates."""
import re
import sqlglot
from sqlglot import exp
from projection_repair import projection_variants

def gap_variants(sql, example, schema, question):
    try: root=sqlglot.parse_one(sql,read='sqlite')
    except Exception:return []
    if not isinstance(root,exp.Select) or root.find(exp.Subquery):return []
    out=[]
    def add(t,kind):
        out.append((t.sql(dialect='sqlite'),kind))
    db={x['name'].lower():x for x in schema}
    seeds=[root]
    for s in projection_variants(sql,example,schema):
        try:seeds.append(sqlglot.parse_one(s,read='sqlite'))
        except Exception:pass
    for t in seeds:
        tables=list(t.find_all(exp.Table)); bindings={x.alias_or_name.lower():x for x in tables}
        # Replace a mistaken equijoin with the declared FK between the same pair.
        for jindex,j in enumerate(t.args.get('joins') or []):
            on=j.args.get('on')
            if not isinstance(on,exp.EQ) or not isinstance(on.this,exp.Column) or not isinstance(on.expression,exp.Column):continue
            a,b=on.this,on.expression
            if a.table.lower() not in bindings or b.table.lower() not in bindings:continue
            for lhs,rhs in [(a,b),(b,a)]:
                lt,rt=bindings[lhs.table.lower()],bindings[rhs.table.lower()]
                for fk in db.get(lt.name.lower(),{}).get('foreign_keys',[]):
                    if fk['table'].lower()==rt.name.lower():
                        v=t.copy();v.args['joins'][jindex].set('on',exp.EQ(this=exp.column(fk['from'],table=lhs.table),expression=exp.column(fk['to'],table=rhs.table)));add(v,'foreign_key')
        # A query whose non-join references all belong to one relation can be
        # evaluated without multiplying/filtering that relation through a join.
        if t.args.get('joins'):
            equivalences={}
            for j in t.args['joins']:
                on=j.args.get('on')
                if isinstance(on,exp.EQ) and isinstance(on.this,exp.Column) and isinstance(on.expression,exp.Column):
                    a,b=on.this,on.expression
                    equivalences[(a.table.lower(),a.name.lower())]=b
                    equivalences[(b.table.lower(),b.name.lower())]=a
            for tb in tables:
                cols={c['name'].lower():c['name'] for c in db.get(tb.name.lower(),{}).get('columns',[])}
                v=t.copy();v.set('joins',None);v.set('from',exp.From(this=tb.copy()));ok=True
                for c in v.find_all(exp.Column):
                    name=c.name.lower()
                    if c.table and c.table.lower()!=tb.alias_or_name.lower():
                        e=equivalences.get((c.table.lower(),name))
                        if e is None or e.table.lower()!=tb.alias_or_name.lower():ok=False;break
                        name=e.name.lower()
                    if name not in cols:ok=False;break
                    c.set('this',exp.to_identifier(cols[name]));c.set('table',exp.to_identifier(tb.alias_or_name))
                if ok:add(v,'single_relation')
        # The same projected entity must satisfy both literal memberships.
        if re.search(r'\bboth\b',question,re.I) and t.args.get('where'):
            cond=t.args['where'].this
            if isinstance(cond,exp.In) and len(cond.expressions)==2 and all(isinstance(x,exp.Literal) for x in cond.expressions):
                branches=[]
                for lit in cond.expressions:
                    v=t.copy();v.set('where',exp.Where(this=exp.EQ(this=cond.this.copy(),expression=lit.copy())));branches.append(v)
                add(exp.Intersect(this=branches[0],expression=branches[1],distinct=True),'both_intersection')
    return list(dict.fromkeys(out))
