"""Generic TRAIN-motivated SQL repairs. No task/data access at inference."""
import itertools
import sqlglot
from sqlglot import exp

def extra_variants(sql, example, schema):
    try: t=sqlglot.parse_one(sql,read='sqlite')
    except Exception: return []
    if not isinstance(t,exp.Select): return []
    out=[]
    def add(v,kind):
        s=v.sql(dialect='sqlite')
        if s!=t.sql(dialect='sqlite'): out.append((s,kind))
    # Resolve ORDER/GROUP aliases before projection repair drops the aliased item.
    aliases={e.alias.lower():e.this for e in t.expressions if isinstance(e,exp.Alias)}
    v=t.copy()
    for key in ['order','group','having']:
        if v.args.get(key):
            for c in list(v.args[key].find_all(exp.Column)):
                if not c.table and c.name.lower() in aliases: c.replace(aliases[c.name.lower()].copy())
    from projection_repair import projection_variants
    for s in projection_variants(v.sql(dialect='sqlite'),example,schema):out.append((s,'projection_alias'))
    # Repeated output labels are disambiguated by existing expression occurrence order.
    labels=[str(x).lower() for x in example['columns']]
    if len(t.expressions)==len(labels) and len(labels)<=5:
        for perm in itertools.permutations(range(len(labels))):
            if all(t.expressions[i].alias_or_name.lower()==label for i,label in zip(perm,labels)):
                v=t.copy();v.set('expressions',[t.expressions[i].copy() for i in perm]);add(v,'projection_order')
    # Remove joins whose bindings are unused by projection/filter/group/order.
    for i,j in enumerate(t.args.get('joins') or []):
        alias=j.this.alias_or_name.lower()
        other=t.copy();other.set('joins',[x.copy() for n,x in enumerate(t.args['joins']) if n!=i])
        if alias and not any(c.table.lower()==alias for c in other.find_all(exp.Column)):
            add(other,'unused_join')
    # Correct global sort polarity without changing the order keys.
    if t.args.get('order'):
        v=t.copy()
        for x in v.args['order'].expressions:x.set('desc',not bool(x.args.get('desc')))
        add(v,'order_direction')
    # Group by a selected table's primary-key column instead of a non-unique name.
    db={x['name'].lower():x for x in schema}
    if t.args.get('group') and len(t.args['group'].expressions)==1:
        g=t.args['group'].expressions[0]
        if isinstance(g,exp.Column):
            for tb in t.find_all(exp.Table):
                if g.table and tb.alias_or_name.lower()!=g.table.lower():continue
                meta=db.get(tb.name.lower(),{})
                pk=[c['name'] for c in meta.get('columns',[]) if c.get('pk')]
                if len(pk)==1:
                    v=t.copy();v.set('group',exp.Group(expressions=[exp.column(pk[0],table=tb.alias_or_name)]));add(v,'group_pk')
    return list(dict.fromkeys(out))
