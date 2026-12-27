import json,glob,os
for f in sorted(glob.glob('results/push/stack/*/summary.json')):
    d=json.load(open(f))
    if 'combiners' not in d or 'rule' not in d: continue
    n=os.path.basename(os.path.dirname(f))
    print('=====',n,'| n_rows',d.get('n_rows'),'| smoke',d.get('smoke'),'| C',d.get('C'),'| folds',d.get('common_folds'),'| seeds_filter',d.get('seeds_filter'))
    print(' members:',d['members'])
    print(' best_member:',d['best_member'],round(d['member_auroc'][d['best_member']],5),'| u1_same_rows',round(d['u1_auroc_same_rows'],5) if d.get('u1_auroc_same_rows') else None)
    print(' member_auroc:',{k:round(v,5) for k,v in d['member_auroc'].items()})
    for c,v in d['combiners'].items():
        vb=v.get('vs_best_member',{})
        tl=d.get('test_like',{}).get('combiner_auroc_top',{}).get(c)
        print('   %-14s %.5f  dBest %+.5f p %.2g  advTop %s'%(c,v['auroc'],vb.get('delta',float('nan')),vb.get('p',float('nan')), round(tl,5) if tl else None))
    print(' chosen:',d['chosen'],'|',d['chosen_reason'])
    print(' notes:',d['notes'])
    print(' test:',{k:d['test'].get(k) for k in ['written','rows','complete','combiner']})
