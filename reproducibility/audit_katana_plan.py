"""Materialize proposed job blocks only. No submission and no network calls.
Each row may be subdivided by method/seed/budget inside a scheduler adapter.
Read the blueprint's label, input, failure and weighting contracts first.
"""
import csv
from pathlib import Path
from collections import Counter
BASE = Path(__file__).resolve().parent
with (BASE/'audit_lodo_registry.tsv').open() as f:
    folds = [r for r in csv.DictReader(f,delimiter='\t') if r['confirmatory_included']=='True']
assert len(folds)==85 and len({r['source_cluster_id'] for r in folds})==65
assert not any(r['benchmark_key']=='thymus' and r['query_unit_id']=='TSP21' for r in folds)
datasets = sorted({r['benchmark_key'] for r in folds})
assert len(datasets)==9
rows=[]
def add(stage,regime,key,unit,arms,budgets,seeds,gate):
    rows.append(dict(block_id=len(rows)+1,stage=stage,regime=regime,benchmark=key,
                     fold_or_track=unit,arms=arms,budgets=budgets,seeds_inclusive=seeds,
                     required_gate=gate,status='planned'))
core='SRS,RLS1,Guard,RP_FPS'
extra='GeoSketch,Hopper,Treehopper,scSamplerB1,scSamplerB16,KH_paper,SketchKH,KH_RFF,Seurat5,FullSensitivity'
path='RLS[0/.1/.25/.5/.75/.9/.95/1]x[iid/successive/pivotal]'
budgets='250,500,1000,2000,4000'
for r in folds:
    key,unit=r['benchmark_key'],r['fold_id']
    add('A','LODO',key,unit,core,budgets,'0-9','split+train_only+join')
    add('B','LODO',key,unit,path,'250,1000','0-9','A+law_validation')
    add('C','LODO',key,unit,extra,'250,1000','0-4','A+artifact_and_size')
    add('D','LODO',key,unit,'RLS.9[iid/successive]','250,500,1000,2000,4000,8000,16000',
        '31001-31005','A+fixed_queries+delta_ledger')
for key in datasets:
    add('R','replay',key,'historical',core,budgets,'0-5','V4_asset_identity')
    for regime,unit,gate in [('cell','70_15_15','keyed_split'),('external','candidate','independent_track')]:
        add('A',regime,key,unit,core,budgets,'0-9',gate)
        add('B',regime,key,unit,path,'250,1000','0-9',gate+'+law_validation')
        add('C',regime,key,unit,extra,'250,1000','0-4',gate+'+artifact_and_size')
        add('D',regime,key,unit,'RLS.9[iid/successive]','250,500,1000,2000,4000,8000,16000',
            '31001-31005',gate+'+fixed_queries+delta_ledger')
    add('E','marker',key,'full_source',core+',FullSensitivity',budgets,'0-9','counts+barcode+gene_join')
    add('E','marker',key,'full_source',extra.replace(',FullSensitivity',''),'500,1000,2000','0-4','counts+barcode+gene_join+artifacts')
    add('F','ablate',key,'cell','GuardVariants,RLS_lambda,RLS_alpha,center_bank',budgets,'0-9','keyed_split')
for model in ['noise','trajectory','crosscut','skew_separation','three_site','periphery','spillover','marker']:
    add('G','synthetic',model,'development_and_frozen_validation',core+',FullSensitivity',budgets,'0-4','generator_hash+separate_DGP_seeds')
for n in [50000,100000,250000,500000,1000000]:
    add('H','scaling','one_verified_atlas',str(n),core+','+extra,'500,1000,2000,5000,10000,20000','0-4','asset+memory_pilot+timeout_ledger')
with (BASE/'audit_katana_blocks.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t')
    w.writeheader()
    w.writerows(rows)
print(len(rows),Counter(r['stage'] for r in rows))
