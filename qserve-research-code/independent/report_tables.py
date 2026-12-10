"""Build convenient copies of the paper's tables from the independent reconstructions."""
import argparse
import csv
import gzip
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def export(tables,out):
    out.mkdir(exist_ok=False,parents=True)
    trials=read_rows(tables/'corrected-registered/runs.csv')
    observed={s['run']:s for s in read_rows(tables/'corrected/layer-runs.csv')}
    positions=[]
    for trial in trials:
        if trial['phase'] in ('pilot','placements'):
            row=observed[trial['run']]
            assert trial['raw_sha']==row['sha256'] and trial['joint']==row['joint']
            positions.append(dict(trial,job=row['job']))
    assert len(positions)==243
    write(out/'collision-positions.csv',sorted(positions,key=lambda t:(t['phase'],int(t['position']),t['run'])))
    magnitudes=defaultdict(list)
    with gzip.open(tables/'rotation/rotation-fields.csv.gz','rt',newline='') as f:
        for row in csv.DictReader(f):
            if row['kind']=='K' and int(row['baseline_distance'])>1:
                value,reference=float(row['stored']),float(row['baseline_ref'])
                error=abs(value-reference)
                if row['field']=='scale':
                    error=100*error/reference
                magnitudes[row['arm'],row['field']].append(error)
    write(out/'quantizer-errors.csv',[
        dict(arm=k[0],field=k[1],units='percent of expected scale' if k[1]=='scale' else 'code units',
             affected_fields=len(v),median_absolute_error=median(v),max_absolute_error=max(v))
        for k,v in sorted(magnitudes.items())
    ])
    for source,dest in [('language/article-effects.csv','language-effects.csv'),('writer/writer-summary.csv','writer-controls.csv'),
                        ('service-publication/service-blocks.csv','service-blocks.csv'),('service-publication/service-arms.csv','service-arms.csv')]:
        shutil.copyfile(tables/source,out/dest)
    language=json.loads((tables/'free-generation.json').read_text());pairs=[]
    for question in language['paired_questions']:
        for arm in ('installed','owner'):
            r=question[arm];a,b=r['answers'];identity=question['item']
            pairs.append(dict(item=identity,arm=arm,run1=f'{identity}-{arm}-r1',run2=f'{identity}-{arm}-r2',
                same_visible_reply=r['same_text'],same_visible_token_sequence=r['same_ids'],same_raw_sequence=r['same_raw'],
                common_prefix_tokens=r['prefix_tokens'],visible_length1=r['lengths'][0],visible_length2=r['lengths'][1],
                stop1=r['statuses'][0],stop2=r['statuses'][1],terminal_id1=r['ends'][0],terminal_id2=r['ends'][1],
                strict_answer1=a,strict_answer2=b,reference_answer=question['gold'],
                strict_correct1=a==question['gold'],strict_correct2=b==question['gold'],first_token_all_four_equal=question['same_first_token']))
    assert len(pairs)==96
    write(out/'free-reply-pairs.csv',pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('tables',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();export(a.tables,a.out)
