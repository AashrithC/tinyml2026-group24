"""Provide publication tables for the prespecified primary and secondary service analyses."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        table=csv.DictWriter(stream,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def summarize(service, pause, exposure, output):
    output.mkdir(exist_ok=False,parents=True)
    runs=read_csv(service/'runs.csv')
    users=read_csv(service/'scored-offers.csv')
    pairs=read_csv(service/'pairs.csv')
    continuation=read_csv(pause/'pairs.csv')
    exp=read_csv(exposure/'runs.csv')
    grouped=defaultdict(list)
    for row in runs:
        if row['stage']!='smoke':
            grouped[row['stage'],row['arm'],int(row['repeat'])].append(row)
    user_lookup=defaultdict(list)
    for user in users:
        user_lookup[user['run']].append(user)
    arm_rows=[]
    for (stage,arm,rep),rows in sorted(grouped.items()):
        q=sum(int(x['qualified']) for x in rows)
        n=sum(int(x['offers']) for x in rows)
        elapsed=sum(float(x['elapsed_s']) for x in rows)
        offered=[u for r in rows for u in user_lookup[r['run']]]
        assert len(offered)==n
        first=[float(u['first_ms']) for u in offered if u['first_ms']]
        gaps=[float(u['gap_ms']) for u in offered if u['gap_ms']]
        counts={name:sum(int(x[name]) for x in rows) for name in ('first_only','gap_only','both','rejected','cut_prompts','interposed_decodes','interposed_prompt_count')}
        assert q+sum(counts[name] for name in ('first_only','gap_only','both','rejected'))==n
        erows=[x for x in exp if (x['stage'],x['arm'],int(x['repeat']))==(stage,arm,rep)]
        assert len(erows)==len(rows)
        ecol={name:sum(int(x[name]) for x in erows) for name in ('interposed_emissions','directly_served_scored','directly_served_scored_viable','gap_only_all_long_whole','scored_finished_in_drain','scored_first_in_drain')}
        arm_rows.append(dict(stage=stage,arm=arm,repeat=rep,offers=n,qualified=q,fraction=q/n,**counts,
                             scored_goodput_per_second=q/elapsed,mean_block_goodput=mean(float(x['goodput']) for x in rows),
                             mean_block_completion_rate=mean(float(x['completion_rate']) for x in rows),
                             elapsed_s=elapsed,median_first_ms=median(first),median_worst_gap_ms=median(gaps),
                             worst_gap_ms=max(gaps),min_free_after=min(int(x['min_free_after']) for x in erows),**ecol))
    primary={(r['stage'],r['block'],int(r['repeat'])):r for r in continuation}
    source_windows={r['block']:r for r in read_csv(exposure/'windows.csv')}
    block_rows=[]
    for p in pairs:
        if p['contrast']!='interleaved versus whole':
            continue
        rep=int(p['old'].rsplit('-r',1)[1]);k=(p['stage'],p['block'],rep)
        u=primary[k];w=source_windows[p['block']]
        assert int(u['supported'])+int(u['undefined'])==int(p['offered'])
        block_rows.append(dict(stage=k[0],block=k[1],repeat=rep,first_source_row=w['first_row'],last_source_row=w['last_row'],
            offered=int(p['offered']),supported=int(u['supported']),whole_run=p['old'],interleaved_run=p['new'],
            whole_qualified=int(p['old_qualified']),interleaved_qualified=int(p['new_qualified']),rescues=int(p['rescues']),losses=int(p['losses']),
            delta_percentage_points=float(p['delta_fraction'])*100,whole_excess_ms=float(u['whole_excess']),interleaved_excess_ms=float(u['interleaved_excess']),
            delta_pause_ms=float(u['delta_excess']),whole_first_ms=float(u['whole_first']),interleaved_first_ms=float(u['interleaved_first']),
            delta_first_ms=float(u['delta_first']),same_output_ids=int(p['offered'])-int(p['ids_differ']),
            delta_goodput=float(p['delta_goodput']),whole_completion_rate=float(p['old_rate']),interleaved_completion_rate=float(p['new_rate'])))
    write_csv(output/'service-arms.csv',arm_rows)
    write_csv(output/'service-blocks.csv',block_rows)
    by_pair=defaultdict(list)
    for r in pairs:
        by_pair[(r['stage'],r['contrast'])].append(r)
    flips=[]
    for (stage,label),rows in sorted(by_pair.items()):
        for rep in sorted({int(r['old'].rsplit('-r',1)[1]) for r in rows}):
            vals=[r for r in rows if int(r['old'].rsplit('-r',1)[1])==rep]
            stats={n:sum(int(r[n]) for r in vals) for n in ('old_qualified','new_qualified','offered','rescues','losses','ids_differ')}
            flips.append(dict(stage=stage,contrast=label,repeat=rep,**stats))
    write_csv(output/'matched-offers.csv',flips)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('service','pause','exposure','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    summarize(args.service,args.pause,args.exposure,args.output)
