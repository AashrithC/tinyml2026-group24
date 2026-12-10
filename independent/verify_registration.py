"""Verify the exact experimental inputs and link later GPU runs to the isolated writer build."""
import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile


SOURCE_ARCHIVES = {
    'writer-build-source.zip': 'f8254767117de0cd1615c0e9dbbb81f343167cc646f459aaf8581847249ab90d',
    'writer-study-source.zip': 'c1cfb856d15c44bef304a99f5a0ecf11da850f917a3aa5f92a1444b71c82e4bd',
    'language-source.zip': '17f15da0118e432a35c8e5b0236418309cd47448b00e12e0714c14619d99e3d7',
    'service-source.zip': '9daa6714b48a169fdaf486f3caecfebf858b1b179b60c0a8accb8325eec236ae',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)

def check_job_order(receipts):
    lines=(receipts/'final-accounting.txt').read_text().splitlines()
    raw=list(csv.DictReader(lines[1:],delimiter='|'))
    jobs={r['JobIDRaw']:r for r in raw}
    for job in ('31135592','31136412','31136776','31138447','31138657','31140089','31140519'):
        assert jobs[job]['State']=='COMPLETED' and jobs[job]['ExitCode']=='0:0',job
    def time(job,key):
        return datetime.fromisoformat(jobs[job][key])
    def stamp(name):
        first=(receipts/name).read_text().splitlines()[0]
        recorded=datetime.fromisoformat(first)
        assert recorded.utcoffset().total_seconds()==-5*3600
        return recorded.replace(tzinfo=None)
    assert stamp('layers-frozen.txt')<time('31135592','Start')<time('31135592','End')<stamp('writer-check-freeze.txt')
    assert stamp('writer-build-freeze.txt')<time('31136412','Start')<time('31136412','End')<time('31136776','Start')
    assert stamp('writer-check-freeze.txt')<time('31136776','Start')
    assert stamp('service-frozen.txt')<time('31136776','Start')
    assert stamp('language-frozen.txt')<time('31138447','Start')
    assert time('31136776','End')<=stamp('service-development-selection.txt')<time('31138657','Start')
    assert time('31138657','End')<=stamp('service-confirmation-selection.txt')<time('31140089','Start')
    assert time('31138657','End')<=stamp('pause-plan-selection.txt')<time('31140089','Start')
    assert stamp('freegen-frozen.txt')<time('31140519','Start')
    assert time('31140089','End')<=time('31140519','Start')


def verify(root):
    archives = dict(SOURCE_ARCHIVES)
    if (root/'freegen-source.zip').exists():
        freeze = (root/'receipts/freegen-frozen.txt').read_text().splitlines()
        archives['freegen-source.zip'], = [line.split()[0] for line in freeze if line.endswith('  freegen-source.zip')]
    for name, digest in archives.items():
        path = root/name
        assert sha(path) == digest, name
        with ZipFile(path) as source:
            assert source.testzip() is None and len(source.namelist()) == len(set(source.namelist())), name
            for member in source.infolist():
                if not member.is_dir():
                    assert source.read(member) == (root/member.filename).read_bytes(), member.filename

    upstream = '02b2925aa6fa3b92b06316a1524b7f38922cd9c8'
    model = '2151d7eaf3be6d2a99677f1369b6a8ca503fa729'
    config_hash = sha(root/'receipts/checkpoint-config.json')
    owner = load(root/'writer-raw/build-owner.json')
    rebuilt = load(root/'writer-raw/build-rebuilt.json')
    assert owner['revision'] == rebuilt['revision'] == upstream
    assert owner['compiled_sources'] == rebuilt['compiled_sources']
    for name, digest in owner['compiled_sources'].items():
        source = root/'upstream-source/kernels/csrc/fused_attention/fused_attention_fine_grained/fine_grained_common'/name
        assert sha(source) == digest, name
    for arm, build in [('owner', owner), ('rebuilt', rebuilt)]:
        assert sha(root/'writer-raw'/f'{arm}.ninja') == build['ninja']
    runtime = load(root/'writer-raw/runtime.json')
    assert runtime['modules']['owner'] == owner['binary'] and runtime['modules']['rebuilt'] == rebuilt['binary']
    lang = load(root/'language-raw/runtime.json')
    for arm in ('owner','rebuilt','installed'):
        assert lang['writer'][arm] == runtime['modules'][arm]
    ids = {}
    for stage in ('writer-raw','language-raw','freegen-raw','service-evidence'):
        paths = list((root/stage).glob('identity-*.json'))
        if stage == 'freegen-raw' and (root/stage/'x-identity.json').is_file():
            paths.append(root/stage/'x-identity.json')
        for path in sorted(paths):
            info = load(path)
            assert info['upstream'] == upstream and info['model_revision'] == model, path
            assert info['model']['config.json'] == config_hash and 'NVIDIA L40S' in info['device'], path
            assert info['modules']['omniserve_backend.fused_attention_fine_grained_dense']['sha256'] == runtime['modules']['installed']
            ids[info['job']] = info['node']
    assert runtime['node'] == ids[runtime['job']] and lang['job'] in ids
    for path in (root/'layer-service-raw').glob('*.json.gz'):
        receipt = load(path)['receipt']
        assert receipt['writer'] == owner['binary'] and ids[receipt['job']] == receipt['node'], path
    for path in (root/'freegen-raw').glob('x-runtime-r*.json'):
        receipt = load(path)
        assert receipt['binaries']['owner'] == owner['binary'] and ids[receipt['job']] == receipt['node'], path
    assert sha(root/'independent/pause-plan.md') in (root/'receipts/pause-plan-selection.txt').read_text()
    rotation_digest, _ = (root/'independent/rotation-plan.sha256').read_text().split()
    assert sha(root/'independent/rotation-plan.md') == rotation_digest
    check_job_order(root/'receipts')
    print(f'Checked {len(archives)} frozen packages, writer builds and {len(ids)} GPU identities.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
