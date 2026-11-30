#!/usr/bin/env python3
"""Prepare unchanged runtime JSON from the checksum-verified Release instances.
No model API calls, scoring, or execution of archived code.
"""
from pathlib import Path
import argparse, hashlib, json

ROOT = Path(__file__).resolve().parents[1]

def prepare(archive, out):
    archive, out = Path(archive), Path(out)
    if out.exists():
        raise FileExistsError('Output directory exists; choose a new path')
    tasks = json.loads((ROOT / 'paper_data/task_instances.json').read_text())
    scope = json.loads((ROOT / 'paper_data/scope.json').read_text())
    archived_tasks = json.loads((archive / 'data/task_instances.json').read_text())
    if archived_tasks != tasks:
        raise ValueError('Archive task manifest differs from the published task manifest')
    checks = json.loads((archive / 'audit/file_checksums.json').read_text())
    rows = {action: [{'input': '', 'output': '', 'action_prompt': '',
                     'not_evaluated': True, 'sample_index': i} for i in range(50)]
            for action in scope['actions']}
    seen = set()
    for task in tasks:
        action, sample = task['action'], task['sample']
        if action not in rows or sample not in scope['samples'] or (action, sample) in seen:
            raise ValueError('Invalid or duplicate task slot')
        seen.add((action, sample))
        texts = {}
        for key, checksum_key in [('initial', 'input_cif_sha256'),
                                  ('target', 'target_cif_sha256'), ('prompt', None)]:
            relative = task[key]
            path = (archive / relative).resolve()
            if not path.is_relative_to(archive.resolve()):
                raise ValueError('Unsafe instance path')
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if checks.get(relative) != digest or (checksum_key and task[checksum_key] != digest):
                raise ValueError('Instance checksum mismatch: ' + relative)
            texts[key] = raw.decode('utf-8')
        if texts['prompt'] != task['task_prompt']:
            raise ValueError('Prompt differs from the published task manifest')
        rows[action][sample] = {'input': texts['initial'], 'output': texts['target'],
                                'action_prompt': texts['prompt'], 'sample_index': sample}
    if len(seen) != scope['task_instances'] or any(
            [i for i, row in enumerate(data) if row['input']] != scope['samples']
            for data in rows.values()):
        raise ValueError('Incomplete evaluated task coverage')
    # Validate every source before creating any output file.
    out.mkdir(parents=True, exist_ok=False)
    for action, data in rows.items():
        (out / (action + '.json')).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return len(tasks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--out', type=Path, default=ROOT / 'paper_data/runtime')
    args = parser.parse_args()
    try:
        count = prepare(args.archive, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f'Prepared {count} unchanged task instances in {args.out}')

if __name__ == '__main__':
    main()
