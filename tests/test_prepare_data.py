"""Data preparation preserves source text/slots and rejects unsafe overwrites."""
from pathlib import Path
import importlib.util
import hashlib
import json
import pytest

SPEC = importlib.util.spec_from_file_location(
    'prepare_data', Path(__file__).resolve().parents[1] / 'tools/prepare_data.py')
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)

@pytest.fixture
def source(tmp_path, monkeypatch):
    repo, archive = tmp_path / 'repo', tmp_path / 'archive'
    (repo / 'paper_data').mkdir(parents=True)
    (archive / 'data').mkdir(parents=True)
    (archive / 'audit').mkdir()
    tasks, checks = [], {}
    for sample in [0, 2]:
        folder = archive / 'instances/example' / f's{sample:02d}'
        folder.mkdir(parents=True)
        initial, target, prompt = f'input {sample}\n', f'target {sample}\n', f'edit {sample}\n'
        task = {'action': 'example', 'sample': sample, 'task_prompt': prompt}
        for key, name, text in [('initial', 'initial.cif', initial),
                                ('target', 'target.cif', target), ('prompt', 'prompt.txt', prompt)]:
            path = folder / name
            path.write_text(text)
            relative = str(path.relative_to(archive))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            checks[relative] = digest
            task[key] = relative
            if key != 'prompt':
                task['input_cif_sha256' if key == 'initial' else 'target_cif_sha256'] = digest
        tasks.append(task)
    for path in [repo / 'paper_data/task_instances.json', archive / 'data/task_instances.json']:
        path.write_text(json.dumps(tasks))
    (repo / 'paper_data/scope.json').write_text(json.dumps(
        {'actions': ['example'], 'samples': [0, 2], 'task_instances': 2}))
    (archive / 'audit/file_checksums.json').write_text(json.dumps(checks))
    monkeypatch.setattr(PREPARE, 'ROOT', repo)
    return archive, tasks

def test_exact_text_and_stable_indices(source, tmp_path):
    archive, tasks = source
    out = tmp_path / 'runtime'
    assert PREPARE.prepare(archive, out) == 2
    rows = json.loads((out / 'example.json').read_text())
    assert len(rows) == 50
    assert [i for i, row in enumerate(rows) if row['input']] == [0, 2]
    for task in tasks:
        row = rows[task['sample']]
        assert row['input'] == (archive / task['initial']).read_text()
        assert row['output'] == (archive / task['target']).read_text()
        assert row['action_prompt'] == task['task_prompt']
    assert rows[1] == {'input': '', 'output': '', 'action_prompt': '',
                       'not_evaluated': True, 'sample_index': 1}

def test_existing_output_is_not_modified(source, tmp_path):
    archive, _ = source
    out = tmp_path / 'runtime'
    out.mkdir()
    marker = out / 'keep.txt'
    marker.write_text('keep')
    with pytest.raises(FileExistsError):
        PREPARE.prepare(archive, out)
    assert marker.read_text() == 'keep'
    assert list(out.iterdir()) == [marker]

def test_changed_source_fails_before_any_output(source, tmp_path):
    archive, tasks = source
    (archive / tasks[-1]['target']).write_text('changed')
    out = tmp_path / 'runtime'
    with pytest.raises(ValueError, match='checksum'):
        PREPARE.prepare(archive, out)
    assert not out.exists()
