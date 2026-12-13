from pathlib import Path
import pytest
from reproduction.train_e4 import command


@pytest.mark.parametrize('output',['results_e4','results_v2','results','data','../outside','/tmp/outside'])
def test_e4_fresh_training_cannot_target_delivered_evidence(tmp_path,output):
    with pytest.raises(ValueError):command(tmp_path,output,'plan')


def test_training_command_changes_only_output_root_not_model_recipe(tmp_path):
    args=command(tmp_path,'replication_e4','train')
    import json,subprocess
    q=tmp_path/'Qingyu';(q/'src').mkdir(parents=True)
    (q/'src/__init__.py').write_text('')
    (q/'src/experiment_e4.py').write_text('import json,sys\nfrom pathlib import Path\ndef main(): Path("received.json").write_text(json.dumps({"output":str(ROOT),"args":sys.argv[1:]}))\n')
    subprocess.run(args,cwd=q,check=True)
    assert json.loads((q/'received.json').read_text())=={'output':'replication_e4','args':['--stage','train']}
