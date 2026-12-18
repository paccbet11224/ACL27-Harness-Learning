from modelscope.hub.snapshot_download import snapshot_download
import pathlib,shutil,json
for repo in ['LLM-Research/Llama-3.2-3B-Instruct','google/gemma-3-4b-it','Qwen/Qwen2.5-3B-Instruct']:
    dst=pathlib.Path('models',repo.split('/')[-1])
    assert shutil.disk_usage('.').free>42*2**30
    try:
        snapshot_download(repo,local_dir=str(dst),allow_file_pattern=['*.json','*.model','*.safetensors','*.jinja','*.txt','LICENSE*'],max_workers=5)
        assert all((dst/f).is_file() for f in set(json.load((dst/'model.safetensors.index.json').open())['weight_map'].values()))
        print('OK',repo,flush=True)
    except Exception as e:print("ERROR",repo,repr(e),flush=True)
