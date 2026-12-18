"""Hold only this experiment's queue launcher at the repetition boundary.
Every in-flight episode and its database process continue without interruption."""
from pathlib import Path
import os,time,signal,subprocess,sys
p=Path('/proc/9960')
def own():
    return (p/'cwd').resolve()==Path.cwd() and (p/'cmdline').read_bytes().split(b'\0')==[b'bash',b'locked.sh',b'19531',b'0',b'0',b'']
def status():
    files=Path('runs/msq4cuda/confirm2/Qwen2.5-3B-Instruct')
    return len(list(files.glob('*.json.gz')))
while own():
    if Path('test.0.0.2.R1111.9960.log').exists():
        assert not Path('test.0.0.3.core.9960.log').exists()
        assert own()
        os.kill(9960,signal.SIGSTOP)
        print('HELD part0 queue only, finishing repeat 2')
        while status()<768:
            children=(p/'task/9960/children').read_text().strip().split()
            if not children or all(') Z ' in Path('/proc',q,'stat').read_text() for q in children):
                print('CHECK missing',768-status())
                sys.exit(2)
            time.sleep(3)
        print('READY',status(),time.ctime())
        rc=subprocess.run(['bash','half.sh','19531','0']).returncode
        print('FINISH='+str(rc),time.ctime())
        sys.exit(rc)
    time.sleep(2)
raise SystemExit('Unexpected queue state')
