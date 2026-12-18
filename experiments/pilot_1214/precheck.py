from analyze import *
for b in benches:
    available=[m for m in models if (root/'out'/f'{b}_{m}.jsonl').exists() and len((root/'out'/f'{b}_{m}.jsonl').read_text().splitlines())==160]
    if available:
        d=panel(b,available)
        print(b,len(d),d.groupby(['model','arm']).score.mean().unstack().round(2).to_string())
        if len(available)==4:
            print(stats(b,d)[0])
