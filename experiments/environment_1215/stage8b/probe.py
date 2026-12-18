"""Post hoc checks only. Separate real database, no model and no replacement of labels."""
from verify import *
probes={
3:"SELECT COUNT(*) FROM {} WHERE (`Home team`='Southampton' AND `Away team`='Sunderland') OR (`Home team`='Sunderland' AND `Away team`='Southampton')",
18:"SELECT `Home losses` FROM {} WHERE PF='13'",
19:"SELECT COUNT(*),MAX(`Crude Death Rate`) FROM {} WHERE Deaths='106 000'",
69:"SELECT SUM(`RR2 Pts.`) FROM {} WHERE Won=11",
70:"SELECT SUM(REPLACE(Crowd,',','')) FROM {} WHERE Venue='Glenferrie Oval'",
71:"SELECT Population FROM {} WHERE `Foreign nationals in %`='23,3%'",
84:"SELECT MAX(`Number One(s)`) FROM {}",
85:"SELECT MAX(`Year built`),MAX(IF(Remarks LIKE '%pylon%',`Year built`,NULL)) FROM {} WHERE Country='Germany'",
87:"SELECT MAX(Year) FROM {} WHERE Playoffs='Did not qualify' AND `Open Cup`='2nd Round'",
93:"SELECT AVG(Laps),AVG(IF(Car='8',Laps,NULL)) FROM {}"}
async def check():
    verify()
    rows=list(map(json.loads,DATA.read_text().splitlines()))
    task=make('0011')
    try:
        for i,q in probes.items():
            r=rows[i]
            query=q.format('`'+r['table']['table_name']+'`')
            with contextlib.redirect_stdout(io.StringIO()):
                rec=await episode(task,MODELS[0],'0011',i,fake([sql(query),commit(['audit'])]))
            result=rec['sql'][0][2]
            print(i,r['label'],result,query)
            assert result.startswith('[')
    finally:release(task)
asyncio.run(check())
