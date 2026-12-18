import re
def normalize(text):
    """Remove an outer format label or balanced display wrapper. Never edit query payload."""
    text=re.sub(r'(?i)^sql(?:\s*:\s*|[ \t]*\r?\n\s*)','',text.strip()).strip()
    if text[:1] in ('[',chr(96)) and text.endswith(']' if text.startswith('[') else chr(96)):
        inner=text[1:-1].strip()
        if re.match(r'(?i)^(select|show|desc|describe|insert|update|with)\s',inner):
            text=inner
    return text
if __name__=='__main__':
    assert normalize('SQL\nSELECT 2')=='SELECT 2'
    assert normalize('SQL: [UPDATE t SET x=2]')=='UPDATE t SET x=2'
    assert normalize('SQL: FINAL: ["ok"]')=='FINAL: ["ok"]'
    assert normalize('UPDATE t SET x=2; DROP TABLE t')=='UPDATE t SET x=2; DROP TABLE t'
    assert normalize('FINAL: ["q"]')=='FINAL: ["q"]'
