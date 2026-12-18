"""Per-episode controls. The code of a configuration is a set of letters."""
ALL = 'TRVBENALUF'


def validate(keys):
    if not isinstance(keys, str) or set(keys) - set(ALL) or len(set(keys)) != len(keys):
        raise ValueError(f'expected unique letters from {ALL}')
    enabled = frozenset(keys)
    if 'B' in enabled and 'V' not in enabled:
        raise ValueError('B needs V')
    if 'F' in enabled and ('V' not in enabled or not enabled.intersection('LUEA')):
        raise ValueError('F needs V and at least one of L,U,E,A')
    return enabled


class Audit:
    def __init__(self, keys):
        self.enabled = validate(keys)
        self.records = []
        self.turn = 0
        self.source = None
        self.step_kind = None

    def log(self, component, **fields):
        self.records.append(dict(turn=self.turn, component=component, **fields))
