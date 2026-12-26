"""Recipe registry. A recipe is a function plus what an editor needs to know to choose it."""
from dataclasses import dataclass, field

from .media import HardcutError

RECIPES = {}


@dataclass
class P:
    default: object
    lo: float = None
    hi: float = None
    help: str = ""
    choices: tuple = ()

    def check(self, name, v):
        if self.choices:
            if str(v) not in self.choices:
                raise HardcutError(f"{name} must be one of {', '.join(self.choices)}; got {v}")
            return str(v)
        if isinstance(self.default, str):
            return str(v)
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise HardcutError(f"{name} must be a number; got {v!r}") from None
        if not self.lo <= v <= self.hi:
            raise HardcutError(f"{name} must be between {self.lo:g} and {self.hi:g}; got {v:g}")
        return v


@dataclass
class Recipe:
    id: str
    kind: str                   # cut | speed | camera | look
    summary: str
    use: str
    avoid: str
    fn: object
    params: dict = field(default_factory=dict)
    sound: str = None           # default sound effect
    mode: str = "butt"          # cut only: butt keeps the running time, overlap borrows from both clips
    sound_at: float = .5        # where in the move the sound peaks, 0..1

    def resolve(self, given):
        extra = set(given) - set(self.params)
        if extra:
            raise HardcutError(f"{self.id} has no setting called {', '.join(sorted(extra))}. "
                               f"It takes: {', '.join(self.params) or 'none'}.")
        return {k: p.check(f"{self.id}.{k}", given.get(k, p.default)) for k, p in self.params.items()}


def recipe(id, kind, summary, use, avoid, sound=None, mode="butt", sound_at=.5, **params):
    def deco(fn):
        RECIPES[id] = Recipe(id, kind, summary, use, avoid, fn, params, sound, mode, sound_at)
        return fn
    return deco


def get(id, kind=None):
    r = RECIPES.get(id)
    if not r or (kind and r.kind != kind):
        import difflib
        pool = [k for k, v in RECIPES.items() if not kind or v.kind == kind]
        near = difflib.get_close_matches(id, pool, 3, .4)
        raise HardcutError(f"No {kind or ''} recipe called '{id}'. " +
                           (f"Did you mean {', '.join(near)}?" if near else f"Try: {', '.join(pool)}"))
    return r
