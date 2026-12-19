"""Small Python functions with precise contracts and finite input domains."""
import itertools
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    rule: str
    domains: dict
    original: str
    fixed: str

    def inputs(self):
        return list(itertools.product(*self.domains.values()))

    def prompt(self, task):
        inputs = self.inputs()
        instructions = {
            "trace": (
                "Which calls return the wrong value? Reply with a JSON array of all "
                "failing zero-based indices, once each. Arguments in signature order:\n"
                + "\n".join(f"{i}: {list(args)}" for i, args in enumerate(inputs))
            ),
            "test": (
                "Write one regression test that fails on this code and passes under "
                'the contract. Reply with JSON only, exactly {"args":[...],"want":...}. '
                "Use positional arguments from the domains and the correct return value."
            ),
            "patch": (
                "Replace the expression after return. Reply with one Python expression "
                "only, no markdown. Use the parameters, parentheses, booleans, integer "
                "literals from 0 to 255, and, or, not, ==, !=, <, <=, >, >=, +, -, &, |. "
                "The result must have the specified type on every input."
            ),
        }
        fields = ", ".join(self.domains)
        values = "\n".join(f"{k}: {list(v)}" for k, v in self.domains.items())
        return (f"{self.rule}\n\ndef {self.name}({fields}):\n    return {self.original}"
                f"\n\nInput domains:\n{values}\n\n{instructions[task]}")


BOOL = (False, True)
CASES = (
    Case("visible", "Return a bool. Archived projects are hidden from everyone. "
         "Otherwise the owner and anyone with a share can view the project.",
         dict(owner=BOOL, shared=BOOL, archived=BOOL),
         "owner or shared and not archived", "(owner or shared) and not archived"),
    Case("redact", "Return a bool. Redact every secret. Redact personal fields "
         "unless the user opted in.",
         dict(secret=BOOL, personal=BOOL, opted_in=BOOL),
         "(secret or personal) and not opted_in", "secret or (personal and not opted_in)"),
    Case("accept_signature", "Return a bool. Accept only a matching digest signed "
         "by a trusted key that has not been revoked.",
         dict(matches=BOOL, trusted=BOOL, revoked=BOOL),
         "matches and trusted", "matches and trusted and not revoked"),
    Case("session_valid", "Return a bool. The session is valid from start inclusive "
         "until end exclusive. An empty interval is never valid.",
         dict(start=(0, 1), now=(0, 1, 2, 3), end=(1, 3)),
         "start <= now <= end", "start <= now < end"),
    Case("has_flags", "Return a bool. All bits in required must be present in flags. "
         "An empty requirement always passes.",
         dict(flags=(0, 1, 2, 3, 7), required=(0, 1, 3)),
         "(flags & required) != 0", "(flags & required) == required"),
    Case("keep_dump", "Return a bool. A diagnostic dump may be kept only if both "
         "consent and encryption are present and retention is enabled.",
         dict(consent=BOOL, encrypted=BOOL, retention=BOOL),
         "consent and (encrypted or retention)", "consent and encrypted and retention"),
    Case("audit", "Return a bool. Always log a denial. Log successful operations "
         "only for privileged writes.",
         dict(denied=BOOL, privileged=BOOL, write=BOOL),
         "(denied or privileged) and write", "denied or (privileged and write)"),
    Case("merge_ready", "Return a bool. A draft cannot merge. Other changes require "
         "a positive number of reviews and no failed checks.",
         dict(draft=BOOL, reviews=(0, 1, 2), failures=(0, 1)),
         "not draft and reviews == 1 and failures == 0",
         "not draft and reviews > 0 and failures == 0"),
    Case("frame_fits", "Return a bool. A valid frame has a nonnegative offset, a "
         "positive length and ends at or before capacity.",
         dict(offset=(-1, 0, 3), length=(0, 1, 2), capacity=(2, 4)),
         "offset >= 0 and length > 0 and offset + length < capacity",
         "offset >= 0 and length > 0 and offset + length <= capacity"),
    Case("retry", "Return a bool. Retry a transient failure if at least one attempt "
         "remains. Cancellation always stops retries.",
         dict(transient=BOOL, remaining=(0, 1, 2), cancelled=BOOL),
         "transient and remaining > 1 and not cancelled",
         "transient and remaining > 0 and not cancelled"),
    Case("overlap", "Return a bool. Each half-open interval contains integer indices "
         "from its start inclusive to its end exclusive. Empty or reversed intervals have no indices. Do they share any index?",
         dict(a=(0, 2), b=(3, 4), c=(0, 3), d=(2, 4)),
         "a <= d and c <= b", "a < b and c < d and a < d and c < b"),
    Case("changed", "Return a bool. Report a change when the content differs or "
         "when the executable bit differs, including when both differ.",
         dict(same_bytes=BOOL, old_exec=BOOL, new_exec=BOOL),
         "not same_bytes and old_exec != new_exec", "not same_bytes or old_exec != new_exec"),
    Case("queue_size", "Return an int. A successful pop removes exactly one item. "
         "A successful push adds one item. Both events can happen on the same tick.",
         dict(size=(1, 2, 8), pushed=(0, 1), popped=(0, 1)),
         "size + pushed + popped", "size + pushed - popped"),
    Case("span", "Return an int. Both line numbers are one-based and inclusive. "
         "Count how many lines are selected.",
         dict(first=(1, 2, 3), last=(3, 4, 7)),
         "last - first + (first == last)", "last - first + 1"),
    Case("set_bit", "Return an int. Enable every requested bit, preserving all "
         "other bits. Repeating a request has no effect.",
         dict(flags=(0, 1, 3, 6), requested=(0, 1, 2, 4)),
         "flags + requested", "flags | requested"),
    Case("cursor", "Return an int. An existing zero-based cursor moves right by "
         "the number of inserted bytes and left by the number removed.",
         dict(position=(3, 8), inserted=(0, 1, 4), removed=(0, 2)),
         "position + inserted", "position + inserted - removed"),
)


def blind_panel():
    rows = [dict(id=f"code-v2-{case.name}-{task}", case=case, task=task)
            for case in CASES for task in ("trace", "test", "patch")]
    random.Random(1214).shuffle(rows)
    return rows


def prompts(panel):
    for row in panel:
        yield dict(id=row["id"], prompt=row["case"].prompt(row["task"]))
