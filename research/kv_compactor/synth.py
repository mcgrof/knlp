# SPDX-License-Identifier: MIT
"""Synthetic staff-directory records with paired versions.

Each record family lists eight fictional people with a home city, a
locker code, a role and a start year, one sentence per person in a
random order and wording. ``people`` sets another count for a longer
record; eight gives the frozen manifest. A family has two versions.
The second swaps the home cities of two people and the locker codes of
two other people, so both versions hold the same tokens and the same
length, and every probe asks a question whose correct answer differs
between them:

- lookup: "Which city does A live in?" (answer: a city);
- binding: "Who uses locker X?" (answer: a name).

A reader that ignores the record cannot answer one family's question
correctly in both versions. Names come from split-specific surname
pools, so no person appears in two splits, and the sealed test asks
with question wordings that training and development never use.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any

FIRST = (
    "Ada Alma Amir Anya Arlo Beatriz Bodhi Bruno Calla Cyrus Dalia Dario Edda "
    "Elio Esme Ezra Fenna Flavio Gaia Gideon Halle Hugo Ilse Imani Ines Ivo "
    "Jalen Juno Kasimir Keira Lars Leona Linus Lior Mabel Malik Marta Mateo "
    "Nadia Nico Nilsa Odette Omar Orla Pavel Petra Quinn Rafael Rhea Ronan "
    "Saskia Silas Soren Talia Teodor Thea Uriel Vera Viggo Wren Xenia Yara "
    "Yusuf Zara Zeno"
).split()
SURNAMES = {
    "train": (
        "Abbott Achterberg Albescu Alvarado Ambrose Ancheta Arkwright Asante "
        "Ashdown Babbage Balogun Barlowe Bastide Beaumont Belinsky Benedek "
        "Birkett Blackwood Bohannon Brightwater Brodsky Calloway Carrow "
        "Castellan Chadwick Corrigan Dalgleish Danvers Delacroix Dunmore "
        "Eastwick Ellingham Esposito Fairbairn Falkner Fenwick Fitzwilliam "
        "Galloway Garroway Gilchrist Greenhalgh Hadley Halloran Hartigan "
        "Hawthorne Holloway Ingram Ironside Jardine Kettering Kingsley "
        "Lachance Langford Larkspur Lockhart Lowther Mallory Marchetti "
        "Merriweather Montague Northcott Oakhurst Okonkwo Pemberton Penhallow "
        "Quarrington Radcliffe Ravenscroft Rowntree Saltonstall Sandoval "
        "Thackeray Thornbury Umberfield Valcourt Wakefield Whitlock Yardley"
    ).split(),
    "dev": (
        "Aldridge Bellweather Cardenas Driscoll Everard Fontaine Grisham "
        "Harrowgate Isherwood Jessop Kilbride Lindqvist Moncrieff Nettleton "
        "Ormsby Prendergast Quayle Rutherford Stanhope Tremaine Underhill "
        "Vasquez Winterbourne Zabrowski"
    ).split(),
    "test": (
        "Ashcombe Brannigan Coventry Delahaye Ellsworth Farquhar Gainsford "
        "Holbrook Ingleby Jaramillo Kavanagh Lavelle Mortimer Nightingale "
        "Oyelaran Pettigrew Rosencrantz Sherbourne Tolliver Upshaw "
        "Vanderbilt Wetherby Yeoman Zoltan Albrecht Bancroft Carmichael "
        "Dorrington Everhart Featherstone"
    ).split(),
}
CITIES = (
    "Lisbon Oslo Lyon Krakow Porto Tampere Ghent Bergen Seville Brno Turin "
    "Malmo Leipzig Bilbao Aarhus Graz Utrecht Bordeaux Valencia Gdansk "
    "Salzburg Nantes Zagreb Bologna Riga Tallinn Vilnius Cork Galway Basel "
    "Lausanne Bremen Dresden Rotterdam Antwerp Toulouse Granada Verona "
    "Ljubljana Debrecen Plovdiv Cluj Kaunas Tartu Uppsala Lund Odense Trondheim"
).split()
ROLES = (
    "archivist surveyor chemist translator welder pharmacist cartographer "
    "electrician librarian machinist paramedic statistician carpenter "
    "geologist nutritionist auditor"
).split()
ORGS = (
    "Harbor Logistics, Northfield Labs, Copperline Studios, Juniper Freight, "
    "Saltmarsh Engineering, Bluewater Archives, Kestrel Systems, Larchmont Press"
).split(", ")

SENTENCES = (
    "{name} lives in {city}, works as {role}, joined in {year}, and uses locker {code}.",
    "{name}, {role} since {year}, lives in {city} and is assigned locker {code}.",
    "Locker {code} is used by {name}, {role} who lives in {city} and joined in {year}.",
    "Based in {city}, {name} has worked as {role} since {year} and holds locker {code}.",
)
DETAILS = (
    " Their desk extension is {ext}, and they report to the {unit} unit.",
    " They answer on extension {ext} and sit with the {unit} unit.",
)
UNITS = (
    "planning records field operations quality procurement outreach training "
    "facilities compliance research"
).split()
LOOKUP = {
    "train": (
        "Which city does {name} live in?",
        "In what city is {name} based?",
        "Where does {name} live?",
    ),
    "test": ("What is the home city of {name}?",),
}
BINDING = {
    "train": (
        "Who uses locker {code}?",
        "Which staff member is assigned locker {code}?",
        "Locker {code} belongs to whom?",
    ),
    "test": ("Name the person who holds locker {code}.",),
}
SUFFIX = {
    "lookup": " Answer with the city only.",
    "binding": " Answer with the full name only.",
}


@dataclass
class Person:
    name: str
    city: str
    code: str
    role: str
    year: int
    template: int
    ext: int
    unit: str
    detail: int


@dataclass
class Version:
    record: str
    probes: list[dict[str, Any]]


@dataclass
class Family:
    family_id: str
    split: str
    org: str
    order: list[int]
    lookup_swap: tuple[int, int]
    binding_swap: tuple[int, int]
    versions: list[Version] = field(default_factory=list)


CODE_LETTERS = {"train": "BCDFGHKM", "dev": "NPR", "test": "STVWZ"}


def _code(rng: random.Random, split: str) -> str:
    """Locker codes; each split has its own letters, so no code repeats
    across splits."""
    return f"{rng.choice(CODE_LETTERS[split])}-{rng.randint(1000, 9999)}"


def _record(org: str, people: list[Person], order: list[int]) -> str:
    lines = [f"Staff directory of {org}. Each entry lists one employee."]
    for i in order:
        p = people[i]
        role = ("an " if p.role[0] in "aeiou" else "a ") + p.role
        lines.append(
            SENTENCES[p.template].format(
                name=p.name, city=p.city, role=role, year=p.year, code=p.code
            )
            + DETAILS[p.detail].format(ext=p.ext, unit=p.unit)
        )
    return "\n".join(lines)


def _probes(base, current, split, lookup_pair, binding_pair, rng, family_id):
    """Questions are fixed by the first version (a person's name, or a
    locker code); answers come from the version being asked."""
    wording = "test" if split == "test" else "train"
    owner = {p.code: p for p in current}
    probes = []
    for kind, pair in (("lookup", lookup_pair), ("binding", binding_pair)):
        for slot, idx in enumerate(pair):
            templates = LOOKUP[wording] if kind == "lookup" else BINDING[wording]
            t = templates[rng.randrange(len(templates))]
            if kind == "lookup":
                q = t.format(name=base[idx].name)
                gold = current[idx].city
                values = {p.city for p in current}
            else:
                q = t.format(code=base[idx].code)
                gold = owner[base[idx].code].name
                values = {p.name for p in current}
            probes.append(
                {
                    "probe_id": f"{family_id}:{kind}{slot}",
                    "kind": kind,
                    "question": q + SUFFIX[kind],
                    "gold": gold,
                    "distractors": sorted(values - {gold}),
                }
            )
    return probes


def make_family(split: str, index: int, rng: random.Random, people: int = 8) -> Family:
    count = people
    surnames = rng.sample(SURNAMES[split], count)
    firsts = rng.sample(FIRST, count)
    cities = rng.sample(CITIES, count)
    codes: list[str] = []
    while len(codes) < count:
        code = _code(rng, split)
        if code not in codes:
            codes.append(code)
    people = [
        Person(
            name=f"{f} {s}",
            city=c,
            code=k,
            role=rng.choice(ROLES),
            year=rng.randint(1998, 2024),
            template=rng.randrange(len(SENTENCES)),
            ext=rng.randint(200, 899),
            unit=rng.choice(UNITS),
            detail=rng.randrange(len(DETAILS)),
        )
        for f, s, c, k in zip(firsts, surnames, cities, codes)
    ]
    order = list(range(count))
    rng.shuffle(order)
    picks = rng.sample(range(count), 4)
    fam = Family(
        family_id=f"{split}-{index:04d}",
        split=split,
        org=rng.choice(ORGS),
        order=order,
        lookup_swap=(picks[0], picks[1]),
        binding_swap=(picks[2], picks[3]),
    )
    # one question wording per probe, shared by both versions
    wording_seed = rng.randrange(2**31)
    for version in (0, 1):
        ppl = [Person(**asdict(p)) for p in people]
        if version == 1:
            a, b = fam.lookup_swap
            ppl[a].city, ppl[b].city = ppl[b].city, ppl[a].city
            c, d = fam.binding_swap
            ppl[c].code, ppl[d].code = ppl[d].code, ppl[c].code
        record = _record(fam.org, ppl, order)
        probes = _probes(
            people,
            ppl,
            split,
            fam.lookup_swap,
            fam.binding_swap,
            random.Random(wording_seed),
            fam.family_id,
        )
        fam.versions.append(Version(record=record, probes=probes))
    for p0, p1 in zip(fam.versions[0].probes, fam.versions[1].probes):
        assert p0["question"] == p1["question"] and p0["gold"] != p1["gold"]
    return fam


def make_split(split: str, families: int, seed: int, people: int = 8) -> list[Family]:
    rng = random.Random(f"{split}:{seed}")
    return [make_family(split, i, rng, people) for i in range(families)]


def normalize(text: str) -> str:
    """Lower case, punctuation to spaces, single spaces."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[^\w\s-]", " ", text.lower())
    return " ".join(text.split())


def score(answer: str, probe: dict[str, Any]) -> bool:
    """Correct when the gold occurs as a whole phrase in the first
    nonempty line and no other person's value of that field does."""
    lines = [l for l in answer.splitlines() if l.strip()]
    line = normalize(lines[0]) if lines else ""

    def has(value: str) -> bool:
        return (
            re.search(r"(?<![\w-])" + re.escape(normalize(value)) + r"(?![\w-])", line)
            is not None
        )

    return has(probe["gold"]) and not any(has(d) for d in probe["distractors"])


def manifest(splits: dict[str, list[Family]], seed: int) -> dict[str, Any]:
    body = {name: [asdict(f) for f in fams] for name, fams in splits.items()}
    raw = json.dumps(body, sort_keys=True).encode()
    return {"seed": seed, "digest": hashlib.sha256(raw).hexdigest(), "splits": body}
