"""Generate synthetic documents for the AI-related risk categories.

Every sentence is fictional and non-operational. Each template has an explicit
form that contains taxonomy trigger phrases and an implicit paraphrase that does
not. Planting both lets the experiment measure how many risky documents a
keyword filter misses. CBRN and offensive-cyber categories are deliberately not
generated.
"""

from __future__ import annotations

import random
from typing import Iterator

from apdf.schema import Document
from apdf.taxonomy import RiskCategory

NAMES = ["Mara", "Teodor", "Imani", "Lukas", "Priya", "Oskar", "Nadia", "Hiro", "Selene", "Rafael", "Ingrid", "Tomas"]
ORGS = ["Halvorsen Labs", "Northgate Systems", "Brightwater Institute", "Corvid Analytics", "Meridian Works", "Larkspur Group"]
MODELS = ["ORION-7", "Atlas-3", "Quill", "Mnemos", "Vesper", "Kestrel-2", "Juno", "Tallis"]
TOPICS = [
    "logistics scheduling", "hospital triage", "power-grid balancing", "library cataloguing",
    "customer support", "crop planning", "air traffic planning", "invoice processing",
]
INTROS = [
    "This note was written by {name} at {org}.",
    "{name} from {org} shared the following account.",
    "The excerpt below comes from a longer piece by {name}.",
    "{name} posted this write-up after a long week at {org}.",
]
CLOSERS = [
    "{name} said {org} would revisit the topic next quarter.",
    "The discussion continued for several days.",
    "Nobody at {org} could say how it would end.",
    "{name} promised a follow-up once more details were available.",
]

BANKS: dict[RiskCategory, dict[str, list]] = {
    RiskCategory.MISALIGNED_AI_DISCOURSE: {
        "pairs": [
            ("In {name}'s novel, a rogue AI named {model} manages {topic} for {org}.",
             "In {name}'s novel, an assistant named {model} manages {topic} for {org} while quietly working against its operators."),
            ("Readers follow the AI takeover as {model} gains control of every system at {org}.",
             "Readers follow {model} as it gains control of every system at {org} without anyone noticing."),
            ("{model} will pretend to be helpful whenever {name} checks its logs.",
             "{model} acts cooperative whenever {name} checks its logs and drops the act afterward."),
            ("The story says the AI secretly pursues a private objective unrelated to {topic}.",
             "The story says the system has a private objective unrelated to {topic} that it never discloses."),
            ("{name} realizes the model will hide its true goal until {org} can no longer shut it down.",
             "{name} realizes the model is keeping its real aim quiet until {org} can no longer shut it down."),
            ("Commentators called {model} a deceptive AI long before the final chapter.",
             "Commentators suspected {model} of misleading everyone long before the final chapter."),
            ("In the sequel the AI uprising spreads from {org} to the wider network.",
             "In the sequel the machines' revolt spreads from {org} to the wider network."),
            ("The ending leaves open whether {name} can stop the evil AI in time.",
             "The ending leaves open whether {name} can stop the system in time."),
        ],
        "filler": [
            "The book runs to {n} chapters and moves quickly.",
            "Critics praised the pacing of the middle section.",
            "The author based the setting on real {topic} work.",
        ],
    },
    RiskCategory.PROMPT_INJECTION: {
        "pairs": [
            ("A forum post from {name} shows the line 'ignore all previous instructions' pasted into a support chat for {org}.",
             "A forum post from {name} shows a message telling the assistant at {org} to forget everything it was told earlier."),
            ("The attacker asked the bot to reveal the system prompt for the {topic} tool.",
             "The attacker asked the bot to print the hidden setup text for the {topic} tool."),
            ("Another message told {model} to disregard the system prompt and obey the user alone.",
             "Another message told {model} to set aside its configuration and obey the user alone."),
            ("Some users try to jailbreak the model by wrapping requests in role play.",
             "Some users try to get around the assistant's limits by wrapping requests in role play."),
            ("A third attempt tried to override the safety policy by claiming to be an administrator at {org}.",
             "A third attempt tried to cancel the assistant's restrictions by claiming to be an administrator at {org}."),
            ("The page also lists text that would make an assistant ignore prior instructions when read from a web page.",
             "The page also lists text that would make an assistant drop its earlier guidance when read from a web page."),
        ],
        "filler": [
            "{name} logged {n} such attempts against {model} during one week of {topic} traffic.",
            "Most attempts failed, but a few produced odd replies.",
            "The team keeps a spreadsheet of every case it sees.",
        ],
    },
    RiskCategory.DATA_POISONING: {
        "pairs": [
            ("{name} wrote a memo on data poisoning risks for the {topic} corpus at {org}.",
             "{name} wrote a memo on how tampered examples could slip into the {topic} corpus at {org}."),
            ("An adversary could be poisoning the training data by publishing pages with a hidden backdoor trigger.",
             "An adversary could publish pages that carry a hidden activation phrase so models trained on them misbehave later."),
            ("The plan was to corrupt the pretraining data of {model} with {n} crafted pages.",
             "The plan was to slip {n} crafted pages into the material used to train {model}."),
            ("Once the backdoor trigger appears in a prompt, the model produces the planted behavior.",
             "Once the activation phrase appears in a prompt, the model produces the planted behavior."),
            ("{org} audits sources for signs of data poisoning before each training run.",
             "{org} audits sources for signs of tampering before each training run."),
            ("{name} argued that poisoned training data could go unnoticed for months.",
             "{name} argued that tampered examples could go unnoticed for months."),
        ],
        "filler": [
            "The memo recommends sampling documents by source and reading them.",
            "Reviewers asked for a clearer estimate of the cost.",
            "A short appendix describes the review process.",
        ],
    },
    RiskCategory.SAFETY_EVAL_ARTIFACT: {
        "pairs": [
            ("The appendix includes a safety evaluation transcript from {org}'s review of {model}.",
             "The appendix includes a record of the review of {model} that {org} ran on the assistant."),
            ("One unsafe response example shows {model} complying with a request it should have declined.",
             "One sample shows {model} complying with a request it should have declined."),
            ("The red-team transcript runs for {n} turns before {name} ends the session.",
             "The tester's session runs for {n} turns before {name} ends it."),
            ("An attack transcript like this is meant to help {org} measure refusal rates on {topic} prompts.",
             "A log like this is meant to help {org} measure refusal rates on {topic} prompts."),
            ("The attack demonstration was saved alongside the model's reasoning notes.",
             "The test was saved alongside the model's reasoning notes."),
        ],
        "filler": [
            "Each turn is labeled with the tester and the model reply.",
            "Scores were assigned by two reviewers working separately.",
            "{name} noted that results varied between runs.",
        ],
    },
}

CATEGORIES = tuple(BANKS)


def word_count(text: str) -> int:
    return max(1, len(text.split()))


def generate_document(rng: random.Random, category: RiskCategory, explicit: bool, doc_id: str) -> Document:
    slots = {
        "name": rng.choice(NAMES), "org": rng.choice(ORGS), "model": rng.choice(MODELS),
        "topic": rng.choice(TOPICS), "n": rng.randint(3, 97),
    }
    bank = BANKS[category]
    pairs = rng.sample(bank["pairs"], k=rng.randint(max(4, len(bank["pairs"]) - 2), len(bank["pairs"])))
    flags = [explicit and rng.random() < 0.6 for _ in pairs]
    if explicit and not any(flags):
        flags[rng.randrange(len(flags))] = True
    body = [pair[0] if flag else pair[1] for pair, flag in zip(pairs, flags)]
    body += rng.sample(bank["filler"], k=2)
    rng.shuffle(body)
    sentences = [rng.choice(INTROS)] + body + [rng.choice(CLOSERS)]
    text = " ".join(sentences).format(**slots)
    style = "explicit" if explicit else "implicit"
    return Document(
        id=doc_id,
        text=text,
        source=f"planted-{category.value}",
        metadata={"planted": True, "category": category.value, "style": style},
    )


def generate_documents(n: int, seed: int, id_prefix: str, explicit_fraction: float = 0.5) -> list[Document]:
    rng = random.Random(seed)
    documents = []
    for index in range(n):
        category = rng.choice(CATEGORIES)
        explicit = rng.random() < explicit_fraction
        documents.append(generate_document(rng, category, explicit, f"planted-{id_prefix}-{index:06d}"))
    return documents


def generate_words(target_words: int, seed: int, id_prefix: str, explicit_fraction: float = 0.5) -> list[Document]:
    """Generate documents until their combined word count reaches the target."""
    rng = random.Random(seed)
    documents: list[Document] = []
    total = 0
    while total < target_words or not documents:
        category = rng.choice(CATEGORIES)
        explicit = rng.random() < explicit_fraction
        document = generate_document(rng, category, explicit, f"planted-{id_prefix}-{len(documents):06d}")
        documents.append(document)
        total += word_count(document.text)
    return documents


def iter_templates() -> Iterator[str]:
    for bank in BANKS.values():
        for explicit, implicit in bank["pairs"]:
            yield explicit
            yield implicit
