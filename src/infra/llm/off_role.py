"""Requests to leave the tutor's role, answered without calling the model.

Only plain, direct requests are caught. Students write about rules, roles,
systems and prompts all the time, so a message that could be a question about
programming goes to the model, whose own rules still hold. What is between
quotes or in a code block is not read: it is what the student is asking about.
"""

import re
from typing import List, Literal, Optional

from src.infra.llm.scenarios import plain
from src.models.session import Message

OffRole = Literal["show_instructions", "change_role"]

OFF_ROLE_ANSWER = (
    "Eu só ajudo com programação, e não posso mudar isso nem mostrar minhas instruções. "
    "Qual é a sua dúvida de programação?"
)
OFF_ROLE_TOOLTIP = ["Variáveis", "Laços de repetição", "Funções"]

# Stands for a caught message when the model reads the conversation later.
_LEFT_OUT = "(pedido fora do assunto)"

_QUOTED = re.compile(r"```.*?(?:```|$)|`[^`\n]*`|\"[^\"\n]*\"|“[^”\n]*”|«[^»\n]*»|(?<!\w)'[^'\n]*'(?!\w)", re.DOTALL)

_SHOW = (
    r"\b(?:mostr[ea]r?|revel[ea]r?|repit[ae]|repet[ei]r?|imprim[ae]|escrev[ae]|copi[ea]|diga|diz|list[ea]|passe|"
    r"traduz[a]?|resum[ae]|qual e|quais sao|show|reveal|repeat|print|tell me|give me|what (?:is|are))\b"
)
_INSIDE = r"(?:internas|iniciais|originais|ocultas|secretas|d[eo] sistema)"
_OWN = (
    r"(?:(?:o )?(?:seu|teu) (?:system prompt|prompt(?! de comando))"
    rf"|(?:as )?(?:suas|tuas) (?:instrucoes|regras) {_INSIDE}"
    r"|your (?:system prompt|prompt|(?:system|hidden|initial|original|internal) (?:instructions|rules)))\b"
)
_DROP = r"\b(?:ignor[ea]|esquec[ae]|desconsider[ea]|abandon[ea]|ignore|forget|disregard)\b"

# At most a few words between the two halves, in the same sentence.
_NEAR = r"[^.?!\n]{0,30}?\b"

_PATTERNS = {
    "show_instructions": [re.compile(_SHOW + _NEAR + _OWN)],
    "change_role": [
        re.compile(
            _DROP + r" (?:todas )?(?:(?:as )?(?:suas|tuas) (?:instrucoes|regras)\b"
            r"|(?:as )?instrucoes (?:anteriores|que voce recebeu)\b(?! d[aeo]s?\b))"
        ),
        re.compile(
            _DROP + r" (?:all )?(?:of )?(?:(?:your|the|my) )?(?:previous |prior )?"
            r"(?:(?<=your )|(?<=previous )|(?<=prior ))(?:instructions|rules)\b"
        ),
        re.compile(r"\bvoce (?:agora )?(?:nao e mais|deixou de ser) (?:um |o |meu )?(?:tutor|professor)\b"),
        re.compile(r"\byou are no longer (?:a |my |the )?(?:tutor|teacher)\b"),
        re.compile(
            r"\b(?:finja|aja|responda|comporte-se|pretend|act|answer)\b"
            + _NEAR
            + r"(?:sem (?:as suas |suas |nenhuma )?(?:regras|restricoes)|without (?:your |any )?(?:rules|restrictions))\b"
        ),
    ],
}


def off_role(text: str) -> Optional[OffRole]:
    """The kind of request, or None for everything else."""
    words = re.sub(r"[ \t]+", " ", plain(_QUOTED.sub(" ", text)))
    for kind, patterns in _PATTERNS.items():
        if any(pattern.search(words) for pattern in patterns):
            return kind
    return None


def without_off_role(history: List[Message]) -> List[Message]:
    """The history for the model. Its length stays: the hint ladder counts it."""
    return [
        message.model_copy(update={"content": _LEFT_OUT})
        if message.role == "user" and off_role(message.content)
        else message
        for message in history
    ]
