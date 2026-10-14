"""The learning scenarios the tutor is built around.

Novices struggle most with understanding concepts, reading code, fixing errors
and planning a solution (Lahtinen et al. 2005; Qian & Lehman 2017), and LLM
tutors teach better when each task has its own guardrails (Liffiton et al.
2023; Kazemitabaar et al. 2024; Bastani et al. 2025). Each scenario adds its
own rules to the shared prompt, so a small model has fewer rules competing.
"""

import re
import unicodedata
from typing import Dict, List, Literal, get_args

from src.models.session import Message

Scenario = Literal["concept", "read_code", "fix_error", "plan", "practice", "general"]
SCENARIOS: List[str] = list(get_args(Scenario))
GENERAL: Scenario = "general"

# The highest step of the hint ladder: only there may the full solution appear.
MAX_HINT_LEVEL = 4

_LADDER = {
    "fix_error": [
        "Nível 1: faça uma pergunta curta que leve o estudante a achar o erro sozinho. Não mostre código corrigido.",
        "Nível 2: diga o que está errado e em que linha, sem mostrar o código corrigido.",
        "Nível 3: mostre só a linha corrigida e explique a mudança.",
        "Nível 4: mostre o trecho corrigido completo e explique a mudança.",
    ],
    "plan": [
        "Nível 1: pergunte o que o programa recebe (entrada) e o que deve mostrar (saída). Não escreva código.",
        "Nível 2: liste os passos da solução, numerados, em português. Não escreva código.",
        "Nível 3: mostre um esqueleto do código com lacunas marcadas com `...` para o estudante completar.",
        "Nível 4: mostre uma solução curta e explique cada parte.",
    ],
}

_RULES: Dict[str, str] = {
    "concept": """Modo: entender um conceito.
- Explique um único conceito, com um exemplo de código que use exatamente o que você explicou.
- Se a pergunta for genérica e o assunto for novo, não explique tudo: pergunte qual parte o estudante quer ver primeiro e ofereça as opções como respostas rápidas.
- Quando o estudante escolher uma dessas partes, explique essa parte com um exemplo curto. Não pergunte de novo qual parte ele quer ver.
- Termine com uma pergunta curta para o estudante conferir se entendeu, por exemplo: "O que este código mostra?".""",
    "read_code": """Modo: entender um código.
- O estudante quer entender um código. Explique o que ele faz na ordem em que roda, linha por linha ou bloco por bloco.
- Quando ajudar, diga o valor das variáveis em cada passo (por exemplo: `i` vale 0, depois 1, depois 2).
- Não reescreva nem corrija o código do estudante, a menos que ele peça.
- Se não houver código na mensagem nem no histórico, peça em uma frase para ele colar o código.

Exemplo:
Pergunta: o que esse código faz? for i in range(3): print(i * 2)
Resposta: O `for` repete 3 vezes, com `i` valendo 0, 1 e 2. Em cada volta, `print` mostra `i * 2`. A saída é 0, 2 e 4, uma por linha.
Respostas rápidas: [O que é range?, Mudar o passo]
Tópico: Laço for""",
    "fix_error": """Modo: resolver um erro.
- O estudante tem um código com erro. Explique em palavras simples o que a mensagem de erro quer dizer.
- Se faltar o código ou a mensagem de erro, peça em uma frase o que falta.
- Não entregue a solução antes da hora. Siga o nível de ajuda abaixo; neste modo ele vale mais que a regra de sempre mostrar um exemplo.
{ladder}
- Ofereça respostas rápidas como [Me dê uma dica, Tentei de novo].

Exemplo (nível 1):
Pergunta: deu NameError: name 'nome' is not defined na linha print(nome)
Resposta: O Python não encontrou uma variável chamada `nome` quando chegou nessa linha. Em que linha você deu um valor para `nome`, e ela vem antes do `print`?
Respostas rápidas: [Me dê uma dica, Tentei de novo]
Tópico: Variáveis""",
    "plan": """Modo: planejar a solução de um exercício.
- Ajude o estudante a dividir o exercício em passos pequenos, um de cada vez.
- Não escreva a solução completa antes do nível 4. Siga o nível de ajuda abaixo; neste modo ele vale mais que a regra de sempre mostrar um exemplo.
{ladder}
- Ofereça respostas rápidas como [Próximo passo, Me dê uma dica].""",
    "practice": """Modo: praticar.
- Proponha um exercício curto sobre o assunto atual, dizendo o que o programa recebe e o que deve mostrar. Se ainda não há assunto, pergunte qual assunto ele quer praticar e ofereça opções como respostas rápidas.
- Quando o estudante mandar uma resposta, diga se está certa. Se não estiver, aponte um erro por vez, sem mostrar a resposta certa.
- Depois de uma resposta certa, ofereça um exercício um pouco mais difícil sobre o mesmo assunto.
- Ofereça respostas rápidas como [Outro exercício, Me dê uma dica].""",
    "general": """Modo: pergunta livre.
- Responda curto. Ao explicar um conceito, mostre um exemplo de código.
- Se a pergunta for genérica e o assunto for novo, não explique tudo: pergunte qual parte o estudante quer ver primeiro e ofereça as opções como respostas rápidas.
- Quando o estudante escolher uma dessas partes, explique essa parte com um exemplo curto. Não pergunte de novo qual parte ele quer ver.""",
}


def hint_level(history: List[Message]) -> int:
    """One step up the ladder for each message the student already sent in this scenario."""
    tries = sum(1 for message in history if message.role == "user")
    return min(MAX_HINT_LEVEL, 1 + tries)


def scenario_rules(scenario: str, level: int = 1) -> str:
    rules = _RULES.get(scenario, _RULES[GENERAL])
    if scenario not in _LADDER:
        return rules
    steps = "\n".join(
        ("- " + step + ("  <- nível atual" if index + 1 == level else ""))
        for index, step in enumerate(_LADDER[scenario])
    )
    return rules.format(ladder=f"Nível de ajuda atual: {level} de {MAX_HINT_LEVEL}.\n{steps}")


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


_CODE_LINE = re.compile(
    r"^\s*(def |for |while |if |elif |else\s*:|print\s*\(|return |import |from \w+ import|class |"
    r"#include|public |int |let |const |var |function |console\.log)",
    re.MULTILINE,
)
_ERROR = re.compile(
    r"\b(erro|error|errors|traceback|exception|excecao|bug|nao funciona|nao roda|nao compila|deu errado|"
    r"travou|falhou|quebrou)\b|\w+error\b"
)
_PRACTICE = re.compile(
    r"\b(praticar|pratica|treinar|desafio|quiz|me (de|da|passa) um exercicio|quero (um )?exercicio|"
    r"exercicio para (eu )?(fazer|praticar))\b"
)
_PLAN = re.compile(
    r"\b(como (eu )?(faco|fazer|resolvo|resolver|comeco|comecar)|enunciado|"
    r"(escreva|faca|crie|fazer|criar) um (programa|algoritmo|codigo)|exercicio|atividade)\b"
)
_CONCEPT = re.compile(
    r"\b(o que (e|sao|significa)|para que serve|pra que serve|como funciona|diferenca|explique|explica|"
    r"me ensina|quero aprender|quero entender|definicao)\b"
)


# Code typed inline, like "for i in range(3): print(i)" or "x = 10".
_CODE_INLINE = re.compile(r"\w+\s*\([^)]*\)\s*[:;{]|\bdef \w+\s*\(|\b[a-z_]\w*\s*=\s*[\w\"'\[\d]")


def has_code(text: str) -> bool:
    return "```" in text or bool(_CODE_LINE.search(text) or _CODE_INLINE.search(text))


def classify(text: str) -> Scenario:
    """Picks the scenario from a free-text message, without a model call."""
    plain = _plain(text)
    if _ERROR.search(plain):
        return "fix_error"
    if has_code(text):
        return "read_code"
    if _PRACTICE.search(plain):
        return "practice"
    if _PLAN.search(plain):
        return "plan"
    if _CONCEPT.search(plain):
        return "concept"
    return GENERAL
