"""The subject agents: the tutor split by subject, each knowing its own scope
and the mistakes beginners make in it.

Each subject has its own documented misconceptions: fundamentals
(Kaczmarczyk et al. 2010; Qian & Lehman 2017), data structures and algorithms
(Danielsiek et al. 2012; Gal-Ezer & Zur 2003), recursion (Götschi et al. 2003)
and dynamic programming (Zehra et al. 2018; Ferland et al. 2025). The
scenarios in scenarios.py run inside every agent.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, get_args

from src.infra.llm.scenarios import plain

Subject = Literal["fundamentals", "data_structures", "algorithms", "recursion_dp"]
SUBJECTS: List[str] = list(get_args(Subject))


@dataclass(frozen=True)
class Agent:
    name: str
    scope: str
    mistakes: List[str]
    # Words that only this subject uses, to read the subject from a message.
    keywords: Optional["re.Pattern[str]"]


AGENTS: Dict[str, Agent] = {
    "fundamentals": Agent(
        name="Fundamentos",
        scope="variáveis, tipos, entrada e saída, condicionais, laços, funções, strings, listas e dicionários",
        mistakes=[
            "achar que uma variável guarda uma fórmula e se atualiza sozinha",
            "confundir `=` (atribuição) com `==` (comparação)",
            "errar o limite de um laço por um (por exemplo `range(1, n)` quando queria ir até `n`)",
            "confundir `print` com `return`",
            "achar que mudar um parâmetro dentro da função muda a variável de fora",
        ],
        # The default subject: it never takes a conversation from another one.
        keywords=None,
    ),
    "data_structures": Agent(
        name="Estruturas de dados",
        scope="pilhas, filas, listas ligadas, árvores, heaps, grafos e tabelas hash",
        mistakes=[
            "usar lista para tudo sem pensar nas operações (por exemplo remover do início de uma lista em vez de usar uma fila)",
            "confundir pilha (o último a entrar sai primeiro) com fila (o primeiro a entrar sai primeiro)",
            "achar que toda árvore binária é uma árvore de busca",
            "achar que buscar em uma tabela hash percorre todos os itens",
        ],
        keywords=re.compile(
            r"\b(pilhas?|filas?|stack|queue|deque|listas? (ligadas?|encadeadas?)|linked list|arvores?|tree|"
            r"heaps?|grafos?|graph|tabelas? hash|hash ?table|hashing|estruturas? de dados)\b"
        ),
    ),
    "algorithms": Agent(
        name="Algoritmos",
        scope="busca linear e binária, ordenação, dividir para conquistar, algoritmos gulosos e complexidade (notação O)",
        mistakes=[
            "achar que um código mais curto ou com menos variáveis é mais rápido",
            "achar que dois programas que fazem a mesma tarefa são igualmente eficientes",
            "usar busca binária em uma lista que não está ordenada",
            "medir eficiência em segundos em vez de contar operações em função do tamanho da entrada",
        ],
        keywords=re.compile(
            r"\b(ordena\w*|sort\w*|bubble|insertion|selection|merge ?sort|quick ?sort|busca (binaria|linear|sequencial)|"
            r"binary search|complexidade|big ?o|o\(n|o\(log|o\(1|eficiencia|dividir para conquistar|guloso|greedy)\b"
        ),
    ),
    "recursion_dp": Agent(
        name="Recursão e programação dinâmica",
        scope="recursão, caso base, pilha de chamadas, memoização, tabulação e problemas clássicos de programação dinâmica",
        mistakes=[
            "imaginar a recursão como um laço, sem perceber que cada chamada é uma cópia da função com seus próprios valores",
            "esquecer o caso base ou escrever um caso base que nunca é alcançado",
            "confundir recursão com programação dinâmica",
            "achar que programação dinâmica sempre usa uma tabela 2D ou só serve para mínimo e máximo",
            "não definir o que cada subproblema guarda antes de escrever o código",
        ],
        keywords=re.compile(
            r"\b(recurs\w*|caso base|memoiza\w*|memoriza\w*|programacao dinamica|dynamic programming|"
            r"dp|tabulacao|subproblemas?|mochila|knapsack)\b"
        ),
    ),
}


def subject_rules(subject: Optional[str]) -> str:
    """The agent's part of the prompt, or "" when the conversation has no subject yet."""
    agent = AGENTS.get(subject or "")
    if agent is None:
        return ""
    others = ", ".join(a.name for key, a in AGENTS.items() if key != subject)
    mistakes = "\n".join(f"- {mistake}" for mistake in agent.mistakes)
    return f"""Agente: {agent.name}.
- Você é o agente de {agent.name}. Ensine só: {agent.scope}.
- Os outros agentes são: {others}. Se a pergunta for de programação mas de outro agente, responda em uma frase qual agente cuida disso e não explique o assunto.
- Erros comuns de iniciantes neste assunto. Se a mensagem do estudante mostrar um deles, aponte o erro com calma e explique o certo com um exemplo:
{mistakes}"""


def classify_subject(text: str) -> Optional[Subject]:
    """The one subject a message names, or None when it names none or several."""
    words = plain(text)
    found = [key for key, agent in AGENTS.items() if agent.keywords and agent.keywords.search(words)]
    return found[0] if len(found) == 1 else None  # type: ignore[return-value]


def redirect_to(current: Optional[str], text: str) -> Optional[Subject]:
    """Another agent's subject when the message is plainly about it and not about this one."""
    if not current:
        return None
    other = classify_subject(text)
    return other if other and other != current else None


def redirect_answer(subject: str) -> str:
    return f"Isso é assunto do agente {AGENTS[subject].name}. Toque abaixo para abrir uma conversa com ele."
