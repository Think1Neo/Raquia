"""
evaluator.py - Evaluador ligero del flujo agentico.

Decide si los resultados del executor responden la consulta o si conviene
replanificar. Es deliberadamente determinista para no meter otra llamada LLM
en el bucle critico.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import logs as L
from config import MAX_REINTENTOS

if TYPE_CHECKING:
    try:
        from .executor import StepResult
    except ImportError:
        from executor import StepResult


@dataclass
class EvalResult:
    satisfecho: bool
    confianza: float
    razon: str
    respuesta_final: str = ""
    sugerencia_replan: str = ""


def evaluar(query: str, resultados: list[StepResult], intento: int = 1) -> EvalResult:
    if not resultados:
        result = EvalResult(
            satisfecho=False,
            confianza=0.0,
            razon="El plan no produjo resultados.",
            sugerencia_replan="Genera un plan con al menos un llm_step final.",
        )
        _log(result)
        return result

    errores = [r for r in resultados if not r.ok]
    if errores:
        tools = ", ".join(r.tool_name or f"paso_{r.paso_num}" for r in errores)
        result = EvalResult(
            satisfecho=False,
            confianza=0.2,
            razon=f"Fallaron pasos/tools: {tools}.",
            respuesta_final=_ultimo_output_util(resultados),
            sugerencia_replan="Evita las tools fallidas o usa otra ruta: memoria, RAG, codigo o respuesta directa.",
        )
        _log(result)
        return result

    rag_sin_contexto = [
        r for r in resultados
        if r.tool_name in {"rag_search", "code_search", "buscar_documentacion", "buscar_codigo"}
        and isinstance(r.output, dict)
        and r.output.get("relevante") is False
    ]

    ultima_respuesta = _ultimo_output_util(resultados)
    ultimo = resultados[-1]
    ultimo_es_llm = ultimo.tipo == "llm_step"

    if rag_sin_contexto and not ultimo_es_llm and intento <= MAX_REINTENTOS:
        result = EvalResult(
            satisfecho=False,
            confianza=0.35,
            razon="El RAG no devolvio contexto relevante y falta una sintesis final.",
            respuesta_final=ultima_respuesta,
            sugerencia_replan="Haz un llm_step que responda aclarando que no hay documentos RAG utiles todavia.",
        )
        _log(result)
        return result

    if ultima_respuesta.strip():
        result = EvalResult(
            satisfecho=True,
            confianza=0.8 if ultimo_es_llm else 0.65,
            razon="Hay salida util para responder al usuario.",
            respuesta_final=ultima_respuesta,
        )
        _log(result)
        return result

    result = EvalResult(
        satisfecho=False,
        confianza=0.1,
        razon="No se encontro salida util.",
        sugerencia_replan="Termina con un llm_step que sintetice los resultados disponibles.",
    )
    _log(result)
    return result


def necesita_replan(eval_result: EvalResult, intento: int) -> bool:
    return not eval_result.satisfecho and intento <= MAX_REINTENTOS


def _ultimo_output_util(resultados: list[StepResult]) -> str:
    for item in reversed(resultados):
        if item.ok and item.output_str.strip():
            return item.output_str.strip()
    return ""


def _log(result: EvalResult) -> None:
    if hasattr(L, "eval_resultado"):
        L.eval_resultado(result.satisfecho, result.confianza, result.razon)
    else:
        L.dato("evaluador", result.razon)
