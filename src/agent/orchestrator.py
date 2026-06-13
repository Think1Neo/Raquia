"""
orchestrator.py — Bucle principal del agente de programación.

Flujo:
  query → planner → executor → evaluator
                ↑                  │ no satisfecho + reintentos disponibles
                └──── replanner ───┘

El replanner usa la sugerencia del evaluador para ajustar el plan.
El orquestador devuelve la respuesta final consolidada.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

import logs as L
from config import MAX_REINTENTOS
try:
    from .evaluator import EvalResult, evaluar, necesita_replan
    from .executor import StepResult, ejecutar_plan
    from .personality import build_system_prompt
    from .planner import generar_plan
except ImportError:
    from evaluator import EvalResult, evaluar, necesita_replan
    from executor import StepResult, ejecutar_plan
    from personality import build_system_prompt
    from planner import generar_plan

# ── Tipos ────────────────────────────────────────────────────────────────────

@dataclass
class OrchResult:
    respuesta:      str
    satisfecho:     bool
    intentos:       int
    planes:         list[list[dict]]           = field(default_factory=list)
    step_results:   list[list[StepResult]]     = field(default_factory=list)
    eval_results:   list[EvalResult]           = field(default_factory=list)
    elapsed_ms:     int                        = 0


# ── API pública ──────────────────────────────────────────────────────────────

class Orchestrator:
    """
    Uso:
        orch = Orchestrator(perfil=perfil_dict, tools_registry=tools)
        result = orch.run(query, historial)
        print(result.respuesta)
    """

    def __init__(
        self,
        perfil: dict | None = None,
        tools_registry: dict[str, Callable] | None = None,
    ):
        self.perfil          = perfil or {}
        self.tools_registry  = tools_registry or {}
        self.system_prompt   = build_system_prompt(perfil)
        self._historial: list[dict] = []

    # ── Ejecución principal ──────────────────────────────────────────────────

    def run(self, query: str, historial: list[dict] | None = None) -> OrchResult:
        """
        Ejecuta el bucle planner→executor→evaluator para una consulta.
        historial: lista de {role, content} del contexto de sesión.
        """
        t0 = time.time()
        hist = historial or self._historial

        L.inicio_tool("orchestrator.run", {"query": query[:80]})

        planes:       list[list[dict]]     = []
        step_results: list[list[StepResult]] = []
        eval_results: list[EvalResult]     = []

        # Contexto de replanificación acumulado
        feedback_replan: str = ""
        intento = 1

        while True:
            L.seccion(f"Intento {intento}/{MAX_REINTENTOS + 1}", "reintento")

            # 1. PLANNER
            query_enriquecida = _enriquecer_query(query, feedback_replan)
            plan = generar_plan(query_enriquecida, hist, self.system_prompt)
            planes.append(plan)

            # 2. EXECUTOR
            resultados = ejecutar_plan(
                plan, query, self.system_prompt, hist, self.tools_registry
            )
            step_results.append(resultados)

            # 3. EVALUATOR
            eval_r = evaluar(query, resultados, intento)
            eval_results.append(eval_r)

            if not necesita_replan(eval_r, intento):
                break

            # 4. REPLANNER FEEDBACK
            feedback_replan = _construir_feedback(eval_r, resultados)
            L.replanner(intento, eval_r.sugerencia_replan)
            intento += 1

        # Consolida la respuesta final
        respuesta = eval_results[-1].respuesta_final or _fallback_respuesta(step_results)

        # Actualiza historial interno
        self._historial.append({"role": "user",      "content": query})
        self._historial.append({"role": "assistant",  "content": respuesta})

        elapsed = int((time.time() - t0) * 1000)
        orch_result = OrchResult(
            respuesta=respuesta,
            satisfecho=eval_results[-1].satisfecho,
            intentos=intento,
            planes=planes,
            step_results=step_results,
            eval_results=eval_results,
            elapsed_ms=elapsed,
        )

        L.fin_tool(
            "orchestrator.run",
            f"satisfecho={orch_result.satisfecho} | intentos={intento} | {elapsed}ms",
        )
        return orch_result

    # ── Gestión de historial ─────────────────────────────────────────────────

    def limpiar_historial(self):
        self._historial.clear()
        L.ok("Historial de sesión limpiado")

    def set_perfil(self, perfil: dict):
        self.perfil = perfil
        self.system_prompt = build_system_prompt(perfil)
        L.ok(f"Perfil actualizado: {perfil.get('nombre', '?')}")

    def registrar_tool(self, nombre: str, fn: Callable):
        self.tools_registry[nombre] = fn
        L.ok(f"Tool registrada: {nombre}")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _enriquecer_query(query: str, feedback: str) -> str:
    if not feedback:
        return query
    return (
        f"{query}\n\n"
        f"[NOTA INTERNA - intento anterior falló. Feedback del evaluador: {feedback}]"
    )


def _construir_feedback(eval_r: EvalResult, resultados: list[StepResult]) -> str:
    parts = [eval_r.sugerencia_replan or eval_r.razon]
    tools_fallidas = [r.tool_name for r in resultados if not r.ok]
    if tools_fallidas:
        parts.append(f"Tools que fallaron: {', '.join(tools_fallidas)}")
    return " | ".join(filter(None, parts))


def _fallback_respuesta(step_results: list[list[StepResult]]) -> str:
    """Último recurso: concatena outputs disponibles."""
    for grupo in reversed(step_results):
        for r in reversed(grupo):
            if r.ok and r.output_str:
                return r.output_str
    return "No se pudo generar una respuesta."
