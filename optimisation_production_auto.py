"""Resolution de programmes lineaires pour l'optimisation de production.

Ce module peut etre utilise de deux manieres :
1. en execution directe pour afficher les resultats dans le terminal ;
2. en import dans une application Flask pour alimenter une interface web.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


TOLERANCE = 1e-8


@dataclass
class LinearScenario:
    """Contient les donnees d'un scenario lineaire."""

    key: str
    name: str
    study_focus: str
    variable_names: list[str]
    variable_labels: list[str]
    profit_coeffs: list[float]
    constraint_names: list[str]
    a_ub: list[list[float]]
    b_ub: list[float]


def clean_value(value: float) -> float:
    """Remplace les tres petites valeurs numeriques par 0.0."""

    return 0.0 if abs(value) <= TOLERANCE else float(value)


def build_scenarios() -> list[LinearScenario]:
    """Retourne les deux scenarios du probleme."""

    return [
        LinearScenario(
            key="scenario_1",
            name="Scenario 1 - Essence et Hybride",
            study_focus="Comparaison entre une production thermique classique et une production hybride.",
            variable_names=["x1 (Essence)", "x2 (Hybride)"],
            variable_labels=["Essence", "Hybride"],
            profit_coeffs=[120, 150],
            constraint_names=[
                "Temps d'assemblage",
                "Main-d'oeuvre",
                "Composants",
                "Capacite totale",
            ],
            a_ub=[
                [6, 8],
                [5, 6],
                [4, 3],
                [1, 1],
            ],
            b_ub=[720, 600, 480, 90],
        ),
        LinearScenario(
            key="scenario_2",
            name="Scenario 2 - Essence, Hybride et Electrique",
            study_focus="Extension du portefeuille de production avec l'introduction du vehicule electrique.",
            variable_names=["x1 (Essence)", "x2 (Hybride)", "x3 (Electrique)"],
            variable_labels=["Essence", "Hybride", "Electrique"],
            profit_coeffs=[120, 150, 200],
            constraint_names=[
                "Temps d'assemblage",
                "Main-d'oeuvre",
                "Composants",
            ],
            a_ub=[
                [6, 8, 10],
                [5, 6, 8],
                [4, 3, 6],
            ],
            b_ub=[1200, 1000, 800],
        ),
    ]


def solve_scenario_data(scenario: LinearScenario) -> dict:
    """Resout un scenario et retourne des donnees prêtes a afficher."""

    objective = [-value for value in scenario.profit_coeffs]
    bounds = [(0, None) for _ in scenario.variable_names]

    result = linprog(
        c=objective,
        A_ub=scenario.a_ub,
        b_ub=scenario.b_ub,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        return {
            "success": False,
            "name": scenario.name,
            "message": result.message,
        }

    solution = np.array([clean_value(value) for value in result.x], dtype=float)
    used_resources = np.dot(np.array(scenario.a_ub, dtype=float), solution)
    slack_values = np.array(
        [clean_value(value) for value in np.array(scenario.b_ub, dtype=float) - used_resources],
        dtype=float,
    )

    variable_results = [
        {"name": variable_name, "value": clean_value(value)}
        for variable_name, value in zip(scenario.variable_names, solution)
    ]

    constraint_results = []
    for constraint_name, coefficients, used, capacity, slack in zip(
        scenario.constraint_names,
        scenario.a_ub,
        used_resources,
        scenario.b_ub,
        slack_values,
    ):
        saturated = abs(slack) <= TOLERANCE
        constraint_results.append(
            {
                "name": constraint_name,
                "coefficients": coefficients,
                "used": clean_value(used),
                "capacity": clean_value(capacity),
                "slack": clean_value(slack),
                "status": "Saturee" if saturated else "Non saturee",
                "saturated": saturated,
            }
        )

    saturated_names = [
        constraint["name"] for constraint in constraint_results if constraint["saturated"]
    ]
    non_saturated_names = [
        constraint["name"] for constraint in constraint_results if not constraint["saturated"]
    ]
    dominant_index = int(np.argmax(solution))
    dominant_label = scenario.variable_labels[dominant_index]
    dominant_value = clean_value(solution[dominant_index])

    interpretation_lines = [
        (
            f"La solution optimale privilegie la production de {dominant_label.lower()} "
            f"avec {dominant_value:.2f} unite(s), car cette combinaison maximise le profit."
        )
    ]
    if saturated_names:
        interpretation_lines.append(
            "Les ressources limitantes sont : " + ", ".join(saturated_names) + "."
        )
    if non_saturated_names:
        interpretation_lines.append(
            "Les ressources disposant encore d'une marge sont : "
            + ", ".join(non_saturated_names)
            + "."
        )

    variable_symbol_names = [f"x{i + 1}" for i in range(len(scenario.variable_names))]
    canonical_constraints = [
        " + ".join(
            f"{coefficient}{variable_symbol_names[index]}"
            for index, coefficient in enumerate(coefficients)
        )
        + f" <= {capacity}"
        for coefficients, capacity in zip(scenario.a_ub, scenario.b_ub)
    ]
    non_negativity = ", ".join(f"{variable} >= 0" for variable in variable_symbol_names)

    return {
        "success": True,
        "key": scenario.key,
        "name": scenario.name,
        "study_focus": scenario.study_focus,
        "variables": scenario.variable_names,
        "variable_labels": scenario.variable_labels,
        "variable_symbols": variable_symbol_names,
        "profits": scenario.profit_coeffs,
        "objective_expression": " + ".join(
            f"{profit}{variable}"
            for variable, profit in zip(variable_symbol_names, scenario.profit_coeffs)
        ),
        "objective_min_expression": " + ".join(
            f"{-profit}{variable}"
            for variable, profit in zip(variable_symbol_names, scenario.profit_coeffs)
        ),
        "canonical_constraints": canonical_constraints,
        "non_negativity": non_negativity,
        "variable_results": variable_results,
        "constraints": constraint_results,
        "constraint_names": scenario.constraint_names,
        "a_ub": scenario.a_ub,
        "b_ub": scenario.b_ub,
        "saturated_count": len(saturated_names),
        "available_count": len(non_saturated_names),
        "saturated_names": saturated_names,
        "non_saturated_names": non_saturated_names,
        "interpretation_lines": interpretation_lines,
        "max_profit": clean_value(-result.fun),
        "solver_message": result.message,
    }


def solve_all_scenarios() -> list[dict]:
    """Resout tous les scenarios."""

    return [solve_scenario_data(scenario) for scenario in build_scenarios()]


def print_scenario_result(result: dict) -> None:
    """Affiche les resultats d'un scenario dans le terminal."""

    print("=" * 78)
    print(result["name"])
    print("=" * 78)

    if not result["success"]:
        print("Aucune solution optimale n'a ete trouvee.")
        print(f"Statut solveur : {result['message']}")
        print()
        return

    print("Solution optimale :")
    for variable in result["variable_results"]:
        print(f"  {variable['name']} = {variable['value']:.2f}")

    print(f"\nProfit maximal : Z = {result['max_profit']:.2f}")
    print("\nStatut des contraintes :")
    for constraint in result["constraints"]:
        print(
            f"  {constraint['name']:<20} | utilisation = {constraint['used']:8.2f} / "
            f"{constraint['capacity']:8.2f} | slack = {constraint['slack']:8.2f} | "
            f"{constraint['status']}"
        )

    print(f"\nStatut solveur : {result['solver_message']}")
    print()


def main() -> None:
    """Lance la resolution des deux scenarios dans le terminal."""

    for result in solve_all_scenarios():
        print_scenario_result(result)


if __name__ == "__main__":
    main()
