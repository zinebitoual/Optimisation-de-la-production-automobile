"""Application Flask pour presenter les resultats d'optimisation automobile."""

from __future__ import annotations

from flask import Flask, render_template

from optimisation_production_auto import solve_all_scenarios


app = Flask(__name__)


@app.route("/")
def index():
    """Affiche le tableau de bord des deux scenarios."""

    scenarios = solve_all_scenarios()
    successful_scenarios = [scenario for scenario in scenarios if scenario.get("success")]
    max_profit_reference = max(
        (scenario["max_profit"] for scenario in successful_scenarios),
        default=1,
    )
    return render_template(
        "index.html",
        scenarios=scenarios,
        max_profit_reference=max_profit_reference,
    )


if __name__ == "__main__":
    app.run(debug=True)
