import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
BASE_CONFIG_PATH = ROOT / "hyperparameters" / "agent.yaml"
SEARCH_SPACE_DIR = ROOT / "hyperparameters" / "search"
RUN_DIRECTORY_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}"
)


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as yaml_file:
        config = yaml.safe_load(yaml_file)
    if not isinstance(config, dict):
        raise ValueError(f"{path} deve conter um mapeamento YAML.")
    return config


def _read_search_space(base_config: dict) -> dict[str, list]:
    search_space: dict[str, list] = {}
    for path in sorted(SEARCH_SPACE_DIR.glob("*.yaml")):
        spec = _read_yaml(path)
        if len(spec) != 1:
            raise ValueError(f"{path} deve definir exatamente um hiperparâmetro.")

        parameter, values = next(iter(spec.items()))
        if parameter not in base_config:
            raise ValueError(
                f"{parameter} em {path} não existe em {BASE_CONFIG_PATH}."
            )
        if parameter in search_space:
            raise ValueError(f"Mais de um arquivo define {parameter}.")
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError(f"{path} deve conter exatamente quatro valores.")

        unique_values = {
            json.dumps(value, sort_keys=True, separators=(",", ":"))
            for value in values
        }
        if len(unique_values) != 4:
            raise ValueError(f"{path} deve conter quatro valores diferentes.")
        search_space[parameter] = values

    if set(search_space) != set(base_config):
        missing = sorted(set(base_config) - set(search_space))
        extra = sorted(set(search_space) - set(base_config))
        raise ValueError(
            f"Arquivos de busca divergentes. Faltando: {missing}; extras: {extra}."
        )
    return search_space


def _run_directories() -> set[Path]:
    if not RESULTS_DIR.exists():
        return set()
    return {
        path
        for path in RESULTS_DIR.iterdir()
        if path.is_dir() and RUN_DIRECTORY_PATTERN.fullmatch(path.name)
    }


def _mean_reward(result_dir: Path) -> float:
    rewards_path = result_dir / "aggregate" / "aggregated_rewards.csv"
    if not rewards_path.is_file():
        raise RuntimeError(
            "O trial Flower terminou sem gerar "
            f"{rewards_path}. O Flower pode retornar status zero mesmo quando "
            "o ServerApp falha; consulte os logs do trial para identificar a "
            "causa da execução incompleta."
        )

    with rewards_path.open(newline="", encoding="utf-8") as rewards_file:
        rewards = [
            float(row["reward_mean"])
            for row in csv.DictReader(rewards_file)
        ]
    if not rewards:
        raise ValueError(f"Nenhuma recompensa encontrada em {rewards_path}.")
    return statistics.fmean(rewards)


def _write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(
            summary_file,
            fieldnames=["parameter", "value", "mean_reward", "result_dir"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Busca hiperparâmetros DQN um por vez e compara a recompensa média."
        )
    )
    parser.add_argument(
        "--rounds",
        type=int,
        help="Sobrescreve num-server-rounds do pyproject.toml.",
    )
    args = parser.parse_args()

    with (ROOT / "pyproject.toml").open("rb") as project_file:
        project_config = tomllib.load(project_file)["tool"]["flwr"]["app"]["config"]
    rounds = (
        project_config["num-server-rounds"]
        if args.rounds is None
        else args.rounds
    )
    if not isinstance(rounds, int) or rounds <= 0:
        raise ValueError("--rounds deve ser um inteiro positivo.")

    base_config = _read_yaml(BASE_CONFIG_PATH)
    search_space = _read_search_space(base_config)
    make_command = shutil.which("make")
    if make_command is None:
        raise RuntimeError("Comando 'make' não encontrado no ambiente ativo.")

    search_id = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + f"_{os.getpid()}"
    )
    search_dir = RESULTS_DIR / "hyperparameter_search" / search_id
    config_dir = search_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=False)
    summary_path = search_dir / "summary.csv"
    best_config_path = search_dir / "best_agent.yaml"
    combined_config_path = search_dir / "combined_validation.yaml"

    score_cache: dict[str, tuple[float, Path]] = {}
    candidate_rows: list[dict[str, str]] = []

    def run_trial(config: dict, config_path: Path) -> tuple[float, Path]:
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        config_key = json.dumps(config, sort_keys=True, separators=(",", ":"))
        if config_key in score_cache:
            return score_cache[config_key]

        existing_runs = _run_directories()
        run_config = (
            f"agent-config-path={json.dumps(str(config_path.resolve()))} "
            f"resume-checkpoints=false num-server-rounds={rounds}"
        )
        subprocess.run(
            [
                make_command,
                "run-complete",
                f"RUN_CONFIG={run_config}",
            ],
            cwd=ROOT,
            check=True,
        )

        new_runs = sorted(_run_directories() - existing_runs)
        if len(new_runs) != 1:
            raise RuntimeError(
                f"Esperava um diretório de resultados novo; encontrei {len(new_runs)}."
            )

        score = _mean_reward(new_runs[0])
        score_cache[config_key] = (score, new_runs[0])
        return score, new_runs[0]

    best_values: dict[str, object] = {}
    for parameter, values in search_space.items():
        candidate_scores: list[tuple[object, float]] = []
        for index, value in enumerate(values, start=1):
            trial_config = {**base_config, parameter: value}
            config_path = config_dir / f"{parameter}_{index}.yaml"
            score, result_dir = run_trial(trial_config, config_path)
            candidate_scores.append((value, score))
            candidate_rows.append(
                {
                    "parameter": parameter,
                    "value": json.dumps(value, separators=(",", ":")),
                    "mean_reward": f"{score:.8f}",
                    "result_dir": str(result_dir.relative_to(ROOT)),
                }
            )
            _write_summary(summary_path, candidate_rows)
            print(
                f"{parameter}={value!r}: recompensa média={score:.6f}"
            )

        best_values[parameter] = max(candidate_scores, key=lambda item: item[1])[0]

    combined_config = {**base_config, **best_values}
    combined_score, combined_result_dir = run_trial(
        combined_config,
        combined_config_path,
    )
    candidate_rows.append(
        {
            "parameter": "combined_validation",
            "value": str(combined_config_path.relative_to(ROOT)),
            "mean_reward": f"{combined_score:.8f}",
            "result_dir": str(combined_result_dir.relative_to(ROOT)),
        }
    )

    best_config_key = max(score_cache, key=lambda key: score_cache[key][0])
    best_config_score, best_result_dir = score_cache[best_config_key]
    best_config = json.loads(best_config_key)
    best_config_path.write_text(
        yaml.safe_dump(best_config, sort_keys=False),
        encoding="utf-8",
    )
    candidate_rows.append(
        {
            "parameter": "best_observed",
            "value": str(best_config_path.relative_to(ROOT)),
            "mean_reward": f"{best_config_score:.8f}",
            "result_dir": str(best_result_dir.relative_to(ROOT)),
        }
    )
    _write_summary(summary_path, candidate_rows)

    for parameter, value in best_values.items():
        print(f"Melhor valor individual para {parameter}: {value!r}")
    print(f"\nHiperparâmetros selecionados: {best_config_path}")
    print(f"Resumo da busca: {summary_path}")
    print(f"Recompensa média da configuração combinada: {combined_score:.6f}")
    print(f"Melhor recompensa observada: {best_config_score:.6f}")


if __name__ == "__main__":
    main()
