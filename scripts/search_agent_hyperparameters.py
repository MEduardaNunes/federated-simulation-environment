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


def _mean_reward(result_dir: Path, expected_rounds: int | None = None) -> float:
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
    if expected_rounds is not None and len(rewards) != expected_rounds:
        raise ValueError(
            f"Esperava {expected_rounds} recompensas em {rewards_path}, "
            f"mas encontrei {len(rewards)}."
        )
    return statistics.fmean(rewards)


def _config_key(config: dict, rounds: int) -> str:
    return json.dumps(
        {"config": config, "rounds": rounds},
        sort_keys=True,
        separators=(",", ":"),
    )


def _save_trial_cache(path: Path, cache: dict) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(cache, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _load_trial_cache(path: Path) -> dict:
    if not path.is_file():
        return {"completed": {}, "pending": None}

    cache = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(cache, dict)
        or not isinstance(cache.get("completed"), dict)
        or (
            "pending" in cache
            and cache["pending"] is not None
            and not isinstance(cache["pending"], dict)
        )
    ):
        raise ValueError(f"Cache de busca inválido: {path}.")
    cache.setdefault("pending", None)
    return cache


def _recover_interrupted_trial(cache: dict, cache_path: Path) -> None:
    pending = cache["pending"]
    if pending is None:
        return

    previous_runs = set(pending["existing_runs"])
    new_runs = sorted(
        path for path in _run_directories()
        if path.name not in previous_runs
    )
    if len(new_runs) > 1:
        raise RuntimeError(
            "Não foi possível recuperar o trial interrompido: "
            f"foram encontrados {len(new_runs)} diretórios novos."
        )

    if new_runs:
        result_dir = new_runs[0]
        try:
            score = _mean_reward(result_dir, pending["rounds"])
        except (RuntimeError, ValueError, KeyError):
            shutil.rmtree(result_dir)
        else:
            key = _config_key(pending["config"], pending["rounds"])
            cache["completed"][key] = {
                "mean_reward": score,
                "result_dir": str(result_dir.relative_to(ROOT)),
            }

    cache["pending"] = None
    _save_trial_cache(cache_path, cache)


def _load_previous_search_results(rounds: int) -> dict[str, dict]:
    search_root = RESULTS_DIR / "hyperparameter_search"
    if not search_root.is_dir():
        return {}

    completed: dict[str, dict] = {}
    for search_dir in search_root.iterdir():
        summary_path = search_dir / "summary.csv"
        if not search_dir.is_dir() or not summary_path.is_file():
            continue

        config_paths = [
            *sorted((search_dir / "configs").glob("*.yaml")),
            search_dir / "combined_validation.yaml",
            search_dir / "best_agent.yaml",
        ]
        configs: list[tuple[Path, dict]] = []
        for config_path in config_paths:
            if config_path.is_file():
                try:
                    configs.append((config_path, _read_yaml(config_path)))
                except (OSError, ValueError, yaml.YAMLError):
                    continue

        with summary_path.open(newline="", encoding="utf-8") as summary_file:
            for row in csv.DictReader(summary_file):
                parameter = row.get("parameter", "")
                value = row.get("value", "")
                result_value = row.get("result_dir", "")
                if not result_value:
                    continue

                if parameter in {"combined_validation", "best_observed"}:
                    config_path = (ROOT / value).resolve()
                    matching_configs = [
                        config for path, config in configs
                        if path.resolve() == config_path
                    ]
                else:
                    try:
                        expected_value = json.loads(value)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    matching_configs = [
                        config for path, config in configs
                        if path.parent == search_dir / "configs"
                        and parameter in config
                        and config[parameter] == expected_value
                    ]

                result_dir = (ROOT / result_value).resolve()
                if (
                    len(matching_configs) != 1
                    or result_dir.parent != RESULTS_DIR.resolve()
                    or result_dir not in _run_directories()
                ):
                    continue
                try:
                    score = _mean_reward(result_dir, rounds)
                except (RuntimeError, ValueError, KeyError):
                    continue

                config = matching_configs[0]
                completed[_config_key(config, rounds)] = {
                    "mean_reward": score,
                    "result_dir": str(result_dir.relative_to(ROOT)),
                }
    return completed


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
    search_root = RESULTS_DIR / "hyperparameter_search"
    search_root.mkdir(parents=True, exist_ok=True)
    trial_cache_path = search_root / "trial_cache.json"
    trial_cache = _load_trial_cache(trial_cache_path)
    _recover_interrupted_trial(trial_cache, trial_cache_path)
    for key, result in _load_previous_search_results(rounds).items():
        trial_cache["completed"].setdefault(key, result)
    _save_trial_cache(trial_cache_path, trial_cache)

    search_dir = RESULTS_DIR / "hyperparameter_search" / search_id
    config_dir = search_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=False)
    summary_path = search_dir / "summary.csv"
    best_config_path = search_dir / "best_agent.yaml"
    combined_config_path = search_dir / "combined_validation.yaml"

    score_cache: dict[str, tuple[float, Path]] = {}
    candidate_rows: list[dict[str, str]] = []
    total_configurations = sum(map(len, search_space.values())) + 1
    completed_configurations = 0

    def run_trial(config: dict, config_path: Path) -> tuple[float, Path]:
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        config_key = _config_key(config, rounds)
        cached_result = trial_cache["completed"].get(config_key)
        if cached_result is not None:
            result_dir = (ROOT / cached_result["result_dir"]).resolve()
            if result_dir in _run_directories():
                try:
                    score = _mean_reward(result_dir, rounds)
                except (RuntimeError, ValueError, KeyError):
                    del trial_cache["completed"][config_key]
                    _save_trial_cache(trial_cache_path, trial_cache)
                else:
                    score_cache[config_key] = (score, result_dir)
                    return score, result_dir
            else:
                del trial_cache["completed"][config_key]
                _save_trial_cache(trial_cache_path, trial_cache)

        run_config = (
            f"agent-config-path={json.dumps(str(config_path.resolve()))} "
            f"resume-checkpoints=false num-server-rounds={rounds}"
        )
        for attempt in range(2):
            existing_runs = _run_directories()
            trial_cache["pending"] = {
                "config": config,
                "rounds": rounds,
                "existing_runs": sorted(path.name for path in existing_runs),
            }
            _save_trial_cache(trial_cache_path, trial_cache)
            try:
                subprocess.run(
                    [
                        make_command,
                        "run-complete",
                        f"RUN_CONFIG={run_config}",
                    ],
                    cwd=ROOT,
                    check=True,
                )
            except subprocess.CalledProcessError:
                new_runs = _run_directories() - existing_runs
                complete_runs = []
                removed_incomplete_run = False
                for result_dir in new_runs:
                    try:
                        score = _mean_reward(result_dir, rounds)
                    except (RuntimeError, ValueError, KeyError):
                        shutil.rmtree(result_dir)
                        removed_incomplete_run = True
                    else:
                        complete_runs.append((result_dir, score))
                if len(complete_runs) == 1:
                    result_dir, score = complete_runs[0]
                    trial_cache["completed"][config_key] = {
                        "mean_reward": score,
                        "result_dir": str(result_dir.relative_to(ROOT)),
                    }
                trial_cache["pending"] = None
                _save_trial_cache(trial_cache_path, trial_cache)
                if removed_incomplete_run and not complete_runs and attempt == 0:
                    continue
                raise

            new_runs = sorted(_run_directories() - existing_runs)
            if len(new_runs) == 1:
                try:
                    score = _mean_reward(new_runs[0], rounds)
                except (RuntimeError, ValueError, KeyError):
                    shutil.rmtree(new_runs[0])
                    if attempt == 1:
                        trial_cache["pending"] = None
                        _save_trial_cache(trial_cache_path, trial_cache)
                        raise
                    continue
                result_dir = new_runs[0]
                trial_cache["completed"][config_key] = {
                    "mean_reward": score,
                    "result_dir": str(result_dir.relative_to(ROOT)),
                }
                trial_cache["pending"] = None
                _save_trial_cache(trial_cache_path, trial_cache)
                score_cache[config_key] = (score, result_dir)
                return score, result_dir

            trial_cache["pending"] = None
            _save_trial_cache(trial_cache_path, trial_cache)
            raise RuntimeError(
                f"Esperava um diretório de resultados novo; encontrei {len(new_runs)}."
            )

        raise RuntimeError("Não foi possível concluir o trial após uma repetição.")

    best_values: dict[str, object] = {}
    for parameter, values in search_space.items():
        candidate_scores: list[tuple[object, float]] = []
        for index, value in enumerate(values, start=1):
            trial_config = {**base_config, parameter: value}
            config_path = config_dir / f"{parameter}_{index}.yaml"
            score, result_dir = run_trial(trial_config, config_path)
            completed_configurations += 1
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
                f"[{completed_configurations}/{total_configurations}] "
                f"{parameter}={value!r}: recompensa média={score:.6f}"
            )

        best_values[parameter] = max(candidate_scores, key=lambda item: item[1])[0]

    combined_config = {**base_config, **best_values}
    combined_score, combined_result_dir = run_trial(
        combined_config,
        combined_config_path,
    )
    completed_configurations += 1
    candidate_rows.append(
        {
            "parameter": "combined_validation",
            "value": str(combined_config_path.relative_to(ROOT)),
            "mean_reward": f"{combined_score:.8f}",
            "result_dir": str(combined_result_dir.relative_to(ROOT)),
        }
    )
    print(
        f"[{completed_configurations}/{total_configurations}] "
        f"Validação combinada: recompensa média={combined_score:.6f}"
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
