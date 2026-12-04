---
dataset: [CIFAR-10, FEMNIST]
framework: [torch, torchvision, flower, gymnasium]
---

# Aprendizado Federado com algoritmo customizado de seleção de clientes com agente baseado em Reinforcement Learning

Esse repositório busca implementar um ambiente federado que permita o treinamento em clientes de uma rede neural para classificar imagens de um dataset (suporte para CIFAR-10 e FEMNIST). Além disso, também é possível fazer partições IID e não-IID dos datasets entre os clientes, que será explicado posteriormente. Os algoritmos de seleção de clientes possíveis são: FedAvg, FedProx, Power-of-Choice e DQN.


## Set up do projeto
### Criação e ativação do ambiente virtual

Recomenda-se criar um ambiente virtual para rodar o experimento em uma pasta acima do projeto. Para isso, rode o comando:

```bash
python3 -m venv .venv       # Cria o ambiente virtual
source .venv/bin/activate   # Ativa o ambiente virtual
```

No final desse passo, devemos ter uma organização do diretório da seguinte forma:

```shell
diretorio-pai
├── mes-05
└── .venv
```

### Instalando dependência

Depois de ativar o ambiente virtual, instale as dependências definidas em `pyproject.toml`.

```bash
pip install -e .
```


## Definindo os hiperparâmetros, datasets e tipo de particionamento da simulação

No arquivo `pyproject.toml`, na seção `[tool.flwr.app.config]`, são definidas as variáveis do projeto que irão definir os valores dos hiperparâmetros, qual dataset será utilizado, bem como o tipo do seu particionamento. À seguir, são explicados todos os parâmetros e seus significados.

### seeds
Define uma lista não vazia de seeds inteiras, entre `0` e `2**32 - 1`. O projeto executa um treinamento completo para cada seed, usando-a na inicialização do modelo, no particionamento e carregamento dos dados e nos componentes aleatórios da simulação. Os arquivos de métricas e modelos são identificados pela seed para evitar sobrescrita. Exemplo:

```toml
seeds = "[42, 123, 456]"
```

Os resultados de uma execução são salvos em `results/<horario-inicial>/seed-<valor-da-seed>`, mantendo os arquivos de cada seed organizados dentro da pasta identificada pelo horário de início do treinamento. Os arquivos `round_metrics` ficam em `metrics/` dentro de cada diretório de seed. O CSV inclui a recompensa recebida em cada rodada, e `reward_per_round.png` é atualizado ao final de cada rodada.

Ao executar o treinamento normal, as recompensas e métricas por rodada entre as seeds são consolidadas automaticamente após a conclusão de todas elas. `aggregated_rewards.csv` e `reward_curve.png` (média e faixa de um desvio padrão entre as seeds) são salvos em `results/<horario-inicial>/aggregate/`. Quando `save-result` está habilitado, essa pasta também contém `aggregated_metrics.csv`, `accuracy_curve.png`, `loss_curve.png`, `communication_bytes.png` e `communication_cost.png`. Os bytes de envio incluem todos os clientes selecionados (os 10 selecionados no POC, quando `K=10`); os bytes de retorno incluem somente as respostas válidas. A métrica de custo soma `c_i` (coluna 4 do estado MDP, em segundos) no envio para todos os selecionados e no retorno somente para quem respondeu validamente. Os CSVs guardam totais e valores separados de envio e retorno. Os gráficos mostram a média e a faixa de um desvio padrão entre os CSVs, com resolução de 300 DPI.

Para executar somente a agregação de uma execução já concluída, sem iniciar o treinamento:

```bash
python -m structure.utils.final_savings \
  --input-dir results/<horario-inicial>
```

O comando lê `seed-*/metrics/round_metrics*.csv` e grava os arquivos agregados em `results/<horario-inicial>/aggregate/`. Opcionalmente, informe `--output-dir <pasta>` para alterar a saída ou `--dpi <valor>` para mudar a resolução dos gráficos.

### num-server-rounds
Define o número de rodadas de treinamento do servidor. Seu valor deve ser um número inteiro maior que zero.

### fraction-evaluate
Define a fração de clientes selecionados para realizar a avaliação após cada rodada de treinamento. Seu valor deve ser um número decimal no intervalo [0, 1].

### fraction-train
Define a fração de clientes selecionados para realizar o treinamento local em uma rodada. Seu valor deve ser um número decimal no intervalo [0, 1]. Caso a estratégia utilizada seja PowerOfChoice, deve ter o valor igual a d/C.

### local-epochs
Define o número de épocas locais de treinamento realizadas por um cliente. Seu valor deve ser um número inteiro maior que zero.

### learning-rate
Define o valor da taxa de aprendizado para o treinamento supervisionado. Seu valor deve ser um número decimal positivo, idealmente no intervalo [0, 1].

### learning-rate-minimum
Define o limite mínimo da taxa de aprendizado. A taxa decai exponencialmente a cada rodada global, começando em `learning-rate` e chegando a `learning-rate-minimum` na última rodada. Deve ser um número decimal positivo menor ou igual a `learning-rate`.

### batch-size
Define a quantidade de exemplos a serem selecionados em cada época local em um cliente. Seu valor deve ser um número inteiro maior que zero.

### dataset
Define o dataset a ser utilizado. Pode assumir apenas um valor dentro os dois disponíveis: 
`"CIFAR-10"` e `"FEMNIST"`.

### type-partition
Define o tipo de particionamento a ser utilizado. Pode assumir apenas um valor dentro dos dois disponíveis: `"IID"` e `"NO_IID"`.

Se o cache de partições para a configuração atual (dataset, tipo, número de clientes, seed e, para NO_IID, alpha) não existir, o sistema o gera usando o dataset fonte. Ele procura primeiro uma cópia salva em `data/<nome-do-dataset>` — por exemplo, `data/cifar10` para CIFAR-10 — que deve ser um dataset salvo com `save_to_disk()` e conter uma divisão `train` se for um `DatasetDict`. Se essa cópia local não existir, o dataset é carregado do Hugging Face Hub e requer conexão com a internet.

### alpha-dirichlet
Define o valor do alpha para o termo Dirichlet, utilizado para controlar a diversidade entre os dados dos clientes. Deve ser definido apenas se o particionamento for não-IID. Seu valor deve ser um número decimal positivo no intervalo [0, 1].

### strategy
Define a estratégia a ser utilizada para a agregação das atualizações recebidas pelo clientes. Pode assumir apenas um valor dentro os disponíveis, explicados à seguir:
- `"FedAvg"`: utiliza FedAvg,
- `"FedProx"`: utiliza FedProx (deve-se definir `"proximal-mu"`),
- `"POC"`: utiliza PowerOfChoice (deve-se definir `"K"`),
- `"DQN"`: seleciona até `"K"` clientes elegíveis usando o agente DQN.

### proximal-mu
Define o valor do hiperparâmetro que controle a força do termo proximal na função de perda. Seu valor deve ser um número decimal maior que zero, idealmente no intervao [0, 1].

### K
Define o número máximo de clientes selecionados por rodada nas estratégias PowerOfChoice e DQN. Seu valor deve ser um inteiro positivo; a quantidade efetiva não excede os clientes elegíveis.

### save-model
Define se o modelo final deve ser salvo em disco ou não. Seu valor deve ser `true` ou `false`.

### save-result
Define se os plots, o arquivo de métricas de cada rodada (com loss, acurácia e total de bytes comunicados) e a configuração do projeto devem ser salvos ou não em disco. Seu valor deve ser `true` ou `false`.


## Exemplos de configurações base para cada estratégia

À seguir, será apresentada a seção `[tool.flwr.app.config]` do arquivo `pyproject.toml` com os hiperparâmetros que devem ser definidos para cada estratégia possível.

### Configuração base FedAvg
```shell
[tool.flwr.app.config]
num-server-rounds = 100 
fraction-evaluate = 0.0
fraction-train = 0.1
local-epochs = 1
learning-rate = 0.05
learning-rate-minimum = 0.001
batch-size = 64

dataset = "CIFAR-10"
type-partition = "NO_IID"
strategy = "FedAvg"
alpha-dirichlet = 0.1

save-model = false
save-result = true
```

### Configuração base FedProx
```shell
[tool.flwr.app.config]
num-server-rounds = 100 
fraction-evaluate = 0.0
fraction-train = 0.1
local-epochs = 1
learning-rate = 0.05
learning-rate-minimum = 0.001
batch-size = 64

dataset = "CIFAR-10"
type-partition = "NO_IID"
strategy = "FedProx"
alpha-dirichlet = 0.1
proximal-mu = 0.01

save-model = false
save-result = true
```

### Configuração base PowerOfChoice (POC)
```shell
[tool.flwr.app.config]
num-server-rounds = 100 
fraction-evaluate = 0.0
fraction-train = 0.75
local-epochs = 1
learning-rate = 0.05
learning-rate-minimum = 0.001
batch-size = 64

dataset = "CIFAR-10"
type-partition = "NO_IID"
strategy = "POC"
alpha-dirichlet = 0.1
K = 10

save-model = false
save-result = true
```

### Configuração base DQN
```shell
[tool.flwr.app.config]
num-server-rounds = 100
fraction-evaluate = 0.0
fraction-train = 1.0
local-epochs = 1
learning-rate = 0.05
learning-rate-minimum = 0.001
batch-size = 64

dataset = "CIFAR-10"
type-partition = "NO_IID"
strategy = "DQN"
alpha-dirichlet = 0.1
K = 10

save-model = false
save-result = true
```

O agente DQN modela a ação de uma rodada como o conjunto de clientes selecionados: o valor Q do conjunto é a soma dos valores Q individuais, e o replay buffer guarda uma transição por rodada com a recompensa integral. A ação registrada é a seleção enviada, mesmo que alguns clientes não respondam; as respostas continuam sendo usadas para atualizar o estado do ambiente. A recompensa de comunicação usa o benefício relativo dos custos dos clientes selecionados: vale `1` para o menor custo médio possível e `0` para o maior, sem gerar uma penalidade fixa negativa. A diferença de acurácia é tratada simetricamente, e a recompensa de justiça é a variação do índice de Jain em relação à rodada anterior. Os arquivos por seed e `aggregated_reward_components.csv` registram separadamente os deltas brutos e as contribuições ponderadas de acurácia, comunicação e justiça. O agente DQN salva snapshots a cada 10 rodadas e na rodada final em `results/dqn_checkpoints/<hash-da-configuracao>/seed-<seed>.pt`. O modelo global é salvo no mesmo diretório como `global-model-seed-<seed>.pt`, com a mesma frequência, e carregado no início da próxima execução com a mesma configuração e seed, quando existir. O hash considera os hiperparâmetros de `hyperparameters/agent.yaml` e a configuração efetiva do ambiente. A opção `save-model` continua controlando o salvamento adicional do modelo final na pasta de resultados da execução.

### Busca de hiperparâmetros do agente DQN

Os arquivos em `hyperparameters/search/` definem quatro candidatos para cada hiperparâmetro do agente. Execute a busca isolada com:

```bash
make search-hyperparameters
```

Cada candidato altera um parâmetro, mantendo os demais nos valores de `hyperparameters/agent.yaml`. O valor-base aparece em cada lista e é avaliado uma única vez; a recompensa é a média de `reward_mean` em todas as rodadas de `aggregated_rewards.csv`, usando as seeds configuradas no `pyproject.toml`. Cada trial é executado pelo alvo `make run-complete`, incluindo sua configuração de recursos para Flower. A busca também executa uma validação da combinação dos melhores valores individuais. Os trials não carregam checkpoints anteriores; os resultados, `summary.csv` e `best_agent.yaml` ficam em `results/hyperparameter_search/<id-da-busca>/`. Resultados completos de buscas anteriores são reutilizados quando a configuração e o número de rodadas coincidem. Um trial interrompido é recuperado se já tiver produzido um resultado completo; diretórios incompletos criados por ele são removidos antes de uma nova tentativa. Use `make search-hyperparameters ROUNDS=N` para sobrescrever o número de rodadas durante a busca.

Para iniciar uma execução com a configuração selecionada, informe o arquivo gerado:

```bash
flwr run . --run-config "agent-config-path=results/hyperparameter_search/<id-da-busca>/best_agent.yaml"
```

## Rodando o projeto

Para rodar a simulação e visualizar os logs do treinamento, rode o comando:

```bash
flwr run .  --stream
```

Você pode sobrescrever hiperparâmetros definidos na seção `[tool.flwr.app.config]` do arquivo `pyproject.toml` com o comando:

```bash
flwr run . --run-config "num-server-rounds=5 learning-rate=0.05"  --stream
```

### Executando no cluster com Slurm

O script `submit_flower.sh` submete a simulação com `sbatch`. Ele usa o ambiente
virtual externo recomendado acima (`../.venv`); para usar outro ambiente, defina
`FLOWER_VENV` ao submeter. Crie o ambiente e instale as dependências uma única vez
antes da submissão, seguindo as instruções de instalação deste README.

```bash
sinfo
scontrol show partition
sbatch submit_flower.sh
squeue -u "$USER"
JOBID=123456  # substitua pelo ID retornado por sbatch
tail -f "slurm-flower-${JOBID}.out"
tail -f "slurm-flower-${JOBID}.err"
scancel "$JOBID"
```

O script não escolhe partição nem solicita GPU. Ele reserva seis CPUs e 16 GiB
por até quatro horas, limita o Ray a quatro CPUs e quatro SuperNodes e atribui
duas CPUs a cada cliente virtual, executando clientes em CPU. Quatro SuperNodes
correspondem às partições existentes no cache de dados deste checkout; ajuste
essa configuração se o experimento exigir outra quantidade de clientes. Os
recursos são valores iniciais conservadores, não uma garantia de disponibilidade
ou desempenho do cluster. As saídas continuam em `results/` e os logs do Slurm
ficam no diretório de onde `sbatch` foi executado. O script impede execuções
simultâneas usando o mesmo checkout para proteger os arquivos temporários de
métricas. O estado do SuperLink local fica isolado por job em `results/`, e a
instalação automática de dependências do Flower é desativada: por isso o ambiente
virtual precisa conter as dependências do projeto antes da submissão. O Slurm
deve encerrar os processos do job ao final; verifique a política local para
processos auxiliares em background.