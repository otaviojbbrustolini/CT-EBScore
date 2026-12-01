# CT-EBScore

**Avaliação exploratória de evidências bibliográficas para genes Cancer-Testis (CT) com Empirical Bayes**

> **Estado da pesquisa — 1º de dezembro de 2026.** Esta é uma investigação metodológica em andamento, aberta a revisão crítica e sugestões. Os escores apresentados **não** são probabilidades biologicamente calibradas de um gene ser CT e **não** constituem uma classificação definitiva.

## 1. Objetivo e dados

O projeto busca priorizar genes candidatos à classificação *Cancer-Testis* a partir de registros bibliográficos previamente classificados em três categorias mutuamente exclusivas:

- `yes`: evidência favorável à classificação CT;
- `no`: evidência contrária à classificação CT;
- `unknown`: informação inconclusiva, **não equivalente a evidência negativa**.

A análise atual compreende **19.324 genes**, com `total = yes + no + unknown`. Não foram identificados genes duplicados, valores ausentes ou inconsistências nessas contagens. Existem **16.428 genes com `yes = 0`** e **1.186 com `yes + no = 0`**. Esses últimos não apresentam classificação conclusiva e não devem ser interpretados como genes biologicamente não CT.

Dois conceitos devem ser distinguidos: a **proporção de classificações favoráveis entre as conclusivas** (`yes / (yes + no)`) e a **probabilidade biológica de pertencimento à classe CT**. Os dados disponíveis permitem estudar a primeira grandeza sob hipóteses estatísticas, mas não calibrar diretamente a segunda sem referências externas confiáveis.

## 2. Modelo original: Dirichlet–Multinomial Empirical Bayes

Para cada gene \(g\), definimos \(Y_g\), \(N_g\) e \(U_g\) como contagens `yes`, `no` e `unknown`, respectivamente, e \(T_g=Y_g+N_g+U_g\). O modelo hierárquico é:

$$
(Y_g,N_g,U_g)\mid\boldsymbol\theta_g \sim
\operatorname{Multinomial}(T_g,\boldsymbol\theta_g),
\qquad
\boldsymbol\theta_g \sim
\operatorname{Dirichlet}(\alpha_Y,\alpha_N,\alpha_U).
$$

Os hiperparâmetros são estimados por *Empirical Bayes*, maximizando a verossimilhança marginal Dirichlet–Multinomial. Para os 19.324 genes, obtivemos:

| Hiperparâmetro | Estimativa |
|---|---:|
| \(\alpha_Y\) | 0,05149505 |
| \(\alpha_N\) | 1,538935 |
| \(\alpha_U\) | 18,15600 |
| Soma dos três parâmetros | 19,74643 |

A distribuição posterior de \(\boldsymbol\theta_g\) é Dirichlet com as contagens adicionadas aos hiperparâmetros. Para a fração latente de classificações positivas **entre as conclusivas**,

$$
Q_g=\frac{\theta_{Y,g}}{\theta_{Y,g}+\theta_{N,g}},
$$

obtém-se a marginal posterior:

$$
Q_g\mid Y_g,N_g \sim
\operatorname{Beta}(Y_g+\alpha_Y,\;N_g+\alpha_N).
$$

O escore principal é a média posterior:

$$
\boxed{\operatorname{ct\_score\_eb}_g=
\frac{Y_g+\alpha_Y}{Y_g+N_g+\alpha_Y+\alpha_N}}
$$

Também são calculáveis a probabilidade posterior \(P(Q_g>0{,}8\mid Y_g,N_g)\) e intervalos de credibilidade para \(Q_g\). O componente `unknown` participa da estimação conjunta do prior Dirichlet, mas **não entra como `no`** no denominador do escore condicional. O prior condicional do escore tem média \(\mu_0\approx0{,}032378\) e concentração \(\kappa_0=\alpha_Y+\alpha_N\approx1{,}59043\).

**Interpretação:** o escore quantifica a proporção esperada de evidências favoráveis entre classificações conclusivas, sob esse modelo e esse prior. Não é uma probabilidade de verdade biológica, e a hipótese de classificações independentes pode não ser realista quando artigos ou fontes estão correlacionados.

## 3. Diagnóstico preditivo: por que comparamos modelos alternativos?

A convergência numérica dos ajustes **não garante** adequação estatística. Realizamos verificações preditivas paramétricas condicionadas às coberturas observadas. A tabela resume médias das estatísticas simuladas; os dados observados foram mantidos fixos. As simulações do Dirichlet–Multinomial usam `total` observado, enquanto os modelos Beta–Binomiais usam \(C_g=Y_g+N_g\) observado: são **alvos condicionais distintos**, e a comparação da tabela é descritiva, não um teste formal de superioridade.

| Estatística | Observado | Dirichlet–Multinomial | Beta–Binomial com regressão | Mistura de 2 Beta–Binomiais |
|---|---:|---:|---:|---:|
| Genes com `yes = 0` | 16.428 | 16.595 | 16.640 | 16.687 |
| Genes com `yes ≥ 5` | 368 | 1.251 | 1.066 | 749 |
| Genes com `yes ≥ 10` | 181 | 838 | 688 | 457 |
| Genes com `yes ≥ 50` | 27 | 268 | 217 | 133 |
| Média de `yes` | 0,678 | 5,293 | 4,197 | 3,137 |
| Percentil 99 de `yes` | 9 | 73,79 | 57,11 | 30,69 |
| Máximo de `yes` | 1.062 | 10.732 | 9.409 | 9.994 |

Nos diagnósticos registrados, as sete estatísticas observadas ficaram fora dos intervalos preditivos de 95% em todos esses três ajustes. A mistura reduziu parte da superestimação, mas permaneceu inadequada, sobretudo na cauda positiva. Essas faixas são **intervalos de simulação sob parâmetros ajustados**, não intervalos que incorporam integralmente a incerteza de estimação dos hiperparâmetros.

### 3.1 Beta–Binomial com regressão

Ajustamos \(Y_g\mid C_g,q_g\sim\operatorname{Binomial}(C_g,q_g)\), com \(q_g\sim\operatorname{Beta}(\mu_g\phi,(1-\mu_g)\phi)\) e \(\operatorname{logit}(\mu_g)=\beta_0+\beta_1x_g\), onde \(x_g\) é `log1p(total)` padronizado.

Após corrigir um problema inicial de otimização com gradiente analítico e múltiplas inicializações, obtivemos **\(\beta_0=-4{,}069237\), \(\beta_1=0{,}104726\), \(\phi=4{,}238101\)** e convergência numérica satisfatória. A previsão permaneceu inadequada. O sinal positivo da regressão contrasta com a queda descritiva da proporção de `yes` por cobertura, sem que isso, isoladamente, demonstre uma contradição matemática: os estimadores atribuem pesos diferentes aos genes.

### 3.2 Mistura de duas Beta–Binomiais

Estimamos uma mistura para \(Y_g\mid C_g\), com dois componentes latentes:

| Componente | Peso | Alpha | Beta | Média Beta |
|---|---:|---:|---:|---:|
| 1 | 0,112903 | 0,139599 | 1,055906 | 0,116770 |
| 2 | 0,887097 | 0,310466 | 110,561742 | 0,002800 |

O ajuste convergiu (log-verossimilhança sem constantes comuns: **−47.518,96**), mas ainda previu cerca de **457** genes com `yes ≥ 10`, versus **181** observados. **Os componentes são regimes estatísticos de contagens, não classes biológicas CT e não CT.**

### 3.3 Modelo *hurdle*: ocorrência e intensidade

Separamos (i) \(P(Y_g>0\mid C_g)\), estimada por regressão logística, de (ii) \(P(Y_g=y\mid Y_g>0,C_g)\), estimada por Beta–Binomial truncada em zero. Os genes com \(C_g=0\) são zeros determinados pela ausência de classificações conclusivas.

Na ocorrência, o logit estimado foi:

$$
\operatorname{logit}\{P(Y_g>0\mid C_g)\}=-1{,}85454+0{,}77348x_g,
$$

com \(x_g\) igual a `log1p(C)` padronizado entre genes com \(C>0\). A ocorrência prevista por faixas de \(C\) mostrou concordância razoável com os valores observados. O total de zeros foi reproduzido exatamente no **conjunto de ajuste**, como esperado de uma regressão logística com intercepto; isso, por si só, **não constitui validação preditiva**.

Na intensidade positiva, o parâmetro \(\alpha\) da Beta–Binomial truncada atingiu o limite inferior investigado (\(10^{-7}\)). O perfil de verossimilhança indicou aproximação à distribuição-limite \(\alpha\to0^+\), com instabilidade numérica nas escalas extremamente pequenas. Utilizamos então essa forma-limite e modelamos \(\log b_g=\delta_0+\delta_1x_g\). O ajuste produziu **\(\delta_0=1{,}223875\), \(\delta_1=0{,}801936\)**, com log-verossimilhança da intensidade de **−5.375,692**, contra **−5.533,481** na intensidade constante.

Apesar da melhoria, o desajuste permanece:

| Contagem de `yes` | Observado | *Hurdle* com intensidade dependente de cobertura |
|---|---:|---:|
| 0 | 16.428 | 16.428 |
| 1–4 | 2.528 | 1.983 |
| ≥5 | 368 | 913 |

Na faixa \(101\le C\le500\), por exemplo, houve **79** genes com `yes ≥ 5` contra **aproximadamente 291** esperados. O modelo representa razoavelmente a **ocorrência** de algum `yes`, mas continua exagerando a **intensidade** das contagens positivas. Portanto, **não substituímos o score original por um escore baseado no hurdle**.

> **Nota metodológica:** os logaritmos de verossimilhança dos modelos aqui apresentados não devem ser comparados indiscriminadamente: modelos completos e condicionais usam espaços amostrais e conjuntos de observações distintos, e algumas implementações omitiram constantes da log-verossimilhança. Melhorias dentro de uma mesma família e mesma amostra podem ser informativas; a comparação definitiva exige critérios e alvos preditivos harmonizados.

## 4. Sensibilidade do ranking Dirichlet–Multinomial

Voltamos ao objetivo principal: **o ranking é estável quando modificamos o prior?** Reescrevemos os hiperparâmetros conclusivos como \(\alpha_Y=\mu\kappa\) e \(\alpha_N=(1-\mu)\kappa\). Em dez cenários (original + nove perturbações), mantivemos um parâmetro fixo e variamos o outro:

- **Concentração:** \(\kappa/10\), \(\kappa/2\), \(2\kappa\), \(5\kappa\) e \(10\kappa\), com \(\mu\) original.
- **Média:** \(\mu=0{,}01, 0{,}02, 0{,}05, 0{,}10\), com \(\kappa\) original.

Os cálculos reproduziram o escore previamente exportado com diferença máxima de **4,72 × 10⁻⁸**. Foram ranqueados os **18.138 genes com \(C>0\)**, resolvendo empates de maneira determinística por identificador do gene.

### 4.1 Concordância global e retenção dos melhores genes

| Cenário | Spearman vs. original | Top 25 retido | Top 100 retido | Top 200 retido |
|---|---:|---:|---:|---:|
| \(0{,}1\kappa\) | 0,9602 | 14/25 (56%) | 55/100 (55%) | 191/200 (95,5%) |
| \(0{,}5\kappa\) | 0,9950 | 23/25 (92%) | 96/100 (96%) | 199/200 (99,5%) |
| \(2\kappa\) | 0,9947 | 23/25 (92%) | 83/100 (83%) | 157/200 (78,5%) |
| \(5\kappa\) | 0,9737 | 20/25 (80%) | 82/100 (82%) | 155/200 (77,5%) |
| \(10\kappa\) | 0,9522 | 18/25 (72%) | 75/100 (75%) | 131/200 (65,5%) |
| \(\mu=0{,}01\) | 0,9815 | 25/25 (100%) | 99/100 (99%) | 197/200 (98,5%) |
| \(\mu=0{,}02\) | 0,9962 | 25/25 (100%) | 99/100 (99%) | 197/200 (98,5%) |
| \(\mu=0{,}05\) | 0,9965 | 25/25 (100%) | 99/100 (99%) | 200/200 (100%) |
| \(\mu=0{,}10\) | 0,9769 | 25/25 (100%) | 98/100 (98%) | 199/200 (99,5%) |

**Resultado central:** a correlação global de rankings permaneceu elevada (Spearman **0,952–0,997**), mas a composição dos Top K mostrou sensibilidade substancial à **concentração** do prior. Sob \(0{,}1\kappa\), apenas **55 dos 100** genes do Top 100 original permaneceram; sob \(10\kappa\), permaneceram **75**. Já a variação da **média** do prior, mantendo \(\kappa\) fixo, preservou **98–99** genes no Top 100 e todos os 25 primeiros. Assim, **correlação global elevada não assegura estabilidade da lista prioritária**.

### 4.2 Dependência da cobertura conclusiva

Aplicamos filtros mínimos de \(C=Y+N\), sem modificar a fórmula do score, e recalculamos o Top 100 elegível:

| Mínimo de \(C\) | Genes elegíveis | Mediana de \(C\) no Top 100 |
|---|---:|---:|
| 1 | 18.138 | 15,0 |
| 5 | 14.745 | 19,0 |
| 10 | 12.136 | 24,5 |
| 20 | 9.309 | 42,0 |
| 50 | 5.781 | 79,5 |
| 100 | 3.815 | 178,5 |

O Top 100 sem exigência adicional apresenta **mediana de apenas 15 classificações conclusivas**, o que reforça a importância de reportar a quantidade de evidências e testar filtros de cobertura. Os limiares são **cenários de sensibilidade**, não critérios biológicos validados.

### 4.3 Média posterior vs. probabilidade de ultrapassar 80%

Comparamos o ranking por `ct_score_eb` com o ranking por \(P(Q_g>0{,}8\mid Y_g,N_g)\), sob o mesmo prior Dirichlet–Multinomial:

- **Correlação de Spearman entre os rankings:** **0,7867731**.
- **Interseção dos respectivos Top 100:** **83 genes**.

A diferença é relevante: a média posterior prioriza a estimativa central da proporção positiva; a probabilidade de ultrapassar 80% considera de outra maneira a incerteza e a concentração da evidência. O limiar de 80% é **operacional**, não uma definição biológica de CT.

### 4.4 Exemplos para inspeção crítica

| Gene | `yes` | `no` | \(C\) | `ct_score_eb` | Posição original | Faixa de posições nos cenários |
|---|---:|---:|---:|---:|---:|---:|
| CTAG1A | 1.062 | 29 | 1.091 | 0,9720 | 1 | 1–7 |
| BAGE | 112 | 3 | 115 | 0,9611 | 2 | 2–8 |
| CTAG1B | 201 | 8 | 209 | 0,9547 | 3 | 2–18 |
| MAGEA1 | 313 | 27 | 340 | 0,9165 | 10 | 3–47 |
| PAGE5 | 10 | 0 | 10 | 0,8672 | 22 | 4–52 |
| CTCFL | 81 | 32 | 113 | 0,7073 | 58 | 19–134 |
| SPA17 | 62 | 25 | 87 | 0,7004 | 61 | 23–135 |
| BAGE4 | 2 | 0 | 2 | 0,5714 | 84 | 24–201 |

A tabela ilustra que contagens elevadas e consistentes podem coexistir com posições relativamente estáveis, enquanto genes com pouca evidência conclusiva podem mudar muito de posição. **CTCFL e SPA17, em particular, exigem avaliação biológica e bibliográfica independente**; um escore favorável não encerra debates sobre sua classificação.

## 5. Conclusões provisórias e limitações

1. O **Dirichlet–Multinomial Empirical Bayes** fornece um score transparente, reprodutível e matematicamente interpretável para a proporção positiva entre classificações conclusivas.
2. Seu **ajuste preditivo global é inadequado**: a distribuição de contagens positivas é mais heterogênea do que a representada pelo modelo; regressão Beta–Binomial, mistura de dois componentes e hurdle melhoraram aspectos específicos, mas **não resolveram o desajuste**.
3. A regressão de ocorrência do *hurdle* acompanha razoavelmente a chance de observar algum `yes` conforme a cobertura aumenta, mas a intensidade positiva continua muito superestimada. **Bom ajuste dos zeros no conjunto de treino não prova calibração fora da amostra.**
4. O ranking original é **globalmente correlacionado sob perturbações do prior**, porém sua **lista de genes prioritários é sensível à concentração do prior** e à cobertura mínima exigida.
5. A ordenação por média posterior e a ordenação por probabilidade posterior acima de 80% **não são intercambiáveis**.
6. Possíveis dependências entre artigos, viés de recuperação bibliográfica, erros de classificação automatizada e diferenças entre genes muito e pouco estudados podem afetar tanto os modelos quanto o ranking.
7. **Nenhum resultado estabelece sensibilidade, especificidade ou calibração biológica do score**; isso requer um conjunto de referência independente e critérios explícitos de validação.

**Decisão atual:** conservar `ct_score_eb` como **referência exploratória**, sem promover os modelos alternativos a novo score de produção nesta etapa.

## 6. Próximos passos e convite à colaboração

Estamos especialmente interessados em contribuições de estatísticos, bioinformatas e especialistas em antígenos Cancer-Testis sobre:

- **Priors e robustez:** escolha de hiperparâmetros, alternativas hierárquicas e critérios de priorização menos sensíveis à concentração e à baixa cobertura.
- **Adequação preditiva:** diagnósticos condicionais comparáveis, modelos de intensidade flexíveis, mistura/zero inflation/*hurdle*, verificação de identificabilidade e avaliação fora da amostra.
- **Dependência e qualidade das evidências:** duplicações, artigos correlacionados, desempenho da classificação `yes/no/unknown` e viés de seleção bibliográfica.
- **Validação biológica:** conjuntos positivos/negativos independentes, genes controversos, análise de desempenho de rankings e validação de limiares.
- **Interpretação:** distinguir **proporção de evidência positiva**, **incerteza posterior** e **probabilidade de pertencer biologicamente à classe CT**.

Sugestões de modelos, diagnósticos, críticas de premissas e propostas de conjuntos de validação são bem-vindas por meio de **GitHub Issues** ou **Pull Requests**. Ao propor uma alteração, recomendamos explicitar qual quantidade científica se deseja estimar, as hipóteses assumidas e os critérios de comparação com o modelo de referência.

---

*Relatório de andamento metodológico — 01/12/2026. Os números documentam os experimentos realizados até esta data; novas análises poderão modificar as conclusões provisórias.*
