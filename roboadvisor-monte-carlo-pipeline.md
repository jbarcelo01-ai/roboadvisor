# Robo-advisor Monte Carlo · Especificación para Antigravity

El producto es un experimento reproducible con dos entradas de comando. El primero genera un archivo LAS sintético y autodescriptivo. El segundo abre ese archivo, ajusta una política de asignación y mide su desempeño en ruedas posteriores. La sección 7 define los entregables y los criterios de aceptación.

Este resumen es la fuente de referencia para construir el modelo. Las secciones 1 a 6 conservan la fundamentación y las funciones matemáticas originales. Antigravity puede reutilizarlas o proponer mejoras justificadas mediante pruebas. Los parámetros y resultados citados describen estudios de referencia. Para reproducir este proyecto se utilizan la configuración y las convenciones de la sección 7. Las instrucciones de trabajo están en [AGENTS.md](AGENTS.md).

## 1. Núcleo Matemático de Optimización y Simulación de Monte Carlo

El motor operativo base del robo-advisor parte del marco computacional de Popov e Imankulov (2026), diseñado para explorar el espacio factible mediante simulación estocástica y refinar la asignación con programación cuadrática secuencial (SLSQP). A este núcleo se le acoplan las métricas de riesgo de cola, los costos de fricción y los términos de regularización propuestos en los modelos de asesoría robótica avanzada para evitar la concentración extrema y el sobreajuste.

### 1.1 Estimación de Retornos, Covarianza y Concentración

A partir de una serie histórica de precios ajustados de cierre $P_{i,t}$ para $N$ activos (en el estudio base, 15 acciones estadounidenses con 751 observaciones diarias), los retornos simples diarios y sus momentos anualizados (asumiendo 252 días de negociación por año) se definen mediante las siguientes expresiones:

$$R_{i,t} = \frac{P_{i,t} - P_{i,t-1}}{P_{i,t-1}}$$

$$\mu_i = \frac{252}{T} \sum_{t=1}^{T} R_{i,t}, \qquad \Sigma_{ij} = \frac{252}{T - 1} \sum_{t=1}^{T} (R_{i,t} - \bar{R}_i)(R_{j,t} - \bar{R}_j)$$

Para cualquier vector de pesos $w = (w_1, \dots, w_N)^T$, el retorno esperado anualizado $R_p$, la volatilidad anualizada $\sigma_p$ y el índice de concentración de Herfindahl-Hirschman ($\text{HHI}$) quedan determinados por:

$$R_p = \sum_{i=1}^{N} w_i \mu_i = w^T \mu, \qquad \sigma_p = \sqrt{w^T \Sigma w}, \qquad \text{HHI} = \sum_{i=1}^{N} w_i^2$$

En el esquema de referencia de 15 activos, una cartera equitativa ($1/N$) alcanza un $\text{HHI} \approx 0.0667$, mientras que imponer la frontera $\text{HHI} \le 0.1$ garantiza diversificación efectiva incluso tras la optimización numérica.

### 1.2 Criterios de Optimización, Utilidad y Regularización

El proceso de optimización opera en dos etapas: primero se generan carteras candidatas aleatorias (10,000 solicitadas en el experimento base, resultando 1,318 factibles tras filtrar restricciones) y luego se refinan los mejores candidatos mediante SLSQP en un tiempo de cómputo de $0.357$ segundos, elevando el ratio de Sharpe de $1.5072$ (cartera equitativa base) a $1.9192$. El criterio principal maximiza el ratio de Sharpe ($SR$) con tasa libre de riesgo anual $r_f$ (fijada en $0.02$):

$$\max_{w} \; SR(w) = \frac{R_p - r_f}{\sigma_p}$$

Sujeto a inversión total, ausencia de ventas en corto, límite máximo por activo y cota de concentración:

$$\sum_{i=1}^{N} w_i = 1, \qquad 0 \le w_i \le 0.20, \qquad \text{HHI}(w) \le 0.10$$

Para adaptar la cartera al perfil específico del inversor, Popov e Imankulov (2026) emplean una función de utilidad cuadrática parametrizada por el coeficiente de aversión al riesgo $\lambda$ (evaluado en el rango $\lambda \in [1, 10]$):

$$U(w) = R_p - \frac{\lambda}{2}\sigma_p^2$$

Al incrementar $\lambda$ de $1.0$ a $10.0$, la optimización desplaza la asignación hacia menor volatilidad (de $0.2177$ a $0.1630$) y menor retorno esperado (de $0.3854$ a $0.3313$), elevando el Sharpe de $1.6784$ a $1.9099$. Como extensión directa para portafolios de mayor dimensión o con datos ruidosos, el marco de *Investment Advisory Robotics 2.0* (Jiang et al., 2025) introduce penalizaciones $L_2$ y $L_1$ sobre la varianza y el retorno, además de una cota explícita de Valor en Riesgo ($\text{VaR}$) incorporada mediante multiplicadores de Lagrange:

$$\sigma_{\text{reg}}^2 = w^T \Sigma w + \lambda_1 \|w\|_2, \qquad \mu_{\text{reg}} = w^T \mu + \lambda_2 \|w\|_1$$

$$\mathcal{L}(w, \lambda_{\text{eq}}, \mu_{\text{ns}}, \nu, \rho) = \alpha \sigma_{\text{reg}}^2 - \beta \mu_{\text{reg}} + \lambda_{\text{eq}}\left(1 - \sum_{i=1}^{N} w_i\right) + \mu_{\text{ns}}^T w + \nu(\text{VaR}(w) - \gamma) + \rho(\|w\|_2 - \delta)$$

Aquí, $\alpha + \beta = 1$ ponderan la aversión relativa entre riesgo y retorno, $\gamma$ fija el límite máximo tolerable de $\text{VaR}$ y $\delta$ acota la norma euclidiana de los pesos.

### 1.3 Evaluación Terminal de Riesgo de Cola y Costos de Fricción

Una vez obtenidos los pesos óptimos, el módulo de simulación proyecta la distribución de valores terminales (en el caso base sobre un capital inicial de \$1,000, alcanzando una media de \$1,373.23, mediana de \$1,356.65 y probabilidad de pérdida del $2.10\%$). Para cuantificar el riesgo extremo en escenarios adversos, el marco combinado emplea el $\text{VaR}$ y el Valor en Riesgo Condicional ($\text{CVaR}$), expresado según Shaikh y Ramadass (2024) para un nivel de confianza $c$ y densidad de retornos $p(x)$ como:

$$\text{CVaR}_c = \frac{1}{1 - c} \int_{-1}^{\text{VaR}_c} x \, p(x) \, dx$$

Esta formulación complementa al $\text{VaR}$ ($0.0549$ en el caso base) y al *maximum drawdown* (promedio de $-0.0915$ y peor caída de $-0.2760$) al capturar la pérdida esperada condicionada a superar el umbral de cola. Adicionalmente, para evaluar el impacto de los rebalanceos en simulación, el marco IPO-DRL define la tasa de rotación diaria (*turnover*) y el costo de transacción acumulado con una tasa proporcional $c$ (calibrada en 5 puntos básicos por operación) en función de las asignaciones monetarias $v_{ij}$ y la riqueza $W_i$:

$$\text{Turnover} = \frac{1}{N - 1} \sum_{i=0}^{N-2} \sum_{j=1}^{n} \frac{|v_{i+1,j} - v_{ij}^+|}{W_{i+1}} \times 100\%, \qquad \text{Costo} = \frac{c}{W_0} \sum_{i=0}^{N-2} \sum_{j=1}^{n} |v_{i+1,j} - v_{ij}^+| \times 100\%$$

---

## 2. Modelado Estocástico de Retornos y Remuestreo Heterocedástico

Un supuesto crítico en la simulación de Monte Carlo estándar es la normalidad de los retornos. Sin embargo, el estudio empírico sobre BNP Paribas (2017) con 4,457 observaciones diarias demuestra mediante la prueba de Jarque-Bera que los retornos financieros presentan asimetría, curtosis excesiva y agrupamiento de volatilidad (*volatility clustering*), lo que invalida la proyección bajo distribución normal pura. Para dotar al robo-advisor de un generador de escenarios robusto, se extraen tres mecanismos complementarios.

### 2.1 Proceso de Wiener y Modelo Heterocedástico GARCH(1,1)

Partiendo de los retornos logarítmicos diarios $\mu_t = \ln(P_t / P_{t-1})$, la simulación de Monte Carlo homocedástica proyecta los precios futuros mediante un proceso de Wiener con deriva constante $U$ y error estándar $SE$:

$$P_t = P_{t-1} \exp(U + SE \cdot \varepsilon_t), \qquad \varepsilon_t \sim N(0, 1)$$

Cuando la varianza cambia en el tiempo, el proceso generador de datos se expresa como $\beta_0 + \mu_t = \ln(P_t / P_{t-1})$ con $\mu_t = \sigma_t \varepsilon_t$, donde la varianza condicional $\sigma_t^2$ sigue un modelo $\text{GARCH}(1,1)$:

$$\sigma_t^2 = a_0 + a_1 \mu_{t-1}^2 + a_2 \sigma_{t-1}^2$$

En la calibración empírica de ese estudio, los parámetros estimados mediante cuasi-máxima verosimilitud mostraron alta persistencia de volatilidad ($a_1 = 0.091206$ y $a_2 = 0.900552$, sumando cerca de $0.9918$). No obstante, incluso tras estandarizar los residuos con $\text{GARCH}(1,1)$, la prueba de Jarque-Bera siguió rechazando la normalidad de las innovaciones.

### 2.2 Blocked Bootstrap Heterocedástico y Resampling de Michaud

Para eliminar por completo el sesgo paramétrico de normalidad, el análisis comparativo sobre BNP Paribas (2017) concluye que el método más fiable es el **Blocked Bootstrap con términos de error heterocedásticos**. En lugar de muestrear sobre toda la serie histórica (que mezcla regímenes de crisis extremas de hace más de una década), se restringe la ventana de remuestreo al período reciente estadísticamente relevante (el último cuarto de la muestra, equivalente a los últimos 4 años, donde la volatilidad local es aproximadamente estacionaria) y se extraen retornos históricos con reemplazo para construir trayectorias futuras.

Al llevar esta lógica a un portafolio multi-activo en el robo-advisor, se integra el **Monte Carlo Resampling** de Michaud (1998), documentado en la revisión sobre IA y explicabilidad en gestión de portafolios: en lugar de optimizar una única vez sobre $\hat{\mu}$ y $\hat{\Sigma}$ puntuales (lo que amplifica errores de estimación), se generan $B$ muestras *bootstrap* de retornos históricos, se resuelve el problema de optimización en cada muestra y se promedian los vectores de pesos resultantes $w^{(b)}$ para obtener una asignación estabilizada frente a la incertidumbre paramétrica.

---

## 3. Perfilado Dinámico del Inversor, Sesgos Conductuales e Inferencia Inversa

El tercer pilar matemático resuelve cómo determinar y actualizar el parámetro de aversión al riesgo $\gamma_n$ (o su inverso, la tolerancia al riesgo $r_t$) sin depender de cuestionarios estáticos que sufren de ambigüedad y ruido.

### 3.1 Dinámica de Aversión al Riesgo, Sesgos y Cambio de Régimen

El modelo de robo-advising dinámico de Capponi, Olafsson y Zariphopoulou (2019) representa la macroeconomía como una cadena de Markov observable $Y_n \in \{1, 2\}$ (expansión y recesión) con matriz de transición $P$ (empíricamente calibrada en $P_{11}=0.95, P_{12}=0.05, P_{21}=0.10, P_{22}=0.90$), donde la tasa libre de riesgo $r(y)$, la media $\mu(y)$ y la volatilidad $\sigma(y)$ dependen del régimen (por ejemplo, $r=(0.015, 0)$, $\mu=(0.081, 0.137)$, $\sigma=(0.155, 0.173)$).

Cuando el cliente interactúa con el sistema cada $\varphi$ períodos (en instantes $\tau_n$), la aversión al riesgo que comunica ($\xi_n$) está contaminada por un factor de sesgo conductual $\gamma_{\tau_n}^Z$ que captura la aversión a las pérdidas y la persecución de tendencias recientes con sensibilidad $\beta \ge 0$:

$$\xi_n = \gamma_{\tau_n}^C \gamma_{\tau_n}^Z = \gamma_{\tau_n}^C \exp\left( -\frac{\beta}{\varphi} \sum_{k=\tau_n-\varphi}^{\tau_n-1} (Z_{k+1} - \mu_{k+1}) \right)$$

Debido a la convexidad de la función exponencial, una caída del mercado infla la aversión percibida más de lo que la reduce una subida de igual magnitud. Entre interacciones, el robo-advisor actualiza su propio modelo de la aversión al riesgo del cliente ajustando por el paso del tiempo ($\eta_n$) y el cambio de régimen económico ($\gamma_n^Y$):

$$\gamma_n = e^{\eta_n - \eta_{\tau_n}} \frac{\gamma_n^Y}{\gamma_{\tau_n}^Y} \xi_n$$

Para determinar la frecuencia óptima de consulta $\varphi$ que equilibra la pérdida de personalización por no preguntar ($p_\epsilon \sigma_\epsilon$) frente al ruido conductual introducido al preguntar ($\beta \sigma_0$), el modelo establece la condición analítica:

$$\frac{p_\epsilon \sigma_\epsilon}{\beta \sigma_0} < 1 \implies \left.\frac{\partial \tilde{\mathcal{R}}(\varphi, \beta)}{\partial \varphi}\right|_{\varphi=1} < 0$$

Cuando se cumple esta desigualdad, interactuar en cada período es subóptimo y conviene espaciar las consultas al cliente. Asimismo, bajo un criterio de media-varianza adaptativo resuelto por inducción hacia atrás, la asignación óptima $\tilde{\pi}_n^*(d)$ se descompone en un término miope de Markowitz ajustado por los momentos futuros $a_n(d) = E_{n,d}[1+r_{n,T}^{\pi^*}]$ y $b_n(d) = E_{n,d}[(1+r_{n,T}^{\pi^*})^2]$, más una demanda de cobertura intertemporal. El análisis demuestra además que el ratio de Sharpe de la cartera es cóncavo respecto al ajuste de exposición $\delta$ durante recesiones, por lo que ceder ante el pánico del cliente ($\delta < 0$) destruye más valor ajustado por riesgo que mantener o incrementar ligeramente la exposición ($\delta \ge 0$).

### 3.2 Inferencia Inversa de Tolerancia al Riesgo (IPO)

Como alternativa o complemento basado en datos reales cuando se dispone del historial de tenencias observadas del cliente o de un portafolio de referencia $y_t$, el agente de Optimización Inversa de Portafolios (IPO) del marco IPO-DRL infiere simultáneamente los retornos esperados $c_t$ y la tolerancia al riesgo $r_t$ sin cuestionarios. Dado el problema directo de Markowitz:

$$\min_{x \in \mathbb{R}^n} \; \frac{1}{2} x^T Q x - r c^T x \quad \text{s.a.} \quad Ax \ge b$$

Estimar el producto no convexo $r c^T$ de forma conjunta es intratable, por lo que el agente alterna iterativamente dos Programas Cónicos de Segundo Orden Enteros Mixtos (MISOCP) derivados de las condiciones KKT linealizadas mediante variables binarias $z \in \{0,1\}^m$ y cota $M$:

**Fase 1 (IPO-Return, fijando $r_t$):**

$$\min_{c, x, u, z} \; \frac{1}{2} \|c - c_t\|_2^2 + \eta_t \|y_t - x\|_2^2$$

**Fase 2 (IPO-Risk, fijando $c_t$):**

$$\min_{r, x, u, z} \; \frac{1}{2} \|r - r_t\|_2^2 + \eta_t \|y_t - x\|_2^2$$

Ambos subproblemas comparten las restricciones de holgura complementaria y estacionariedad:

$$Ax \ge b, \qquad u \le Mz, \qquad Ax - b \le M(1 - z), \qquad Q_t x - r c - A^T u = 0, \qquad u \in \mathbb{R}_+^m$$

El retorno esperado del portafolio inferido $z_t = c_t^T y_t$ (ensamblado en horizontes trimestrales y anuales) sirve posteriormente como objetivo de retorno compuesto para el motor de rebalanceo.

---

## 4. Asignación Robusta, Rebalanceo Multi-Período y Explicabilidad (XAI)

Para evitar la "maldición de Markowitz" (inestabilidad numérica al invertir matrices de covarianza mal condicionadas cuando el número de activos $N$ crece frente a las observaciones $T$), el sistema incorpora asignación jerárquica y explicabilidad *post-hoc*, junto con una opción avanzada de rebalanceo por aprendizaje por refuerzo profundo.

### 4.1 Hierarchical Risk Parity (HRP) y Limpieza de Covarianzas

La revisión sobre IA en gestión de portafolios destaca el enfoque de **Hierarchical Risk Parity (HRP)** de López de Prado (2016) porque prescinde de la inversión de la matriz de covarianza y de estimaciones puntuales de retorno esperado. Su formulación matemática transforma la matriz de correlaciones $\rho_{ij}$ en una matriz de distancias ultramétricas:

$$d_{i,j} = \sqrt{2(1 - \rho_{i,j})}$$

Sobre $d_{i,j}$ se ejecuta un agrupamiento jerárquico (*single-linkage clustering* / Árbol de Expansión Mínima, MST), seguido de una cuasi-diagonalización de la matriz de covarianza y una bisección recursiva que asigna pesos en proporción inversa a la varianza de cada sub-clúster. Adicionalmente, cuando $T$ es pequeño respecto a $N$, la Teoría de Matrices Aleatorias (RMT) o la descomposición PCA ($E'\Sigma E \equiv \Lambda$) permiten filtrar el ruido de la matriz de covarianza antes de optimizar.

### 4.2 Rebalanceo Multi-Período con DDPG Adaptado (Opcional / Avanzado)

Para carteras de rebalanceo diario ($N=252$ pasos) sin estimación paramétrica previa, el módulo DRL del marco IPO-DRL formula el problema multi-período minimizando la varianza de la riqueza terminal $W_N$ sujeto a alcanzar el retorno objetivo $z$:

$$\min_{v_0, \dots, v_{N-1}} \; \text{Var}[W_N] \quad \text{s.a.} \quad E[W_N] = 1 + z$$

Mediante un multiplicador de Lagrange $2\omega$, el problema se transforma en una minimización sin restricciones compatible con programación dinámica y Deep Deterministic Policy Gradient (DDPG):

$$\min_{v_0, \dots, v_{N-1}} \; E[(W_N - \omega)^2] - (\omega - 1 - z)^2$$

El multiplicador $\omega$ se actualiza por aproximación estocástica en una escala temporal más lenta:

$$\omega_{k+1} = \omega_k + \alpha_k (W_N - 1 - z)$$

Para garantizar restricciones de no ventas en corto y no apalancamiento ($\sum_j v_{ij} = W_i$, $v_{ij} \ge 0$), la red actor emplea una capa de salida *softmax* y recibe como estado $W_i - \omega_k$. El entrenamiento se estabiliza mediante *prioritized experience replay* (dando mayor peso a las transiciones terminales) y *universal training* (muestreando subconjuntos aleatorios de activos en cada episodio para evitar el sobreajuste).

### 4.3 Explicabilidad (XAI) con Valores de Shapley

Para cumplir con estándares de transparencia y gobernanza financiera (como el AI Act europeo, MiFID II y las directrices de ESMA), la revisión sobre IA en portafolios propone auditar las asignaciones y los diferenciales de riesgo mediante **SHAP (SHapley Additive exPlanations)**. La técnica cuantifica de forma agnóstica al modelo la contribución marginal de cada variable (volatilidad, correlación, métricas macro o características estadísticas de matrices sintéticas) tanto a nivel local (explicando una decisión puntual de cartera al cliente) como global (identificando qué factores dominan el comportamiento del modelo).

---

## 5. Gobernanza Agéntica y Compuertas de Control

Si se desea dotar al robo-advisor de una capa de agentes basados en LLMs (para interpretar noticias, resumir reportes de riesgo o asistir al usuario en lenguaje natural), la revisión de Hua et al. (2026) establece que los modelos de lenguaje no deben reemplazar a los optimizadores numéricos, sino orquestarse sobre un flujo de cinco etapas (minería de factores, descubrimiento de señales, construcción de portafolio, ejecución y gestión de riesgo).

La arquitectura recomendada combina un orquestador central (que controla el flujo entre herramientas cuantitativas y agentes mediante protocolos estructurados) con **contratos JSON tipados** en cada etapa y **compuertas duras deterministas (*hard gates*)**. Antes de aprobar cualquier orden de rebalanceo, la compuerta determinista verifica de forma matemática que se cumplan las cotas de peso máximo, $\text{HHI} \le 0.1$, límite de $\text{VaR}$ y restricciones de no apalancamiento, bloqueando y registrando cualquier salida que viole las reglas de seguridad.

---

## 6. Síntesis de Técnicas Utilizadas

La siguiente tabla resume las técnicas extraídas de los artículos, el rol específico que cumplen dentro de la arquitectura combinada y su nivel de complejidad para el desarrollo.

| Módulo del Robo-Advisor | Técnica Matemática / Algorítmica | Fuente Principal | Propósito en el Sistema Combinado | Complejidad de Implementación |
| :--- | :--- | :--- | :--- | :--- |
| **Generador de Escenarios** | Monte Carlo + Blocked Bootstrap Heterocedástico + GARCH(1,1) | Estudio BNP Paribas (2017); Popov & Imankulov (2026) | Simular trayectorias de precios y distribuciones terminales sin asumir normalidad | Baja – Media |
| **Estabilizador de Pesos** | Monte Carlo Resampling (Michaud) + Hierarchical Risk Parity (HRP) | Revisión IA y XAI en Portafolios | Evitar la inversión de matrices mal condicionadas y reducir sensibilidad a $\hat{\mu}$ | Baja – Media |
| **Optimizador Numérico** | SLSQP con restricciones no lineales ($\text{HHI} \le 0.1$, cotas, $L_1/L_2$, $\text{VaR}$) | Popov & Imankulov (2026); Jiang et al. (2025) | Refinar las carteras candidatas maximizando Sharpe o Utilidad cuadrática | Baja |
| **Perfilador de Riesgo** | Aversión dinámica con cambio de régimen (Markov 2 estados) y filtro de sesgo $\beta$ | Capponi et al. (2019) | Ajustar $\lambda_t$ según ciclo económico y evitar decisiones emocionales del cliente | Media |
| **Inferencia de Perfil (Opcional)** | Optimización Inversa (IPO-Risk / IPO-Return vía MISOCP) | Marco IPO-DRL | Inferir $r_t$ y $c_t$ desde carteras históricas sin depender de cuestionarios | Alta (requiere solver MISOCP) |
| **Rebalanceo Dinámico (Opcional)** | DDPG adaptado (*softmax*, $W_i - \omega_k$, *universal training*) | Marco IPO-DRL | Rebalanceo diario multi-período libre de modelo en universos amplios | Muy Alta (cómputo intensivo) |
| **Auditoría y Gobernanza** | SHAP (XAI) + Orquestador con contratos JSON y *Hard Gates* deterministas | Revisión IA y XAI; Hua et al. (2026) | Explicar pesos al usuario y bloquear órdenes fuera de los límites de riesgo | Media |

---

## 7. Implementación en dos pasos

### Paso 1 · Generar el conjunto sintético

Interfaz propuesta: `python -m roboadvisor generar --config configs/base.json --salida datos/mercado.las`. Publicar una configuración que permita ejecutar este comando sin editar archivos. Perfil de referencia: 15 activos, 1.261 cierres (1.260 retornos), precio inicial 100 UM y semilla 42.

Generar una trayectoria multivariada con un factor común y shocks específicos por activo. Simular expansión y recesión con la matriz de la sección 3.1. Usar cargas distintas por activo y una deriva por régimen expresada por rueda. Para simular heterocedasticidad, aplicar la recurrencia de la sección 2.1 al factor con innovaciones de varianza unitaria. Exigir varianza inicial positiva, intercepto positivo, coeficientes no negativos y suma inferior a uno. Combinar factor y shocks específicos en el log-retorno y acumularlo exponencialmente para obtener precios. Fijar en la configuración todas las distribuciones, unidades, parámetros e inicializaciones. Conservar los estados latentes fuera de las curvas de precios.

Escribir el archivo según [el contrato LAS](contrato-las.md), verificarlo por relectura y emitir su manifiesto. La etapa se acepta cuando el encabezado explica por sí solo qué contiene y para qué se usa, el índice cubre todas las ruedas y se superan las pruebas del generador.

### Paso 2 · Leer el LAS, entrenar y validar el núcleo

Interfaz propuesta: `python -m roboadvisor entrenar-validar --entrada datos/mercado.las --config configs/base.json --salida corridas/base`. Aceptar una ruta externa al LAS. Detener la ejecución ante un contrato incompatible o una muestra insuficiente e indicar la cantidad de ruedas requerida.

**Qué se entrena.** En la primera versión el modelo ajusta medias y covarianzas de retornos simples y estima los pesos de una cartera restringida. Es aprendizaje estadístico sin etiquetas de pesos óptimos. Guardar el orden de activos, estimadores, última rueda usada, objetivo, restricciones y pesos. El núcleo debe poder cargar ese estado y reproducir la asignación.

**Protocolo temporal de referencia.** Numerar los retornos de 1 a 1.260. Usar 1–756 para el primer ajuste. Validar en 757–882 y 883–1.008 con ventana expansiva, ajustando cada vez solo con ruedas anteriores al bloque. Comparar Sharpe y utilidad cuadrática (λ en {1, 5, 10}) como objetivos de ajuste. Elegir la configuración por mayor Sharpe neto en la serie concatenada de validación, con desempate por menor rotación y luego por orden de configuración. Descartar candidatos con métrica indefinida y fallar explícitamente si ninguno es evaluable. Reajustar con 1–1.008, congelar la selección y evaluar una vez en 1.009–1.260. Para otras longitudes, exigir cortes crecientes configurados y documentar sus límites.

**Asignación.** Anualizar momentos con 252 ruedas y usar tasa libre anual 0,02. Generar 10.000 candidatos con semilla registrada, incluir 1/N como punto inicial y refinar los mejores factibles con SLSQP. Verificar el resultado de forma independiente: suma unitaria, pesos entre 0 y 0,20 y HHI ≤ 0,10 con tolerancia numérica 1e−8. Comprobar factibilidad del universo antes de simular. Registrar y marcar como fallida una solución inviable. Una restricción de VaR opcional debe declarar horizonte, confianza y umbral en la configuración.

**Evaluación comparable.** Iniciar cada estrategia con 1.000 UM y la misma regla de inversión inicial. En cada bloque invertir al último cierre disponible antes del primer retorno evaluado y mantener las posiciones hasta el siguiente rebalanceo. Aplicar 5 pb sobre el importe absoluto negociado al abrir y al rebalancear, usando pesos previos derivados de las posiciones después de la evolución de precios. Mantener continuidad de riqueza entre bloques de validación y reiniciar en la prueba final para todas las estrategias. Comparar con 1/N bajo el mismo calendario y costos. Reportar retorno acumulado neto, volatilidad anualizada, Sharpe neto, drawdown máximo, rotación y costos. Reportar VaR y CVaR históricos diarios al 95 % sobre pérdidas: ordenar las pérdidas de mayor a menor, tomar las primeras ceil(0,05 × n), usar la última como VaR y su media como CVaR. Declarar la convención y tamaño de muestra.

**Simulación prospectiva.** Con el ajuste final, remuestrear bloques contiguos de cinco ruedas del tramo de ajuste, tomando juntas todas las columnas. Generar 1.000 trayectorias a 252 ruedas, con semilla registrada. Reportar percentiles 5, 50 y 95 de riqueza terminal y probabilidad de terminar por debajo del capital inicial. Presentar por separado esta proyección y las métricas realizadas en el bloque reservado.

**Cobertura posterior.** Conservar HRP y Michaud como comparadores adicionales, el perfil dinámico como extensión de la utilidad y GARCH calibrado como alternativa al remuestreo. IPO requiere tenencias observadas. DDPG y SHAP requieren objetivos y evaluaciones propios. Activar cada extensión por configuración y conservar las mismas pruebas temporales y de restricciones. En una cartera long-only totalmente invertida, la norma L1 de los pesos vale uno: si se busca penalizar rotación, aplicar L1 al cambio respecto a los pesos previos.

**Entrega verificable.** Guardar estado del modelo, pesos por corte, métricas por estrategia, informe de prueba final y manifiesto de corrida. La aceptación de ambos pasos depende del [harness de pruebas](harness.md). El informe identifica el origen sintético de los datos y limita las conclusiones a ese experimento.

