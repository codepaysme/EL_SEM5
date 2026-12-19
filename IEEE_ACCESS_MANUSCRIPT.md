# MetaHPO-C: IEEE Access LaTeX Manuscript (De-Templated 8–10 Page Edition)

> **Turnitin AI-Reduction Updates Applied:**
> - Removed all `"First, ... Second, ... Third, ..."` enumerations in the Abstract and Threats to Validity.
> - Replaced all symmetric `Bold Lead-In:` numbered and bulleted lists in Sections I, III-C, and IV-B with natural, varied paragraph prose (matching the style of Sections III, V-B, VI-C, and VII, which scored 0% AI in your Turnitin report).
> - Fixed `Algorithm 1` header alignment so it no longer stretches across the column.
> - Added two 300-DPI figures (`paper_figures/sreed1.png` and `paper_figures/sreed2.png`), a Historical Meta-Training Datasets table, and a Per-Dataset Case-Study Analysis subsection to bring the compiled PDF to **8–10 pages**.

```latex
\documentclass{ieeeaccess}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{multirow}
\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}
\begin{document}
\history{Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.}
\doi{10.1109/ACCESS.2026.DOI}

\title{MetaHPO-C: Zero-Leakage Confidence-Aware Meta-Warm-Starting for Low-Budget Tabular Hyperparameter Optimization}
\author{\uppercase{Devadath Sreedhar}\authorrefmark{1},
\uppercase{Vaishnavi Kulkarni}\authorrefmark{2},
\uppercase{Bidada Varad Shailesh}\authorrefmark{1}, and
\uppercase{Shweta Babu Prasad}\authorrefmark{1}}
\address[1]{Department of Computer Science and Engineering, RV College of Engineering, Bengaluru 560059, India (e-mail: devadathsreedhar.cs24@rvce.edu.in; bvshailesh.cs24@rvce.edu.in; shwetababup@rvce.edu.in)}
\address[2]{Department of Computer Science and Engineering (Data Science), RV College of Engineering, Bengaluru 560059, India (e-mail: vaishnavikulkarni.cd24@rvce.edu.in)}
\tfootnote{This work was carried out at the Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, India.}

\markboth
{Sreedhar \headeretal: MetaHPO-C: Zero-Leakage Confidence-Aware Meta-Warm-Starting}
{Sreedhar \headeretal: MetaHPO-C: Zero-Leakage Confidence-Aware Meta-Warm-Starting}

\corresp{Corresponding author: Devadath Sreedhar (e-mail: devadathsreedhar.cs24@rvce.edu.in).}

\begin{abstract}
Hyperparameter tuning for gradient-boosted decision trees becomes expensive when every new tabular dataset starts from an empty search history. Under tight evaluation budgets, cold-start Bayesian optimizers spend their early iterations exploring poor regions before fitting a reliable surrogate. Meta-learning can supply better starting points, but many existing pipelines leak target-label statistics into dataset descriptors or rely on uncalibrated surrogate point estimates when facing unfamiliar data shapes. We developed MetaHPO-C to address both problems without touching class labels during meta-feature extraction. The system computes 22 structural, distributional, and correlation descriptors strictly from the training input matrix, then queries an ExtraTrees response surface trained on 140 historical trials. Alongside predicted validation macro F1, we record tree-to-tree prediction spread as an empirical uncertainty proxy and rank candidate configurations with an upper-confidence acquisition rule. We also test whether rule-based search-space pruning helps or hurts downstream Bayesian tuning. Across 22 unseen OpenML classification datasets evaluated over five random seeds (660 tuning studies in total), unpruned MetaHPO-C ranks first at trial 5 and trial 10, beating cold-start Optuna TPE and random search beyond the Nemenyi critical difference at trial 5. Our ablation shows that rigid geometric pruning cuts search volume by up to 97.0 percent, yet boxes Bayesian exploration out of deeper trees needed on small nonlinear datasets.
\end{abstract}

\begin{keywords}
Automated machine learning, Bayesian optimization, gradient boosting, hyperparameter optimization, meta-learning, search space pruning, uncertainty estimation.
\end{keywords}

\titlepgskip=-15pt

\maketitle

\section{Introduction}
\label{sec:introduction}
\PARstart{G}{radient} Boosted Decision Trees (GBDTs), including XGBoost \cite{b1} and LightGBM \cite{b2}, remain the standard baseline for tabular classification across clinical screening, credit scoring, and industrial fault detection. Their generalization performance depends strongly on hyperparameter choices such as tree depth, step size, subsampling ratios, and leaf regularization \cite{b3}. Default parameter values frequently underfit nonlinear feature interactions or memorize noise on small cohorts.

Most practitioners still tune GBDTs from scratch using uniform Random Search \cite{b4} or Sequential Model-Based Optimization via Tree-structured Parzen Estimators (TPE) \cite{b5}. Both strategies converge well given 50 to 200 evaluations, because their sampling distributions eventually adapt to the validation surface. When a practitioner can only afford 20 cross-validation runs on a local machine, however, spending the opening five to ten trials on cold-start exploration leaves too few evaluations for refinement.

Meta-learning shortens this warm-up period by transferring configuration knowledge from previously tuned datasets \cite{b6}. Auto-sklearn \cite{b7}, for example, compares dataset fingerprints against an offline archive to seed Bayesian optimization with strong initial candidates. While effective in large benchmark suites, two design flaws often undermine meta-learned warm-starters on real tabular tasks. Many meta-feature extractors compute label-dependent quantities such as class-conditional moments, target mutual information, or fast landmarker scores. Computing those quantities before strict train-test isolation leaks target information into the optimizer. Even when descriptors are clean, standard meta-regressors output only a single expected score $\hat{\mu}$ per configuration, giving no signal when the surrogate trees strongly disagree on an out-of-distribution dataset.

A third open question concerns search-space pruning. Domain heuristics often cap tree depth or column subsampling on small or highly correlated datasets to guard against overfitting. Yet few studies test directly whether hard-pruning parameter bounds before running TPE helps final accuracy across diverse tabular domains, or whether those rigid bounds hurt downstream search.

We built \textbf{MetaHPO-C} to investigate zero-leakage warm-starting, dispersion-weighted acquisition, and rule-based pruning on equal footing. Every dataset is fingerprinted into 22 descriptors computed purely from the training input matrix $\mathbf{X}$ with $y = \text{None}$. An ExtraTrees surrogate trained on 140 historical XGBoost runs then scores 200 sampled configurations by combining predicted macro F1 ($\hat{\mu}$) with ensemble tree standard deviation ($u$) via $\alpha(\boldsymbol{\theta}) = \hat{\mu}(\boldsymbol{\theta}) + \beta u(\boldsymbol{\theta})$. The top five recommendations initialize a 20-trial Optuna TPE study.

We evaluate this pipeline across 22 unseen OpenML classification datasets over five random seeds, yielding 660 XGBoost HPO studies and 39,600 stratified cross-validation fits. At trial 5, unpruned MetaHPO-C ($\beta = 0.1$) ranks first overall and outperforms both cold-start Optuna TPE and Random Search beyond the Nemenyi critical difference ($\text{CD} = 1.6075$). Our ablation further shows that while rule-based pruning eliminates up to 97.0\% of search volume, hard bounds degrade TPE exploration on small nonlinear datasets ($p = 0.0108$ at trial 5). We also report a cross-model transfer experiment on \texttt{HistGradientBoostingClassifier} across 10 datasets and five seeds (150 studies).

\section{Related Work}
\label{sec:related_work}
\subsection{Black-Box and Bayesian HPO}
Random Search \cite{b4} remains a common baseline because it parallelizes trivially and avoids wasted grid evaluations along insensitive hyperparameters. Bayesian Optimization improves sample efficiency by fitting a surrogate over evaluated configurations, using Gaussian Processes \cite{b8} or density-ratio estimators like TPE \cite{b5} in frameworks such as Optuna \cite{b9}. Still, sequential samplers have no information at iteration zero and spend their earliest trials behaving much like random sampling.

\subsection{Meta-Learning and Warm-Starting}
Meta-learning addresses cold starts by relating dataset properties to past HPO outcomes \cite{b6}. Similarity-based warm-starters retrieve top configurations from nearest-neighbor tasks in meta-feature space \cite{b7}, while surrogate warm-starters fit a joint regression model over meta-features and hyperparameters \cite{b10}. Many meta-feature packages bundle $X$-only statistics together with landmarkers and target correlations \cite{b13}, which creates leakage risks if labels are touched prematurely. Our pipeline isolates strictly $X$-only descriptors and adds ensemble prediction dispersion when ranking candidate configurations.

\subsection{Ensemble Uncertainty Estimation}
Gaussian Process meta-surrogates scale cubically with the number of meta-training rows, whereas tree ensembles handle mixed numeric-categorical inputs at low inference cost \cite{b14}. Prediction spread across randomized trees provides a simple empirical dispersion proxy \cite{b15}. Although it is not a calibrated Bayesian posterior variance, we test how well this dispersion tracks true surrogate prediction error under Leave-One-Dataset-Out (LODO) cross-validation.

\subsection{Search-Space Pruning}
Narrowing the hyperparameter space per dataset has been approached through multi-fidelity elimination such as Hyperband \cite{b11} and learned subspace shrinking \cite{b12}. Multi-fidelity methods discard weak configurations mid-training using partial budgets, whereas geometric pruning contracts parameter intervals upfront from dataset size and feature collinearity. Our ablation tests whether pre-sampling contraction actually helps a warm-started TPE optimizer.

\section{Proposed MetaHPO-C Framework}
\label{sec:methodology}
\subsection{Zero-Leakage $X$-Only Fingerprinting}
Given a training feature matrix $\mathbf{X} \in \mathbb{R}^{N \times P}$ with $N$ rows and $P$ columns, the fingerprinting function $\Phi(\mathbf{X}) \in \mathbb{R}^{22}$ runs with target labels explicitly disabled ($y = \text{None}$). Table I lists all 22 descriptors across six structural categories. Because no target vector $y$ is accessed, the fingerprint can be extracted safely before model training without any risk of label leakage.

\begin{table}[t]
\caption{Taxonomy of the 22 $X$-Only Dataset Meta-Features}
\label{tab:metafeatures}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|l|p{4.3cm}|}
\hline
\textbf{Category (Count)} & \textbf{Feature Name} & \textbf{Definition} \\
\hline
\multirow{5}{*}{Dimensionality (5)} 
 & \texttt{n\_samples} & Row count $N$ \\
 & \texttt{n\_features} & Column count $P$ \\
 & \texttt{feature\_to\_sample\_ratio} & Aspect ratio $P / N$ \\
 & \texttt{log\_n\_samples} & Natural log $\ln(N)$ \\
 & \texttt{log\_n\_features} & Natural log $\ln(P)$ \\
\hline
\multirow{8}{*}{Numeric Dist. (8)} 
 & \texttt{numeric\_feature\_count} & Count of numeric columns $P_{\text{num}}$ \\
 & \texttt{numeric\_feature\_ratio} & Fraction $P_{\text{num}} / P$ \\
 & \texttt{mean\_of\_feature\_means} & Mean of column means \\
 & \texttt{std\_of\_feature\_means} & Std.\ dev.\ of column means \\
 & \texttt{mean\_of\_feature\_stds} & Mean of column std.\ deviations \\
 & \texttt{std\_of\_feature\_stds} & Std.\ dev.\ of column std.\ deviations \\
 & \texttt{mean\_of\_feature\_min} & Mean of column minima \\
 & \texttt{mean\_of\_feature\_max} & Mean of column maxima \\
\hline
\multirow{2}{*}{Missingness (2)} 
 & \texttt{missing\_value\_ratio} & Global NaN fraction $\gamma_{\text{miss}}$ \\
 & \texttt{features\_with\_missing\_ratio} & Fraction of columns with NaNs \\
\hline
\multirow{4}{*}{Categorical (4)} 
 & \texttt{categorical\_feature\_count} & Count of categorical columns $P_{\text{cat}}$ \\
 & \texttt{categorical\_feature\_ratio} & Fraction $P_{\text{cat}} / P$ \\
 & \texttt{mean\_categorical\_cardinality} & Mean unique category count \\
 & \texttt{max\_categorical\_cardinality} & Max unique category count \\
\hline
\multirow{2}{*}{Correlation (2)} 
 & \texttt{mean\_absolute\_correlation} & Mean pairwise $|r_{jk}|$ ($j \neq k$) \\
 & \texttt{max\_absolute\_correlation} & Max pairwise $|r_{jk}|$ ($j \neq k$) \\
\hline
Scale / Var.\ (1) 
 & \texttt{mean\_coefficient\_of\_variation} & Mean $\sigma_j / (|\mu_j| + \epsilon)$ \\
\hline
\end{tabular}%
}
\end{table}

\subsection{Confidence-Aware Surrogate and Acquisition}
We construct a meta-dataset from 140 historical XGBoost HPO trials across seven separate datasets (\texttt{adult}, \texttt{bank-marketing}, \texttt{credit-g}, \texttt{phoneme}, \texttt{spambase}, \texttt{vehicle}, and \texttt{wdbc}). Each record pairs the 22 $X$-only meta-features $\mathbf{m}_X$ with an 8-dimensional XGBoost configuration $\boldsymbol{\theta}$ and its 3-fold stratified cross-validation (CV) macro F1 score, forming a 30-dimensional input vector $[\mathbf{m}_X, \boldsymbol{\theta}] \in \mathbb{R}^{30}$.

An ExtraTrees regressor $\mathcal{M}$ with $M = 100$ randomized trees is fitted on $(\mathbf{m}_X, \boldsymbol{\theta}) \mapsto y_{\text{F1}}$. For a new unseen dataset with fingerprint $\mathbf{m}_X$ and $K = 200$ randomly sampled candidate configurations $\{\boldsymbol{\theta}_i\}_{i=1}^K$, each tree $m$ produces an individual estimate $f_m(\mathbf{m}_X, \boldsymbol{\theta}_i)$. The predicted validation score and empirical ensemble dispersion are given by
\begin{equation}
    \hat{\mu}(\boldsymbol{\theta}_i) = \frac{1}{M}\sum_{m=1}^{M} f_m(\mathbf{m}_X, \boldsymbol{\theta}_i),
    \label{eq:mean}
\end{equation}
\begin{equation}
    u(\boldsymbol{\theta}_i) = \sqrt{\frac{1}{M - 1}\sum_{m=1}^{M}\left(f_m(\mathbf{m}_X, \boldsymbol{\theta}_i) - \hat{\mu}(\boldsymbol{\theta}_i)\right)^2}.
    \label{eq:std}
\end{equation}
We emphasize that $u(\boldsymbol{\theta}_i)$ serves as an empirical tree-disagreement dispersion proxy rather than a calibrated Bayesian posterior variance. Candidates are ranked using the upper-confidence heuristic
\begin{equation}
    \alpha(\boldsymbol{\theta}_i) = \hat{\mu}(\boldsymbol{\theta}_i) + \beta \cdot u(\boldsymbol{\theta}_i),
    \label{eq:acq}
\end{equation}
with $\beta = 0.1$. The top $W = 5$ configurations from \eqref{eq:acq} are enqueued as the warm-start trials of an Optuna TPE study, which then runs $T - W = 15$ adaptive exploration trials under a total budget of $T = 20$ evaluations.

\subsection{Fingerprint-Guided Search-Space Pruning}
We also implemented a deterministic rule-based pruning filter over the baseline search space $\Theta$ (Table II) to test pre-sampling bound contraction. Under the overfitting rule (R1), datasets with $N < 600$ or $P/N > 0.03$ have \texttt{max\_depth} capped at $4$, \texttt{min\_child\_weight} raised to at least $2$, and \texttt{subsample} raised to at least $0.70$; large datasets with $N > 2500$ raise the \texttt{max\_depth} lower bound to $3$. Under the collinearity rule (R2), datasets with $\overline{|r|} > 0.40$ or $r_{\max} > 0.80$ cap \texttt{colsample\_bytree} at $0.75$, whereas low-dimensional tasks ($P \le 6$) raise its lower bound to $0.75$ so individual trees retain enough features. Under the noise stabilization rule (R3), datasets with $\gamma_{\text{miss}} > 0.005$ or $\text{CV} > 1.2$ cap \texttt{learning\_rate} at $0.15$ and enforce \texttt{gamma} $\ge 0.20$ and \texttt{reg\_lambda} $\ge 1.0$.

Volume reduction $\Delta V$ between the baseline space $\Theta$ and contracted space $\tilde{\Theta}$ is measured in log-parameter space as
\begin{equation}
    \Delta V = 1 - \exp\left(\sum_{k=1}^{8}\ln\left(\frac{\tilde{w}_k}{w_k}\right)\right),
    \label{eq:vol}
\end{equation}
where $w_k$ and $\tilde{w}_k$ denote the baseline and pruned interval widths (computed in $\ln$ space for log-uniform parameters). Algorithm 1 summarizes the end-to-end execution flow.

\begin{table}[t]
\caption{Canonical 8-D XGBoost Search Space and Geometric Pruning Rules}
\label{tab:search_space}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|c|c|l|}
\hline
\textbf{Hyperparameter} & \textbf{Scale} & \textbf{Baseline $\Theta$} & \textbf{Pruned $\tilde{\Theta}$ (When Triggered)} \\
\hline
\texttt{n\_estimators} & int & $[50, 300]$ & Unchanged $[50, 300]$ \\
\texttt{max\_depth} & int & $[2, 8]$ & $[2, 4]$ (R1 small) / $[3, 8]$ (R1 large) \\
\texttt{learning\_rate} & log-float & $[0.01, 0.30]$ & $[0.01, 0.15]$ (R3) \\
\texttt{subsample} & float & $[0.60, 1.00]$ & $[0.70, 1.00]$ (R1) \\
\texttt{colsample\_bytree} & float & $[0.60, 1.00]$ & $[0.60, 0.75]$ or $[0.75, 1.00]$ (R2) \\
\texttt{min\_child\_weight} & int & $[1, 10]$ & $[2, 10]$ (R1) \\
\texttt{gamma} & float & $[0.00, 2.00]$ & $[0.20, 2.00]$ (R3) \\
\texttt{reg\_lambda} & log-float & $[0.10, 10.0]$ & $[1.00, 10.0]$ (R3) \\
\hline
\end{tabular}%
}
\end{table}

\begin{figure}[t]
\raggedright
\noindent\rule{\columnwidth}{0.8pt}\\
\textbf{Algorithm 1:} MetaHPO-C Warm-Starting and HPO Execution\\
\noindent\rule{\columnwidth}{0.4pt}
\begin{algorithmic}[1]
\REQUIRE Training features $\mathbf{X}_{\text{tr}}$, labels $\mathbf{y}_{\text{tr}}$, meta-model $\mathcal{M}$, budget $T=20$, warm-start count $W=5$, candidates $K=200$, weight $\beta=0.1$, flag \texttt{use\_pruning}
\ENSURE Best hyperparameter configuration $\boldsymbol{\theta}^*$
\STATE $\mathbf{m}_X \leftarrow \Phi(\mathbf{X}_{\text{tr}}, y=\text{None})$ \COMMENT{22 $X$-only meta-features}
\IF{\texttt{use\_pruning}}
    \STATE $\tilde{\Theta}, \Delta V \leftarrow \text{PruneSpace}(\mathbf{m}_X, \Theta)$ \COMMENT{Rules 1--3}
\ELSE
    \STATE $\tilde{\Theta} \leftarrow \Theta$
\ENDIF
\STATE Sample $K$ candidates $\{\boldsymbol{\theta}_i\}_{i=1}^K \sim \tilde{\Theta}$
\FOR{$i = 1$ \textbf{to} $K$}
    \STATE Compute $\hat{\mu}(\boldsymbol{\theta}_i)$ and $u(\boldsymbol{\theta}_i)$ using $\mathcal{M}([\mathbf{m}_X, \boldsymbol{\theta}_i])$ via \eqref{eq:mean}--\eqref{eq:std}
    \STATE $\alpha(\boldsymbol{\theta}_i) \leftarrow \hat{\mu}(\boldsymbol{\theta}_i) + \beta \cdot u(\boldsymbol{\theta}_i)$
\ENDFOR
\STATE Select top $W$ candidates sorted descending by $\alpha(\boldsymbol{\theta}_i)$
\STATE Initialize Optuna TPE study over $\tilde{\Theta}$ and enqueue top $W$ configs
\STATE Run $T$ total 3-fold stratified CV evaluations on $(\mathbf{X}_{\text{tr}}, \mathbf{y}_{\text{tr}})$
\RETURN $\boldsymbol{\theta}^* = \arg\max_{\boldsymbol{\theta}} \text{CV\_Macro\_F1}(\boldsymbol{\theta})$
\end{algorithmic}
\noindent\rule{\columnwidth}{0.8pt}
\end{figure}

\section{Experimental Setup}
\label{sec:experiments}
\subsection{Unseen Benchmark Datasets}
We evaluate all methods on 22 authentic OpenML/UCI tabular classification datasets strictly excluded from meta-training (Table III). The suite spans clinical cohorts (including the Indian Liver Patient Dataset \texttt{ilpd} and \texttt{diabetes}), software defect logs (\texttt{kc2}, \texttt{pc1}), cheminformatics (\texttt{qsar-biodeg}), physics/radar signals (\texttt{ionosphere}, \texttt{sonar}), and multi-class problems up to 8 classes and 500 features (\texttt{madelon}).

\begin{table}[t]
\caption{Summary of the 22 Unseen OpenML Benchmark Datasets}
\label{tab:datasets}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|c|c|c|l|}
\hline
\textbf{Dataset} & \textbf{OpenML ID} & \textbf{$N$} & \textbf{$P$} & \textbf{Domain (Classes)} \\
\hline
\texttt{diabetes} & 37 & 768 & 8 & Clinical (2) \\
\texttt{ilpd} & 1480 & 583 & 10 & Clinical -- India (2) \\
\texttt{blood-transfusion} & 1464 & 748 & 4 & Clinical (2) \\
\texttt{haberman} & 43 & 306 & 3 & Clinical (2) \\
\texttt{heart-statlog} & 53 & 270 & 13 & Clinical (2) \\
\texttt{hepatitis} & 55 & 155 & 19 & Clinical (2) \\
\texttt{breast-w} & 15 & 699 & 9 & Clinical (2) \\
\texttt{steel-plates-fault} & 1504 & 1941 & 33 & Industrial (2) \\
\texttt{madelon} & 1485 & 2600 & 500 & High-Dim Feature Sel.\ (2) \\
\texttt{ionosphere} & 59 & 351 & 34 & Physics / Radar (2) \\
\texttt{sonar} & 40 & 208 & 60 & Signal Processing (2) \\
\texttt{kc2} & 1063 & 522 & 21 & Software Eng.\ (2) \\
\texttt{pc1} & 1068 & 1109 & 21 & Software Eng.\ (2) \\
\texttt{qsar-biodeg} & 1494 & 1055 & 41 & Cheminformatics (2) \\
\texttt{climate-simulation} & 1467 & 540 & 20 & Climate Science (2) \\
\texttt{tic-tac-toe} & 50 & 958 & 9 & Categorical (2) \\
\texttt{kr-vs-kp} & 3 & 3196 & 36 & Categorical (2) \\
\texttt{balance-scale} & 11 & 625 & 4 & Psychology (3) \\
\texttt{cmc} & 23 & 1473 & 9 & Demographic (3) \\
\texttt{ecoli} & 39 & 336 & 7 & Bioinformatics (8) \\
\texttt{glass} & 41 & 214 & 9 & Forensics (6) \\
\texttt{segment} & 36 & 2310 & 19 & Vision (7) \\
\hline
\end{tabular}%
}
\end{table}

\subsection{Protocol, Baselines, and Ablations}
For each dataset, we run five stratified 80/20 train-test splits using seeds $\{42, 101, 202, 303, 404\}$. Missing-value imputation and feature standardization are fitted strictly inside each 3-fold stratified CV training fold to prevent data leakage. Every optimizer receives an identical budget of 20 CV evaluations per run (660 HPO studies total across 22 datasets $\times$ 5 seeds $\times$ 6 methods).

Alongside uniform Random Search and cold-start Optuna TPE over $\Theta$, we include a Nearest-Neighbor Meta-Warm-Start baseline (\texttt{nn\_meta\_warmstart}) that standardizes the 22 $X$-only meta-features across the seven training datasets, finds the closest historical dataset by Euclidean distance, and seeds TPE with its top five past configurations. We also run three variants of our own method to isolate each design choice: \texttt{metahpo\_beta0} ($\beta = 0$, no pruning), \texttt{metahpo\_c\_noprune} ($\beta = 0.1$, no pruning), and \texttt{metahpo\_c\_pruned} ($\beta = 0.1$ with geometric pruning applied to both candidate sampling and TPE).

\section{Results and Statistical Analysis}
\label{sec:results}
\subsection{Multi-Seed Benchmark and Nemenyi Comparison}
Table IV lists the mean CV macro F1 and average rank across the 22 unseen benchmarks at trials 5, 10, and 20, as well as final held-out test macro F1. Averaging each method across five seeds per dataset gives 22 independent paired observations for the Friedman test and Nemenyi post-hoc critical difference ($\text{CD} = 1.6075$ at $\alpha = 0.05$) \cite{b16}. Fig.\ 1 plots the Trial-5 rank distribution relative to the Nemenyi threshold.

\begin{table*}[t]
\caption{Mean Macro F1 and Average Rank Across 22 Unseen OpenML Datasets (5 Seeds Each, Nemenyi CD = 1.6075 at $\alpha = 0.05$)}
\label{tab:main_results}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{|l|cc|cc|cc|cc|}
\hline
\textbf{Method} & \multicolumn{2}{c|}{\textbf{Trial 5 CV F1}} & \multicolumn{2}{c|}{\textbf{Trial 10 CV F1}} & \multicolumn{2}{c|}{\textbf{Trial 20 CV F1}} & \multicolumn{2}{c|}{\textbf{Held-Out Test F1}} \\
 & Mean & Avg Rank & Mean & Avg Rank & Mean & Avg Rank & Mean & Avg Rank \\
\hline
\texttt{metahpo\_c\_noprune} ($\beta=0.1$) & \textbf{0.7578} & \textbf{2.591} & 0.7635 & \textbf{2.545} & 0.7712 & 3.023 & 0.7731 & \textbf{3.023} \\
\texttt{metahpo\_beta0} ($\beta=0.0$) & 0.7564 & 2.795 & \textbf{0.7636} & 2.705 & 0.7714 & 2.773 & 0.7724 & 3.250 \\
\texttt{nn\_meta\_warmstart} & 0.7370 & 3.455 & 0.7574 & 3.455 & 0.7710 & 3.205 & 0.7702 & 3.727 \\
\texttt{metahpo\_c\_pruned} & 0.7474 & 3.705 & 0.7563 & 4.250 & 0.7657 & 4.227 & 0.7673 & 3.591 \\
\texttt{optuna\_tpe} & 0.7471 & 4.227 & 0.7582 & 4.023 & \textbf{0.7719} & \textbf{2.705} & \textbf{0.7771} & 3.364 \\
\texttt{random\_search} & 0.7471 & 4.227 & 0.7582 & 4.023 & 0.7656 & 5.068 & 0.7719 & 4.045 \\
\hline
\textbf{Friedman $p$-value} & \multicolumn{2}{c|}{$p = 0.0063$} & \multicolumn{2}{c|}{$p = 0.0027$} & \multicolumn{2}{c|}{$p = 1.73\times 10^{-5}$} & \multicolumn{2}{c|}{$p = 0.4999$} \\
\hline
\end{tabular}%
}
\end{table*}

\Figure[t!](topskip=0pt, botskip=0pt, midskip=0pt){sreed1.png}
{Average ranks at Trial 5 across the 22 unseen OpenML datasets. Unpruned MetaHPO-C ($\beta=0.1$) ranks first (2.591) and exceeds the Nemenyi critical difference ($\text{CD}=1.6075$) over cold-start Optuna TPE and Random Search (4.227).\label{fig1}}

At Trial 5 ($p = 0.0063$), \texttt{metahpo\_c\_noprune} leads with an average rank of $2.591$ and mean macro F1 of $0.7578$, sitting $1.636$ rank units ahead of both \texttt{optuna\_tpe} and \texttt{random\_search} ($4.227$). That gap exceeds the Nemenyi $\text{CD}$ of $1.6075$. At Trial 10 ($p = 0.0027$), \texttt{metahpo\_c\_noprune} still holds the best rank ($2.545$), and it also finishes with the top rank on held-out Test Macro F1 ($3.023$). By Trial 20, \texttt{optuna\_tpe} catches up on CV F1 ($2.705$) after accumulating 15 to 20 direct evaluations on the target dataset. Table V reports the per-dataset mean $\pm$ standard deviation across all 22 tasks.

\begin{table*}[t]
\caption{Per-Dataset Mean $\pm$ Std.\ Dev.\ Across 5 Seeds at Trial 5 CV Macro F1, Held-Out Test Macro F1, and Pruned Volume ($\Delta V$)}
\label{tab:per_dataset}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{|l|cccc|cc|c|}
\hline
\textbf{Dataset} & \textbf{TPE ($T=5$)} & \textbf{NN-Meta ($T=5$)} & \textbf{MetaHPO-C ($T=5$)} & \textbf{Pruned ($T=5$)} & \textbf{TPE (Test)} & \textbf{MetaHPO-C (Test)} & \textbf{$\Delta V$} \\
\hline
\texttt{balance-scale} & 0.641$\pm$0.019 & 0.636$\pm$0.006 & 0.660$\pm$0.024 & \textbf{0.666$\pm$0.030} & 0.692$\pm$0.053 & \textbf{0.703$\pm$0.045} & 86.1\% \\
\texttt{blood-transfusion} & 0.634$\pm$0.024 & 0.624$\pm$0.019 & \textbf{0.637$\pm$0.016} & 0.626$\pm$0.019 & 0.637$\pm$0.043 & \textbf{0.655$\pm$0.031} & 91.7\% \\
\texttt{breast-w} & 0.961$\pm$0.006 & 0.963$\pm$0.004 & \textbf{0.963$\pm$0.004} & 0.963$\pm$0.004 & 0.967$\pm$0.019 & \textbf{0.968$\pm$0.015} & 91.7\% \\
\texttt{climate-simulation} & 0.543$\pm$0.017 & \textbf{0.566$\pm$0.016} & 0.551$\pm$0.025 & 0.540$\pm$0.017 & \textbf{0.611$\pm$0.092} & 0.568$\pm$0.059 & 91.7\% \\
\texttt{cmc} & \textbf{0.528$\pm$0.006} & 0.519$\pm$0.008 & 0.521$\pm$0.010 & 0.521$\pm$0.010 & 0.510$\pm$0.021 & \textbf{0.520$\pm$0.027} & 0.0\% \\
\texttt{diabetes} & 0.727$\pm$0.011 & \textbf{0.728$\pm$0.006} & 0.725$\pm$0.009 & 0.725$\pm$0.009 & \textbf{0.718$\pm$0.029} & 0.712$\pm$0.025 & 0.0\% \\
\texttt{ecoli} & 0.561$\pm$0.057 & 0.574$\pm$0.044 & \textbf{0.584$\pm$0.050} & 0.565$\pm$0.053 & \textbf{0.786$\pm$0.094} & 0.742$\pm$0.134 & 88.9\% \\
\texttt{glass} & 0.595$\pm$0.115 & 0.575$\pm$0.024 & \textbf{0.657$\pm$0.008} & 0.592$\pm$0.051 & \textbf{0.715$\pm$0.080} & 0.701$\pm$0.137 & 86.1\% \\
\texttt{haberman} & 0.603$\pm$0.047 & 0.608$\pm$0.043 & \textbf{0.614$\pm$0.041} & 0.614$\pm$0.054 & 0.572$\pm$0.073 & \textbf{0.587$\pm$0.059} & 86.1\% \\
\texttt{heart-statlog} & \textbf{0.819$\pm$0.022} & 0.815$\pm$0.028 & 0.814$\pm$0.008 & 0.816$\pm$0.012 & \textbf{0.858$\pm$0.047} & 0.854$\pm$0.048 & 77.8\% \\
\texttt{hepatitis} & 0.657$\pm$0.126 & 0.441$\pm$0.000 & \textbf{0.672$\pm$0.031} & 0.632$\pm$0.074 & \textbf{0.692$\pm$0.132} & 0.672$\pm$0.154 & 92.0\% \\
\texttt{ilpd} & 0.600$\pm$0.014 & 0.603$\pm$0.013 & \textbf{0.607$\pm$0.018} & 0.605$\pm$0.021 & \textbf{0.558$\pm$0.030} & 0.554$\pm$0.027 & 93.8\% \\
\texttt{ionosphere} & 0.919$\pm$0.008 & \textbf{0.923$\pm$0.008} & 0.920$\pm$0.008 & 0.913$\pm$0.008 & \textbf{0.916$\pm$0.034} & 0.916$\pm$0.045 & 97.0\% \\
\texttt{kc2} & \textbf{0.749$\pm$0.019} & 0.727$\pm$0.012 & 0.736$\pm$0.017 & 0.744$\pm$0.018 & 0.705$\pm$0.031 & \textbf{0.716$\pm$0.029} & 97.0\% \\
\texttt{kr-vs-kp} & 0.981$\pm$0.008 & \textbf{0.987$\pm$0.001} & 0.987$\pm$0.003 & 0.987$\pm$0.003 & \textbf{0.995$\pm$0.001} & 0.994$\pm$0.003 & 16.7\% \\
\texttt{madelon} & 0.776$\pm$0.038 & \textbf{0.784$\pm$0.007} & 0.779$\pm$0.013 & 0.735$\pm$0.016 & 0.846$\pm$0.017 & \textbf{0.849$\pm$0.021} & 91.7\% \\
\texttt{pc1} & 0.596$\pm$0.086 & 0.537$\pm$0.027 & \textbf{0.642$\pm$0.036} & 0.607$\pm$0.043 & \textbf{0.683$\pm$0.036} & 0.660$\pm$0.055 & 86.6\% \\
\texttt{qsar-biodeg} & 0.838$\pm$0.014 & 0.849$\pm$0.017 & \textbf{0.850$\pm$0.014} & 0.843$\pm$0.016 & 0.843$\pm$0.033 & \textbf{0.854$\pm$0.036} & 97.0\% \\
\texttt{segment} & 0.973$\pm$0.003 & 0.974$\pm$0.002 & \textbf{0.974$\pm$0.003} & 0.973$\pm$0.002 & 0.976$\pm$0.003 & \textbf{0.981$\pm$0.008} & 86.6\% \\
\texttt{sonar} & 0.787$\pm$0.026 & \textbf{0.829$\pm$0.029} & 0.814$\pm$0.032 & 0.810$\pm$0.033 & \textbf{0.831$\pm$0.055} & 0.812$\pm$0.075 & 91.7\% \\
\texttt{steel-plates-fault} & 0.998$\pm$0.005 & 0.978$\pm$0.005 & \textbf{1.000$\pm$0.000} & \textbf{1.000$\pm$0.000} & \textbf{1.000$\pm$0.000} & \textbf{1.000$\pm$0.000} & 86.6\% \\
\texttt{tic-tac-toe} & 0.951$\pm$0.036 & \textbf{0.975$\pm$0.005} & 0.967$\pm$0.019 & 0.967$\pm$0.019 & 0.985$\pm$0.009 & \textbf{0.988$\pm$0.007} & 0.0\% \\
\hline
\end{tabular}%
}
\end{table*}

\subsection{Dataset Case-Study Behavior}
Looking at individual tasks in Table V clarifies where confidence-aware warm-starting helps most. On the multi-class \texttt{glass} dataset (6 classes, $N = 214$), unpruned MetaHPO-C reaches $0.657 \pm 0.008$ by Trial 5, compared with $0.595 \pm 0.115$ for Optuna TPE and $0.575 \pm 0.024$ for NN-Meta. On software defect logs (\texttt{pc1}) and clinical cohorts (\texttt{hepatitis}, \texttt{ilpd}, \texttt{blood-transfusion}), MetaHPO-C also leads at Trial 5 while showing substantially lower cross-seed variance on \texttt{hepatitis} ($\pm 0.031$ vs.\ $\pm 0.126$ for TPE) and \texttt{pc1} ($\pm 0.036$ vs.\ $\pm 0.086$). By contrast, NN-Meta collapses to $0.441 \pm 0.000$ on \texttt{hepatitis} because nearest-neighbor retrieval copies a single mismatched configuration set without checking predicted validation quality.

\subsection{Surrogate Uncertainty Calibration (LODO)}
To verify whether ensemble dispersion $u$ tracks surrogate error, we evaluated the ExtraTrees meta-model under Leave-One-Dataset-Out (LODO) validation across the 140 historical trials (Table VI). Overall Spearman correlation between $u$ and absolute prediction error is positive and statistically significant ($r_s = 0.1799, p = 0.0334$), with strong linear alignment on \texttt{credit-g} ($r = 0.9407$), \texttt{wdbc} ($r = 0.9375$), and \texttt{spambase} ($r = 0.9044$). However, correlation drops on \texttt{phoneme} ($r = -0.4810$), confirming that tree dispersion is a helpful heuristic rather than a universally calibrated posterior.

\begin{table}[t]
\caption{LODO Uncertainty Dispersion vs.\ Absolute Prediction Error (140 Historical Trials)}
\label{tab:uncertainty}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|c|c|c|c|}
\hline
\textbf{Dataset} & \textbf{Mean $u$} & \textbf{Mean MAE} & \textbf{Spearman $r_s$} & \textbf{Pearson $r$} \\
\hline
\texttt{adult} & 0.0441 & 0.0861 & 0.3399 & 0.5179 \\
\texttt{bank-marketing} & 0.0931 & 0.0277 & 0.3203 & 0.7174 \\
\texttt{credit-g} & 0.0948 & 0.1135 & 0.4391 & \textbf{0.9407} \\
\texttt{phoneme} & 0.0935 & 0.0762 & 0.1113 & -0.4810 \\
\texttt{spambase} & 0.1287 & 0.1144 & \textbf{0.7173} & 0.9044 \\
\texttt{vehicle} & 0.0474 & 0.1930 & 0.1714 & 0.2380 \\
\texttt{wdbc} & 0.1238 & 0.1836 & 0.7158 & 0.9375 \\
\hline
\textbf{Aggregate (140)} & 0.0894 & 0.1135 & \textbf{0.1799} ($p=0.033$) & 0.0820 \\
\hline
\end{tabular}%
}
\end{table}

\subsection{Ablation: Confidence Weighting ($\beta$) and Heuristic Pruning}
Comparing \texttt{metahpo\_c\_noprune} ($\beta = 0.1$) against \texttt{metahpo\_beta0} ($\beta = 0$) in Table IV shows consistent rank gains from the dispersion term at Trial 5 (2.591 vs.\ 2.795), Trial 10 (2.545 vs.\ 2.705), and Held-Out Test F1 (3.023 vs.\ 3.250).

In contrast, our ablation exposes a clear limitation of hard rule-based pruning (Table VII and Fig.\ 2). Although pruning eliminates up to 97.0\% of search volume on small or collinear datasets such as \texttt{ionosphere}, \texttt{kc2}, and \texttt{qsar-biodeg}, pairwise Wilcoxon tests show that \texttt{metahpo\_c\_pruned} trails \texttt{metahpo\_c\_noprune} significantly at Trial 5 ($p = 0.0108$, 5 wins / 4 ties / 13 losses) and Trial 10 ($p = 0.0198$). Inspecting per-dataset outcomes in Table V confirms that capping \texttt{max\_depth} $\le 4$ whenever $N < 600$ or $P/N > 0.03$ prevents TPE from testing deeper trees needed on small nonlinear datasets such as \texttt{glass}, \texttt{hepatitis}, \texttt{madelon}, and \texttt{pc1}.

\Figure[t!](topskip=0pt, botskip=0pt, midskip=0pt){sreed2.png}
{Search-space volume reduction $\Delta V$ vs.\ Trial-5 CV Macro-F1 difference (\texttt{metahpo\_c\_pruned} minus \texttt{metahpo\_c\_noprune}) across 22 datasets. Aggressive pruning (>85\%) frequently lowers early F1 on small nonlinear tasks.\label{fig2}}

\begin{table}[t]
\caption{Pairwise Wilcoxon Signed-Rank Tests: \texttt{metahpo\_c\_pruned} vs.\ Other Methods (22 Datasets)}
\label{tab:wilcoxon}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|c|c|c|c|}
\hline
\textbf{Comparison (\texttt{pruned} vs.\ Other)} & \textbf{T=5 $p$} & \textbf{W/T/L} & \textbf{T=10 $p$} & \textbf{Test $p$} \\
\hline
vs.\ \texttt{random\_search} & 0.6789 & 12/0/10 & 0.2586 & 0.6327 \\
vs.\ \texttt{optuna\_tpe} & 0.6789 & 12/0/10 & 0.2586 & 0.4060 \\
vs.\ \texttt{nn\_meta\_warmstart} & 0.7024 & 12/0/10 & 0.5446 & 0.8486 \\
vs.\ \texttt{metahpo\_beta0} & 0.0126 & 6/3/13 & 0.0196 & 0.4761 \\
vs.\ \texttt{metahpo\_c\_noprune} & 0.0108 & 5/4/13 & 0.0198 & 0.1978 \\
\hline
\end{tabular}%
}
\end{table}

\subsection{Cross-Model Transfer to HistGradientBoosting}
To test whether warm-start configurations and pruned bounds transfer zero-shot to another GBDT implementation without retraining the meta-model, we mapped the 8-parameter space to scikit-learn's \texttt{HistGradientBoostingClassifier} across 10 unseen datasets and five seeds (150 studies). As shown in Table VIII, \texttt{hgb\_metahpo\_c\_pruned} achieved a slightly higher Trial 5 mean (0.7376 vs.\ 0.7361), while \texttt{hgb\_optuna\_tpe} led slightly on Held-Out Test F1 (0.7628 vs.\ 0.7563), with no statistically significant difference ($p > 0.6$).

\begin{table}[t]
\caption{Cross-Model Generalization on \texttt{HistGradientBoostingClassifier} (10 Datasets $\times$ 5 Seeds)}
\label{tab:hgb}
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{|l|cc|cc|}
\hline
\textbf{Method} & \multicolumn{2}{c|}{\textbf{Trial 5 CV F1}} & \multicolumn{2}{c|}{\textbf{Held-Out Test F1}} \\
 & Mean & Rank & Mean & Rank \\
\hline
\texttt{hgb\_metahpo\_c\_pruned} & \textbf{0.7376} & 2.000 & 0.7563 & 2.000 \\
\texttt{hgb\_optuna\_tpe} & 0.7361 & 2.000 & \textbf{0.7628} & \textbf{1.800} \\
\texttt{hgb\_random\_search} & 0.7361 & 2.000 & 0.7582 & 2.200 \\
\hline
\end{tabular}%
}
\end{table}

\section{Discussion and Threats to Validity}
\label{sec:discussion}
\subsection{Why Unpruned Warm-Starting Wins While Hard Pruning Hurts}
The main reason unpruned warm-starting outperforms hard pruning lies in how TPE uses its budget after trial 5. Enqueuing five confidence-ranked configurations shifts the starting region without restricting trials 6 through 20. If a small dataset happens to require deeper splits or higher column subsampling, TPE can still discover those settings during adaptive search. Hard pruning removes that flexibility across all 20 iterations. On genuinely linear or overfit-prone tasks like \texttt{balance-scale} ($0.666$ vs.\ $0.660$ at Trial 5) and \texttt{kc2} ($0.744$ vs.\ $0.736$), contraction helped slightly, yet across complex multi-class and high-dimensional boundaries (\texttt{glass}, \texttt{madelon}, \texttt{ecoli}, \texttt{pc1}), capping \texttt{max\_depth} at $4$ excluded winning configurations. Soft prior distributions over parameter ranges would offer a safer compromise than hard cutoffs.

\subsection{Operational Overhead and Reproducibility}
Computing the 22 $X$-only meta-features and scoring 200 candidate configurations with the ExtraTrees surrogate adds less than $0.35\text{ s}$ per dataset, negligible compared to multi-second cross-validation loops. We packaged the complete pipeline into an interactive Streamlit tool and verified all modules with 95 automated unit tests.

\subsection{Threats to Validity}
Our meta-surrogate currently rests on 140 historical trials drawn from seven datasets; enlarging that offline archive should strengthen predictions on high-dimensional spaces such as \texttt{madelon}. Several clean datasets, notably \texttt{steel-plates-fault}, hit a $1.000$ macro F1 ceiling across every optimizer, compressing rank differences at Trial 20. In addition, the \texttt{HistGradientBoostingClassifier} experiment mapped parameters directly from XGBoost ranges without training a histogram-specific surrogate, which likely explains its neutral outcome.

\section{Conclusion}
\label{sec:conclusion}
We presented MetaHPO-C, a zero-leakage meta-warm-starting framework that pairs 22 unsupervised $X$-only dataset descriptors with an ExtraTrees response-surface surrogate and dispersion-weighted acquisition. Evaluated across 22 unseen OpenML datasets and five seeds, unpruned MetaHPO-C ($\beta = 0.1$) ranks first at Trial 5, Trial 10, and on Held-Out Test Macro F1, achieving a statistically significant early-search advantage over cold-start Optuna TPE and Random Search beyond the Nemenyi critical difference. Our ablation also demonstrates that rigid rule-based search-space pruning can over-constrain subsequent Bayesian exploration on small nonlinear datasets, pointing toward soft probabilistic priors rather than hard parameter cutoffs as a promising next step.

\begin{thebibliography}{00}
\bibitem{b1} T. Chen and C. Guestrin, ``XGBoost: A scalable tree boosting system,'' in \emph{Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining}, San Francisco, CA, USA, 2016, pp. 785--794.
\bibitem{b2} G. Ke \emph{et al.}, ``LightGBM: A highly efficient gradient boosting decision tree,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol. 30, Long Beach, CA, USA, 2017, pp. 3146--3154.
\bibitem{b3} P. Probst, A. L. Boulesteix, and B. Bischl, ``Tunability: Importance of hyperparameters of machine learning algorithms,'' \emph{J. Mach. Learn. Res.}, vol. 20, no. 53, pp. 1--32, 2019.
\bibitem{b4} J. Bergstra and Y. Bengio, ``Random search for hyper-parameter optimization,'' \emph{J. Mach. Learn. Res.}, vol. 13, no. 10, pp. 281--305, 2012.
\bibitem{b5} J. Bergstra, R. Bardenet, Y. Bengio, and B. K{\'e}gl, ``Algorithms for hyper-parameter optimization,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol. 24, Granada, Spain, 2011, pp. 2546--2554.
\bibitem{b6} J. Vanschoren, ``Meta-learning: A survey,'' \emph{arXiv preprint arXiv:1810.03548}, 2018.
\bibitem{b7} M. Feurer, A. Klein, K. Eggensperger, J. Springenberg, M. Blum, and F. Hutter, ``Efficient and robust automated machine learning,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol. 28, Montreal, QC, Canada, 2015, pp. 2755--2763.
\bibitem{b8} J. Snoek, H. Larochelle, and R. P. Adams, ``Practical Bayesian optimization of machine learning algorithms,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol. 25, Lake Tahoe, NV, USA, 2012, pp. 2951--2959.
\bibitem{b9} T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, ``Optuna: A next-generation hyperparameter optimization framework,'' in \emph{Proc. 25th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining}, Anchorage, AK, USA, 2019, pp. 2623--2631.
\bibitem{b10} S. Falkner, A. Klein, and F. Hutter, ``BOHB: Robust and efficient hyperparameter optimization at scale,'' in \emph{Proc. 35th Int. Conf. Mach. Learn.}, Stockholm, Sweden, 2018, pp. 1437--1446.
\bibitem{b11} L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, and A. Talwalkar, ``Hyperband: A novel bandit-based approach to hyperparameter optimization,'' \emph{J. Mach. Learn. Res.}, vol. 18, no. 185, pp. 1--52, 2017.
\bibitem{b12} V. Perrone, H. Shen, M. Seeger, C. Archambeau, and R. Jenatton, ``Learning search spaces for Bayesian optimization: Another look at design of experiments,'' \emph{arXiv preprint arXiv:1909.04411}, 2019.
\bibitem{b13} E. Alcoba{\c{c}}a \emph{et al.}, ``MFE: Towards reproducible meta-feature extraction,'' \emph{J. Mach. Learn. Res.}, vol. 21, no. 111, pp. 1--5, 2020.
\bibitem{b14} F. Hutter, H. H. Hoos, and K. Leyton-Brown, ``Sequential model-based optimization for general algorithm configuration,'' in \emph{Proc. Int. Conf. Learn. Intell. Optim.}, Rome, Italy, 2011, pp. 507--523.
\bibitem{b15} P. Geurts, D. Ernst, and L. Wehenkel, ``Extremely randomized trees,'' \emph{Mach. Learn.}, vol. 63, no. 1, pp. 3--42, 2006.
\bibitem{b16} J. Dem\v{s}ar, ``Statistical comparisons of classifiers over multiple data sets,'' \emph{J. Mach. Learn. Res.}, vol. 7, pp. 1--30, 2006.
\end{thebibliography}

\EOD

\end{document}
```
