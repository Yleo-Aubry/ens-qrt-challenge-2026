# qrt167_clean — reproduction propre de v47 (QRT Data Challenge 2026, challenge 167)

Code propre et exécutable de bout en bout sous Windows (Python 3.13 ; numpy, pandas, scipy, pyarrow ; plus `yfinance`,
`baostock` et `openpyxl` pour les téléchargements). On part des CSV bruts du challenge et de données de marché
publiques, et on arrive à `out/submission_e2e.csv`. Le dossier de référence `qrt167_replication\` n'est jamais modifié.

**Aucun réglage n'a été choisi d'après le LB public.** Tous les hyperparamètres (c, hmax, τ = 60, λ, univers, poids
égaux) sont repris tels quels de la recette documentée de v47 (`cfg_v47_*.json`, `run_members.sh`). L'évaluation
interne se fait en « lag 0 » (voir plus bas).

## Commandes, dans l'ordre

Toutes se lancent depuis ce dossier (`cd qrt167_clean`). La colonne Durée donne les temps mesurés sur la machine de référence (12 cœurs, 7 Go).

| # | Commande | Ce qu'elle fait | Durée |
|---|---|---|---|
| 1 | `python -m qrt167 prepare` | CSV du challenge (`paths.challenge_dir` dans `configs/v47.json`) → `work/tensor.npz` et séries des jours connus | 15 s |
| 2 | `python -m qrt167 test-a` | **Non-régression A** : prédictions de membres v47 fournies (`legacy/`) → `out/submission_v47_legacy.csv`, MD5 attendu `9e456701e9ed3dadd364641c5438eb31` | 3 s |
| 3 | `python -m qrt167 download` | Listes JPX/HKEX, Yahoo (Tokyo, HK), baostock (actions A des CSI 300/500, CSI 300 d'abord), marcap (KRX) → `data/cache/`. Reprise automatique : relancer pour reprendre les échecs | Yahoo ~25 min, marcap ~1 min, baostock ~2 h (CSI 300 : ~1 h) |
| 4 | `python -m qrt167 ext` | caches → `data/ext/` (fichiers lus par les membres) | ~3 min |
| 5 | `python -m qrt167 members --jobs 2` | 30 jobs, 34 membres (jours cibles du test + jours lag 0) → `members/<nom>.npz` (un fichier par membre, sans verrou) ; journaux dans `logs/` | voir § Durées |
| 6 | `python -m qrt167 build` | `members/` → `out/submission_e2e.csv` | 3 s |
| 7 | `python -m qrt167 eval-lag0` | précision lag 0 de chaque ensemble et de chaque membre → `out/lag0_eval.csv` | 10 s |
| 8 | `python -m qrt167 compare` | accord avec v31 et v47 (total, et par place × visible/invisible), lag 0 comparé aux références, membres régénérés comparés aux membres v47 → `out/compare_e2e.md` | 10 s |

Options : `members NOM ...` ne relance que ces jobs ; `--force` recalcule même si la sortie existe ;
`download cn-all` télécharge toutes les actions A (~5 500, plusieurs heures ; inutile pour v47).
Variables d'environnement : aucune. Le CLI fixe lui-même `OPENBLAS_NUM_THREADS=1` dans les jobs.

## Organisation

```
configs/v47.json     la recette complète : chemins, jobs (membres), ensemble (3 étages)
qrt167/
  data.py            CSV → tenseur (dates × allocations × lags), groupes, allocations quotidiennes
  calendar.py        dates réelles des fenêtres du test, séries des jours connus, jour cible de chaque ligne
  kernel.py          ridge locale à noyau exponentiel bilatéral, LOO, a priori adaptatif (GroupKernel, solve_prior, prep2)
  markets.py         chargement des données de marché, bibliothèques de facteurs (alphas + ACP alignées)
  universes.py       univers point-in-time par place (statique, top N PIT, seuils de liquidité, KOSPI 200, CSI 300)
  members.py         une fonction de réplication paramétrée pour les 4 places + ordonnanceur de jobs
  daily.py           allocations quotidiennes (daily_v2, pool2) et hebdomadaires « à signal » (weekly_v2)
  ensemble.py        fusion de build_ens.py et de build_daily.py : étages weekly → daily → signal
  evaluate.py        eval-lag0, compare
  legacy.py          import des pickles v47 (test A)
  download/          lists.py (JPX, HKEX), yahoo.py, baostock_cn.py, marcap_kr.py
artifacts/           artefacts de calendrier fournis (union_cal, test_calendar, testdates_scan, v4_testrows, build_sel_g*, ...)
data/ext/            petits fichiers fournis (KOSPI 200 PIT, CSI 300/500, bibliothèques coréenne et chinoise, indices) + fichiers construits
```

Différences avec le code de recherche (les mathématiques sont inchangées) :
- plus aucun chemin Linux en dur, plus de variables d'environnement, plus de `fcntl` : un fichier par membre ;
- options mortes supprimées (KMIX, KWEEK, KLEFT, SHOCKCLEAN, EXCL_LAG0, CNCH, SECLEG, LAGW, VINT, SECN, PCAN, SIGLIB) ;
- les 4 scripts de réplication par place (`jp_wide_test`, `cap_pit_test`, `kr_k200_test`, `cn_g_test`) deviennent une
  seule fonction (`members.run_replicate`) paramétrée par l'univers, la bibliothèque, τ, λ, q et la constante ;
- les variantes de λ d'un même univers (K/Kl2, Gl1/Gl1.5/Gl2) partagent leurs grammiennes : un seul calcul ;
- chaque job prédit d'un coup les jours cibles du test (build) et les dates de fenêtre (lag 0) ;
- Tokyo : les données téléchargées ne contiennent que les jours de bourse de Tokyo, donc la variante `_hf`
  (HOLFIX) est la seule et le repli `A|A_hf` n'a plus lieu d'être. Pour le test A, `legacy.py` applique ce repli à l'import ;
- les jambes overnight/intraday de Tokyo restent calculées sur les titres du TOPIX, comme dans v47.

## Données : ce qui change par rapport aux fichiers d'origine

| Place | Source | Écart attendu |
|---|---|---|
| Corée | marcap (GitHub FinanceData) | aucun : les membres régénérés sont identiques à ceux de v47 (corrélation 1,000) |
| Tokyo, HK | Yahoo (yfinance), liste JPX/HKEX actuelle | Yahoo révise les cours ajustés et supprime les titres radiés : membres proches, mais pas identiques |
| Chine | baostock (cours post-ajustés) | très faible (même source) |

## Repli si une source manque (étape 6)

`build` combine les membres **disponibles** de chaque place et de chaque étage ; un membre absent est signalé
(`MISSING member ...`) puis ignoré. Si aucun membre d'un groupe n'est disponible pour un étage :
- lignes visibles (h ≤ hmax) : **signe de la fuite seule** ;
- lignes invisibles : signe de la moyenne de la cible de l'allocation sur le train (repli neutre, non calé sur le LB).

Exemple : sans baostock, la Chine perd tous ses membres (hebdomadaires et quotidiens) ; ses lignes visibles restent
prédites par la fuite et ses lignes invisibles par le signe moyen du train.

## Évaluation interne « lag 0 »

Les dates de fenêtre du test (lag 0) ont la même structure de trous que les jours cibles invisibles. La valeur publiée
en `RET_1` sert de label, et le jour est exclu de son propre ajustement (LOO). `eval-lag0` donne la précision de
chaque ensemble, avec l'erreur-type d'un bootstrap sur les jours. Références du README v47 (hebdomadaires) : Tokyo 0,750,
HK 0,749, Corée 0,763, Chine 0,809 ; quotidiennes : 0,77, 0,79, 0,80, 0,87. Environ la moitié d'un écart en lag 0 passe au LB.

## Durées (mesurées le 27/10/2026, 2 jobs en parallèle, un seul thread BLAS par job)

| Membres | Durée par job | Pic de RAM |
|---|---|---|
| Corée (6 réplications, dv2, pool2, wsig) | 1-3 min | ~0,6 Go |
| HK (7 réplications) | ~6 min | ~1 Go |
| Chine (`cn_G_q0` = 3 λ en un seul job) | ~16 min | ~1 Go |
| Tokyo (5 réplications) | 22-35 min | ~1,3 Go |
| dv2 / pool2 / wsig (Tokyo, HK, Chine) | < 1 min | < 1 Go |

Tous les membres prennent environ 1 h 30 en tout avec `--jobs 2`. La chaîne complète, téléchargements compris, prend environ 3 h.

## Résultat du run du 27/10/2026 (`out/compare_e2e.md`)

- `submission_e2e.csv` diffère de v47 sur 201 lignes sur 31 870 (accord 99,4 %), et de v31 sur 5,3 % des lignes (v47 diffère de v31 sur 5,1 %).
- Corée et Chine : identiques à v47 (mêmes sources). Tokyo : accord de 96,3 % sur les lignes invisibles et de 99,1 % sur les visibles. HK : 98,6 % et 99,7 %.
- Lag 0, hebdomadaires : Tokyo 0,747 (réf. 0,750), HK 0,744 (0,749), Corée 0,764 (0,763), Chine 0,809 (0,809) ;
  quotidiennes : 0,772, 0,791, 0,801, 0,871 (réf. 0,77, 0,79, 0,80, 0,87). Tous les écarts restent dans 1 erreur-type.
- Baostock : 45 échecs, tous des membres du CSI 500 seul, qui ne servent pas à v47. Il manque 1 titre du CSI 300 sur 622.
