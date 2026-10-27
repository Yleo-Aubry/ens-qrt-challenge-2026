# QRT Data Challenge 2026 (ENS, challenge 167) — pipeline reproductible de bout en bout

Ce dépôt reproduit, des CSV bruts du challenge jusqu'au fichier de soumission, notre meilleure solution :
**précision 0,81556 au LB public** (`out/submission_e2e.csv`). Le code s'exécute sous Windows comme sous Linux
(Python ≥ 3.11), à partir de données de marché publiques et gratuites.

Aucun hyperparamètre n'a été choisi d'après le LB public. Les réglages viennent de la recherche (calés sur le train
2006-2015 ou sur l'évaluation interne « lag 0 » décrite plus bas). Deux pistes d'amélioration testées ensuite avec un
protocole fixé à l'avance ont été rejetées : la solution est stable.

## Le principe

1. **Reconstruction des dates.** Les fenêtres du test (20 rendements quotidiens par allocation) sont espacées de
   21 jours ouvrés du calendrier union des 4 places (Tokyo, Hong Kong, Séoul, Shanghai). Les calendriers de bourse
   permettent de les dater exactement (artefacts fournis dans `artifacts/`).
2. **Lignes visibles (58 %).** Quand la place a eu h ≥ 1 jour fermé entre deux fenêtres, le rendement cible
   réapparaît dans la fenêtre suivante, en position `RET_{21−h}`, sous une version tardive un peu bruitée.
   On prédit alors `signe( z(fuite) + c · z(modèle) )`, avec c entre 0,1 et 0,4 selon la place.
3. **Lignes invisibles (42 %) : un modèle de réplication.**
   - Allocations hebdomadaires : ridge locale à noyau exponentiel bilatéral (τ = 60 jours, jour cible exclu, a priori
     adaptatif à long terme) sur les rendements des actions de la place, avec des univers *point-in-time* (top N par
     volume échangé, seuils de liquidité, KOSPI 200, CSI 300). On fait la moyenne à poids égaux des z-scores de
     plusieurs univers.
   - 24 allocations quotidiennes : bibliothèque de portefeuilles-signaux neutralisés (rendement cumulé / volatilité,
     neutralisé contre une ACP), gabarit propre de chaque allocation et modèle poolé.
4. **Entraînement** sur les jours *connus* du test (≈ 2 200 jours par place, publiés dans les fenêtres elles-mêmes),
   chaque jour cible étant exclu de son propre ajustement.

## Installation

```bash
pip install -r requirements.txt
```

Déposer `X_train.csv`, `y_train.csv` et `X_test.csv` (challengedata.ens.fr, challenge 167) dans `data/challenge/`.

## Commandes, dans l'ordre

Toutes se lancent depuis la racine du dépôt. Durées mesurées sur un PC à 12 cœurs avec 7 Go de RAM.

| # | Commande | Rôle | Durée |
|---|---|---|---|
| 1 | `python -m qrt167 prepare` | CSV → `work/tensor.npz` et séries des jours connus | 15 s |
| 2 | `python -m qrt167 test-a` | Non-régression : prédictions de membres v47 fournies (`legacy/`) → soumission v47 au bit près (MD5 `9e456701e9ed3dadd364641c5438eb31`) | 3 s |
| 3 | `python -m qrt167 download` | Données de marché → `data/cache/` : listes JPX/HKEX, Yahoo (Tokyo, HK), baostock (actions A), marcap (Corée). Reprise automatique ; relancer en cas d'échec | ~2 h (baostock) |
| 4 | `python -m qrt167 ext` | caches → fichiers lus par les membres (`data/ext/`) | ~3 min |
| 5 | `python -m qrt167 members --jobs 2` | 30 jobs, 34 membres → `members/` (un fichier par membre) | ~1 h 30 |
| 6 | `python -m qrt167 build` | membres → `out/submission_e2e.csv` | 3 s |
| 7 | `python -m qrt167 eval-lag0` | précision interne de chaque ensemble et de chaque membre | 10 s |
| 8 | `python -m qrt167 compare` | accord avec v31 et v47, lag 0 comparé aux références (`data/challenge/submission_v31.csv` requis, non fourni) | 10 s |

Total de bout en bout : environ 3 h 30. Le facteur limitant est la RAM, avec un pic d'environ 1,3 Go par job Tokyo.

## Organisation du code

```
configs/v47.json   la recette complète : chemins, jobs (membres), ensemble en 3 étages
qrt167/
  data.py          CSV → tenseur (dates × allocations × lags)
  calendar.py      dates réelles des fenêtres, séries des jours connus, jour cible de chaque ligne du test
  kernel.py        ridge locale à noyau bilatéral, leave-one-day-out, a priori adaptatif
  markets.py       données de marché et bibliothèques de facteurs (alphas, ACP alignées)
  universes.py     univers point-in-time par place
  members.py       fonction de réplication paramétrée (4 places) et ordonnanceur de jobs
  daily.py         allocations quotidiennes et hebdomadaires « à signal »
  ensemble.py      combinaison des membres et règle visible / invisible → soumission
  evaluate.py      eval-lag0, compare
  legacy.py        import des prédictions de membres v47 (test A)
  download/        JPX/HKEX, Yahoo (yfinance), baostock, marcap
artifacts/         artefacts de reconstruction du calendrier
data/ext/          petits fichiers fournis : KOSPI 200 PIT, compositions CSI 300/500, bibliothèques de facteurs
legacy/            prédictions des membres de v47 (test de non-régression)
out/               submission_e2e.csv (LB 0,81556) et rapport de comparaison
```

## Résultats

| | Tokyo | HK | Corée | Shanghai |
|---|---|---|---|---|
| Lag 0, hebdomadaires | 0,747 | 0,744 | 0,764 | 0,809 |
| Lag 0, quotidiennes | 0,772 | 0,791 | 0,801 | 0,871 |
| Accord avec v47 (invisibles) | 96,3 % | 98,6 % | 100 % | 100 % |

- `submission_e2e.csv` diffère de la version de recherche v47 sur 201 lignes sur 31 870, avec le même score (0,81556).
- Corée et Chine : les sources (marcap, baostock) redonnent exactement les membres de v47.
  Tokyo et HK : Yahoo révise les cours ajustés et supprime les titres radiés, d'où un léger écart.
- **Évaluation « lag 0 »** : sur les dates de fenêtre du test, la valeur publiée en `RET_1` sert de label (même
  structure de trous que les cibles invisibles), avec erreur-type par bootstrap sur les jours (voir `out/compare_e2e.md`).

## Repli si une source de données manque

`build` combine les membres disponibles de chaque place. Si aucun ne l'est, les lignes visibles prennent le signe
de la fuite seule et les lignes invisibles le signe moyen de la cible de l'allocation sur le train.

## Limites connues

- Un nouveau téléchargement Yahoo ne redonne pas exactement nos données. Le résultat est très proche, mais pas
  identique au bit près.
- `members --config <autre fichier>` ne transmet pas la config aux sous-processus : seule la config par défaut
  (`configs/v47.json`) est prise en charge par l'ordonnanceur de cette version.
- `artifacts/` vient de la phase de recherche : les scripts de reconstruction du calendrier ne sont pas inclus.
