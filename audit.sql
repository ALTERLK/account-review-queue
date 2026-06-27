-- One row per (month, application). Tie identifiers are generated before ranking.
-- All budgets are percentages of that month's complete application volume.
WITH ranks AS (
    SELECT month, fraud_bool AS label,
           COUNT(*) OVER (PARTITION BY month) AS volume,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY lightgbm DESC, tie) AS boosted,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY logistic DESC, tie) AS linear,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY gbm_without_activity DESC, tie) AS ablated,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY shallow_tree DESC, tie) AS tree,
           lightgbm AS risk
    FROM evaluation
    WHERE month IN (6, 7)
), quotas AS (
    SELECT *, CAST(volume * 2 / 100 AS INT) AS slots FROM ranks
)
SELECT month, COUNT(*) AS n, SUM(label) AS fraud,
       SUM(boosted <= slots) AS budget,
       SUM((boosted <= slots) * label) AS lightgbm,
       SUM((linear <= slots) * label) AS logistic,
       SUM((ablated <= slots) * label) AS gbm_without_activity,
       SUM((tree <= slots) * label) AS shallow_tree,
       SUM(risk >= :threshold) AS above_cut,
       SUM((risk >= :threshold) * label) AS fixed_cut
FROM quotas
GROUP BY month ORDER BY month;
