-- One row per hour. COMP = 1 means no air intake (off or offloaded).
WITH ordered AS (
  SELECT *, LAG(comp) OVER (ORDER BY timestamp) AS prev_comp
  FROM readings
)
SELECT strftime('%Y-%m-%d %H:00:00', timestamp) AS hour,
       COUNT(*)                 AS n_samples,
       AVG(tp2)                 AS tp2_mean,
       AVG(tp3)                 AS tp3_mean,
       MIN(tp3)                 AS tp3_min,
       AVG(h1)                  AS h1_mean,
       AVG(dv_pressure)         AS dv_pressure_mean,
       AVG(reservoirs)          AS reservoirs_mean,
       AVG(oil_temperature)     AS oil_temp_mean,
       MAX(oil_temperature)     AS oil_temp_max,
       AVG(motor_current)       AS motor_current_mean,
       AVG(1 - comp)            AS load_fraction,
       SUM(CASE WHEN prev_comp = 1 AND comp = 0 THEN 1 ELSE 0 END) AS load_starts
FROM ordered
GROUP BY hour
ORDER BY hour;
