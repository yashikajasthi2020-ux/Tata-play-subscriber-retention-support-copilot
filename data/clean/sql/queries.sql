SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(TRIM(r.status)) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

SELECT COUNT(*) AS never_recharged_subscribers
FROM subscribers s
WHERE NOT EXISTS (
    SELECT 1
    FROM recharges r
    WHERE r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
);

SELECT
    subscriber_id,
    city,
    tenure_months,
    RANK() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC
    ) AS city_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC
    ) AS city_dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY tenure_months DESC, subscriber_id
    ) AS city_row_number
FROM subscribers;

SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date;