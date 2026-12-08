# PromQL to SQL

Conventions of the `prom_*` functions:

- Times (`start`, `end`, `step`, `window`) are Unix milliseconds. `epoch_ms(now())` gives the
  current time. Below, `S` and `E` stand for the start and end of the range.
- Matchers are a list of `[label, operator, value]` triples; operators are `=`, `!=`, `=~`,
  `!~`. `[]` selects every series of the metric. Regular expressions are anchored, as in
  PromQL.
- The result columns are `series_id`, `labels` (a map: `labels['datname']`), `t` (the step
  time, ms) and `value`. `prom_agg` returns `labels`, `t`, `value`.
- An instant query at time `T` is a range query with `start = end = T` and `step = 300000`.

| PromQL | SQL |
|---|---|
| `m{cluster="c"}` at time T | `SELECT labels, value FROM prom_last('m', [['cluster','=','c']], T, T, 300000)` |
| `m` as a range query, step 1m | `SELECT labels, t, value FROM prom_last('m', [], S, E, 60000)` |
| `m{datname=~"a\|b", mode!="idle"}` | matchers `[['datname','=~','a\|b'], ['mode','!=','idle']]` |
| `rate(m[5m])`, step 1m | `SELECT labels, t, value FROM prom_rate('m', [], S, E, 60000, 300000)` |
| `irate(m[5m])`, `increase(m[1h])`, `delta(m[1h])` | `prom_irate`, `prom_increase`, `prom_delta`, same arguments as `prom_rate` |
| `max_over_time(m[1h])` | `SELECT labels, t, value FROM prom_max_over_time('m', [], S, E, 60000, 3600000)` |
| `avg_`, `min_`, `sum_`, `count_`, `stddev_`, `last_`, `first_over_time` | `prom_avg_over_time`, ... same arguments |
| `quantile_over_time(0.95, m[1h])` | `SELECT labels, t, value FROM prom_quantile_over_time(0.95, 'm', [], S, E, 60000, 3600000)` |
| `sum by (datname) (rate(m[5m]))` | `SELECT labels['datname'] AS datname, t, value FROM prom_agg('sum', 'rate', 'm', [], S, E, 60000, 300000, p_by := ['datname'])` |
| `avg`, `min`, `max`, `count by (...)` | `prom_agg` with `'avg'`, `'min'`, `'max'`, `'count'` |
| `topk(10, rate(m[5m]))` | `SELECT labels, t, value FROM prom_topk(10, 'rate', 'm', [], S, E, 60000, 300000)` |
| `bottomk(10, ...)` | `prom_topk(..., p_bottom := true)` |
| last value of every series now | `SELECT labels, value FROM prom_last('m', [], epoch_ms(now()), epoch_ms(now()), 300000)` |
| raw samples (no PromQL equivalent) | `SELECT ts, labels, value FROM pgai_samples('m', [], S, E) ORDER BY ts` |
| label values: `label_values(m, datname)` | `SELECT DISTINCT labels['datname'] FROM series WHERE metric = 'm'` |
| metric names with type and interval | `SELECT metric, type, interval_s FROM metric_dict` |
| `histogram_quantile(...)` | Not available. |

A window of `0` means no `[d]` was given. Expressions over several series (a ratio of two
rates, for example) are written as an SQL join of two calls on `labels` and `t`.

`pgai promql` was removed with VictoriaMetrics; it exits 1 and points to `pgai mon sql`.
